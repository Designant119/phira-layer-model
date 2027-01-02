"""CPU regressions. Only the optional integration test needs local weights."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['AR_DEVICE'] = 'cpu'
import ar_attn as A
import ar_core as ac
import ar_core_cal as calibration
import attn_candidates as tokens
import build_official_notes as builder
import clean_hold_overlaps as cleaner
from clearance import Rules, actual_distances, in_bounds, in_hold
import eval_attn_v3 as evaluation
import feel_metrics
import training_state


def setUpModule():
    torch.set_num_threads(1)


def chart():
    return dict(
        x=np.array([0.1, -4.0, 2.61, 3.0, -4.0, 0.0]),
        b=np.array([0.0, 1.0, 2.0, 3.0, 3.0, 4.0]),
        t=np.array([2, 1, 0, 0, 1, 3]),
        tail=np.array([4.0, *([np.nan] * 5)]),
        file='example',
        diff='HD',
    )


def tiny_model(scorer=True):
    torch.manual_seed(21)
    return A.AttnChartModel(
        d=16, heads=2, layers=1, dropout=0.1, type_enc='gru', candidate_scorer=scorer
    ).eval()


def frame(c, name='example'):
    return pd.DataFrame(
        dict(
            x=c['x'],
            beat=c['b'],
            type=np.array(feel_metrics.TNAMES)[c['t']],
            tail_beat=c['tail'],
            file=name,
            diff=c['diff'],
        )
    )


class DataTests(unittest.TestCase):
    def test_split(self):
        tr, va, te = feel_metrics.frozen_split()
        self.assertEqual((len(tr), len(va), len(te)), (225, 39, 65))
        # Reproduce the prior split3 algorithm once on the *original* corpus.
        songs = sorted(set(pd.read_csv(ROOT / 'step3_notes_dedup_v2.csv', usecols=['file']).file))
        np.random.RandomState(42).shuffle(songs)
        n = len(songs) // 5
        rest = songs[n:]
        np.random.RandomState(7).shuffle(rest)
        k = int(len(rest) * .15)
        self.assertEqual((set(rest[k:]), set(rest[:k]), set(songs[:n])), (tr, va, te))
        self.assertEqual(ac.split3(list(tr | va | te) + ['new']), (tr | {'new'}, va, te))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.json'
            with self.assertRaises(FileNotFoundError):
                ac.split3([], path)
            for bad in (
                {},
                dict(train=['x'], test=['x'], val=['z']),
                dict(train=['x'], test=['y'], val=['z', 'z']),
                dict(train=['x'], test=['y'], val=['z'], bench=['y'], eval45=['y']),
            ):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    ac.split3([], path)

    def test_cleaner_tail_and_order(self):
        c = chart()
        c['b'][1] = 0.0
        c['x'][1] = -0.1
        c['x'][2] = 2.6
        df = frame(c).iloc[::-1]
        # Same-beat Hold is processed first even with scrambled, x-sorted input.
        self.assertEqual(cleaner.mark_conflicts(df)[0], {1})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'notes.csv'
            df.to_csv(path, index=False)
            a = feel_metrics.load_charts(path)[0]
            df['x'] *= -1
            df.to_csv(path, index=False)
            b = feel_metrics.load_charts(path)[0]
            for key in ('t', 'b', 'tail'):
                np.testing.assert_equal(a[key], b[key])
            np.testing.assert_equal(a['x'], -b['x'])
            self.assertEqual((a['t'][0], a['tail'][0]), (2, 4.0))
            np.testing.assert_equal(
                np.flatnonzero(in_hold(actual_distances(a['x'], a['b'], a['t'], a['tail']))), [1]
            )

    def test_build_cannot_overwrite_cleaned_data(self):
        self.assertEqual(Path(builder.DEFAULT_OUT).name, 'official_notes_raw.csv')
        with tempfile.TemporaryDirectory() as tmp, patch('sys.stderr'):
            for name in ('official_notes.csv', 'raw.csv'):
                path = Path(tmp) / name
                path.write_text('preserve')
                args = ['build', '--out', str(path), '--info', str(Path(tmp) / 'info')]
                if name == 'official_notes.csv':
                    args.append('--overwrite')
                with patch.object(sys, 'argv', args), self.assertRaises(SystemExit):
                    builder.main()
                self.assertEqual(path.read_text(), 'preserve')

    def test_full_validation_includes_all_difficulties(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'charts.csv'
            manifest = Path(tmp) / 'split.json'
            manifest.write_text(json.dumps(dict(train=['t'], test=['e'], val=['v', 'w'])))
            charts = [frame(chart(), name) for name in ('t', 'v', 'e')]
            pd.concat(charts).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'missing 1'):
                A.validation_charts(path, manifest)
            charts += [frame(dict(chart(), diff='IN'), 'v'), frame(chart(), 'w')]
            pd.concat(charts).to_csv(path, index=False)
            songs = A.validation_charts(path, manifest)
            self.assertEqual([(s['file'], s['diff']) for s in songs],
                             [('v', 'HD'), ('v', 'IN'), ('w', 'HD')])
            model = tiny_model()
            ev = evaluation.evaluate_model(model, {}, [A.song_features(c) for c in songs], seeds=(1, 2))
            self.assertEqual(ev['teacher']['charts'], 3)
            self.assertEqual(ev['rollout']['charts'], 6)
            for report in (ev['teacher'], ev['rollout']):
                for field in ('raw_hold_mass', 'sampler_hold_mass'):
                    self.assertAlmostEqual(sum(x[field] for x in report['by_family'].values()), report[field])
            self.assertEqual(sum(x['collisions'] for x in ev['rollout']['by_type'].values()),
                             ev['rollout']['collisions'])


class GeometryTests(unittest.TestCase):
    def test_resolver_all_families_and_causality(self):
        n = ac.L + 3
        x = np.arange(n) * 0.25
        sk = tokens.Skeleton(np.arange(n), np.zeros(n, int))
        c = sk.candidates(x)
        self.assertTrue(np.isnan(c.pos[0, : ac.NEW0]).all())
        self.assertTrue(np.isnan(c.pos[ac.L, ac.LAG0 : ac.REF0]).all())
        self.assertTrue(np.isnan(c.pos[ac.L, ac.REL0 : ac.NEW0]).all())
        self.assertEqual(c.pos[ac.L + 1, ac.LAG0 - 1], x[ac.L - 1])
        self.assertEqual(c.lag[ac.L + 1, ac.LAG0 - 1], 2)
        self.assertEqual(c.pos[ac.L + 1, ac.LAG0], x[ac.L])
        self.assertEqual(c.pos[ac.L + 1, ac.REF0 + 8], x[ac.L])
        self.assertEqual(c.pos[ac.L + 1, ac.REL0], x[ac.L] - 3.0)
        self.assertFalse(c.support()[0][:, ac.NEW0].any())
        for i in range(n):
            future = x.copy()
            future[i:] += 7
            single = sk.candidates(future, i)
            np.testing.assert_equal(single.pos[0], c.pos[i])
            np.testing.assert_equal(single.features(2.5)[0], c.features(2.5)[i])

    def test_gold_repair_active_tail_grid_and_stack(self):
        c = chart()
        s = A.song_features(c)
        cand = s['sk'].candidates(s['history'])
        self.assertTrue(cand.hold[2, s['preferred'][2]])  # NEW 2.50, legal continuous gold 2.61
        self.assertTrue(cand.hold[1, ac.LAG0])
        self.assertFalse(cand.hold[5].any())  # tail
        self.assertFalse(cand.same[4, ac.LAG0])  # Tap+Drag stack
        self.assertTrue(cand.same[4, ac.REL0 + 14])
        self.assertTrue((s['y'] >= 0).all())
        self.assertFalse(cand.hold[np.arange(len(s['y'])), s['y']].any())
        self.assertEqual(s['tokens'][2], s['preferred'][2])
        self.assertNotEqual(s['tokens'][2], s['y'][2])
        self.assertEqual(s['position_target'][2], cand.pos[2, s['y'][2]])
        self.assertTrue(cand.support()[0][np.arange(len(s['y'])), s['y']].all())
        for width in (0.5, 2.5, 3.25):
            v = A.song_features(c, rules=Rules(width))
            can = v['sk'].candidates(v['history'])
            np.testing.assert_equal(v['feats'][:, -64:], can.hold[:, ac.NEW0 :] & in_bounds(tokens.GRID))
            np.testing.assert_equal(v['feats'][:, -64:],
                                    A.hold_grid_features(c['x'], c['b'], c['t'], c['tail'], width))
        edge = A.song_features(dict(x=[-7.9], b=[0], t=[0]))
        self.assertNotEqual(edge['y'][0], ac.NEW0)

    def test_hard_support_extremes(self):
        sk = tokens.Skeleton([0, 1, 1], [2, 0, 3], [3, np.nan, np.nan], Rules(2.5, 30))
        c = sk.candidates(np.array([0.0, -5.0, 0.0]))
        mask, fallback = c.support(hard_hold=True)
        self.assertTrue(fallback[-1])
        self.assertFalse((c.hold & mask).any())
        logits = torch.tensor(np.where(mask, -10000.0, 10000.0))
        p = tokens.distribution(logits, torch.from_numpy(mask), weights=torch.zeros_like(logits))
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue((p[~mask] == 0).all())
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(3, dtype=p.dtype)))
        blocked = tokens.Skeleton([0, 1], [2, 0], [3, np.nan], Rules(20))
        with self.assertRaisesRegex(ValueError, 'hard Hold'):
            blocked.candidates(np.zeros(2)).support(hard_hold=True)
        # A masked or zero-weight token cannot dominate centering at low temperature.
        q = tokens.distribution(torch.tensor([1e30, 0., -1e30]), torch.tensor([True, False, True]),
                                temperature=1e-10, weights=torch.tensor([0., 1., 1.]))
        torch.testing.assert_close(q, torch.tensor([0., 0., 1.]))

    def test_copy_features_and_no_mask_support(self):
        n = ac.L + 2
        b, t = np.arange(n), np.zeros(n, int)
        t[0:2] = 2
        tail = np.full(n, np.nan)
        tail[:2] = n
        x = np.full(n, 3.)
        x[0] = -5.
        cand = tokens.Skeleton(b, t, tail).candidates(x, n - 1)
        free = tokens.Skeleton(b, t).candidates(x, n - 1)
        np.testing.assert_equal(cand.support()[0], free.support()[0])
        f = cand.features(2.5)[0]
        for tok, family, lag in [(ac.LAG0 - 1, 0, 2), (ac.LAG0, 1, 1)]:
            self.assertTrue(cand.support()[0][0, tok])
            self.assertFalse(cand.support(hard_hold=True)[0][0, tok])
            np.testing.assert_allclose(f[tok, :9], [3/8, 0., 2.5, 1, np.log(3), np.log1p(lag), 2.5, 1, 1])
            self.assertEqual(f[tok, 9 + family], 1.)
        self.assertEqual(len(set(tokens.PRIORITY)), ac.V)


class ModelTests(unittest.TestCase):
    def test_scorer_migration_gradient_and_rollout(self):
        model, old = tiny_model(), tiny_model(False)
        A._load_weights(model, old.state_dict())
        c = chart()
        s = A.song_features(c)
        data = A._pad_batch([s], model)
        torch.testing.assert_close(A.batch_logits(old, data), A.batch_logits(model, data), rtol=0, atol=0)
        losses = A.training_losses(model, [s])
        (losses['ce'] + losses['hold']).backward()
        self.assertGreater(model.scorer.net[-1].weight.grad.abs().sum(), 0)
        with torch.no_grad():
            model.scorer.net[-1].weight.fill_(0.5)
        x, trace = A.sample_chart_attn(
            model, {}, c['b'], c['t'], tail=c['tail'], hard_hold=False, return_trace=True
        )
        replay = A.song_features(c, history=x, feedback=trace['feedback'])
        logits = A.batch_logits(model, A._pad_batch([replay], model))[0]
        np.testing.assert_allclose(trace['raw'], logits.softmax(-1).detach(), atol=1e-6)
        self.assertTrue(in_bounds(x).all())

    def test_generated_prefix_recomputes_without_target_leakage(self):
        c = chart()
        teacher = A.song_features(c, rules=Rules(1.75))
        model = tiny_model().train()
        mixed = A.generated_prefix(model, teacher, 15, window=3, start=1)
        self.assertTrue(model.training)
        self.assertFalse(np.array_equal(mixed['history'][1:4], c['x'][1:4]))
        np.testing.assert_equal(mixed['history'][4:], c['x'][4:])
        np.testing.assert_equal(mixed['xg'], c['x'])
        altered = dict(c, x=c['x'].copy())
        altered['x'][1:] += 2
        other = A.generated_prefix(model, A.song_features(altered, rules=Rules(1.75)), 15, window=3, start=1)
        np.testing.assert_equal(mixed['history'][:4], other['history'][:4])
        np.testing.assert_equal(mixed['feats'][:5], other['feats'][:5])
        data = A._pad_batch([mixed, teacher], model)
        np.testing.assert_equal(data['pt'][0, 1:].numpy(), mixed['tokens'][:-1])
        self.assertEqual(data['history'][0, 1], mixed['history'][1])
        self.assertTrue(torch.isfinite(A.training_losses(model, [mixed, teacher])['hold']))

    def test_mixed_window_crosses_chunk_and_replays_generated_hold(self):
        n = ac.L + 4
        c = dict(x=np.full(n, -5.), b=np.arange(n), t=np.zeros(n, int), tail=np.full(n, np.nan))
        c['t'][ac.L - 1] = 2
        c['tail'][ac.L - 1] = n
        teacher = A.song_features(c)
        m = tiny_model()
        with torch.no_grad():
            m.head.bias[ac.NEW0 + ac.new_cell(5.)] = 100.
        mixed = A.generated_prefix(m, teacher, 123, window=3, start=ac.L - 1)
        self.assertEqual(mixed['generated'], (ac.L - 1, ac.L + 2))
        self.assertEqual(mixed['history'][ac.L - 1], 5.)
        data = A._pad_batch([mixed], m)
        self.assertTrue(data['hold'][0, ac.L, ac.LAG0 - 1])
        self.assertTrue(data['hold'][0, ac.L + 1, ac.LAG0])
        self.assertFalse(data['hold'][0, ac.L, ac.NEW0 + ac.new_cell(-5.)])
        self.assertFalse(data['hold'][0, torch.arange(n), mixed['y']].any())
        loss = A.training_losses(m, [mixed])['hold']
        self.assertGreater(loss, 10.)
        loss.backward()
        self.assertGreater(m.head.bias.grad[ac.NEW0 + ac.new_cell(5.)], 0.)
        self.assertGreater(m.scorer.net[-1].weight.grad.abs().sum(), 0.)
        # Priming from a known prefix must match full-sequence causal replay.
        with torch.no_grad():
            m.head.bias.zero_()
            m.scorer.net[-1].weight.fill_(0.5)
        start = ac.L - 1
        x, trace = A.sample_chart_attn(m, {}, c['b'], c['t'], tail=c['tail'], teacher=teacher,
                                      start=start, hard_hold=False, return_trace=True)
        replay = A.song_features(c, history=x, feedback=trace['feedback'])
        p = A.batch_logits(m, A._pad_batch([replay], m)).softmax(-1).detach().numpy()[0]
        np.testing.assert_allclose(trace['raw'][start:], p[start:], atol=1e-6)

    def test_no_mask_metrics_count_actual_collisions_and_illegal_gold(self):
        model = tiny_model()
        with torch.no_grad():
            model.head.bias[ac.LAG0] = 100.0
            model.head.bias[ac.NEW0] = 200.0  # structural invalid dominates raw
        s = A.song_features(chart())
        ev = evaluation.evaluate_model(model, {}, [s], seeds=(7, 9))
        self.assertGreater(ev['illegal_gold_tokens'], 0)
        self.assertGreater(ev['sampler_hold_mass'], ev['raw_hold_mass'])
        self.assertEqual(ev['teacher']['hold_rows'], 4)
        roll = ev['rollout']
        self.assertEqual(roll['hold_rows'], 8)
        self.assertEqual(roll['by_type']['Drag']['collisions'], 4)
        self.assertEqual(roll['by_family']['LAG']['collisions'], 8)
        self.assertAlmostEqual(roll['sampler_hold_mass'], 1.0)
        self.assertEqual(roll['collision_rate'], 1.0)
        self.assertEqual(len(roll['per_seed']), 2)
        hard = evaluation.rollout_metrics(model, {}, [s], (7,), hard_hold=True)
        self.assertEqual(hard['collisions'], 0)
        self.assertGreater(hard['sampler_hold_mass'], 0)
        json.dumps(ev, allow_nan=False)

    def test_legacy_checkpoints(self):
        paths = [ROOT / 'models' / f'ar_attn_v4_holdfeat{suffix}.pt' for suffix in ('', '_ft_holdbest')]
        if not all(p.exists() for p in paths):
            self.skipTest('local Hold checkpoints are not tracked')
        for path, step in zip(paths, (8000, 9750)):
            model, ck = A.load_attn(path, dev='cpu')
            self.assertEqual(ck['step'], step)
            s = A.song_features(chart())
            ev = evaluation.evaluate_model(model, ck, [s], seeds=(11,))
            self.assertTrue(np.isfinite(ev['ce']))
            self.assertTrue(np.isfinite(ev['rollout']['sampler_hold_mass']))
            upgraded = A.AttnChartModel(candidate_scorer=True)
            A._load_weights(upgraded, ck['state'])
            mixed = A.generated_prefix(upgraded, s, 19)
            self.assertTrue(torch.isfinite(A.training_losses(upgraded, [mixed])['ce']))

    def test_unsatisfiable_row_keeps_risk_without_illegal_label(self):
        c = chart()
        s = A.song_features(c, rules=Rules(20.0))
        self.assertTrue((s['y'][1:5] == -1).all())
        model = tiny_model()
        losses = A.training_losses(model, [s])
        self.assertGreater(losses['hold'], 1.0)
        self.assertTrue(all(torch.isfinite(loss) for loss in losses.values()))
        ev = evaluation.evaluate_model(model, {}, [s])
        self.assertEqual(ev['unsatisfiable_targets'], 4)
        self.assertEqual(ev['hold_rows'], 4)
        self.assertAlmostEqual(ev['sampler_hold_mass'], 1.0, places=6)

    def test_calibrated_sampler_matches_replay(self):
        model = tiny_model()
        c = chart()
        calib = A.load_calibration(ROOT / 'models' / 'v5ds_bundle.npz')
        x, trace = A.sample_chart_attn(
            model,
            {},
            c['b'],
            c['t'],
            tail=c['tail'],
            seed=8,
            calib=calib,
            temp=0.9,
            hard_hold=False,
            return_trace=True,
        )
        replay = A.song_features(c, history=x, feedback=trace['feedback'])
        cand = replay['sk'].candidates(x)
        weights = evaluation._calibration(replay, cand.pos, calib)
        logits = A.batch_logits(model, A._pad_batch([replay], model))[0]
        p = tokens.distribution(logits, torch.tensor(cand.support()[0]), 0.9, torch.Tensor(weights))
        np.testing.assert_allclose(p.detach(), trace['sampler'], atol=1e-6)
        # A style from an old call site must not select an oracle bucket for v5.
        _, other = A.sample_chart_attn(model, {}, c['b'], c['t'], style=np.ones(6), tail=c['tail'],
                                       seed=8, calib=calib, temp=0.9, hard_hold=False, return_trace=True)
        np.testing.assert_equal(trace['sampler'], other['sampler'])

    def test_calibration_sees_real_in_block_references_and_local_state(self):
        n = ac.L + 3
        b, t = np.arange(n), np.zeros(n, int)
        refs = ac.rhythm_refs(b, t)
        observed = []

        def force_copy(cond, y, x, valid, ref_x, ref_ok):
            i = len(observed) % ac.L
            observed.append(ref_x[0, i].numpy() * 8)
            logits = torch.zeros(1, ac.L, ac.V)
            logits[..., ac.NEW0] = 500.  # out of bounds
            logits[..., ac.REF0 + 8] = 250.
            logits[..., ac.NEW0 + ac.new_cell(4.)] = 100.
            return logits

        ck = dict(mu=np.zeros(6), sd=np.ones(6))
        cal = calibration.Calib.global_(np.ones((5, 2, calibration.NB)))
        with patch.object(cal, 'mult', wraps=cal.mult) as mult:
            x = calibration.sample_chart_cal(force_copy, ck, b, t, np.zeros(6), 1, calib=cal)
        np.testing.assert_equal(x, np.full(n, 4.))
        np.testing.assert_equal(np.array(observed)[refs >= 0], x[refs[refs >= 0]])
        np.testing.assert_equal([call.args[0] for call in mult.call_args_list],
                                calibration.state_series(x, b, cal.cw)[1:])

    def test_legacy_chunks_and_calibration_use_training_styles(self):
        import seg_style

        train, val, test = [sorted(group)[0] for group in feel_metrics.frozen_split()]
        held_out = dict(chart(), x=np.ones(6) * 7.0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ac.dc, 'W', tmp):
            pd.concat([frame(chart(), train), frame(held_out, val), frame(held_out, test)]).to_csv(
                Path(tmp) / 'step3_notes_dedup_v2.csv', index=False
            )
            cache = Path(tmp) / 'chunks.npz'
            tr = ac.build_chunks(cache=cache, mirror=True)
            va = ac.build_chunks(('val',), cache=cache)
            self.assertEqual(len(tr[0]), 2)
            self.assertEqual(len(va[0]), 1)
            self.assertEqual(len(va[8]), 0)
            np.testing.assert_equal(va[6], tr[6])
            np.testing.assert_equal(va[1][0, -ac.SB :], np.zeros(ac.SB))
            np.testing.assert_equal(tr[0][0], -tr[0][1])
            charts = [dict(file=f, b=np.arange(300), diff='IN') for f in (train, val, test)]
            pool, fit, bench, styles = seg_style.calibration_inputs(
                charts, [(f,) for f in (train, val, test)], 10
            )
            self.assertEqual(styles, [(train,)])
            self.assertEqual([group[0]['file'] for group in (pool, fit, bench)], [train, train, val])
            self.assertTrue(np.isfinite(ac.build_chunks(style8=True)[6]).all())
            opts = dict(B=1, hidden=16, threads=1, out=Path(tmp) / 'legacy.pt')
            ac.train_ar_v4(steps=1, **opts)
            last = Path(tmp) / 'legacy.pt.last.pt'
            self.assertTrue(last.is_file())
            with self.assertRaisesRegex(ValueError, 'start_step'):
                ac.train_ar_v4(steps=1, resume=last, **opts)
            ac.train_ar_v4(steps=2, resume=last, **opts)
            ck = torch.load(last, weights_only=False)
            self.assertEqual(ck['step'], 2)
            self.assertEqual(ck['training']['scheduler']['last_epoch'], 1)
            self.assertTrue(all(s['step'] == 2 for s in ck['training']['optimizer']['state'].values()))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = self.root / 'split.json'
        self.manifest.write_text(json.dumps(dict(train=['t'], val=['v'], test=['e'])))
        self.csv = self.root / 'charts.csv'
        pd.concat([frame(chart(), k) for k in 'tve']).to_csv(self.csv, index=False)
        self.opts = dict(
            B=1,
            steps=2,
            d=16,
            layers=1,
            heads=2,
            type_enc='gru',
            threads=1,
            eval_every=1,
            csv=self.csv,
            manifest=self.manifest,
            generated_prob=1.0,
            prefix_steps=3,
            hold_pen_lambda=2.0,
            pen_hold=2.1,
            rollout_ce_budget=12.0,
            rollout_seeds=(1, 3),
            short_w=0.0,
            mirror=True,
        )

    def test_bad_resume_fails_before_loading_data(self):
        with self.assertRaises(FileNotFoundError):
            A.train_attn(resume=self.root / 'absent', steps=30)
        path = self.root / 'legacy.pt'
        torch.save(dict(step=3, state={}, ema={}), path)
        for steps in (2, 3):
            with self.assertRaisesRegex(ValueError, 'start_step'):
                A.train_attn(resume=path, steps=steps)
        with self.assertWarnsRegex(UserWarning, 'Warm-starting'):
            training_state.read_resume(path, 5)
        with self.assertRaises(FileNotFoundError):
            ac.train_ar_v4(resume=self.root / 'absent', steps=30)
        with self.assertRaisesRegex(ValueError, 'requires a checkpoint'):
            A.train_attn(steps=1, finetune=True)
        with self.assertRaisesRegex(ValueError, 'independent output'):
            A.train_attn(resume=path, out=path, finetune=True, steps=4)
        torch.save(dict(step=3, state={}, ema={}, training={}), path)
        with self.assertRaisesRegex(ValueError, 'incomplete restart'):
            A.train_attn(resume=path, steps=4)
        torch.save(dict(step=3.5, state={}, ema={}), path)
        with self.assertRaisesRegex(ValueError, 'integer'):
            A.train_attn(resume=path, steps=4)

    def test_one_update_from_each_legacy_checkpoint(self):
        for suffix, step in [('', 8000), ('_ft_holdbest', 9750)]:
            path = ROOT / 'models' / f'ar_attn_v4_holdfeat{suffix}.pt'
            if not path.is_file():
                self.skipTest('local Hold checkpoints are not tracked')
            opts = dict(self.opts, resume=path, finetune=True, steps=step + 1, out=self.root / 'new.pt',
                        d=256, layers=4, heads=4, type_enc='transformer', lr=1e-5, lr_min=1e-6)
            # Run the real forward/backward/optimizer path without writing
            # hundreds of MB of temporary checkpoint copies.
            with patch.object(A, 'save_attn') as save:
                A.train_attn(**opts)
                self.assertEqual(save.call_args_list[0].args[3], step)
                self.assertEqual(save.call_args.args[3], step + 1)
                st = save.call_args.kwargs['state']
                self.assertEqual(st['scheduler']['last_epoch'], 1)
                self.assertTrue(st['optimizer']['state'])
                self.assertGreater(save.call_args.args[1].scorer.net[-1].weight.abs().sum(), 0.)

    def test_selection(self):
        best = {}
        base = dict(
            ce=3.6,
            hold_mass=0.02,
            rollout=dict(hard_hold=False, hold_rows=100, collision_rate=0.04, sampler_hold_mass=0.03),
        )
        self.assertNotIn('rollout', A.update_bests(best, base, 1, 3.5))
        self.assertIn('rollout', A.update_bests(best, base, 2, 3.6))
        worse = dict(base, ce=3.4, rollout=dict(base['rollout'], collision_rate=0.05))
        self.assertNotIn('rollout', A.update_bests(best, worse, 3, 3.6))
        self.assertEqual(best['rollout'][-1], 2)
        self.assertEqual(best['ce'][-1], 3)
        hard = dict(base, rollout=dict(base['rollout'], collision_rate=0., hard_hold=True))
        self.assertNotIn('rollout', A.update_bests(best, hard, 4, 3.6))
        tie = dict(base, rollout=dict(base['rollout'], sampler_hold_mass=0.02))
        self.assertIn('rollout', A.update_bests(best, tie, 5, 3.6))

    def test_resume_does_not_replace_better_historical_records(self):
        path = self.root / 'orig.pt'
        A.train_attn(**dict(self.opts, steps=1), out=path)
        ck = torch.load(str(path) + '.last.pt', weights_only=False)
        prior = dict(ce=(0., 1), hold=(0., 1), rollout=(0., 0., 0., 1))
        ck['training']['best'] = prior
        saved = self.root / 'interrupted.pt'
        torch.save(ck, saved)
        dest = self.root / 'resumed.pt'
        result = A.train_attn(**self.opts, out=dest, resume=saved)
        self.assertEqual(result, str(dest) + '.last.pt')
        self.assertEqual(torch.load(result, weights_only=False)['training']['best'], prior)
        for name, p in A._checkpoint_paths(dest).items():
            self.assertEqual(p.is_file(), name == 'last')

    def test_exact_resume_and_new_checkpoint(self):
        path = self.root / 'model.pt'
        saved = self.root / 'interrupted.pt'
        write = training_state.atomic_save

        def capture(payload, dest):
            write(payload, dest)
            if str(dest).endswith('.last.pt') and payload['step'] == 1:
                write(payload, saved)

        with patch.object(training_state, 'atomic_save', side_effect=capture):
            A.train_attn(**self.opts, out=path)
        self.assertTrue((self.root / 'model_rolloutbest.pt').exists())
        second = self.root / 'continued.pt'
        A.train_attn(**self.opts, out=second, resume=saved)
        model, ck = A.load_attn(str(path) + '.last.pt')
        _, other = A.load_attn(str(second) + '.last.pt')
        self.assertIsNotNone(model.scorer)
        self.assertEqual(A.checkpoint_rules(ck).hold_clear, 2.1)
        self.assertEqual(ck['training']['best'], other['training']['best'])
        self.assertEqual(ck['training']['scheduler'], other['training']['scheduler'])
        self.assertEqual(ck['val'], other['val'])
        for field in ('state', 'ema'):
            for name in ck[field]:
                torch.testing.assert_close(ck[field][name], other[field][name], atol=0, rtol=0)
        self.assertTrue(torch.equal(ck['training']['torch_rng'], other['training']['torch_rng']))
        self.assertEqual(ck['training']['python_rng'], other['training']['python_rng'])
        np.testing.assert_equal(ck['training']['numpy_rng'], other['training']['numpy_rng'])
        torch.testing.assert_close(ck['training']['optimizer'], other['training']['optimizer'], rtol=0, atol=0)
        sample = evaluation.evaluate(path, csv=self.csv, manifest=self.manifest, seeds=(3,))
        self.assertEqual(sample['validation_charts'], 1)
        with self.assertRaisesRegex(ValueError, 'configuration changed'):
            A.train_attn(**dict(self.opts, pen_hold=1.0), out=second, resume=saved)


if __name__ == '__main__':
    unittest.main()
