"""CPU fingering regressions. Local CSV passage tests skip on a clean checkout."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['AR_DEVICE'] = 'cpu'
import ar_attn as A
import build_handfeel_bpms as builder
import eval_attn_v3 as evaluation
import handfeel_eval as hands
from handfeel import Config, infer, TYPES, TAP, DRAG, HOLD, FLICK


def setUpModule():
    torch.set_num_threads(1)


def fingers(result):
    return [row['finger'] for row in result['trace']]


class SearchTests(unittest.TestCase):
    def test_parallel_drags_and_order_invariance(self):
        x = [-5, 2, -4, 3, -3, 4]
        b = [0, 0, .125, .125, .25, .25]
        result = infer(x, b, [DRAG] * 6, bpm=180, trace=True)
        self.assertEqual(fingers(result), ['L', 'R'] * 3)
        m = result['metrics']
        self.assertEqual(m['drag_continued'], 4)
        self.assertEqual(m['drag_step_median'], 1)
        self.assertEqual(m['travel_cells'], 4)
        self.assertEqual(m['split_doubles'], 3)
        self.assertIsNone(m['alternation_rate'])
        rev = infer(x[::-1], b[::-1], [DRAG] * 6, bpm=180, trace=True)
        self.assertEqual(rev['metrics'], m)
        self.assertEqual(fingers(rev), fingers(result))
        self.assertEqual([row['row'] for row in rev['trace']], list(reversed(range(6))))

    def test_broken_sweeps_stay_in_denominator(self):
        smooth = infer([-2, -1, 0], [0, .1, .2], [DRAG] * 3, bpm=120)['metrics']
        leaps = infer([-5, 5, -5], [0, .1, .2], [DRAG] * 3, bpm=120)['metrics']
        self.assertEqual(smooth['drag_pairs'], leaps['drag_pairs'])
        self.assertEqual(smooth['drag_continuity'], 1)
        self.assertEqual(leaps['drag_continuity'], 0)

    def test_trill_jack_and_finger_repeat_are_distinct(self):
        result = infer([3, -3, 3, -3], [0, .1, .2, .3], [TAP] * 4, bpm=120, trace=True)
        self.assertEqual(fingers(result), ['R', 'L'] * 2)
        self.assertEqual(result['rapid_order'], [True] * 3)
        self.assertEqual(result['metrics']['chart_jacks'], 0)
        self.assertEqual(result['metrics']['finger_jacks'], 2)
        self.assertEqual(result['metrics']['travel_cells'], 0)
        jack = infer([-5, -5], [0, .15], [TAP, TAP], bpm=120, trace=True)
        self.assertEqual(jack['metrics']['chart_jacks'], 1)
        self.assertEqual(jack['metrics']['finger_jacks'], 1)
        four = infer([-5, -5], [0, .15], [TAP, TAP], bpm=120, config=Config(mode='four'), trace=True)
        self.assertEqual(four['metrics']['chart_jacks'], 1)
        self.assertEqual(four['metrics']['finger_jacks'], 0)
        self.assertEqual(set(fingers(four)), {'LI', 'LM'})

    def test_beam_can_prepare_for_future_anchor(self):
        args = ([-1, -2, -3], [0, .2, .4], [HOLD, TAP, TAP], [1, np.nan, np.nan])
        greedy = infer(*args, bpm=120, config=Config(beam_width=1), trace=True)
        best = infer(*args, bpm=120, trace=True)
        self.assertEqual(fingers(greedy), ['L', 'R', 'R'])
        self.assertEqual(greedy['metrics']['crossed_groups'], 2)
        self.assertEqual(fingers(best), ['R', 'L', 'L'])
        self.assertEqual(best['metrics']['crossed_groups'], 0)
        self.assertLess(best['metrics']['cost_per_note'], greedy['metrics']['cost_per_note'])

    def test_release_and_capacity(self):
        result = infer([-3, 3, 1, -3, 3], [0, 0, .5, 1, 1], [HOLD, HOLD, TAP, TAP, TAP],
                       [1, 1, np.nan, np.nan, np.nan], bpm=120, trace=True)
        self.assertEqual(fingers(result), ['L', 'R', None, 'L', 'R'])
        self.assertEqual(result['trace'][2]['anchors'], ['L', 'R'])
        self.assertEqual(result['trace'][3]['anchors'], [])
        self.assertEqual(result['trace'][3]['gap_ms'], 0)
        self.assertEqual(result['metrics']['unassigned'], 1)
        self.assertEqual(result['metrics']['anchored_groups'], 1)
        self.assertEqual(result['metrics']['rushes'], 0)

    def test_overflow_and_four_finger_span(self):
        args = ([-6, -1, 1, 6], [0] * 4, [TAP] * 4)
        two = infer(*args, bpm=150, trace=True)
        self.assertEqual(two['metrics']['unassigned'], 2)
        four = infer(*args, bpm=150, trace=True, config=Config(mode='four'))
        self.assertEqual(fingers(four), ['LM', 'LI', 'RI', 'RM'])
        self.assertEqual(four['metrics']['unassigned'], 0)
        self.assertEqual(four['metrics']['stretched_groups'], 1)

    def test_scheduled_demand_includes_missed_holds(self):
        result = infer([-3, 0, 3, 0], [0, 0, 0, 1], [HOLD, HOLD, HOLD, TAP],
                       [2, 2, 2, np.nan], bpm=120, trace=True)
        self.assertEqual(result['metrics']['overloaded_groups'], 2)
        self.assertEqual(result['metrics']['peak_contacts'], 4)
        self.assertEqual(result['trace'][-1]['required_contacts'], 4)
        self.assertEqual(len(result['trace'][-1]['anchors']), 2)
        self.assertEqual(result['metrics']['unassigned'], 2)

    def test_time_recovery_and_cost_components(self):
        def score(bpm, kind):
            return infer([-3, 3, -1, 1], [0, 0, .2, .2], [kind, kind, TAP, TAP], bpm=bpm)['metrics']
        slow, fast, flick = score(60, TAP), score(240, TAP), score(240, FLICK)
        self.assertLess(slow['rushes'], fast['rushes'])
        self.assertLess(slow['travel_per_note'], fast['travel_per_note'])
        self.assertLess(fast['recovery_per_note'], flick['recovery_per_note'])
        self.assertAlmostEqual(flick['cost_per_note'],
                               sum(v for k, v in flick.items() if k.endswith('_per_note') and k != 'cost_per_note'))

    def test_missing_tail_validation_and_chord_tolerance(self):
        result = infer([-2, 2], [0, .01], [HOLD, TAP], bpm=120, trace=True)
        self.assertEqual(result['metrics']['missing_tails'], 1)
        self.assertEqual(result['metrics']['doubles'], 1)
        json.dumps(result, allow_nan=False)
        for kw in [dict(mode='three'), dict(beam_width=0), dict(rapid_ms=0), dict(travel_cps=np.nan)]:
            with self.assertRaises(ValueError):
                Config(**kw)
        for args in [([], [], []), ([0], [0], [4]), ([0], [np.nan], [TAP]), ([0], [0], [HOLD], [-1])]:
            with self.assertRaises(ValueError):
                infer(*args, bpm=120)
        with self.assertRaises(ValueError):
            infer([0], [0], [TAP], bpm=0)


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def song():
        c = dict(x=np.array([3., -3., 3., -3.]), b=np.arange(4) / 10,
                 t=np.full(4, TAP), tail=np.full(4, np.nan), file='test.png', diff='IN')
        return A.song_features(c)

    def test_reference_is_cached_and_mirror_preserves_switches(self):
        s = self.song()
        comparison = hands.Comparison([s], hands.Options(bpm=120))
        with patch.object(hands, 'infer', wraps=infer) as solve:
            comparison.add(0, s, 1, -s['xg'])
            comparison.add(0, s, 2, np.full(4, 5.0))
            self.assertEqual(solve.call_count, 3)
        report = comparison.report()
        samples = report['per_chart'][0]['samples']
        self.assertEqual(samples[0]['rapid_order']['agreement'], 1)
        self.assertNotIn('trace', samples[0])
        self.assertNotIn('aggregate', report)
        self.assertEqual(list(report['by_difficulty']), ['IN'])
        self.assertEqual(report['by_difficulty']['IN']['rapid_order']['compared'], 6)
        m = report['by_difficulty']['IN']['metrics']
        self.assertEqual(m['chart_jacks']['delta'], 1.5)
        self.assertEqual(m['drag_continuity']['pairs'], 0)
        self.assertIsNone(m['drag_continuity']['mae'])
        json.dumps(report, allow_nan=False)

    def test_in_and_at_are_never_pooled(self):
        s_in = self.song()
        s_at = A.song_features(dict(
            x=np.array([2., -2., 2., -2.]), b=np.arange(4) / 10,
            t=np.full(4, TAP), tail=np.full(4, np.nan), file='hard.png', diff='AT'))
        comparison = hands.Comparison([s_in, s_at], hands.Options(bpm=120))
        comparison.add(0, s_in, 1, -s_in['xg'])
        comparison.add(1, s_at, 1, np.full(4, 5.0))
        report = comparison.report()
        self.assertEqual(list(report['by_difficulty']), ['IN', 'AT'])
        self.assertEqual(report['by_difficulty']['IN']['charts'], 1)
        self.assertEqual(report['by_difficulty']['IN']['runs'], 1)
        self.assertEqual(report['by_difficulty']['AT']['charts'], 1)
        self.assertEqual(report['by_difficulty']['AT']['runs'], 1)
        self.assertEqual(report['by_difficulty']['IN']['rapid_order']['compared'], 3)
        self.assertEqual(report['by_difficulty']['AT']['rapid_order']['compared'], 3)
        self.assertEqual(report['by_difficulty']['IN']['metrics']['notes']['reference'], 4)
        self.assertEqual(report['by_difficulty']['IN']['metrics']['notes']['generated'], 4)
        self.assertEqual(report['by_difficulty']['AT']['metrics']['notes']['generated'], 4)
        json.dumps(report, allow_nan=False)

    def test_order_baseline_includes_only_comparable_decisions(self):
        order = hands._order([True, True, False, True], [True, True, True, None])
        self.assertEqual(order['compared'], 3)
        self.assertEqual(order['agreement'], order['always_switch_agreement'])
        self.assertEqual(order['balanced_agreement'], .5)
        self.assertIsNone(hands._order([True], [False])['balanced_agreement'])

    def test_opt_in_does_not_change_rollout_or_teacher(self):
        s = self.song()
        model = A.AttnChartModel(d=16, heads=2, layers=1, dropout=0.1, type_enc='gru').train()
        plain = evaluation.evaluate_model(model, {}, [s], seeds=(7, 9))
        options = hands.Options(bpm=120, trace=True)
        report = evaluation.evaluate_model(model, {}, [s], seeds=(7, 9), handfeel=options)
        self.assertTrue(model.training)
        hand = report['rollout'].pop('handfeel')
        self.assertEqual(plain, report)
        self.assertEqual(hand['runs'], 2)
        self.assertEqual(hand['charts'], 1)
        entry = hand['per_chart'][0]
        self.assertEqual([row['x'] for row in entry['reference']['trace']], s['xg'].tolist())
        self.assertEqual([r['seed'] for r in entry['samples']], [7, 9])
        self.assertEqual(len(entry['samples'][0]['trace']), 4)
        with self.assertRaisesRegex(ValueError, 'rollout'):
            evaluation.evaluate_model(model, {}, [s], handfeel=options)

    def test_tempo_map_mixed_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'charts.zip'
            info = dict(charts=[dict(file='test.png', diff=d, chart_id='test') for d in ('IN', 'AT')])
            with ZipFile(archive, 'w') as z:
                for d, tempos in [('IN', [150, 200]), ('AT', [120, 120])]:
                    z.writestr(f'谱面_按曲名/sub/test/{d}.json',
                               json.dumps(dict(judgeLineList=[dict(bpm=b) for b in tempos])))
            bpms = builder.tempos(info, archive)
            self.assertEqual(bpms, {('test.png', 'IN'): None, ('test.png', 'AT'): 120})
            path = Path(tmp) / 'bpms.csv'
            path.write_text('file,diff,bpm\ntest.png,IN,\ntest.png,AT,120\n')
            options = hands.Options(bpm_map=path)
            self.assertEqual(hands.load_bpms(path), bpms)
            report = hands.Comparison([self.song()], options).report()
            self.assertEqual(len(report['skipped']), 1)
            self.assertEqual(report['charts'], 0)
            with self.assertRaisesRegex(ValueError, 'tempo entry'):
                hands.Comparison([dict(self.song(), diff='HD')], options)


class PassageTests(unittest.TestCase):
    """Cold starts on closed beat windows. These are training examples, not validation."""

    @staticmethod
    def window(df, prefix, diff, start, stop, bpm):
        rows = df[df.file.str.startswith(prefix) & (df['diff'] == diff) & df.beat.between(start, stop)]
        return infer(rows.x, rows.beat, rows.type.map(TYPES), rows.tail_beat, bpm=bpm, trace=True)

    @unittest.skipUnless((ROOT / 'step3_notes_dedup.csv').exists(), 'local image-derived events unavailable')
    def test_erabye_parallel_drags(self):
        data = pd.read_csv(ROOT / 'step3_notes_dedup.csv')
        r = self.window(data, 'ERABYECONNEC10N.', 'AT', 95.5, 97.75, 230)
        self.assertEqual(fingers(r), ['L', 'R'] * 14)
        self.assertEqual(r['metrics']['drag_continued'], 26)
        self.assertAlmostEqual(r['metrics']['drag_step_median'], .92444444)
        self.assertAlmostEqual(r['metrics']['travel_cells'], 32.32)

    @unittest.skipUnless((ROOT / 'official_notes.csv').exists(), 'local official events unavailable')
    def test_fractured_and_exoplanetary(self):
        data = pd.read_csv(ROOT / 'official_notes.csv')
        r = self.window(data, 'FracturedAngel.', 'IN', 438.5, 439.5, 301)
        self.assertEqual(fingers(r), list('RLRLR'))
        self.assertEqual(r['metrics']['alternations'], 4)
        self.assertLess(r['metrics']['travel_cells'], .001)
        r = self.window(data, 'FracturedAngel.', 'IN', 124, 127, 301)
        self.assertEqual(fingers(r), list('LRLLL'))
        self.assertEqual(r['trace'][1]['tail_beat'], 127)
        self.assertEqual([a['anchors'] for a in r['trace'][2:]], [['R'], ['R'], []])
        r = self.window(data, 'ExoplanetaryMirage.', 'AT', 294.5, 294.75, 192)
        self.assertEqual(fingers(r), ['L', 'L'])
        self.assertEqual(r['metrics']['finger_jacks'], 1)
        self.assertAlmostEqual(r['trace'][1]['gap_ms'], 78.125)
        r = self.window(data, 'ExoplanetaryMirage.', 'AT', 299, 299.875, 192)
        self.assertEqual(r['metrics']['drag_continued'], 7)
        self.assertAlmostEqual(r['metrics']['travel_cells'], 12.24614, places=4)


if __name__ == '__main__':
    unittest.main()
