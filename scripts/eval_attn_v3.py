#!/usr/bin/env python3
"""Full frozen validation by default, across every difficulty and listed seed.

Hold masses are averaged over all notes with prior live heads. Raw uses the
model softmax. Sampler uses the deployment filters, temperature and calibration
before any hard Hold mask, even when measuring hard-masked draws. Family masses
sum to the total. Null denotes a zero denominator.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ar_attn as A
import ar_core_cal as acc
from attn_candidates import FAMILY, FAMILIES, distribution, sampler_logits
from clearance import actual_distances, in_hold
from feel_metrics import TNAMES

DEFAULT_SEEDS = (3000, 4000, 5000)


def ratio(value, count):
    return float(value / count) if count else None


class Risk:
    """Micro-averages over *all* rows with active Holds, including illegal gold."""

    def __init__(self):
        self.notes = self.charts = self.fallbacks = 0
        self.rows = np.zeros(4, int)
        self.raw = np.zeros((4, len(FAMILIES)))
        self.sampler = np.zeros_like(self.raw)
        self.collisions = np.zeros_like(self.raw, dtype=int)
        self.close = np.zeros(4, int)

    def add(self, types, active, hold, raw, sampler, fallbacks=0, collisions=None, chosen=None, close=None):
        self.charts += 1
        self.notes += len(types)
        self.fallbacks += int(fallbacks)
        for k in range(4):
            rows = active & (types == k)
            self.rows[k] += rows.sum()
            if not rows.any():
                continue
            for totals, p in ((self.raw, raw), (self.sampler, sampler)):
                contribution = (p[rows] * hold[rows]).sum(axis=0, dtype=float)
                totals[k] += np.bincount(FAMILY, contribution, minlength=len(FAMILIES))
            if collisions is not None:
                bad = rows & collisions
                self.collisions[k] += np.bincount(FAMILY[chosen[bad]], minlength=len(FAMILIES))
                self.close[k] += (rows & close).sum()

    def report(self, actual=False):
        def summary(rows, raw, sampler, bad, close):
            result = dict(
                hold_rows=int(rows), raw_hold_mass=ratio(raw, rows), sampler_hold_mass=ratio(sampler, rows)
            )
            if actual:
                result.update(
                    collisions=int(bad), collision_rate=ratio(bad, rows), collisions_lt_1_5=int(close)
                )
            return result

        total = self.rows.sum()
        result = summary(total, self.raw.sum(), self.sampler.sum(), self.collisions.sum(), self.close.sum())
        result.update(notes=self.notes, charts=self.charts, spacing_fallbacks=self.fallbacks)
        result['by_type'] = {
            name: summary(
                self.rows[k],
                self.raw[k].sum(),
                self.sampler[k].sum(),
                self.collisions[k].sum(),
                self.close[k],
            )
            for k, name in enumerate(TNAMES)
        }
        result['by_family'] = {}
        for k, name in enumerate(FAMILIES):
            entry = dict(
                raw_hold_mass=ratio(self.raw[:, k].sum(), total),
                sampler_hold_mass=ratio(self.sampler[:, k].sum(), total),
            )
            if actual:
                entry['collisions'] = int(self.collisions[:, k].sum())
            result['by_family'][name] = entry
        return result


def _calibration(s, positions, calib):
    """Replay exactly the sampler's local state with neutral, non-oracle style."""
    local = acc.LocalState(calib.cw)
    sk, x = s['sk'], s['history']
    bucket = acc.style_bucket(np.zeros(6), calib.drag_bit)
    weights = []
    for i, row in enumerate(positions):
        weights.append(A.calibration_weights(calib, local, bucket, row, x, sk, i))
        if i:
            local.push(x[i - 1], x[i], sk.same_start[i] < i)
    return np.asarray(weights)


@torch.no_grad()
def teacher_metrics(model, songs, batch=2, calib=None, temp=1.0):
    """Report general accuracy, target repairs and deployment-normalized risk."""
    if not songs or batch < 1:
        raise ValueError('evaluation requires charts and a positive batch size')
    risk = Risk()
    repaired = impossible = gold_bad = gold_x_bad = hold_repaired = 0
    type_n = np.zeros(4, int)
    type_ce = np.zeros(4)
    type_hit = np.zeros(4)
    raw_ce = raw_hit = 0.0
    xs, gs = [], []
    same = same_gold = overlap = shape = 0.0
    transitions = overlap_rows = shape_rows = 0
    for st in range(0, len(songs), batch):
        ss = songs[st : st + batch]
        data = A._pad_batch(ss, model)
        logits = A.batch_logits(model, data).cpu()
        for k, s in enumerate(ss):
            n = len(s['y'])
            sk = s['sk']
            cand = sk.candidates(s['history'])
            allowed, fallback = cand.support()
            lg = logits[k, :n]
            support = torch.from_numpy(allowed)
            weights = (
                None if calib is None else torch.as_tensor(_calibration(s, cand.pos, calib), dtype=lg.dtype)
            )
            raw = lg.softmax(-1).numpy()
            p = distribution(lg, support, temp, weights).numpy()
            risk.add(sk.t, cand.count > 0, cand.hold, raw, p, fallback.sum())
            y = torch.from_numpy(s['y'])
            valid = s['y'] >= 0
            impossible += int((~valid).sum())
            repaired += int((valid & (s['y'] != s['preferred'])).sum())
            prior_hits = cand.hold[np.arange(n), s['preferred']]
            gold_bad += int(prior_hits.sum())
            hold_repaired += int((prior_hits & valid).sum())
            if cand.hold[np.flatnonzero(valid), s['y'][valid]].any():
                raise ValueError('unsafe supervised target after repair')
            gold_x_bad += int(
                in_hold(
                    actual_distances(s['xg'], sk.b, sk.t, s['chart'].get('tail'), history=s['history']),
                    sk.rules.hold_clear,
                ).sum()
            )
            # Accuracy is always uncalibrated at T=1, independent of rollout knobs.
            masked = sampler_logits(lg, support)
            ce = F.cross_entropy(masked, y, ignore_index=-1, reduction='none').numpy()
            hit = (masked.argmax(-1) == y).numpy()
            raw_ce += float(F.cross_entropy(lg, y, ignore_index=-1, reduction='sum'))
            raw_hit += int((lg.argmax(-1) == y).sum())
            for j in range(4):
                use = (sk.t == j) & valid
                type_n[j] += use.sum()
                type_ce[j] += ce[use].sum(dtype=float)
                type_hit[j] += hit[use].sum()

            pos = cand.pos
            ex = (p * np.nan_to_num(pos)).sum(axis=1)
            gold = s['xg']
            xs.append(ex)
            gs.append(gold)
            transitions += n - 1
            same += (p[1:] * (np.abs(pos[1:] - s['history'][:-1, None]) < 0.02)).sum(dtype=float)
            same_gold += (np.abs(np.diff(gold)) < 0.02).sum()
            forbidden = cand.same | cand.hold
            overlap += (raw * forbidden).sum(dtype=float)
            overlap_rows += forbidden.any(axis=1).sum()
            if n >= 4:
                errors = np.lib.stride_tricks.sliding_window_view((ex - gold) / 8, 4)
                shape += ((errors[:, 1:] - errors[:, :1]) ** 2).mean(axis=1).sum()
                shape_rows += n - 3

    x, g = np.concatenate(xs), np.concatenate(gs)
    r = risk.report()
    count = type_n.sum()
    ce = ratio(type_ce.sum(), count)
    top = ratio(type_hit.sum(), count)
    return dict(
        ce=ce,
        top1=top,
        val_ce=ce,
        val_top1=top,
        raw_ce=ratio(raw_ce, count),
        raw_top1=ratio(raw_hit, count),
        n=risk.notes,
        supervised=int(count),
        repaired_targets=repaired,
        unsatisfiable_targets=impossible,
        illegal_gold_tokens=gold_bad,
        illegal_gold_positions=gold_x_bad,
        repaired_hold_targets=hold_repaired,
        hold_rows=r['hold_rows'],
        hold_mass=r['sampler_hold_mass'],
        raw_hold_mass=r['raw_hold_mass'],
        sampler_hold_mass=r['sampler_hold_mass'],
        teacher=r,
        overlap_mass=ratio(overlap, overlap_rows),
        per_type={
            name: dict(
                n=int(type_n[j]),
                ce=ratio(type_ce[j], type_n[j]),
                top1=ratio(type_hit[j], type_n[j]),
                **r['by_type'][name],
            )
            for j, name in enumerate(TNAMES)
        },
        pred_mean_abs=float(np.abs(x).mean()),
        gold_mean_abs=float(np.abs(g).mean()),
        frac_pred_center=float((np.abs(x) < 1).mean()),
        frac_gold_center=float((np.abs(g) < 1).mean()),
        ex_mae=float(np.abs(x - g).mean()),
        ex_mse=float(((x - g) ** 2).mean()),
        ex_corr=float(np.corrcoef(x, g)[0, 1]) if x.std() and g.std() else None,
        same_col_prob=ratio(same, transitions),
        same_col_gold=ratio(same_gold, transitions),
        block_shape_mse=ratio(shape, shape_rows),
    )


@torch.no_grad()
def rollout_metrics(model, ck, songs, seeds=DEFAULT_SEEDS, hard_hold=False, calib=None, temp=1.0,
                    handfeel=None):
    """Run actual autoregressive draws, using no validation x or oracle style."""
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds) or not songs:
        raise ValueError('rollout requires charts and distinct seeds')
    total = Risk()
    runs = []
    comparison = None
    if handfeel is not None:
        from handfeel_eval import Comparison
        comparison = Comparison(songs, handfeel)
    for seed in seeds:
        run = Risk()
        for ci, s in enumerate(songs):
            sk = s['sk']
            tail = s['chart'].get('tail')
            # Disjoint random streams per chart and seed.
            stream = int(np.random.SeedSequence([seed, ci]).generate_state(1)[0])
            x, trace = A.sample_chart_attn(
                model,
                dict(ck, rules=asdict(sk.rules)),
                sk.b,
                sk.t,
                seed=stream,
                tail=tail,
                hard_hold=hard_hold,
                return_trace=True,
                calib=calib,
                temp=temp,
            )
            if comparison is not None:
                comparison.add(ci, s, seed, x)
            cand = sk.candidates(x)
            distance = actual_distances(x, sk.b, sk.t, tail)
            bad = in_hold(distance, sk.rules.hold_clear)
            for risk in (run, total):
                risk.add(
                    sk.t,
                    cand.count > 0,
                    cand.hold,
                    trace['raw'],
                    trace['sampler'],
                    trace['spacing_fallbacks'],
                    bad,
                    trace['chosen'],
                    in_hold(distance, 1.5),
                )
        runs.append(dict(seed=seed, **run.report(actual=True)))
    result = dict(hard_hold=hard_hold, seeds=list(seeds), per_seed=runs, **total.report(actual=True))
    if comparison is not None:
        result['handfeel'] = comparison.report()
    return result


def evaluate_model(model, ck, songs, batch=2, seeds=(), hard_hold=False, calib=None, temp=1.0,
                   handfeel=None):
    if handfeel is not None and not seeds:
        raise ValueError('handfeel requires rollout seeds')
    was_training = model.training
    model.eval()
    try:
        result = teacher_metrics(model, songs, batch, calib, temp)
        if seeds:
            result['rollout'] = rollout_metrics(model, ck, songs, seeds, hard_hold, calib, temp,
                                                handfeel=handfeel)
        return result
    finally:
        model.train(was_training)


def evaluate(
    ckpt,
    batch=2,
    limit=None,
    *,
    seeds=DEFAULT_SEEDS,
    hard_hold=False,
    calib=None,
    temp=1.0,
    csv=None,
    manifest=None,
    hold_clear=None,
    handfeel=None,
):
    model, ck = A.load_attn(ckpt)
    rules = A.checkpoint_rules(ck, hold_clear)
    charts = A.validation_charts(csv, manifest, limit)
    songs = [
        A.song_features(c, feat_ver=model.feat_ver, use_sec=model.feat_dim > A.BASE_F_DIM, rules=rules)
        for c in charts
    ]
    return dict(
        ckpt=str(ckpt),
        step=int(ck.get('step', 0)),
        feat_dim=model.feat_dim,
        feat_ver=model.feat_ver,
        candidate_scorer=model.scorer is not None,
        type_aware=model.type_aware,
        rules=asdict(rules),
        validation_charts=len(songs),
        validation_songs=len({c['file'] for c in charts}),
        limit=limit,
        temperature=temp,
        calibration=calib.name if calib else None,
        **evaluate_model(model, ck, songs, batch, seeds, hard_hold, calib, temp, handfeel=handfeel),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    parser.add_argument('--teacher-only', action='store_true')
    parser.add_argument('--handfeel', choices=('two', 'four'), help='infer two- or four-finger rollout paths')
    parser.add_argument('--hand-beam', type=int, help='states retained per chord (default 12)')
    parser.add_argument('--hand-trace', action='store_true', help='include per-note finger assignments')
    tempo = parser.add_mutually_exclusive_group()
    tempo.add_argument('--hand-bpm-map', type=Path, help='file,diff,bpm CSV (default tmp/handfeel_bpm.csv)')
    tempo.add_argument('--hand-bpm', type=float, help='assume this fixed BPM for all selected charts')
    parser.add_argument('--hard-hold', action='store_true', help='diagnose deployment masking')
    parser.add_argument('--hold-clear', type=float)
    parser.add_argument('--csv')
    parser.add_argument('--manifest')
    parser.add_argument('--calib')
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--limit', type=int, help='explicitly restrict to the shortest N validation charts')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    handfeel = None
    if args.handfeel:
        import handfeel_eval as hands

        if args.teacher_only:
            parser.error('--handfeel requires rollout, remove --teacher-only')
        try:
            beam = hands.Config.beam_width if args.hand_beam is None else args.hand_beam
            config = hands.Config(mode=args.handfeel, beam_width=beam)
            handfeel = hands.Options(config, bpm=args.hand_bpm, bpm_map=args.hand_bpm_map, trace=args.hand_trace)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.hand_beam is not None or args.hand_trace or args.hand_bpm is not None or args.hand_bpm_map:
        parser.error('hand options require --handfeel')
    torch.set_num_threads(args.threads)
    calib = A.load_calibration(args.calib)
    results = [
        evaluate(
            path,
            args.batch,
            args.limit,
            seeds=() if args.teacher_only else args.seeds,
            hard_hold=args.hard_hold,
            calib=calib,
            temp=args.temp,
            csv=args.csv,
            manifest=args.manifest,
            hold_clear=args.hold_clear,
            handfeel=handfeel,
        )
        for path in args.checkpoints
    ]
    report = json.dumps(results if len(results) > 1 else results[0], indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + '\n', encoding='utf-8')
    else:
        print(report)


if __name__ == '__main__':
    main()
