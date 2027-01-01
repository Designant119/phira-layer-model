#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从官谱 CSV 中整条剔除「落进还立着的 Hold 身体 ±HOLD_CLEAR 格内」的 note。

口径与 ar_attn.overlap_forbidden 的第二条完全一致：
  * 拍点按原 CSV 的 (beat, x, type) 顺序扫描
  * Hold 只在 b[i] < tail - 1e-9 时还立着（尾拍那一拍不再挡）
  * 同一张谱里，离任一还立着的 Hold 的 x 小于 hold_clear 格的 note 全部记录为冲突
  * 先按原谱把所有冲突 note 标出来，再一次性全部删掉（删 Hold 不会反过来放过原谱里的其它冲突）
  * multi 列按删完后的同拍音数重算

用法：
  python3 scripts/clean_hold_overlaps.py \
      --in official_notes_raw.csv --out official_notes.csv \
      --stats official_notes_clean_stats.json
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_attn as A

TYPE_NAMES = ['Tap', 'Drag', 'Hold', 'Flick']
TP = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}


def _split_of_files(files):
    import ar_core as ac
    tr, va, te = ac.split3(list(dict.fromkeys(files)))
    return {f: name for name, fs in [('train', tr), ('val', va), ('test', te)] for f in fs}


def mark_conflicts(df, hold_clear=A.HOLD_CLEAR):
    """按主训练代码同款顺序标出所有 Hold 身体禁带内的 note 行索引。"""
    bad = set()
    per_chart = {}
    for (diff, file), g in df.groupby(['diff', 'file'], sort=False):
        b = g['beat'].to_numpy(float)
        x = g['x'].to_numpy(float)
        t = g['type'].map(TP).to_numpy(int)
        tail = g['tail_beat'].to_numpy(float)
        active = []
        idxs = g.index.to_numpy()
        chart_bad = []
        for i in range(len(b)):
            active = [h for h in active if b[i] < h[0] - 1e-9]
            if active:
                d = min(abs(x[i] - hx) for _, hx in active)
                if d < hold_clear:
                    bad.add(int(idxs[i]))
                    chart_bad.append((int(idxs[i]), TYPE_NAMES[t[i]], float(d)))
            if t[i] == 2 and np.isfinite(tail[i]) and tail[i] > b[i]:
                active.append((float(tail[i]), float(x[i])))
        if chart_bad:
            per_chart[f'{diff}/{file}'] = len(chart_bad)
    return bad, per_chart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', default='official_notes_raw.csv')
    ap.add_argument('--out', default='official_notes.csv')
    ap.add_argument('--stats', default='official_notes_clean_stats.json')
    ap.add_argument('--hold-clear', type=float, default=A.HOLD_CLEAR)
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    before = len(df)
    bad, per_chart = mark_conflicts(df, hold_clear=args.hold_clear)
    rem = df.loc[sorted(bad)]
    clean = df.drop(index=sorted(bad)).reset_index(drop=True)

    # multi 按清理后的同拍音数重算
    key = clean['diff'].astype(str) + '\0' + clean['file'].astype(str) + '\0' + clean['beat'].round(6).astype(str)
    cnt = key.map(key.value_counts())
    clean['multi'] = (cnt > 1).astype(int)

    # 清理后复验必须为 0
    bad2, per_chart2 = mark_conflicts(clean, hold_clear=args.hold_clear)
    assert not bad2, f'清理后仍有 {len(bad2)} 个 Hold 禁带冲突'
    assert len(clean) == before - len(rem)

    split_map = _split_of_files(clean['file'])
    rem_split = collections.Counter(split_map.get(f, 'unknown') for f in rem['file'])
    before_split = collections.Counter(split_map.get(f, 'unknown') for f in df['file'])
    after_split = collections.Counter(split_map.get(f, 'unknown') for f in clean['file'])

    stats = {
        'hold_clear_cells': args.hold_clear,
        'input': os.path.abspath(args.inp),
        'output': os.path.abspath(args.out),
        'rows_before': int(before),
        'rows_after': int(len(clean)),
        'rows_removed': int(len(rem)),
        'removed_by_type': {k: int(v) for k, v in rem['type'].value_counts().items()},
        'removed_by_diff': {k: int(v) for k, v in rem['diff'].value_counts().items()},
        'charts_affected': len(per_chart),
        'charts_total': int(clean[['diff', 'file']].drop_duplicates().shape[0]),
        'songs_total': int(clean['file'].nunique()),
        'by_split_before': dict(before_split),
        'removed_by_split': dict(rem_split),
        'by_split_after': dict(after_split),
        'remaining_conflicts': len(bad2),
        'per_chart_removed_top20': sorted(per_chart.items(), key=lambda kv: -kv[1])[:20],
        'rule': 'b[i] < tail - 1e-9 and min|x[i]-hold_x| < hold_clear (all note types incl Drag/Hold/Flick)',
    }
    clean.to_csv(args.out, index=False)
    with open(args.stats, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
