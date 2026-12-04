#!/usr/bin/env python3
"""分析光晕(多押提示)规则: 同伴类型/x距离 与 glow 的关系。"""
import json, numpy as np, collections, sys
path = sys.argv[1] if len(sys.argv) > 1 else 'tmp/step3_rows.jsonl'
rows = [json.loads(l) for l in open(path)]
by = collections.defaultdict(list)
for r in rows: by[r['file']].append(r)
TOL = 0.011

dist_glow = []; dist_plain = []
for f, rs in by.items():
    for r in rs:
        if r['type'] != 'Flick': continue
        others = [q for q in rs if q is not r and abs(q['beat'] - r['beat']) <= TOL]
        if len(others) == 1 and others[0]['type'] == 'Flick':
            d = abs(others[0]['x'] - r['x']); (dist_glow if r['multi'] else dist_plain).append(d)
dg = np.array(dist_glow); dp = np.array(dist_plain)
print('F+F pairs: glow n=%d dist q(格) 5/25/50/75/95:' % len(dg), np.round(np.percentile(dg, [5, 25, 50, 75, 95]), 2) if len(dg) else '-')
print('F+F pairs: plain n=%d dist q:' % len(dp), np.round(np.percentile(dp, [5, 25, 50, 75, 95]), 2) if len(dp) else '-')

agg = collections.Counter()
for f, rs in by.items():
    fl = [r for r in rs if r['type'] == 'Flick']
    for i in range(len(fl)):
        for j in range(i + 1, len(fl)):
            if abs(fl[i]['beat'] - fl[j]['beat']) <= TOL and not any(q['type'] != 'Flick' and q is not fl[i] and q is not fl[j] and abs(q['beat'] - fl[i]['beat']) <= TOL for q in rs):
                d = abs(fl[i]['x'] - fl[j]['x'])
                agg[(fl[i]['multi'], fl[j]['multi'], '<=1.5' if d <= 1.5 else ('1.5-3' if d <= 3 else '>3'))] += 1
for k, v in sorted(agg.items()): print('  F+F pair (glowA,glowB,dist)=', k, v)

dd = []
for f, rs in by.items():
    for r in rs:
        if r['type'] == 'Tap' and r['multi']:
            near = min((abs(q['beat'] - r['beat']), q['type'][0], abs(q['x'] - r['x'])) for q in rs if q is not r)
            if near[0] > TOL: dd.append(near)
arr = np.array([d[0] for d in dd])
print('Tap glow-alone: nearest-note dbeat q(10/25/50/75/90):', np.round(np.percentile(arr, [10, 25, 50, 75, 90]), 3), 'n', len(dd))
print('   nearest types:', collections.Counter(d[1] for d in dd).most_common())
print('   dx q:', np.round(np.percentile([d[2] for d in dd], [10, 50, 90]), 2))
