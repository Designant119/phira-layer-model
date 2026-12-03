#!/usr/bin/env python
"""feel_rejudge: 按新口径重判 —— 复用不强制 (near/ex 只报告), drag 可黏但不同列 (同列率 / 最长同列 run <= 真谱 p90),
另加 7 项性状落在真谱 min–max 内。所有版本读 tmp/eval/<名字>/<k>_s0.csv (与 bench 曲同节奏)。
用法: python3 scripts/feel_rejudge.py [名字=首数 ...]   默认 rules=20 none=20 diff=20 ar1=20 ar2=20 v3=20 (没有的跳过)
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feel_eval_lib as E
from feel_metrics import drag_cols

W = E.W
args = sys.argv[1:] or ['rules=20', 'none=20', 'diff=20', 'ar1=20', 'ar2=20', 'v3=20']
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts); D = E.drag_bands(charts)
print("== 真谱 387 首: 连续 drag 的同列统计 (门槛取 p90) ==")
print(f"{'指标':22s} {'min':>6s} {'p2.5':>6s} {'p10':>6s} {'p50':>6s} {'p90':>6s} {'p97.5':>6s} {'max':>6s}")
DESC = dict(dstep='drag 步长中位', dsame='drag 同列率 |dx|<0.15', dtight='drag 近列率 |dx|<0.5', drun2='处于>=2条同列run的drag占比',
            drun3='处于>=3条同列run的drag占比', dmax='最长同列 drag run (条)')
for k in E.DRAG_COLS: print(f"{DESC[k]:22s} " + " ".join(f"{v:6.3f}" for v in D[k]))
# 全库汇总: 有连续 drag 的谱里, 同列率超过 0.5 / 最长 run >= 5 的占比
Dall = pd.DataFrame([drag_cols(c['x'], c['b'], c['t']) for c in charts])
print(f"真谱: drag 同列率 >0.5 的谱 {float((Dall.dsame>0.5).mean()):.3f}; 最长同列 run >=5 的谱 {float((Dall.dmax>=5).mean()):.3f}; "
      f">=10 的谱 {float((Dall.dmax>=10).mean()):.3f}; 没有连续 drag (nan) 的谱 {float(Dall.dsame.isna().mean()):.3f}")

sets = []
rows = []
for c in bench:
    m = E.metrics_of(c['x'], c['b'], c['t'], pooled); rows.append(dict(name=c['file'], m=m, j=E.judge(m, bands)))
sets.append((f"真谱(bench{len(bench)})", E.summarize(rows, R), rows))
for a in args:
    name, n = a.split('='); n = int(n); d = f"{W}/tmp/eval/{name}"
    if not os.path.exists(f"{d}/0_s0.csv"): continue
    rows = []
    for k, c in enumerate(bench[:n]):
        if not os.path.exists(f"{d}/{k}_s0.csv"): break
        x, b, t = E.read_csv_x(f"{d}/{k}_s0.csv", c); m = E.metrics_of(x, b, t, pooled); rows.append(dict(name=f"{k}", m=m, j=E.judge(m, bands)))
    if rows: sets.append((name, E.summarize(rows, R), rows))

print(f"\n== 各版本同口径对比 (逐曲中位; 括号里是逐曲 p10–p90) ==")
hdr = f"{'集合':18s} {'新门通过':>8s} {'同列门':>6s} {'近列门':>6s} {'性状门':>6s} {'非随机':>6s} | {'drag同列率':>13s} {'近列率':>6s} {'最长run':>7s} {'drag步长':>8s} | {'|dx|中位':>14s} {'lag1':>6s} {'复用8':>6s} | {'近重复':>6s} {'精确复用':>8s} {'lag2':>6s}"
print(hdr)
for nm, S, rows in sets:
    med = S['med']; q = lambda c: np.nanpercentile(np.array([r['m'].get(c, np.nan) for r in rows], float), [10, 90])
    ds, dm = q('dsame'), q('dmax'); dx = q('dxmed')
    print(f"{nm:18s} {S.get('new_pass', float('nan')):8.3f} {S.get('new_gate', {}).get('dsame_ok', float('nan')):6.2f} {S.get('new_gate', {}).get('dtight_ok', float('nan')):6.2f} "
          f"{1-S.get('hard2_any', float('nan')):6.2f} {S.get('soft_ok', float('nan')):6.2f} | {med['dsame']:4.2f}({ds[0]:.2f}-{ds[1]:.2f}) {med['dtight']:6.2f} {med['dmax']:7.0f} {med['dstep']:8.2f} | "
          f"{med['dxmed']:4.2f}({dx[0]:.1f}-{dx[1]:.1f}) {med['lag1']:6.3f} {med['reuse8']:6.3f} | {med['near']:6.3f} {med['ex']:8.3f} {med['lag2']:6.3f}")
print("\n真谱参照 (全库): drag 同列率 p10–p90 " + f"{D['dsame'][2]:.2f}–{D['dsame'][4]:.2f} (中位 {D['dsame'][3]:.2f}) | 近列率 {D['dtight'][2]:.2f}–{D['dtight'][4]:.2f} (中位 {D['dtight'][3]:.2f}) | 最长同列 run 中位 {D['dmax'][3]:.0f}, p90 {D['dmax'][4]:.0f}"
      + f"\n              drag 步长 {D['dstep'][2]:.2f}–{D['dstep'][4]:.2f} (中位 {D['dstep'][3]:.2f}) | |dx| 中位 {bands['dxmed'][1]:.2f}–{bands['dxmed'][3]:.2f} (min {bands['dxmed'][0]:.2f}, 中位 3.70) | lag1 中位 0.06 (max {bands['lag1'][3]:.2f}) | 复用8 0.34–0.65"
      + "\n              近重复 0.20–0.49 (min 0.106) | 精确复用 0.065–0.38 | lag2 0.072–0.24")
print("新门 = drag 同列率 <= %.2f 且 近列率 <= %.2f 且 最长同列 run <= %.0f, 且 7 项性状在真谱 min–max 内; 非随机(软) = 近重复 >= 0.10 且 lag2 >= 0.07" % (D['dsame'][4], D['dtight'][4], D['dmax'][4]))
for nm, S, rows in sets[1:]:
    if S.get('hard2_list'): print(f"{nm} 性状越界: " + "; ".join(f"{n}{h}" for n, h in S['hard2_list'][:6]))
json.dump({nm: S for nm, S, rows in sets}, open(f"{W}/tmp/eval/rejudge.json", "w"), indent=1, default=float)
