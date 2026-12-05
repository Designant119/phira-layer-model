"""screen_overlap_probe: 屏幕上会叠住的 note 对 —— 时间差 < T 且 |dx| < R 的任意两条 note (同拍不算)。
真谱 vs 生成 (v5b+v5bs, 20 首测试曲), 按类型对与 (T, R) 网格拆开, 用来定「排除区」的参数。
拍 -> ms 用 tmp/audio_map_final.csv。"""
import sys, numpy as np, pandas as pd
TAP, DRG, HLD, FLK = 0, 1, 2, 3
df = pd.read_csv('step3_notes_dedup.csv'); am = pd.read_csv('tmp/audio_map_final.csv').set_index('file')
tp = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}; df = df[df['type'].isin(tp)]; df['tc'] = df['type'].map(tp)


def pairs(x, b, t, msb, T):
    """所有 0 < 时间差 < T 秒 的 note 对 (i<j, 不限相隔几条): (type_i, type_j, dt秒, |dx|)"""
    out = []; tm = b * msb / 1000.0
    for i in range(len(x)):
        j = i + 1
        while j < len(x) and tm[j] - tm[i] < T:
            if tm[j] - tm[i] > 1e-6: out.append((t[i], t[j], tm[j] - tm[i], abs(x[j] - x[i])))
            j += 1
    return out


def cls(ti, tj):
    if ti == TAP and tj in (TAP, HLD): return 'Tap→Tap/Hold'
    if ti == HLD and tj in (TAP, HLD): return 'Hold→Tap/Hold'
    if DRG in (ti, tj): return '含 Drag'
    return '含 Flick (无 Drag)'


real = []; nreal = 0; per_chart = []
for (dif, f), g in df.groupby(['diff', 'file']):
    if f not in am.index: continue
    g = g.sort_values(['beat', 'x']); msb = 60000.0 / am['bpm'][f]
    p = pairs(g['x'].values, g['beat'].values, g['tc'].values, msb, 0.30); real += p; nreal += len(g)
    per_chart.append(sum(1 for q in p if q[2] < 0.15 and q[3] < 0.5) / len(g) * 1000)
R = pd.DataFrame(real, columns=['ti', 'tj', 'dt', 'dx']); R['cls'] = [cls(a, b) for a, b in zip(R.ti, R.tj)]
print(f"真谱 {nreal} note, 0.3s 内的 note 对 {len(R)}")
for (T, Rr) in [(0.15, 0.5), (0.15, 0.75), (0.15, 1.0), (0.23, 0.75), (0.23, 1.0), (0.23, 1.5)]:
    sel = (R.dt < T) & (R.dx < Rr); print(f"  时间差<{T}s 且 |dx|<{Rr}格: {sel.sum() / nreal * 1000:6.2f} 对/千note | 按类型: " + "  ".join(f"{c} {float(sel[R.cls == c].sum()) / nreal * 1000:.2f}" for c in ['Tap→Tap/Hold', 'Hold→Tap/Hold', '含 Drag', '含 Flick (无 Drag)']))
print("  逐谱 (0.15s, 0.5格) 对/千note: 中位", round(float(np.median(per_chart)), 2), "p90", round(float(np.percentile(per_chart, 90)), 2), "最大", round(float(np.max(per_chart)), 2), "| 完全为 0 的谱", int(sum(1 for v in per_chart if v == 0)), "/", len(per_chart))
print("  真谱 时间差<0.15s 的对里 |dx| 分位 (p1/p5/p10/p50):", [round(float(np.percentile(R.dx[R.dt < 0.15], q)), 2) for q in (1, 5, 10, 50)])
for lo, hi in [(0, 0.08), (0.08, 0.15), (0.15, 0.23), (0.23, 0.30)]:
    s = (R.dt >= lo) & (R.dt < hi); print(f"    时间差 [{lo},{hi})s: 对数 {int(s.sum())}, |dx|<0.5 占 {float((R.dx[s] < 0.5).mean()):.3f}, <0.75 占 {float((R.dx[s] < 0.75).mean()):.3f}, <1.0 占 {float((R.dx[s] < 1.0).mean()):.3f}, |dx| p1/p5 {np.percentile(R.dx[s], [1, 5]).round(2).tolist()}")

sys.path.insert(0, 'scripts'); import torch; torch.set_num_threads(2)
import ar_core_cal as acc, feel_eval_lib as E
Rr, bands, charts = E.real_ref(); bench = E.bench_set(charts)[:20]
m, ck = acc.load(); calib = acc.load_calib(); styles = acc.load('models/ar_v3.pt')[1]['style_table']
gen = []; ngen = 0; perg = []
for k, c in enumerate(bench):
    if c['file'] not in am.index: continue
    msb = 60000.0 / am['bpm'][c['file']]; o = np.lexsort((c['t'], c['b'])); bt = c['b'][o]; tt = c['t'][o]
    st = styles[np.random.RandomState(k).randint(len(styles))][2]
    x = acc.sample_chart_cal(m, ck, bt, tt, st, 1000 * k, calib)
    p = pairs(x, bt, tt, msb, 0.30); gen += p; ngen += len(x); perg.append(sum(1 for q in p if q[2] < 0.15 and q[3] < 0.5) / len(x) * 1000)
G = pd.DataFrame(gen, columns=['ti', 'tj', 'dt', 'dx']); G['cls'] = [cls(a, b) for a, b in zip(G.ti, G.tj)]
print(f"\n生成 v5b (20 首) {ngen} note")
for (T, Rr) in [(0.15, 0.5), (0.15, 0.75), (0.15, 1.0), (0.23, 0.75), (0.23, 1.0), (0.23, 1.5)]:
    sel = (G.dt < T) & (G.dx < Rr); print(f"  时间差<{T}s 且 |dx|<{Rr}格: {sel.sum() / ngen * 1000:6.2f} 对/千note | 按类型: " + "  ".join(f"{c} {float(sel[G.cls == c].sum()) / ngen * 1000:.2f}" for c in ['Tap→Tap/Hold', 'Hold→Tap/Hold', '含 Drag', '含 Flick (无 Drag)']))
print("  逐谱 (0.15s, 0.5格) 对/千note: 中位", round(float(np.median(perg)), 2))
for lo, hi in [(0, 0.08), (0.08, 0.15), (0.15, 0.23), (0.23, 0.30)]:
    s = (G.dt >= lo) & (G.dt < hi); print(f"    时间差 [{lo},{hi})s: 对数 {int(s.sum())}, |dx|<0.5 占 {float((G.dx[s] < 0.5).mean()):.3f}, <0.75 占 {float((G.dx[s] < 0.75).mean()):.3f}, <1.0 占 {float((G.dx[s] < 1.0).mean()):.3f}")
