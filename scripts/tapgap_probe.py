"""tapgap_probe: 「Tap 后面紧跟 Tap 或 Hold, 间隔至少 G ms」在真谱与生成谱上的事实。
口径: 时间上相邻 (不同拍) 的两条 note i -> i+1, type(i)=Tap, type(i+1)∈{Tap,Hold}。同拍多押不算 (间隔为 0)。
  全图: 所有这样的对; 同列: 其中 |x_i − x_{i+1}| < 0.75 格的对 (同列 jack)。
拍 -> ms 用 tmp/audio_map_final.csv 的 bpm。另报「跳过中间 drag/flick 的上一次 Tap」的宽口径作对照。
"""
import sys, numpy as np, pandas as pd
TAP, HOLD = 0, 2
df = pd.read_csv('step3_notes_dedup.csv'); am = pd.read_csv('tmp/audio_map_final.csv').set_index('file')
tp = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
df = df[df['type'].isin(tp)]; df['tc'] = df['type'].map(tp)
G = 230


def pairs(x, b, t, msb):
    """返回 (间隔ms, 同列?) 列表: 相邻不同拍, Tap -> Tap/Hold"""
    dt = np.diff(b) * msb; dx = np.abs(np.diff(x)); out = []
    for i in range(len(dt)):
        if dt[i] > 1e-6 and t[i] == TAP and t[i + 1] in (TAP, HOLD): out.append((dt[i], dx[i] < 0.75))
    return out


def wide(x, b, t, msb):
    """宽口径: 每条 Tap/Hold 与它之前最近的一条 Tap (中间隔着 drag/flick 也算)"""
    last = None; out = []
    for i in range(len(x)):
        if t[i] in (TAP, HOLD) and last is not None and (b[i] - last[0]) * msb > 1e-6: out.append(((b[i] - last[0]) * msb, abs(x[i] - last[1]) < 0.75))
        if t[i] == TAP: last = (b[i], x[i])
    return out


P = []; W = []; PS = []
for (dif, f), g in df.groupby(['diff', 'file']):
    if f not in am.index: continue
    g = g.sort_values(['beat', 'x']); msb = 60000.0 / am['bpm'][f]
    p = pairs(g['x'].values, g['beat'].values, g['tc'].values, msb); P += p; W += wide(g['x'].values, g['beat'].values, g['tc'].values, msb)
    if p: PS.append((np.mean([a < G for a, _ in p]), np.mean([a < G for a, s in p if s]) if any(s for _, s in p) else np.nan))
P = np.array(P, float); W = np.array(W, float); PS = np.array(PS, float)
print(f"真谱: 严格相邻 Tap->Tap/Hold 对 {len(P)}; 其中同列 {int(P[:,1].sum())}")
print(f"  全图: <{G}ms {float((P[:,0] < G).mean()):.3f} | 同列: <{G}ms {float((P[P[:,1] > 0.5, 0] < G).mean()):.3f} | 同列在全部对里占 {float(P[:,1].mean()):.3f}")
print(f"  宽口径 (跳过中间 drag/flick): 对 {len(W)}; 全图 <{G}ms {float((W[:,0] < G).mean()):.3f} | 同列 <{G}ms {float((W[W[:,1] > 0.5, 0] < G).mean()):.3f} (同列对 {int(W[:,1].sum())})")
print(f"  逐谱: 全图违反占比 中位 {np.nanmedian(PS[:,0]):.3f}, 完全不违反的谱 {int((PS[:,0] == 0).sum())}/{len(PS)} | 同列违反占比 中位 {np.nanmedian(PS[:,1]):.3f}, 完全不违反的谱 {int((PS[:,1] == 0).sum())}/{len(PS)}")
for th in (150, 200, 230, 300):
    print(f"  阈值 {th}ms: 全图 {float((P[:,0] < th).mean()):.3f} | 同列 {float((P[P[:,1] > 0.5, 0] < th).mean()):.3f}")
# 生成谱 (v5b + v5bs, 20 首测试曲, 随机曲风): 同列 jack 率 与 真谱对照
sys.path.insert(0, 'scripts'); import torch; torch.set_num_threads(2)
import ar_core_cal as acc, feel_eval_lib as E
R, bands, charts = E.real_ref(); bench = E.bench_set(charts)[:20]
m, ck = acc.load(); calib = acc.load_calib(); styles = acc.load('models/ar_v3.pt')[1]['style_table']
rr = []; gg = []
for k, c in enumerate(bench):
    if c['file'] not in am.index: continue
    msb = 60000.0 / am['bpm'][c['file']]; b = c['b']; t = c['t']
    o = np.lexsort((t, b)); bt = b[o]; tt = t[o]
    st = styles[np.random.RandomState(k).randint(len(styles))][2]
    x = acc.sample_chart_cal(m, ck, bt, tt, st, 1000 * k, calib)
    pg = pairs(x, bt, tt, msb); pr = pairs(c['x'], b, t, msb)
    if any(s for _, s in pr) and any(s for _, s in pg): rr.append(np.mean([a < G for a, s in pr if s])); gg.append(np.mean([a < G for a, s in pg if s]))
print(f"\n同列 Tap->Tap/Hold 中不足 {G}ms 的占比 (20 首测试曲, 同一节奏): 真谱 {np.median(rr):.3f} | v5b 生成 {np.median(gg):.3f}")
