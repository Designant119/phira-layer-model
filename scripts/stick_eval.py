"""zc32_stick: 「黏」的候选度量 —— 现有门看不见的三类: 同拍重叠 / 糊柱 (0.5 格内不相等) / 每拍首 note 的同 x 连段。
各版本 (真谱 / 随机散点 / 旧规则版 / v3s / v5b) 在 12 首测试曲上同种子重生成后对比。
"""
import sys, os, importlib.util, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); import torch; torch.set_num_threads(2)
import ar_core_cal as acc, diff_core as dc, feel_eval_lib as E, blind_test as BT
from feel_metrics import TNAMES, order

R, bands, charts = E.real_ref(); bench = E.bench_set(charts)[:12]
toks = {k: (acc.load(os.path.join(E.W, 'models', v[0])), acc.load_calib(os.path.join(E.W, 'models', v[1]))) for k, v in BT.TOKEN.items() if k in ('v3s', 'v5b')}
sp = importlib.util.spec_from_file_location('cg', os.path.join(E.W, 'chartgen.py')); cg = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg)
old, fn = cg.load_model_any(os.path.join(E.W, 'tmp', 'global_best.pt')); prior = cg.load_prior()


def runs(d, tol):
    lens = []; cur = 1
    for r in (np.abs(d) < tol):
        if r: cur += 1
        else: lens.append(cur); cur = 1
    lens.append(cur); return np.array(lens)


def metrics(x, b, t):
    x, b, t = order(x, b, t); n = len(x); dt = np.diff(b); adx = np.abs(np.diff(x)); same = dt <= 1e-9; nz = ~same; m = {}
    m['同拍重叠/千note'] = float((same & (adx < 0.15)).sum()) / n * 1000                 # 同拍且 x 几乎相同 = 精灵图叠在一起 (真谱去重后应为 0)
    m['和弦内重叠率'] = float((same & (adx < 0.15)).sum()) / max(float(same.sum()), 1)
    m['和弦内<0.5格'] = float((same & (adx < 0.5)).sum()) / max(float(same.sum()), 1)
    m['转_精确'] = float((nz & (adx < 0.15)).sum()) / max(float(nz.sum()), 1)
    m['转_0.15-0.5'] = float((nz & (adx >= 0.15) & (adx < 0.5)).sum()) / max(float(nz.sum()), 1)
    m['转_0.5-1'] = float((nz & (adx >= 0.5) & (adx < 1.0)).sum()) / max(float(nz.sum()), 1)
    first = np.r_[True, b[1:] != b[:-1]]; gx = x[first]; d = np.diff(gx)
    L = runs(d, 0.15); m['拍首_同x段数/百拍'] = len(L) / len(gx) * 100
    m['拍首_段均长'] = float(L.mean()); m['拍首_长>=3占比'] = float((L >= 3).mean()); m['拍首_长>=5占比'] = float((L >= 5).mean()); m['拍首_最长'] = int(L.max())
    m['拍首_长>=3的note占比'] = float(L[L >= 3].sum() / L.sum())
    L5 = runs(d, 0.5); m['糊柱_段均长'] = float(L5.mean()); m['糊柱_长>=5占比'] = float((L5 >= 5).mean()); m['糊柱_长>=10占比'] = float((L5 >= 10).mean()); m['糊柱_最长'] = int(L5.max())
    m['糊柱_note占比(长>=5)'] = float(L5[L5 >= 5].sum() / L5.sum())
    c05 = [(np.abs(x[max(0, i - 8):i] - x[i]) < 0.5).sum() for i in range(n)]; c10 = [(np.abs(x[max(0, i - 8):i] - x[i]) < 1.0).sum() for i in range(n)]
    m['近8条内<0.5格数'] = float(np.mean(c05)); m['近8条内<1格数'] = float(np.mean(c10))
    m['0.25格点上占比'] = float((np.abs(x * 4 - np.round(x * 4)) < 1e-4).mean())
    return m


rows = []
for k, c in enumerate(bench):
    df = pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], multi=c['multi'])).sort_values(['beat', 'type'], kind='stable').reset_index(drop=True)
    b = df['beat'].values.astype(float); t = df['type'].map(dc.TYPES).values.astype(int); mm = df['multi'].values.astype(float)
    rows_ = [dict(variant='真谱', song=k, **metrics(c['x'], c['b'], c['t']))]
    rw = [dict(b=float(b[i]), t=int(t[i]), m=float(mm[i]), at=0.0) for i in range(len(b))]
    rows_.append(dict(variant='随机散点', song=k, **metrics(cg.linear_scale(cg.gen_once(rw, old, prior, seed=600 + 10 * k, reuse=0.0, repel=0.0, pcopy=0.0, feat_fn=fn), prior), b, t)))
    for s in range(2):
        rows_.append(dict(variant='旧规则版', song=k, **metrics(cg.linear_scale(cg.gen_once(rw, old, prior, seed=600 + 10 * k + s, reuse=0.8, repel=1.0, pcopy=0.4, feat_fn=fn), prior), b, t)))
    for variant in ('v3s', 'v5b'):
        (mdl, ck), calib = toks[variant]; st = acc.own_style(c['x'], c['b'], c['t'], ck)
        for s in range(2):
            rows_.append(dict(variant=variant, song=k, **metrics(acc.sample_chart_cal(mdl, ck, b, t, st, 700 + 10 * k + s, calib), b, t)))
    rows += rows_
D = pd.DataFrame(rows); order_v = ['真谱', '旧规则版', 'v3s', 'v5b', '随机散点']
cols = [c for c in D.columns if c not in ('variant', 'song')]
print(f"{len(bench)} 首测试曲 (每版本 12 或 24 张), 逐曲中位:")
print(f"{'指标':22s}" + "".join(f"{v:>10s}" for v in order_v))
for col in cols:
    print(f"{col:22s}" + "".join(f"{D[D.variant == v][col].median():10.3f}" for v in order_v))
print("\n真谱拍首同 x 最长连段的逐曲分布 (p10/p50/p90):", np.percentile(D[D.variant == '真谱']['拍首_最长'], [10, 50, 90]).tolist(),
      "| v5b:", np.percentile(D[D.variant == 'v5b']['拍首_最长'], [10, 50, 90]).tolist(), "| 旧规则版:", np.percentile(D[D.variant == '旧规则版']['拍首_最长'], [10, 50, 90]).tolist())
print("真谱糊柱 (0.5 格内) 最长的逐曲分布:", np.percentile(D[D.variant == '真谱']['糊柱_最长'], [10, 50, 90]).tolist(),
      "| v5b:", np.percentile(D[D.variant == 'v5b']['糊柱_最长'], [10, 50, 90]).tolist(), "| 旧规则版:", np.percentile(D[D.variant == '旧规则版']['糊柱_最长'], [10, 50, 90]).tolist())
D.to_csv('tmp/zc32_stick.csv', index=False)
