"""zc30_segvar: 曲内分段性状方差 —— 32 note 窗口，真谱 vs v3c，看是否"太平均"。"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
import feel_eval_lib as E

R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts)
NAMES = ['dxmed', 'reuse8', 'meanabs', 'dsame']


def win_traits(x, b, t, w=32):
    out = []
    for s in range(0, len(x) - w + 1, w):
        try:
            m = E.metrics_of(x[s:s + w], b[s:s + w], t[s:s + w], pooled)
            out.append([m.get(k, np.nan) for k in NAMES])
        except Exception:
            out.append([np.nan] * len(NAMES))
    return np.array(out, float)


def stats(W):
    if len(W) < 3:
        return None
    std = np.nanstd(W, axis=0)
    corr = []
    for j in range(W.shape[1]):
        a, c = W[:-1, j], W[1:, j]
        ok = np.isfinite(a) & np.isfinite(c)
        corr.append(np.corrcoef(a[ok], c[ok])[0, 1] if ok.sum() > 3 and np.std(a[ok]) > 1e-6 and np.std(c[ok]) > 1e-6 else np.nan)
    return std, np.array(corr)


for label, loader in [('真谱', lambda k, c: c['x']), ('v3c', lambda k, c: pd.read_csv(os.path.join(E.W, 'tmp/eval/v3c', f'{k}_s0.csv'))['x'].values)]:
    stds, corrs, ns = [], [], []
    for k, c in enumerate(bench):
        x = loader(k, c)
        if len(x) < 100: continue
        W = win_traits(x, c['b'], c['t'])
        st = stats(W)
        if st is None: continue
        stds.append(st[0]); corrs.append(st[1]); ns.append(len(W))
    stds = np.array(stds); corrs = np.array(corrs)
    print(f'{label}: {len(stds)} 首, 窗口数中位 {int(np.median(ns))}')
    print('  曲内 std 中位: ' + ' '.join(f'{NAMES[i]} {np.nanmedian(stds[:,i]):.3f}' for i in range(len(NAMES))))
    print('  相邻窗口相关中位: ' + ' '.join(f'{NAMES[i]} {np.nanmedian(corrs[:,i]):.3f}' for i in range(len(NAMES))))
