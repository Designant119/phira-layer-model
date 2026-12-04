"""评估公共部分: 真谱参照、训练曲 pooled 参照、门槛判定、集合汇总、画图、多样性。

真谱逐曲指标来自 tmp/zc24a_real.json (387 首, 口径 = feel_metrics.chart_metrics)。
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import ks_2samp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feel_metrics import *

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(W, 'step3_notes_dedup.csv')
GATE = dict(dragstep=2.5, lag2=0.07, near=0.15, ex=0.05)
RANGE_TRAITS = ['dxmed', 'fast3', 'lag1', 'tight', 'tv2', 'reuse8', 'lag2', 'near', 'ex', 'dragstep', 'meanabs']
NEW_TRAITS = ['dxmed', 'fast3', 'lag1', 'tight', 'tv2', 'reuse8', 'meanabs']     # 新口径下仍要求落在真谱 min–max 内的性状
DRAG_COLS = ['dstep', 'dsame', 'dtight', 'drun2', 'drun3', 'dmax']
KS_TRAITS = ['dxmed', 'reuse8', 'ex', 'lag1', 'tight', 'meanabs', 'center']
STYLE_TRAITS = ['dxmed', 'meanabs', 'reuse8', 'lag1', 'tight', 'center']
SHOW = ['dragstep', 'lag2', 'near', 'ex', 'reuse8', 'dxmed', 'lag1', 'meanabs', 'tight', 'fast3', 'tv2', 'center', 'ovl'] + DRAG_COLS
_DRAG = {}


def drag_bands(charts=None):
    """真谱 drag 同列统计的分位 (min p2.5 p10 p50 p90 p97.5 max), 门槛用 p90"""
    if 'dsame' not in _DRAG:
        if charts is None: charts = load_charts(CSV)
        D = pd.DataFrame([drag_cols(c['x'], c['b'], c['t']) for c in charts])
        for k in DRAG_COLS:
            _DRAG[k] = [float(np.nanpercentile(D[k].values.astype(float), q)) for q in (0, 2.5, 10, 50, 90, 97.5, 100)]
    return _DRAG


def real_ref():
    """返回 (逐曲真谱指标表, 各性状 min/p2.5/p97.5/max)。真谱参照表优先读 models/feel_real.json (已入库), tmp 里那份只是工作副本"""
    ref = os.path.join(W, 'models', 'feel_real.json')
    if not os.path.exists(ref): ref = os.path.join(W, 'tmp', 'zc24a_real.json')
    R = pd.read_json(ref)
    R['file'] = R['key'].apply(lambda k: k[1]); R['diff'] = R['key'].apply(lambda k: k[0])
    for c in RANGE_TRAITS: R[c] = pd.to_numeric(R[c], errors='coerce').astype(float)
    charts = load_charts(CSV)
    cen = {(c['diff'], c['file']): float((np.abs(c['x']) < 0.5).mean()) for c in charts}
    R['center'] = [cen[(d, f)] for d, f in zip(R['diff'], R['file'])]
    v = R[RANGE_TRAITS].values.astype(float)
    bands = {c: (float(np.nanmin(v[:, i])), float(np.nanpercentile(v[:, i], 2.5)), float(np.nanpercentile(v[:, i], 97.5)),
                float(np.nanmax(v[:, i]))) for i, c in enumerate(RANGE_TRAITS)}
    return R, bands, charts


def pooled_train(charts):
    tr, te = split_songs([c['file'] for c in charts])
    return pooled_ref([order(c['x'], c['b'], c['t']) for c in charts if c['file'] in tr])


def bench_set(charts, n=20, min_notes=300):
    """测试曲里 (seed42 前 20%) IN 谱 >=300 note 的前 n 首"""
    files = sorted(set(c['file'] for c in charts)); rng = np.random.RandomState(42); rng.shuffle(files)
    te = set(files[:max(1, len(files) // 5)]); out = []
    for f in files:
        if f in te:
            c = [c for c in charts if c['file'] == f and c['diff'] == 'IN'][0]
            if len(c['x']) >= min_notes: out.append(c)
            if len(out) >= n: break
    return out


def judge(m, bands):
    ds = m['dragstep']
    g = dict(dragstep=bool(np.isnan(ds) or ds <= GATE['dragstep']), lag2=m['lag2'] >= GATE['lag2'],
             near=m['near'] >= GATE['near'], ex=m['ex'] >= GATE['ex'])
    g['pass4'] = all(g.values())
    hard = [c for c in RANGE_TRAITS if not np.isnan(m[c]) and not (bands[c][0] - 1e-9 <= m[c] <= bands[c][3] + 1e-9)]
    soft = [c for c in RANGE_TRAITS if not np.isnan(m[c]) and (m[c] < bands[c][1] or m[c] > bands[c][2])]
    # 新口径: drag 可黏但不同列 (同列率 / 近列率 / 最长同列 run 不超过真谱 p90) + 7 项性状落在真谱 min–max 内
    # near / lag2 只作「像随机」的软报警 (真谱 near 最小 0.106, 打乱 <= 0.03; lag2 真谱 p10 0.072, 打乱 p90 0.077)
    if 'dsame' in m:
        D = drag_bands(); le = lambda v, hi: bool(np.isnan(v) or v <= hi + 1e-9)
        g['dsame_ok'] = le(m['dsame'], D['dsame'][4]); g['dtight_ok'] = le(m['dtight'], D['dtight'][4]); g['dmax_ok'] = le(m['dmax'], D['dmax'][4])
        hard2 = [c for c in NEW_TRAITS if not np.isnan(m[c]) and not (bands[c][0] - 1e-9 <= m[c] <= bands[c][3] + 1e-9)]
        g['ovl_ok'] = bool(m.get('ovl', 0.0) <= 2.0)          # 同拍重叠 (两条 note 叠在一起): 真谱 ≈ 0, 全库只有零星几对; 超过 2 对/千 note 记违规
        if not g['ovl_ok']: hard2.append('ovl')
        g['near_soft'] = bool(m['near'] >= 0.10); g['lag2_soft'] = bool(m['lag2'] >= 0.07)
        g['new_pass'] = bool(g['dsame_ok'] and g['dtight_ok'] and g['dmax_ok'] and g['ovl_ok'] and not hard2)
        return dict(gates=g, hard=hard, soft=soft, hard2=hard2)
    return dict(gates=g, hard=hard, soft=soft)


def metrics_of(x, b, t, pooled):
    x, b, t = order(x, b, t); return chart_metrics(x, b, t, pooled)


def summarize(rows, R):
    """rows: list of dict(name, m=指标, j=judge)"""
    col = lambda c: np.array([r['m'].get(c, np.nan) for r in rows], dtype=float)
    S = dict(n=len(rows), pass4=float(np.mean([r['j']['gates']['pass4'] for r in rows])))
    S['gate'] = {k: float(np.mean([r['j']['gates'][k] for r in rows])) for k in GATE}
    S['hard_any'] = float(np.mean([len(r['j']['hard']) > 0 for r in rows])); S['soft3'] = float(np.mean([len(r['j']['soft']) >= 3 for r in rows]))
    S['hard_list'] = [(r['name'], r['j']['hard']) for r in rows if r['j']['hard']]
    if 'new_pass' in rows[0]['j']['gates']:
        S['new_pass'] = float(np.mean([r['j']['gates']['new_pass'] for r in rows]))
        S['new_gate'] = {k: float(np.mean([r['j']['gates'][k] for r in rows])) for k in ('dsame_ok', 'dtight_ok', 'dmax_ok')}
        S['soft_ok'] = float(np.mean([r['j']['gates']['near_soft'] and r['j']['gates']['lag2_soft'] for r in rows]))
        S['near_soft'] = float(np.mean([r['j']['gates']['near_soft'] for r in rows])); S['lag2_soft'] = float(np.mean([r['j']['gates']['lag2_soft'] for r in rows]))
        S['hard2_any'] = float(np.mean([len(r['j']['hard2']) > 0 for r in rows]))
        S['hard2_list'] = [(r['name'], r['j']['hard2']) for r in rows if r['j']['hard2']]
    S['med'] = {c: float(np.nanmedian(col(c))) for c in SHOW}
    S['p10p90'] = {c: [float(np.nanpercentile(col(c), 10)), float(np.nanpercentile(col(c), 90))] for c in KS_TRAITS}
    S['ks'] = {c: float(ks_2samp(col(c)[~np.isnan(col(c))], R[c].dropna().values).statistic) for c in KS_TRAITS}
    S['std_ratio'] = {c: float(np.nanstd(col(c)) / np.nanstd(R[c].values)) for c in KS_TRAITS}
    return S


def real_rows(R, charts, files, diff='IN'):
    out = []
    for f in files:
        r = R[(R['file'] == f) & (R['diff'] == diff)]
        if len(r): out.append(dict(name=f, m=r.iloc[0].to_dict()))
    return out


def diversity(samples, b, t):
    """同一节奏、同一种子以外的变化: K 个样本, 非重叠 4-note 窗口的相对排法 (平移不变, 镜像算同一种)。
    div = 至少有两种不同排法的窗口占比; dist = 两两排法平均距离 (格)"""
    K = len(samples); n = len(b); ar = np.arange(4); ndiv = 0; tot = 0; dist = []
    for i in range(0, n - 3, 4):
        rel = np.array([s[i:i + 4] - s[i] for s in samples]); tot += 1; d = 0.0; cnt = 0; multi = False
        for a in range(K):
            for c in range(a + 1, K):
                dd = np.abs(rel[a] - rel[c]).max(); dm = np.abs(rel[a] + rel[c]).max()
                d += min(dd, dm); cnt += 1
                if min(dd, dm) >= 0.3: multi = True
        ndiv += multi; dist.append(d / max(cnt, 1))
    return dict(div=ndiv / max(tot, 1), dist=float(np.mean(dist)) if dist else np.nan)


def plot_song(variants, path):
    """variants: list of (标题, x, beat, type)"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    COL = {0: "#26C6F0", 1: "#F5C242", 2: "#7FE0C8", 3: "#FD2871"}
    fig, axes = plt.subplots(1, len(variants), figsize=(3.2 * len(variants), 8), squeeze=False)
    for ax, (title, x, b, t) in zip(axes[0], variants):
        x = np.asarray(x); b = np.asarray(b); t = np.asarray(t)
        for ty in range(4):
            m = t == ty; ax.scatter(x[m], b[m], s=7, c=COL[ty], linewidths=0)
        ax.set_xlim(-8.5, 8.5); ax.set_ylim(b.max() + 2, b.min() - 2); ax.axvline(0, c="#888", lw=0.6, ls=":")
        ax.set_title(title, fontsize=10); ax.set_xlabel("x (格)")
    axes[0][0].set_ylabel("beat"); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def read_csv_x(path, c):
    """生成的 csv (beat,type,x) → 与 c 的 (beat,x) 顺序对齐的 x"""
    g = pd.read_csv(path); t = g['type'].map(TYPES).values.astype(int)
    idx = np.lexsort((g['x'].values, g['beat'].values)); g = g.iloc[idx]; t = t[idx]
    if len(g) != len(c['x']): raise ValueError(f"{path}: 行数 {len(g)} != {len(c['x'])}")
    return g['x'].values, g['beat'].values, t
