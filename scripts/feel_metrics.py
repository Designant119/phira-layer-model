"""手感代理指标（口径同 tmp/zc24a_feel_real.py）。手感统计按 (beat, x) 排序，模型输入按骨架排序。

chart_metrics 返回：
  顺序门: dragstep(连续 drag 步长中位) lag2 near(排法近重复) ex(排法精确重复)
  性状:   dxmed meanabs lag1 tight reuse8 tv2 fast3 chord
song_traits 返回整曲 6 维曲风向量（扩散模型的条件）。
"""
import os, json
import numpy as np, pandas as pd
if __package__:
    from .clearance import skeleton_order
else:
    from clearance import skeleton_order

TYPES = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
TNAMES = ['Tap', 'Drag', 'Hold', 'Flick']
DT_EDGES = np.array([0.25, 0.5, 1.0, 2.0, 1e9])
TRAIT_NAMES = ['dxmed', 'meanabs', 'reuse8', 'lag1', 'tight', 'center']


def order(x, b, t):
    x = np.asarray(x, dtype=float); b = np.asarray(b, dtype=float); t = np.asarray(t, dtype=int)
    idx = np.lexsort((x, b)); return x[idx], b[idx], t[idx]


def symbols(x, b):
    dt = np.diff(b); dx = np.diff(x); adx = np.abs(dx)
    s = np.full(len(dt), 2); z = dt <= 1e-9
    s[z & (adx < 1.5)] = 0; s[z & (adx >= 1.5)] = 1
    nz = ~z
    s[nz & (adx >= 0.5) & (adx < 2.5) & (dx < 0)] = 3
    s[nz & (adx >= 0.5) & (adx < 2.5) & (dx > 0)] = 4
    s[nz & (adx >= 2.5) & (dx < 0)] = 5
    s[nz & (adx >= 2.5) & (dx > 0)] = 6
    return s, dt, adx


def ngram(s, n):
    h = np.bincount(s, minlength=7).astype(float) if n == 1 else np.bincount(s[:-1] * 7 + s[1:], minlength=49).astype(float)
    return h / max(h.sum(), 1)


def tv(a, b): return 0.5 * np.abs(a - b).sum()


def dist_hists(adx, dt):
    H = np.zeros((5, 16)); C = np.zeros(5); m = dt > 1e-9
    if m.any():
        bk = np.searchsorted(DT_EDGES, dt[m] - 1e-9, side='right'); bin_ = np.minimum(adx[m].astype(int), 15)
        for j in range(5):
            sel = bk == j; C[j] = sel.sum()
            if sel.any(): H[j] = np.bincount(bin_[sel], minlength=16) / sel.sum()
    return H, C


def pooled_ref(xbt_list):
    """全库参照: 形状 1-gram/2-gram 与按 dt 桶的 |dx| 直方图"""
    P = dict(H=np.zeros((5, 16)), C=np.zeros(5), d1=np.zeros(7), d2=np.zeros(49))
    for x, b, t in xbt_list:
        s, dt, adx = symbols(x, b); H, C = dist_hists(adx, dt)
        P['H'] += H * C[:, None]; P['C'] += C; P['d1'] += ngram(s, 1); P['d2'] += ngram(s, 2)
    P['H'] /= np.maximum(P['C'], 1)[:, None]; P['d1'] /= len(xbt_list); P['d2'] /= len(xbt_list)
    return P


def motif_keys(b, t, K=4):
    n = len(b); dt = np.diff(b); keys = []
    for i in range(n - K + 1):
        keys.append(tuple(t[i:i + K]) + tuple(np.round(dt[i:i + K - 1], 3)))
    occ = {}
    for i, k in enumerate(keys): occ.setdefault(k, []).append(i)
    return keys, occ


def motif(x, b, t, K=4):
    """曲内再次出现的 K note 节奏型: 后一次排法是否复用先出现的。ex=全部<0.15, near=全部<=1, tr=平移不变同形"""
    n = len(x); keys, occ = motif_keys(b, t, K); ar = np.arange(K)
    rep = ex = near = tr = 0; covered = np.zeros(n, bool)
    for key, idx in occ.items():
        if len(idx) < 2: continue
        for a, l in enumerate(idx):
            E = np.array(idx[:a], dtype=int); E = E[E + K <= l]
            if len(E) == 0: continue
            rep += 1; covered[l:l + K] = True
            XE = x[E[:, None] + ar]; d = x[l:l + K][None, :] - XE; rel = d - d[:, :1]
            ex += (np.abs(d) < 0.15).all(1).any(); near += (np.abs(d) <= 1.0).all(1).any()
            tr += (np.abs(rel) < 0.3).all(1).any()
    return dict(cov=covered.mean(), ex=ex / max(rep, 1), near=near / max(rep, 1), tr=tr / max(rep, 1))


def _reuse8(x):
    n = len(x); return float(np.mean([(np.abs(x[max(0, i - 8):i] - x[i]) < 0.15).any() for i in range(1, n)])) if n > 1 else 0.0


def song_traits(x, b, t):
    """整曲 6 维曲风: 相邻|dx|中位, mean|x|, 8条内精确复用, lag-1 精确, 紧双押占比, 中线占比"""
    x = np.asarray(x, float); b = np.asarray(b, float)
    s, dt, adx = symbols(x, b); z = dt <= 1e-9; nz = ~z
    dxmed = float(np.median(adx[nz])) if nz.any() else 4.0
    lag1 = float((adx < 0.15).mean()) if len(adx) else 0.0
    tight = float((adx[z] < 1.5).mean()) if z.any() else 0.0
    return np.array([dxmed, float(np.abs(x).mean()), _reuse8(x), lag1, tight, float((np.abs(x) < 0.5).mean())], dtype=float)


def song_traits8(x, b, t, fill=(1.28, 0.14)):
    """整曲 8 维曲风 = 6 维 + drag 步长中位 (截到 4 格, 重尾) + drag 同列率。没有连续 drag 时这两维取 fill;
    fill=(nan, nan) 时保留 nan (用于估计填充值)。v6 起使用; 6 维模型不要调用。"""
    d = drag_cols(x, b, t)
    dstep = min(float(d['dstep']), 4.0) if np.isfinite(d['dstep']) else float(fill[0])
    dsame = float(d['dsame']) if np.isfinite(d['dsame']) else float(fill[1])
    return np.append(song_traits(x, b, t), [dstep, dsame])


def drag_cols(x, b, t):
    """连续 drag (相邻两条都是 drag 且不同拍): 步长中位 dstep, 同列率 dsame (|dx|<0.15), 近列率 dtight (<0.5),
    处在 >=2 / >=3 条同列 run 里的 drag 占比 drun2 / drun3, 最长同列 run dmax"""
    out = dict(dstep=np.nan, dsame=np.nan, dtight=np.nan, drun2=np.nan, drun3=np.nan, dmax=np.nan)
    dt = np.diff(b); adx = np.abs(np.diff(x))
    pair = (t[1:] == 1) & (t[:-1] == 1) & (dt > 1e-9)
    if pair.sum() < 5: return out
    out['dstep'] = float(np.median(adx[pair])); out['dsame'] = float((adx[pair] < 0.15).mean()); out['dtight'] = float((adx[pair] < 0.5).mean())
    runs = []; cur = 0; prev = -2
    for i in np.where(pair)[0]:
        if i != prev + 1 or adx[i] >= 0.15:          # 链断, 或这一对不同列 → 结束当前 run
            if cur >= 1: runs.append(cur + 1)
            cur = 0
        if adx[i] < 0.15: cur += 1
        prev = i
    if cur >= 1: runs.append(cur + 1)
    runs = np.array(runs, int) if runs else np.zeros(0, int); nd = max(int((t == 1).sum()), 1)
    out['drun2'] = float(runs[runs >= 2].sum() / nd); out['drun3'] = float(runs[runs >= 3].sum() / nd)
    out['dmax'] = float(runs.max()) if len(runs) else 0.0
    return out


def chart_metrics(x, b, t, pooled):
    x, b, t = order(x, b, t); n = len(x)
    s, dt, adx = symbols(x, b); z = dt <= 1e-9; nz = ~z
    out = dict(n=n)
    H, C = dist_hists(adx, dt); sel = C > 0
    out['dtv'] = float((np.abs(H[sel] - pooled['H'][sel]).sum(1) * 0.5 * C[sel]).sum() / C[sel].sum()) if sel.any() else np.nan
    f = nz & (dt <= 0.25); out['fast3'] = float((adx[f] > 3).mean()) if f.any() else np.nan
    out['tight'] = float((adx[z] < 1.5).mean()) if z.any() else np.nan; out['chord'] = float(z.mean())
    out['ovl'] = float((z & (adx < 0.75)).sum()) / n * 1000     # 同拍且间距 < 0.75 格的对数 / 千 note: 两条 note 叠在一起。真谱 ≈ 0 (全库 70224 对里 7 对)
    out['ovl_n'] = int((z & (adx < 0.75)).sum())                # 同上的绝对对数 (门槛用绝对数, 短谱里偶然 1 对不算违规)
    out['tv1'] = tv(ngram(s, 1), pooled['d1']); out['tv2'] = tv(ngram(s, 2), pooled['d2'])
    out['dxmed'] = float(np.median(adx[nz])) if nz.any() else np.nan
    out['meanabs'] = float(np.abs(x).mean()); out['center'] = float((np.abs(x) < 0.5).mean())
    out['lag1'] = float((adx < 0.15).mean()); out['lag2'] = float((np.abs(x[2:] - x[:-2]) < 0.15).mean()) if n > 2 else 0.0
    out['lag4'] = float((np.abs(x[4:] - x[:-4]) < 0.15).mean()) if n > 4 else 0.0
    dd = (t[1:] == 1) & (t[:-1] == 1) & nz
    out['dragstep'] = float(np.median(adx[dd])) if dd.sum() >= 5 else np.nan
    out['reuse8'] = _reuse8(x)
    out.update(motif(x, b, t)); out.update(drag_cols(x, b, t))
    return out


_FROZEN_SPLIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'split_frozen.json')


def frozen_split(path=None):
    """The manifest is required. Never reshuffle a changed corpus silently."""
    path = _FROZEN_SPLIT if path is None else path
    with open(path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise ValueError(f'{path}: expected a split manifest')
    groups = []
    seen = set()
    for name in ('train', 'val', 'test'):
        files = manifest.get(name)
        if (not isinstance(files, list) or not files
                or any(not isinstance(f, str) or not f.strip() for f in files)
                or len(files) != len(set(files)) or seen.intersection(files)):
            raise ValueError(f'{path}: missing, invalid or overlapping {name} entries')
        groups.append(set(files))
        seen.update(files)
    subsets = set()
    for name in ('bench', 'eval45'):
        files = manifest.get(name, [])
        if (not isinstance(files, list) or not all(isinstance(f, str) and f in groups[2] for f in files)
                or len(files) != len(set(files)) or subsets.intersection(files)):
            raise ValueError(f'{path}: {name} must be a disjoint subset of test')
        subsets.update(files)
    return tuple(groups)


def split_songs(songs):
    """Legacy two-way split. Validation joins training, new songs join training."""
    songs = set(songs)
    test = songs & frozen_split()[2]
    return songs - test, test


def load_charts(csv):
    """Load aligned arrays in skeleton order, including older CSVs without tails."""
    df = pd.read_csv(csv)
    df = df[df['type'].isin(TYPES)]
    out = []
    for (dif, f), g in df.groupby(['diff', 'file'], sort=False):
        b = g['beat'].to_numpy(float)
        t = g['type'].map(TYPES).to_numpy(int)
        tail = g['tail_beat'].to_numpy(float) if 'tail_beat' in g else np.full(len(g), np.nan)
        multi = g['multi'].to_numpy(float) if 'multi' in g else g['beat'].duplicated(False).to_numpy(float)
        idx = skeleton_order(b, t, tail, f'{dif}/{f}')
        out.append(dict(diff=dif, file=f, x=g['x'].to_numpy(float)[idx], b=b[idx],
                        t=t[idx], multi=multi[idx], tail=tail[idx]))
    return out
