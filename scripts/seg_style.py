#!/usr/bin/env python
"""seg_style: 局部状态条件化的分布校准 —— 估表、消融、选型。

背景: 全局校准表把每个窗口都拉向全库边缘分布, 曲内黏度失去持续 (32-note 窗口相邻相关: reuse8 真谱 0.355 / v3c 0.087)。
      真谱的曲风只在 4 小节尺度有持续 (相邻段相关约 0.2), 8 小节以上为 0 —— 所以不做长段曲风轨迹。
做法: 校准比值按 局部状态 (12) × 曲风桶 (4) 分表 (见 ar_core_cal.Calib), 真谱侧与模型侧用同一套因果状态;
      样本少的格子向父表收缩。曲风轨迹保留一个「4 小节抖动」对照臂, 用数据回答有没有用。
用法:
  python3 scripts/seg_style.py sweep [--songs 20 --round-seeds 2] [--ckpt 权重 --configs state+bucket --out 表.npz]
      --ckpt: 估表用的检查点 (默认 models/ar_v5d.pt); 表是照该模型自己的生成分布估的, 换权重必须重估
输出 tmp/eval/seg_sweep.log; 违规最少且不比全局表差的配置存 <out> (默认 models/v3s_bundle.npz),
  最优配置的 20 首输出存 tmp/eval/seg/*.csv (可用 scripts/feel_rejudge.py seg=20 复核)。
"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
from scipy.stats import ks_2samp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import ar_core as ac, diff_core as dc, ar_core_cal as acc, feel_eval_lib as E
import feel_metrics as M
from feel_metrics import order, song_traits, TNAMES

NB = acc.NB; B, S = acc.N_BUCKET, acc.N_STATE
WIN = 32; WNAMES = ['dxmed', 'reuse8', 'meanabs', 'dsame']
#            名称            用状态  用曲风桶  4小节曲风抖动
#            名称                    用状态  用曲风桶  4小节曲风抖动  连续drag不校准
CONFIGS = [('global', False, False, False, False), ('state', True, False, False, False), ('bucket', False, True, False, False),
           ('state+bucket', True, True, False, False), ('state+bucket+jitter', True, True, True, False),
           ('state+bucket-nodrag', True, True, False, True)]     # nodrag: 连续 drag 一类 token 不校准 (保住模型自己按曲风调的 drag 黏度)


def label_chart(x, b, t):
    """真实谱按训练标签规则 (16 条一块, 不重叠) 逐 note 贴 token 家族"""
    n = len(b); RF = ac.rhythm_feats(b, t); refs = ac.rhythm_refs(b, t); fam = np.full(n, -1, int)
    for s in range(0, n, ac.L):
        m_ = min(ac.L, n - s); CF = dc.ctx_feats(x, b, t); cond = dc.chunk_cond(x, b, t, RF, CF, s, np.zeros(ac.SB))
        ctx_x, ctx_ok = ac.ctx_from_cond(cond); ref_x, ref_ok = acc.refs_block(x, refs, s, m_)
        y = ac.encode_chunk(x[s:s + m_], ctx_x, ctx_ok, ref_x[:m_], ref_ok[:m_]); fam[s:s + m_] = ac.token_family(y[:m_])
    return fam


def recent_width(x, b):
    """note g 的状态量: 截至 g 之前最近 8 次带拍距跳变的中位距离 (没有则 nan)"""
    ad = []; w = np.zeros(len(x))
    for g in range(len(x)):
        w[g] = np.median(ad) if ad else np.nan
        if g >= 1 and abs(b[g] - b[g - 1]) > 1e-9: ad = (ad + [abs(x[g] - x[g - 1])])[-8:]
    return w


def accumulate(H, fam, dx, drag, st, bk):
    """note g>=1: 家族 fam[g], 与前一条距离 dx[g-1], 连续 drag 标志 drag[g-1], 状态 st[g], 曲风桶 bk[g]"""
    f = fam[1:]; ok = f >= 0
    np.add.at(H, (bk[1:][ok], st[1:][ok], f[ok], drag[ok].astype(int), acc.bin_of(dx)[ok]), 1)


def real_side(charts_tr, mu, sd, B=4, drag_bit=False, fill=(np.nan, np.nan)):
    """真谱侧: 近期跳变中位的三分位切点 (训练曲) + 分表直方图 H_real[曲风桶, 状态, 家族, drag, 桶]。
    曲风桶 4 个 (6 维模型) 或 8 个 (v6 起多一位 drag 黏度); 真谱的曲风用它自己的整曲性状"""
    WW = np.concatenate([recent_width(c['x'], c['b'])[8:] for c in charts_tr]); cw = tuple(np.nanpercentile(WW, [100 / 3, 200 / 3]))
    H = np.zeros((B, S, 5, 2, NB))
    for c in charts_tr:
        x, b, t = c['x'], c['b'], c['t']; n = len(x)
        st = acc.state_series(x, b, cw)
        trait = M.song_traits8(x, b, t, fill) if drag_bit else song_traits(x, b, t)
        bk = np.full(n, acc.style_bucket((trait - mu) / sd, drag_bit))
        accumulate(H, label_chart(x, b, t), np.abs(np.diff(x)), (t[1:] == 1) & (t[:-1] == 1) & (np.diff(b) > 1e-9), st, bk)
    return H, cw


def _level(Hr, Hm):
    Pr = Hr / np.maximum(Hr.sum(-1, keepdims=True), 1.0); Pm = Hm / np.maximum(Hm.sum(-1, keepdims=True), 1.0)
    return (Pr + 1e-3) / (Pm + 1e-3), Hm.sum(-1)


def fit_ratio(Hr, Hm, use_state, use_bucket, kappa=40.0):
    """比值 = 真谱直方图 / 模型直方图; 由粗到细: 细表按自身计数 n/(n+kappa) 收缩到粗表。返回 [桶, 状态, 家族, drag, 桶]"""
    B = Hr.shape[0]
    r0, _ = _level(Hr.sum((0, 1)), Hm.sum((0, 1)))
    R = np.broadcast_to(r0[None, None], (B, S, 5, 2, NB)).copy()
    if use_state:      # 状态表 [状态, 家族, drag, 桶] → [1, 状态, 家族, drag, 桶]
        r, n = _level(Hr.sum(0), Hm.sum(0)); w = (n / (n + kappa))[None, :, ..., None]; R = (1 - w) * R + w * r[None]
    if use_bucket:     # 曲风桶表 [桶, 家族, drag, 桶] → [桶, 1, 家族, drag, 桶]
        r, n = _level(Hr.sum(1), Hm.sum(1)); w = (n / (n + kappa))[:, None, ..., None]; R = (1 - w) * R + w * r[:, None]
    if use_state and use_bucket:
        r, n = _level(Hr, Hm); w = (n / (n + kappa))[..., None]; R = (1 - w) * R + w * r
    return R


def jitter_seq(b, z_song, seed, rho=0.2, sigma=0.5, section_beats=16.0):
    """对照臂: 4 小节一段的曲风抖动 (标准化空间), 相邻段相关 rho"""
    z = np.asarray(z_song).reshape(-1); dim = len(z)   # v6 起 8 维, 不再写死 6
    k = np.floor((b - b[0]) / section_beats).astype(int); K = int(k.max()) + 1
    rs = np.random.RandomState(seed); d = np.zeros((K, dim))
    for j in range(1, K): d[j] = rho * d[j - 1] + np.sqrt(1 - rho ** 2) * sigma * rs.randn(dim)
    return z[None, :] + d[k]


def win_stats(x, b, t, w=WIN):
    """32-note 窗口性状 (口径同 zc30_segvar) → 曲内 std [4], 相邻窗口相关 [4]"""
    rows = []
    for s in range(0, len(x) - w + 1, w):
        xs, bs, ts = x[s:s + w], b[s:s + w], t[s:s + w]
        _, dt, adx = M.symbols(xs, bs); nz = dt > 1e-9
        rows.append([np.median(adx[nz]) if nz.any() else np.nan, M._reuse8(xs), np.abs(xs).mean(), M.drag_cols(xs, bs, ts)['dsame']])
    W = np.array(rows, float)
    if len(W) < 3: return None
    cor = []
    for j in range(W.shape[1]):
        a, c = W[:-1, j], W[1:, j]; ok = np.isfinite(a) & np.isfinite(c)
        cor.append(np.corrcoef(a[ok], c[ok])[0, 1] if ok.sum() > 3 and np.nanstd(a[ok]) > 1e-6 and np.nanstd(c[ok]) > 1e-6 else np.nan)
    # Some windows have no Drag pair, leaving an entire statistic undefined.
    std = [np.nanstd(col) if np.isfinite(col).any() else np.nan for col in W.T]
    return np.array(std), np.array(cor)


def win_summary(xs_list, cs):
    st = [win_stats(x, c['b'], c['t']) for x, c in zip(xs_list, cs)]; st = [s for s in st if s is not None]
    return np.nanmedian(np.array([s[0] for s in st]), 0), np.nanmedian(np.array([s[1] for s in st]), 0)


def violations(sr, cr, gate, ks, sdr=None):
    v = [f'{n}std' for i, n in enumerate(WNAMES) if not 0.8 <= sr[i] <= 1.2]
    v += [f'{n}corr' for i, n in ((0, 'dxmed'), (1, 'reuse8'), (3, 'dsame')) if not 0.5 <= cr[i] <= 1.5]   # cr 的列是 dxmed/reuse8/meanabs/dsame
    if sdr is not None:   # 跨曲离散: drag 两项的逐曲差异不能被校准压平 (v6 起列为硬指标: 比值 0.7–1.5)
        v += [f'{n}Spread' for n in ('dsame', 'dstep') if not 0.7 <= sdr[n] <= 1.5]
    if gate < 0.95: v.append('gate')
    return v


def calibration_inputs(charts, styles, count):
    """Fit on training charts, rank on validation charts, leave test untouched."""
    train, val, _ = ac.split3(c['file'] for c in charts)
    pool = [c for c in charts if c['file'] in train]
    choices = [s for s in styles if s[0] in train]
    eligible = sorted((c for c in charts if c['diff'] == 'IN' and len(c['b']) >= 300),
                      key=lambda c: c['file'])
    fit = [c for c in eligible if c['file'] in train][:count]
    bench = [c for c in eligible if c['file'] in val][:count]
    if not fit or not bench or not choices:
        raise ValueError('calibration needs training styles, training charts and validation charts')
    return pool, fit, bench, choices


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', nargs='?', default='sweep', choices=['sweep'])
    ap.add_argument('--songs', type=int, default=20); ap.add_argument('--round-seeds', type=int, default=2)
    ap.add_argument('--out', default=os.path.join(E.W, 'models', 'v3s_bundle.npz')); ap.add_argument('--configs', default=None)
    ap.add_argument('--ckpt', default=None, help='估表用的检查点, 默认 models/ar_v5d.pt (可用 AR_MODEL 覆盖); 校准表必须跟着权重走')
    a = ap.parse_args(); t0 = time.time()
    if min(a.songs, a.round_seeds) <= 0:
        ap.error('songs and round-seeds must be positive')
    torch.set_num_threads(2)
    m, ck = acc.load(a.ckpt)
    mu, sd = np.asarray(ck['mu']), np.asarray(ck['sd'])
    charts_tr, fit, bench, styles = calibration_inputs(dc.load_charts(ac.chart_csv()), ck['style_table'], a.songs)
    pooled = M.pooled_ref([order(c['x'], c['b'], c['t']) for c in charts_tr])
    R = pd.DataFrame([E.metrics_of(c['x'], c['b'], c['t'], pooled) for c in charts_tr])
    bands = {k: np.nanpercentile(R[k], [0, 2.5, 97.5, 100]) for k in E.RANGE_TRAITS}
    # E.judge reads this process-wide cache, potentially populated by an
    # earlier evaluation on another split.
    E._DRAG.clear()
    E.drag_bands(charts_tr)
    DRAG = int(ck.get('n_style', 6)) == 8; B = 8 if DRAG else 4; fill = tuple(ck.get('fill', (np.nan, np.nan)))   # v6 起: 曲风桶多一位 drag 黏度
    rng0 = np.random.RandomState(0); pick = [styles[rng0.randint(len(styles))][2] for _ in range(max(len(fit), len(bench)))]
    Hr, cw = real_side(charts_tr, mu, sd, B, DRAG, fill)
    print(f"训练曲谱 {len(charts_tr)}; 状态切点: 近期跳变中位 {cw[0]:.2f}/{cw[1]:.2f} 格; 用时 {time.time()-t0:.0f}s", flush=True)
    hs = Hr.sum((2, 3, 4)); print("真谱各状态的 note 占比 (%): " + " ".join(f"s{i}:{100*hs[:, i].sum()/hs.sum():.1f}" for i in range(S)))
    print("真谱各曲风桶的 note 占比 (%): " + " ".join(f"b{i}:{100*hs[i].sum()/hs.sum():.1f}" for i in range(B)))
    real_std, real_cor = win_summary([c['x'] for c in bench], bench)
    print(f"真谱参照 ({len(bench)} 首, 32-note 窗口): 曲内 std " + " ".join(f"{n} {v:.3f}" for n, v in zip(WNAMES, real_std))
          + " | 相邻相关 " + " ".join(f"{n} {v:.3f}" for n, v in zip(WNAMES, real_cor)))

    def gen(k, seed, calib, jitter=False, *, charts=bench):
        c = charts[k]; zq = jitter_seq(c['b'], acc.standardize(pick[k], ck), seed) if jitter else None
        x, fam = acc.sample_chart_cal(m, ck, c['b'], c['t'], pick[k], seed, calib, z_seq=zq, return_fam=True)
        bk = np.full(len(x), acc.style_bucket(acc.standardize(pick[k], ck), DRAG)) if zq is None else np.array([acc.style_bucket(zq[s], DRAG) for s in range(0, len(x), ac.L) for _ in range(min(ac.L, len(x) - s))])
        return x, fam, c, bk

    def model_hist(items):
        H = np.zeros_like(Hr)
        for x, fam, c, bk in items:
            t_, b_ = c['t'], c['b']; accumulate(H, fam, np.abs(np.diff(x)), (t_[1:] == 1) & (t_[:-1] == 1) & (np.diff(b_) > 1e-9), acc.state_series(x, b_, cw), bk)
        return H

    rs = a.round_seeds
    items0 = [gen(k, 1000 * k + s, None, charts=fit) for k in range(len(fit)) for s in range(rs)]
    Hm0 = model_hist(items0); print(f"未校准参照生成完毕 用时 {time.time()-t0:.0f}s", flush=True)
    results = []
    for name, use_state, use_bucket, jitter, nodrag in CONFIGS:
        if a.configs and name not in a.configs.split(','): continue
        R1 = np.clip(fit_ratio(Hr, Hm0, use_state, use_bucket), 0.25, 4.0)
        if nodrag: R1[:, :, :, 1, :] = 1.0
        calib1 = acc.Calib(R1, cw, drag_bit=DRAG)
        items1 = [gen(k, 1000 * k + s, calib1, jitter, charts=fit) for k in range(len(fit)) for s in range(rs)]
        R2 = np.clip(R1 * fit_ratio(Hr, model_hist(items1), use_state, use_bucket), 0.25, 4.0)
        if nodrag: R2[:, :, :, 1, :] = 1.0
        calib2 = acc.Calib(R2, cw, drag_bit=DRAG)
        finals = [gen(k, 1000 * k, calib2, jitter) for k in range(len(bench))]
        results.append((name, use_state, use_bucket, jitter, R2, finals))
        print(f"[{name}] 两轮估表 + 终版生成完毕 用时 {time.time()-t0:.0f}s", flush=True)

    real_drag = {k: float(np.nanstd([M.drag_cols(c['x'], c['b'], c['t'])[k] for c in bench])) for k in ('dsame', 'dstep')}   # 真谱 drag 两项的跨曲离散 (bench 曲)

    def evaluate(name, finals):
        xs = [f[0] for f in finals]; std, cor = win_summary(xs, bench); mets = []
        for (x, fam, c, bk) in finals:
            mm = E.metrics_of(x, c['b'], c['t'], pooled); mm['j'] = E.judge(mm, bands); mets.append(mm)
        g = lambda k: np.array([mm[k] for mm in mets], float)
        ks = {k: float(ks_2samp(g(k), R[k].dropna().values).statistic) for k in ('dxmed', 'reuse8', 'lag1')}
        sdr = {k: float(np.nanstd(g(k)) / np.nanstd(R[k].values)) for k in ('dxmed', 'reuse8', 'lag1')}
        sdr.update({k: float(np.nanstd(g(k)) / real_drag[k]) for k in ('dsame', 'dstep')})
        gate = float(np.mean([mm['j']['gates']['new_pass'] for mm in mets]))
        sr = std / real_std; cr = cor / real_cor
        return dict(gate=gate, sr=sr, cr=cr, ks=ks, sdr=sdr, med={k: float(np.nanmedian(g(k))) for k in ('dxmed', 'reuse8', 'lag1', 'dsame', 'dstep', 'near', 'meanabs')},
                    viol=violations(sr, cr, gate, ks, sdr), mets=mets)

    ev0 = evaluate('raw', [gen(k, 1000 * k, None) for k in range(len(bench))])
    evs = [(n, evaluate(n, f)) for (n, us, ub, jt, R2, f) in results]
    print(f"\n== 消融 ({len(bench)} 首, 窗口 32 note; 比值 = 生成 / 真谱, 验收: std 比值 0.8–1.2, 相邻相关比值 0.5–1.5, 新门 >= 0.95) ==")
    print(f"{'配置':22s} {'新门':>5s} | {'曲内std比值 ' + '/'.join(WNAMES):38s} | {'相邻相关比值 dxmed/reuse8/dsame':28s} | {'中位 dxmed/reuse8/lag1/dsame/dstep':36s} | KS dx/reuse/lag1")
    rows = [('raw(未校准)', ev0)] + evs
    for n, e in rows:
        print(f"{n:22s} {e['gate']:5.2f} | " + " ".join(f"{v:5.2f}" for v in e['sr']) + f" ({'/'.join(WNAMES)}) | "
              + " ".join(f"{e['cr'][i]:5.2f}" for i in (0, 1, 3)) + " (dxmed/reuse8/dsame) | "
              + " ".join(f"{e['med'][k]:.2f}" for k in ('dxmed', 'reuse8', 'lag1', 'dsame', 'dstep')) + " | " + " ".join(f"{e['ks'][k]:.2f}" for k in ('dxmed', 'reuse8', 'lag1')))
    print("跨曲标准差之比 (生成/真谱): " + " | ".join(f"{n} " + " ".join(f"{k}:{e['sdr'][k]:.2f}" for k in ('dxmed', 'reuse8', 'lag1', 'dsame', 'dstep')) for n, e in rows))
    print("\n违规清单 (硬: 曲内std / 相邻相关 / drag 两项跨曲离散 / 新门; KS 另列):")
    for n, e in rows: print(f"  {n:22s} {e['viol']}  KS>0.2: {[k for k, v in e['ks'].items() if v > 0.2]}")
    def badness(e):   # 选型用: 违规数 → 新门 → 离 1 的距离 (每项最多记 1; nan / 负相关记 1)
        ratios = np.r_[e['sr'], e['cr'][[0, 1, 3]]]
        d = [min(abs(np.log(v)), 1.) if np.isfinite(v) and v > 0 else 1. for v in ratios]
        return (len(e['viol']), -e['gate'], float(np.nanmean(d)) if np.isfinite(d).any() else 3.0)
    order_ = sorted(evs, key=lambda ne: badness(ne[1]))
    best_name, best_ev = order_[0]; best = [r for r in results if r[0] == best_name][0]
    np.savez(a.out, table=best[4], cw=np.array(cw), mu=mu, sd=sd, config=best_name, drag_bit=DRAG)
    os.makedirs(os.path.join(E.W, 'tmp', 'eval', 'seg'), exist_ok=True)
    for k, (x, fam, c, bk) in enumerate(best[5]):
        pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], x=x)).to_csv(os.path.join(E.W, 'tmp', 'eval', 'seg', f'{k}_s0.csv'), index=False)
    json.dump(dict(best=best_name, rows={n: {k: v for k, v in e.items() if k not in ('mets', 'viol')} for n, e in rows}, viol={n: e['viol'] for n, e in rows}),
              open(os.path.join(E.W, 'tmp', 'eval', 'seg_sweep.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
    print(f"\n选型: {best_name} → 校准表存 {a.out}; 用时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
