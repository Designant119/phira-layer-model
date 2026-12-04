#!/usr/bin/env python3
"""zz_diag_analysis.py — 用现有 checkpoint + 提取数据补算 PROBLEM.md 缺的诊断（不训练）。
D1 训练/测试对比与信息量（CE、互信息）
D2 逐曲精度分布 → 变体间差异的噪声底
D5 统一标尺下的基线（含「采样器」基线、曲内 oracle）
D6 曲内重复检索 vs 跨曲检索（检验「剩余信息只在旋律里」）
D7 a) 从模型分布采样的期望精度  b) 全测试集 AR：argmax / 期望 / 采样，逐 note 精度 + 分布统计
D8 top-k 候选覆盖率（辅助模式指标）
D9 x 分布细结构
"""
import json, sys, time
from collections import defaultdict
import numpy as np, pandas as pd, torch
from zz_diag_common import WORK, C, load_all, chart_struct, TYPES, to_bin
sys.path.insert(0, f"{WORK}/scripts")
from step4n_softar import feats_for, load_model, centers


def met(pred, true):
    pred = np.asarray(pred, float); true = np.asarray(true, float)
    if len(pred) == 0:
        return dict(n=0)
    e = np.abs(pred - true)
    return dict(le05=round(float((e <= .5).mean()), 4), le1=round(float((e <= 1).mean()), 4),
                le2=round(float((e <= 2).mean()), 4), mae=round(float(e.mean()), 4), n=int(len(e)))


r4 = lambda v: round(float(v), 4)


def run_ar(g, model, dec, rng):
    x_true = g['x'].values; t = g['type'].map(TYPES).values
    m = g['multi'].values.astype(float); b = g['beat'].values
    is_at = 1.0 if g['diff'].iloc[0] == 'AT' else 0.0
    cen = centers(); preds = []; seq = []
    for i in range(len(g)):
        seq.append(dict(x=x_true[i] if i == 0 else preds[-1], t=int(t[i]), m=float(m[i]), b=float(b[i]), is_at=is_at))
        if i == 0:
            preds.append(float(x_true[0])); continue
        f = feats_for(seq)
        with torch.no_grad():
            lg = model(torch.from_numpy(f[None, :]))[0]
            if dec == 'argmax':
                v = float(cen[lg.argmax().item()])
            else:
                p = torch.softmax(lg, 0).numpy()
                v = float(cen[rng.choice(C, p=p / p.sum())]) if dec == 'sample' else float((p * cen).sum())
        preds.append(v)
    return np.array(preds)


def dist_stats(x, b):
    new = np.r_[True, b[1:] != b[:-1]]; gid = np.cumsum(new) - 1; sz = np.bincount(gid)
    first = np.r_[True, new[1:]]; nxt_new = np.r_[new[1:], True]
    pair = (sz[gid] == 2) & first
    sym = float((np.abs(x[pair] + x[np.where(pair)[0] + 1]) <= 0.6).mean()) if pair.any() else float('nan')
    idx = np.where(new)[0][1:]            # 每组首 note（首组除外）：与上一个 note 不同时刻
    dx = np.abs(x[idx] - x[idx - 1])
    h = np.histogram(x, bins=np.arange(-8, 8.01, 1.0))[0]; h = h / h.sum()
    return dict(sd=r4(x.std()), mean_absx=r4(np.abs(x).mean()), frac_absx_le1=r4((np.abs(x) <= 1).mean()),
                frac_absx_ge5=r4((np.abs(x) >= 5).mean()), mean_absdx_distinct_time=r4(dx.mean()),
                median_absdx=r4(np.median(dx)), symmetric_pair_rate=r4(sym), hist16=h.round(4).tolist())


def repetition(charts, L):
    """窗口 = 以第 g 组结尾的连续 L 组，签名 = 每组 (类型多重集, 与前组的像素 dt, 与后组的像素 dt)。
    曲内：同一张谱里更早且不重叠的同签名窗口（取最近一次）；跨曲：训练谱里的同签名窗口（取其逐位中位模式）。"""
    retr = {}; seen_global = defaultdict(list)
    for key, ch in charts.items():
        b = ch['b']; t = ch['t']; starts, ends = ch['starts'], ch['ends']; ng = len(starts)
        gb = b[starts]; d = np.round((gb[1:] - gb[:-1]) * 96).astype(int)
        sigs = [(tuple(sorted(t[s:e].tolist())), -1 if i == 0 else int(d[i - 1]), -1 if i == ng - 1 else int(d[i]))
                for i, (s, e) in enumerate(zip(starts, ends))]
        seen_local = defaultdict(list)
        for p in range(L - 1, ng):
            sig = tuple(sigs[p - L + 1:p + 1])
            if ch['is_test']:
                loc = [q for q in seen_local.get(sig, []) if q <= p - L]
                if loc:
                    retr[(key, p)] = ('in', (key, loc[-1]))
                elif seen_global.get(sig):
                    retr[(key, p)] = ('x', seen_global[sig][-50:])
            else:
                seen_global[sig].append((key, p))
                seen_local[sig].append(p)
            if not ch['is_test']:
                continue
            seen_local[sig].append(p)
    return retr


def main():
    t0 = time.time()
    df, X, meta, te, test_songs = load_all()
    charts, aux, PRES, FUT = chart_struct(df, test_songs)
    assert len(PRES) == len(meta)
    _k = np.arange(0, len(meta), 499)
    assert np.allclose(np.array([charts[aux['key'][k]]['x'][aux['i'][k]] for k in _k]), meta['x'].values[_k]), "行对齐失败"
    xt = meta['x'].values; yb = np.array([to_bin(v) for v in xt]); cen = centers()
    print(f"data ready {time.time()-t0:.0f}s", flush=True)

    model = load_model()
    with torch.no_grad():
        logits = np.concatenate([model(torch.from_numpy(X[s:s + 65536])).numpy() for s in range(0, len(X), 65536)])
    P = np.exp(logits - logits.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    ce_all = -np.log(P[np.arange(len(yb)), yb] + 1e-12)
    pred_all = cen[logits.argmax(1)]
    out = {}

    # ---------------- D1 ----------------
    ytr = yb[~te]; p16 = np.bincount(ytr, minlength=C) / len(ytr)
    H = -(p16[p16 > 0] * np.log(p16[p16 > 0])).sum()
    ce_marg = -np.log(p16[yb[te]]).mean(); same = meta['same_time'].values
    out['D1'] = dict(train=met(pred_all[~te], xt[~te]), test=met(pred_all[te], xt[te]),
                     ce_train=r4(ce_all[~te].mean()), ce_test=r4(ce_all[te].mean()),
                     H_marginal_bits=r4(H / np.log(2)), test_CE_of_marginal_bits=r4(ce_marg / np.log(2)),
                     MI_model_bits=r4((ce_marg - ce_all[te].mean()) / np.log(2)),
                     MI_fraction_of_marginal_entropy=r4((ce_marg - ce_all[te].mean()) / H),
                     ce_test_groupfirst_bits=r4(ce_all[te & ~same].mean() / np.log(2)),
                     ce_test_sametime_bits=r4(ce_all[te & same].mean() / np.log(2)))

    # ---------------- D2 ----------------
    mte = meta[te].reset_index(drop=True); pte = pred_all[te]; xte = xt[te]; sm = mte['same_time'].values
    e1 = np.abs(pte - xte) <= 1
    per = pd.Series(e1).groupby(mte['song'].values).mean().values
    bs = np.random.RandomState(0).choice(per, size=(4000, len(per))).mean(1)
    gf = pd.Series(e1[~sm]).groupby(mte['song'].values[~sm]).mean().values
    out['D2'] = dict(n_songs=int(len(per)), mean=r4(per.mean()), sd=r4(per.std(ddof=1)),
                     se_of_mean=r4(per.std(ddof=1) / np.sqrt(len(per))), min=r4(per.min()),
                     p10=r4(np.percentile(per, 10)), median=r4(np.median(per)), p90=r4(np.percentile(per, 90)),
                     max=r4(per.max()), boot95=np.percentile(bs, [2.5, 97.5]).round(4).tolist(),
                     groupfirst_per_song=dict(mean=r4(gf.mean()), sd=r4(gf.std(ddof=1)), min=r4(gf.min()), max=r4(gf.max())))
    print("D1/D2", json.dumps(out['D1']), flush=True)

    # ---------------- D5 ----------------
    xprev = mte['x_prev'].values; typ = mte['type'].values
    mtr = meta[~te]; ytr_t = yb[~te]; ttr = mtr['type'].values
    gmode = cen[np.bincount(ytr_t, minlength=C).argmax()]
    tmode_of = {tt: cen[np.bincount(ytr_t[ttr == tt], minlength=C).argmax()] for tt in TYPES}
    tmode = np.array([tmode_of[tt] for tt in typ])
    xp2 = aux['xprev2'][te]; ok = ~np.isnan(xp2)
    B = {'zero': met(np.zeros(len(xte)), xte), 'global_mode': met(np.full(len(xte), gmode), xte),
         'per_type_mode': met(tmode, xte), 'copy_prev': met(xprev, xte), 'mirror_prev': met(-xprev, xte),
         'linear_extrap': met(np.clip(xprev[ok] + (xprev[ok] - xp2[ok]), -8, 7.5), xte[ok]),
         'copy_prev_if_sametime_else_type_mode': met(np.where(sm, xprev, tmode), xte)}
    # 采样器基线：从全局边际抽一个 x，与真值落进 ±1 的期望概率；MAE = E|X-X'|
    edges = np.arange(-8, 8.0001, 0.05); h, _ = np.histogram(xt[~te], edges); h = h / h.sum(); ctr = (edges[:-1] + edges[1:]) / 2
    b1 = np.array([h[np.abs(ctr - c) <= 1].sum() for c in ctr]); b05 = np.array([h[np.abs(ctr - c) <= .5].sum() for c in ctr])
    mae_s = float((h[:, None] * h[None, :] * np.abs(ctr[:, None] - ctr[None, :])).sum())
    pos = np.clip(np.searchsorted(edges, xte, 'right') - 1, 0, len(ctr) - 1)
    B['sampler_global_marginal'] = dict(le05=r4(b05[pos].mean()), le1=r4(b1[pos].mean()), mae=r4(mae_s))
    # 曲内 oracle（同一张谱自身的边际）：风格能解释多少
    ps_mode = np.empty(len(xte)); ps_samp = np.empty(len(xte)); ps_mae = np.empty(len(xte))
    for key in dict.fromkeys(aux['key'][te].tolist()):
        ch = charts[key]; xs = ch['x']; n = len(xs)
        rows = np.where(aux['key'][te] == key)[0]
        ii = aux['i'][te][rows]
        h16 = np.bincount([to_bin(v) for v in xs], minlength=C)
        ps_mode[rows] = cen[h16.argmax()]
        srt = np.sort(xs)
        ps_samp[rows] = (np.searchsorted(srt, xs[ii] + 1, 'right') - np.searchsorted(srt, xs[ii] - 1, 'left') - 1) / (n - 1)
        ps_mae[rows] = np.array([np.abs(srt - v).mean() for v in xs[ii]]) * n / (n - 1)
    B['oracle_song_mode'] = met(ps_mode, xte)
    B['oracle_sampler_song_marginal'] = dict(le1=r4(ps_samp.mean()), mae=r4(ps_mae.mean()))
    out['D5'] = B
    print("D5", json.dumps(B, ensure_ascii=False), flush=True)

    # ---------------- D7a / D8 ----------------
    Pt = P[te]; yt = yb[te]; ar = np.arange(len(yt))
    D = np.abs(cen[None, :] - xte[:, None]); band1 = D <= 1.0; band05 = D <= .5
    order = np.argsort(-Pt, axis=1)
    out['D7a'] = dict(expected_le1_sampling_from_model=r4((Pt * band1).sum(1).mean()),
                      expected_le05=r4((Pt * band05).sum(1).mean()),
                      groupfirst=dict(argmax_le1=r4(e1[~sm].mean()), sample_le1=r4((Pt * band1).sum(1)[~sm].mean()), n=int((~sm).sum())),
                      sametime=dict(argmax_le1=r4(e1[sm].mean()), sample_le1=r4((Pt * band1).sum(1)[sm].mean()), n=int(sm.sum())))
    out['D8'] = dict(topk_exact={k: r4((order[:, :k] == yt[:, None]).any(1).mean()) for k in (1, 2, 3, 5)},
                     topk_within1_all={k: r4(band1[ar[:, None], order[:, :k]].any(1).mean()) for k in (1, 2, 3, 5)},
                     topk_within1_groupfirst={k: r4(band1[ar[:, None], order[:, :k]].any(1)[~sm].mean()) for k in (1, 2, 3, 5)},
                     topk_within1_sametime={k: r4(band1[ar[:, None], order[:, :k]].any(1)[sm].mean()) for k in (1, 2, 3, 5)})

    # ---------------- D9 ----------------
    out['D9'] = {name: r4((np.abs(xt - np.round(xt * q) / q) <= 0.036).mean()) for name, q in
                 [('on_integer', 1), ('on_half', 2), ('on_quarter', 4), ('on_third', 3), ('on_sixth', 6)]}
    out['D9'].update(hist16_train=p16.round(4).tolist(), sd=r4(xt.std()), mean_absx=r4(np.abs(xt).mean()))
    print("D7a/D8/D9", json.dumps(out['D7a']), json.dumps(out['D8']), flush=True)

    # ---------------- D6 ----------------
    keys_te = aux['key'][te]; g_te = aux['gid'][te]; i_te = aux['i'][te]
    rows_of = defaultdict(list)
    for r in range(len(xte)):
        rows_of[(keys_te[r], g_te[r])].append(r)
    R = {}
    for L in (1, 2, 4, 8):
        retr = repetition(charts, L)
        for kind in ('in', 'x'):
            pr_d = []; pr_m = []; pr_s = []; tt = []; mod = []; dist_g = []; dist_n = []
            for r in range(len(xte)):
                hit = retr.get((keys_te[r], g_te[r]))
                if not hit or hit[0] != kind:
                    continue
                ch = charts[keys_te[r]]; s, e = ch['starts'][g_te[r]], ch['ends'][g_te[r]]
                truth = ch['x'][s:e]
                if kind == 'in':
                    q = hit[1][1]; pat = charts[hit[1][0]]['x'][ch['starts'][q]:ch['ends'][q]]
                    dist_g.append(g_te[r] - q); dist_n.append(i_te[r] - ch['starts'][q])
                else:
                    pats = np.array([charts[k2]['x'][charts[k2]['starts'][q2]:charts[k2]['ends'][q2]] for k2, q2 in hit[1]])
                    pat = np.median(pats, 0)
                j = i_te[r] - s
                pr_d.append(pat[j]); pr_m.append(-pat[j]); pr_s.append(pat[j] - pat.mean() + truth.mean())
                tt.append(xte[r]); mod.append(pte[r])
            pr_d, pr_m, pr_s, tt, mod = map(np.array, (pr_d, pr_m, pr_s, tt, mod))
            # 实用组合：直接/镜像二选一，按「整组离模型 argmax 最近」来选
            comb = mod.copy(); cov = np.zeros(len(xte), bool)
            if kind == 'in':
                for (key, g), (k2, q) in [(k, v[1]) for k, v in retr.items() if v[0] == 'in']:
                    rows = np.array(rows_of.get((key, g), []), dtype=int)
                    if not len(rows):
                        continue
                    ch = charts[key]; s, e = ch['starts'][g], ch['ends'][g]
                    pat = charts[k2]['x'][ch['starts'][q]:ch['ends'][q]]
                    cand = pat if np.abs(pat - pte[rows]).sum() <= np.abs(-pat - pte[rows]).sum() else -pat
                    comb[rows] = cand[i_te[rows] - s]; cov[rows] = True
                R[f'L{L}_{kind}_combined_with_model'] = dict(cov=r4(cov.mean()), le1=r4((np.abs(comb - xte) <= 1).mean()),
                                                             le05=r4((np.abs(comb - xte) <= .5).mean()), mae=r4(np.abs(comb - xte).mean()))
            R[f'L{L}_{kind}'] = dict(cov=r4(len(tt) / len(xte)), direct=met(pr_d, tt), mirror=met(pr_m, tt),
                                     shift_invariant=met(pr_s, tt), model_on_covered=met(mod, tt),
                                     model_le1_all=r4(e1.mean()),
                                     median_gap_groups=float(np.median(dist_g)) if dist_g else None,
                                     p10_gap_notes=float(np.percentile(dist_n, 10)) if dist_n else None,
                                     median_gap_notes=float(np.median(dist_n)) if dist_n else None)
        print(f"D6 L{L} done {time.time()-t0:.0f}s", json.dumps({k: v for k, v in R.items() if k.startswith(f'L{L}_')}, ensure_ascii=False), flush=True)
    # 对照：不看签名，直接抄同曲 16 组之前的模式
    for G in (4, 16, 32):
        pr = []; tt = []
        for r in range(len(xte)):
            g = g_te[r] - G
            if g < 0:
                continue
            ch = charts[keys_te[r]]
            if ch['gsz'][g] != ch['gsz'][g_te[r]]:
                continue
            pr.append(ch['x'][ch['starts'][g] + i_te[r] - ch['starts'][g_te[r]]]); tt.append(xte[r])
        R[f'null_copy_{G}_groups_earlier'] = dict(cov=r4(len(tt) / len(xte)), **met(np.array(pr), np.array(tt)))
    out['D6'] = R

    # ---------------- D7b ----------------
    rng = np.random.RandomState(1); res = defaultdict(list)
    gdf = {k: g.sort_values(['beat', 'x']).reset_index(drop=True) for k, g in df.groupby(['diff', 'file'], sort=False)}
    song_absx_t = []; song_absx_s = []
    for key, ch in charts.items():
        if not ch['is_test']:
            continue
        g = gdf[key]; song_absx_t.append(np.abs(ch['x'][1:]).mean()); acc = []
        for dec, reps in (('argmax', 1), ('soft', 1), ('sample', 3)):
            for _ in range(reps):
                pr = run_ar(g, model, dec, rng)
                res[dec].append((pr[1:], ch['x'][1:], ch['b'][1:]))
                if dec == 'sample':
                    acc.append(np.abs(pr[1:]).mean())
        song_absx_s.append(np.mean(acc))
    truth_x = np.concatenate([a for _, a, _ in res['argmax']]); truth_b = np.concatenate([b for _, _, b in res['argmax']])
    out['D7b'] = dict(truth_dist=dist_stats(truth_x, truth_b))
    for dec in ('argmax', 'soft', 'sample'):
        pr = np.concatenate([a for a, _, _ in res[dec]])
        out['D7b'][dec] = met(pr, truth_x); out['D7b'][dec]['dist'] = dist_stats(pr, truth_b)
        out['D7b'][dec]['TV_to_truth_hist16'] = r4(0.5 * np.abs(np.array(out['D7b'][dec]['dist']['hist16']) - np.array(out['D7b']['truth_dist']['hist16'])).sum())
    out['D7b']['pearson_song_mean_absx_truth_vs_sampled'] = r4(np.corrcoef(song_absx_t, song_absx_s)[0, 1])
    out['D7b']['n_test_songs_AR'] = len(song_absx_t)
    print("D7b", json.dumps(out['D7b'], ensure_ascii=False), flush=True)

    json.dump(out, open(f"{WORK}/zz_diag_results.json", 'w'), indent=1, ensure_ascii=False)
    print(f"done {time.time()-t0:.0f}s → zz_diag_results.json")


if __name__ == '__main__':
    main()
