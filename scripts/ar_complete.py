#!/usr/bin/env python
"""ar_complete: token 模型补全模式 —— 人排每拍最左一条 (组首), 模型补同押。

口径同 tmp/zc5_probe.py 的 A4 (旧产品: 同押 ±1 0.641 / top-3 0.903, 同一组 10 首测试曲):
  已知 note = 每拍按 (beat, x) 排序的第一条; 其余为待补的同押; 指标只算同押。
做法:
  已知 note: token 取「解析位置最接近人所给位置」的合法 token, 前文里用人的精确位置。
  未知 note: 取对数概率 top-K 候选; 每个候选向前模拟 <=H 步 (未知步取 argmax, 已知步取最近 token),
            得分 = 本条对数概率 + lam × 后续已知 note 的对数概率; 取最高。确定性, 不采样。
  曲风向量只用已知的组首算。校准表用默认表 (AR_CALIB 可覆盖)。
用法:
  python3 scripts/ar_complete.py [--songs 65] [--topk 6] [--look 3] [--lam 1.0] [--arms greedy,greedy_nc,look,look_nc]
输出 tmp/eval/ar_complete.json, 同名 .log。
"""
import os, sys, time, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(2)
import ar_core as ac, diff_core as dc, ar_core_cal as acc, feel_eval_lib as E
from feel_metrics import order, song_traits


def group_first(b):
    return np.r_[True, np.asarray(b)[1:] != np.asarray(b)[:-1]]


def complete_chart(model, ck, b, t, xt, K, style, calib, topk=1, look=0, lam=1.0, tf=False):
    """返回 (位置, 逐 note 的 top-3 候选位置)。K: 已知 note 掩码。topk<=1 且 look=0 即贪心。tf=True 为诊断用的 teacher forcing。"""
    b = np.asarray(b, float); t = np.asarray(t, int); xt = np.asarray(xt, float); n = len(b)
    z = acc.standardize(style, ck); bk = acc.style_bucket(z)
    RF = ac.rhythm_feats(b, t); refs = ac.rhythm_refs(b, t)
    out = np.zeros(n); pred = np.zeros(n); top3 = [None] * n
    ls = acc.LocalState(calib.cw) if calib is not None else None
    for s in range(0, n, ac.L):
        m_ = min(ac.L, n - s)
        CF = dc.ctx_feats(out, b, t); cond = dc.chunk_cond(out, b, t, RF, CF, s, z)
        ctx_x, ctx_ok = ac.ctx_from_cond(cond); ref_x, ref_ok = acc.refs_block(out, refs, s, m_)
        cond_t = torch.from_numpy(cond)[None].to(ac.DEV); toks = np.full(ac.L, -1, int); xs = np.zeros(ac.L)

        def logp(i):
            g = s + i
            y = torch.from_numpy(toks)[None].to(ac.DEV); valid = torch.from_numpy((toks >= 0).astype(np.float32))[None].to(ac.DEV)
            rx = torch.from_numpy(ref_x / 8.0)[None].float().to(ac.DEV); rk = torch.from_numpy(ref_ok.astype(np.float32))[None].to(ac.DEV)
            logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float().to(ac.DEV), valid, rx, rk)[0, i].cpu().numpy()
            logits[ac.CTX0: ac.CTX0 + ac.C][~ctx_ok] = -1e9
            if i < ac.N_LAG: logits[ac.LAG0 + i: ac.LAG0 + ac.N_LAG] = -1e9
            logits[ac.REF0: ac.REF0 + ac.N_REF * ac.N_OFF][np.repeat(~ref_ok[i], ac.N_OFF)] = -1e9
            p = np.exp(logits - logits.max())
            if calib is not None and (i >= 1 or ctx_ok[-1]):
                prev = xs[i - 1] if i >= 1 else ctx_x[-1]
                p = p * calib.mult(ls.index(), bk, acc.DRAG1 if (g >= 1 and t[g] == 1 and t[g - 1] == 1) else acc.DRAG0,
                                   acc.bin_of(np.abs(acc.token_positions(i, xs, ctx_x, ref_x) - prev)))
            p /= p.sum(); return np.log(p + 1e-12)

        def nearest(i, xq, lp):      # 解析位置最接近 xq 的合法 token (被 mask 的 token 对数概率 = -27.6, 用 -25 排除)
            pos = acc.token_positions(i, xs, ctx_x, ref_x); pos[lp < -25] = 1e9
            return int(np.argmin(np.abs(pos - xq)))

        def lookahead(i, c):         # 候选 c 之后的 H 步里, 已知 note 的对数概率之和 (状态不更新, 近似)
            toks[i] = c; xs[i] = ac.resolve(i, c, xs, ctx_x, ref_x); a = 0.0
            for j in range(i + 1, min(m_, i + 1 + look)):
                lpj = logp(j); tj = nearest(j, xt[s + j], lpj) if K[s + j] else int(np.argmax(lpj))
                if K[s + j]: a += lpj[tj]
                toks[j] = tj; xs[j] = ac.resolve(j, tj, xs, ctx_x, ref_x)
            return a

        with torch.no_grad():
            for i in range(m_):
                g = s + i; lp = logp(i)
                if K[g]:
                    tok = nearest(i, xt[g], lp); xs[i] = xt[g]; toks[i] = tok; top3[g] = [xt[g]]
                else:
                    if topk <= 1 and look == 0:
                        order = [int(np.argmax(lp))]
                    else:
                        cand = np.argsort(-lp)[:topk]
                        sc = [lp[c] + (lam * lookahead(i, c) if look > 0 else 0.0) for c in cand]
                        order = [int(cand[j]) for j in np.argsort(-np.asarray(sc))] + [int(c) for c in np.argsort(-lp)[topk:topk + 8]]
                    pred_i = ac.resolve(i, order[0], xs, ctx_x, ref_x)
                    pos = []
                    for c in order:
                        q = ac.resolve(i, c, xs, ctx_x, ref_x)
                        if all(abs(q - w) > 1.0 for w in pos): pos.append(q)      # 三个候选各覆盖 ±1, 彼此至少隔 1 格
                        if len(pos) >= 3: break
                    top3[g] = pos
                    if tf:            # 诊断用 (完整 teacher forcing): 记下预测, 前文 (含块间上下文) 全部放真实位置
                        toks[i] = nearest(i, xt[g], lp); xs[i] = xt[g]; pred[g] = pred_i
                    else:
                        toks[i] = order[0]; xs[i] = pred_i
                if ls is not None and g >= 1: ls.push(out[g - 1], xs[i], bool(abs(b[g] - b[g - 1]) <= 1e-9))
        out[s:s + m_] = xt[s:s + m_] if tf else xs[:m_]
    return (pred, top3) if tf else (out, top3)


def metrics(out, top3, c, K):
    xt = c['x']; m = ~K; e = np.abs(out - xt); idx = np.where(m)[0]
    t3 = np.array([any(abs(p - xt[g]) <= 1 for p in top3[g]) for g in idx]) if len(idx) else np.array([0.0])
    return dict(n=len(xt), nm=int(m.sum()), all1=float((e <= 1).sum()), mate1=float((e[m] <= 1).sum()), mae=float(e[m].sum()), t3=float(t3.sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--songs', type=int, default=65); ap.add_argument('--topk', type=int, default=6)
    ap.add_argument('--look', type=int, default=3); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--arms', default='greedy,greedy_nc,look,look_nc'); a = ap.parse_args()
    t0 = time.time()
    R, bands, charts = E.real_ref(); tr, te = dc.split_songs([c['file'] for c in charts])
    test_in = [c for c in charts if c['file'] in te and c['diff'] == 'IN']
    sets = {'旧口径10首': sorted([c for c in test_in if 100 <= len(c['x']) <= 700], key=lambda c: len(c['x']))[:10],
            f'测试集全部{a.songs}首': [c for c in test_in if len(c['x']) >= 300][:a.songs]}
    m, ck = acc.load(); calib = acc.load_calib()
    ARM = {'greedy': (1, 0, True), 'greedy_nc': (1, 0, False), 'look': (a.topk, a.look, True), 'look_nc': (a.topk, a.look, False)}
    res = {}
    for sname, cs in sets.items():
        first = [group_first(c['b']) for c in cs]
        # 参照: 同押直接照抄组首位置 / 镜像组首
        for name, fn in [('同押=组首位置', lambda c, K, g: c['x'][np.where(K)[0][np.searchsorted(np.where(K)[0], g, side='right') - 1]]),
                         ('同押=组首镜像', lambda c, K, g: -c['x'][np.where(K)[0][np.searchsorted(np.where(K)[0], g, side='right') - 1]])]:
            hit = n = 0
            for c, K in zip(cs, first):
                for g in np.where(~K)[0]: hit += abs(fn(c, K, g) - c['x'][g]) <= 1; n += 1
            res.setdefault(sname, {})[name] = dict(mate1=hit / max(n, 1), nm=n)
        for an in a.arms.split(','):
            topk, look, use_cal = ARM[an]; tot = dict(n=0, nm=0, all1=0, mate1=0, mae=0, t3=0)
            for c, K in zip(cs, first):
                st = song_traits(c['x'][K], c['b'][K], c['t'][K])
                out, top3 = complete_chart(m, ck, c['b'], c['t'], c['x'], K, st, calib if use_cal else None, topk, look, a.lam)
                r = metrics(out, top3, c, K)
                for k in tot: tot[k] += r[k]
            res[sname][an] = dict(mate1=tot['mate1'] / max(tot['nm'], 1), t3=tot['t3'] / max(tot['nm'], 1), all1=tot['all1'] / max(tot['n'], 1), mae=tot['mae'] / max(tot['nm'], 1), nm=tot['nm'], n=tot['n'])
            print(f"[{sname}] {an:10s} 同押 ±1 {tot['mate1']/max(tot['nm'],1):.3f}  top-3 {tot['t3']/max(tot['nm'],1):.3f}  全 note ±1 {tot['all1']/max(tot['n'],1):.3f}  MAE {tot['mae']/max(tot['nm'],1):.2f}  (同押 {tot['nm']} 条)  用时 {time.time()-t0:.0f}s", flush=True)
    for sname in sets:
        print(f"\n[{sname}] 参照: " + " | ".join(f"{k} 同押±1 {v['mate1']:.3f}" for k, v in res[sname].items() if v.get('nm') and len(v) <= 2))
    print("旧产品 (同口径, 贪心 argmax, 16 桶 MLP): 同押 ±1 0.641 / top-3 0.903; 验收: ±1 >= 0.70 且 top-3 >= 0.93, ±1 < 0.65 停")
    json.dump(res, open(os.path.join(E.W, 'tmp', 'eval', 'ar_complete.json'), 'w'), indent=1, ensure_ascii=False)
    print(f"saved tmp/eval/ar_complete.json  用时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
