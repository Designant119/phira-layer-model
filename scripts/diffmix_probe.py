#!/usr/bin/env python
"""diffmix_probe: 校准表「真谱侧」混进 AT 的影响有多大。

生产表 models/v5bs_bundle.npz 是 state+bucket 配置, 由 seg_style.py sweep 估出来的。
sweep 里两边不同源:
  - 真谱侧 real_side(charts_tr) 用的是训练曲的**全部谱面** (IN 329 首 + AT 58 首, AT 占约 19% 音符)
  - 模型侧 Hm 用的是 bench_set, 只取 **IN** 谱
两边难度不一致, 比值的分子里混了 AT 的分布。

本脚本量化这一项:
  1. 用同一份 Hm (v5b 未校准生成, 20 首 × 2 种子) 分别配 Hr_all 与 Hr_in, 估两张 state+bucket 表
  2. 两轮估表 (第二轮模型侧共用 R_all 的生成), 尽量貼近生产流程
  3. 比较两张表, 并算出各自对「平均位移」的推力

输出 tmp/diffmix_probe.log
"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(2)
import ar_core as ac, ar_core_cal as acc, diff_core as dc, feel_eval_lib as E, feel_metrics as M
import seg_style as ss

W = ac.dc.W
CKPT = os.path.join(W, 'models', 'ar_v5b.pt')
CENTERS = (np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 16.001])[:-1] + np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 16.001])[1:]) / 2


def main():
    t0 = time.time()
    m, ck = acc.load(CKPT); mu, sd = np.asarray(ck['mu']), np.asarray(ck['sd']); styles = ck['style_table']
    fill = tuple(ck.get('fill', (np.nan, np.nan)))
    R_, bands, charts = E.real_ref(); pooled = E.pooled_train(charts)
    bench = E.bench_set(charts)[:20]
    rng0 = np.random.RandomState(0); pick = [styles[rng0.randint(len(styles))][2] for _ in bench]
    print(f"bench {len(bench)} 首 (全 IN); 用时 {time.time()-t0:.0f}s", flush=True)

    tr, te = dc.split_songs([c['file'] for c in charts])
    charts_tr = [c for c in charts if c['file'] in tr]
    n_in = sum(1 for c in charts_tr if c['diff'] == 'IN'); n_at = sum(1 for c in charts_tr if c['diff'] == 'AT')
    n_note_in = sum(len(c['x']) for c in charts_tr if c['diff'] == 'IN')
    n_note_at = sum(len(c['x']) for c in charts_tr if c['diff'] == 'AT')
    print(f"训练曲谱面: IN {n_in} 首 {n_note_in} note | AT {n_at} 首 {n_note_at} note | AT 音符占比 {100*n_note_at/(n_note_in+n_note_at):.1f}%", flush=True)

    def gen(k, seed, calib):
        c = bench[k]
        x, fam = acc.sample_chart_cal(m, ck, c['b'], c['t'], pick[k], seed, calib, return_fam=True)
        bk = np.full(len(x), acc.style_bucket(acc.standardize(pick[k], ck)))
        return x, fam, c, bk

    def model_hist(items, Href):
        H = np.zeros_like(Href)
        for x, fam, c, bk in items:
            t_, b_ = c['t'], c['b']
            ss.accumulate(H, fam, np.abs(np.diff(x)), (t_[1:] == 1) & (t_[:-1] == 1) & (np.diff(b_) > 1e-9),
                          acc.state_series(x, b_, cw), bk)
        return H

    t1 = time.time()
    items0 = [gen(k, 1000 * k + s, None) for k in range(len(bench)) for s in range(2)]
    print(f"未校准生成完毕 {time.time()-t1:.0f}s", flush=True)

    t1 = time.time()
    Hr_all, cw = ss.real_side(charts_tr, mu, sd, 4, False, fill)
    Hr_in, _ = ss.real_side([c for c in charts_tr if c['diff'] == 'IN'], mu, sd, 4, False, fill)
    print(f"真谱直方图: all / IN-only 完毕 {time.time()-t1:.0f}s; 状态切点 {cw[0]:.2f}/{cw[1]:.2f}", flush=True)

    Hm0 = model_hist(items0, Hr_all)
    R1_all = np.clip(ss.fit_ratio(Hr_all, Hm0, True, True), 0.25, 4.0)
    R1_in = np.clip(ss.fit_ratio(Hr_in, Hm0, True, True), 0.25, 4.0)

    # 第二轮: 模型侧共用 R1_all 的生成 (两张表只差真谱侧, 这样比最干净)
    t1 = time.time()
    cal1 = acc.Calib(R1_all, cw, drag_bit=False)
    items1 = [gen(k, 2000 * k + s, cal1) for k in range(len(bench)) for s in range(2)]
    Hm1 = model_hist(items1, Hr_all)
    R2_all = np.clip(R1_all * ss.fit_ratio(Hr_all, Hm1, True, True), 0.25, 4.0)
    R2_in = np.clip(R1_in * ss.fit_ratio(Hr_in, Hm1, True, True), 0.25, 4.0)
    print(f"第二轮估表完毕 {time.time()-t1:.0f}s", flush=True)

    prod = np.load(os.path.join(W, 'models', 'v5bs_bundle.npz'))['table']
    d = np.abs(np.log(R2_all) - np.log(prod))
    print(f"\n== 复现核对: 本脚本 R2_all 与生产表 log 比值 平均差 {d.mean():.4f}, 95 分位 {np.percentile(d,95):.4f} (应接近 0; 差在采样噪声与共用第二轮生成)")

    dd = np.abs(np.log(R2_in) - np.log(R2_all))
    print(f"== 两张表差异: 平均 |log 比| {dd.mean():.4f}, 95 分位 {np.percentile(dd,95):.4f}, 最大 {dd.max():.3f}; 改动超 10% 的格子占 {100*(dd>np.log(1.1)).mean():.1f}%")

    def mean_dx(R):
        """把 Hm1 的分布按比值表重加权后, 平均 |dx| (格)"""
        H = Hm1.astype(float).copy()
        H[..., 0] += 0  # noqa
        P = H / np.maximum(H.sum(-1, keepdims=True), 1.0)
        num_0 = (P * CENTERS).sum(-1).sum(); w = H.sum(-1).sum()
        Q = P * R; Q = Q / np.maximum(Q.sum(-1, keepdims=True), 1e-12)
        num_1 = (Q * CENTERS).sum(-1).sum()
        return num_0 / max(w, 1e-9), num_1 / max(w, 1e-9)

    a0, a1 = mean_dx(R2_all); b0, b1 = mean_dx(R2_in)
    print(f"== 平均 |dx| 推力 (按模型分布重加权): 未校准 {a0:.3f} 格 → 生产表 {a1:.3f} 格 → 纯 IN 表 {b1:.3f} 格")
    print(f"   也就是说, 真谱侧混进 AT 之后, 校准把位移整体推向 {'更大' if a1>b1 else '更小'} 约 {abs(a1-b1):.3f} 格")

    # 分家族看差异集中在哪
    fams = ['CTX', 'LAG', 'REF', 'REL', 'NEW']
    for f in range(5):
        share = Hm1[:, :, f].sum() / Hm1.sum()
        print(f"   家族 {fams[f]}: token 占 {100*share:.1f}%, 两表平均 |log 比| {dd[:, :, f].mean():.4f}")

    print(f"\n总用时 {time.time()-t0:.0f}s")
    np.savez(os.path.join(W, 'tmp', 'diffmix_probe.npz'), R_all=R2_all, R_in=R2_in, Hr_all=Hr_all, Hr_in=Hr_in, Hm1=Hm1, cw=np.array(cw))


if __name__ == '__main__':
    main()