#!/usr/bin/env python
"""drag_style_eval: 生成器的 drag 黏度能不能跟着歌走。

做法: 对每首测试曲 (IN, >= 300 note), 用它真谱自己的曲风向量生成一版, 比较生成谱与真谱的 drag 步长中位 / drag 同列率。
      v5b 的曲风是 6 维, 没有 drag 两维, 作基线 (预期不跟着走); v6 起曲风 8 维, 预期能跟着走。
用法: python3 scripts/drag_style_eval.py models/ar_v5b.pt models/ar_v6.pt:models/v6s_bundle.npz [--songs 65]
      每个检查点可跟自己的校准表 (权重:校准表); 不写则用 AR_CALIB / 生产默认表。未校准与校准各算一遍。
输出: 相关 (生成 vs 真谱, Pearson / Spearman)、跨曲标准差之比 (生成 / 真谱)、中位、自有曲风下的新门通过率。
"""
import os, sys, argparse, numpy as np
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(2)
import ar_core_cal as acc, diff_core as dc, feel_eval_lib as E
from feel_metrics import drag_cols


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ckpts', nargs='+'); ap.add_argument('--songs', type=int, default=65)
    ap.add_argument('--calib', default=None, help='校准表路径 (不给则用 AR_CALIB / 生产默认表)'); a = ap.parse_args()
    R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); tr, te = dc.split_songs([c['file'] for c in charts])
    cs = [c for c in charts if c['file'] in te and c['diff'] == 'IN' and len(c['x']) >= 300][:a.songs]
    real = np.array([[drag_cols(c['x'], c['b'], c['t'])['dstep'], drag_cols(c['x'], c['b'], c['t'])['dsame']] for c in cs], float)
    ok = np.isfinite(real).all(1)
    print(f"测试曲 {len(cs)} 首 (其中 {int(ok.sum())} 首真谱有连续 drag); 真谱 drag 步长 p10–p90 " +
          f"{np.nanpercentile(real[ok, 0], 10):.2f}–{np.nanpercentile(real[ok, 0], 90):.2f}, 同列率 {np.nanpercentile(real[ok, 1], 10):.2f}–{np.nanpercentile(real[ok, 1], 90):.2f}")
    for spec in a.ckpts:          # 每个检查点可跟自己的校准表: "权重:校准表"; 不写则用 AR_CALIB / 生产默认表
        path, cal = (spec.split(':', 1) + [None])[:2] if ':' in spec else (spec, a.calib)
        m, ck = acc.load(path); calib = acc.load_calib(cal)
        for tag, cal in (('未校准', None), (f'校准 {os.path.basename(calib.name)}' if calib is not None else '校准 (无表)', calib)):
            gen = np.full((len(cs), 2), np.nan); gate = []
            for n, c in enumerate(cs):
                st = acc.own_style(c['x'], c['b'], c['t'], ck)
                x = acc.sample_chart_cal(m, ck, c['b'], c['t'], st, 3000 + n, cal)
                d = drag_cols(x, c['b'], c['t']); gen[n] = [d['dstep'], d['dsame']]
                mm = E.metrics_of(x, c['b'], c['t'], pooled); gate.append(bool(E.judge(mm, bands)['gates'].get('new_pass', False)))
            sel = ok & np.isfinite(gen).all(1)
            print(f"\n== {os.path.basename(path)} (曲风 {ck.get('n_style', 6)} 维) | {tag} | 可比 {int(sel.sum())} 首")
            if sel.sum() < 8 or np.nanstd(real[sel, 0]) < 1e-6: print("   可比的曲子太少 (需要 >= 8 首且真谱 drag 有差异), 相关与标准差之比不算"); continue
            pr = [pearsonr(real[sel, j], gen[sel, j])[0] for j in (0, 1)]; sr = [spearmanr(real[sel, j], gen[sel, j])[0] for j in (0, 1)]
            ratio = [np.nanstd(gen[sel, j]) / np.nanstd(real[sel, j]) for j in (0, 1)]
            print(f"   drag 步长: 生成 vs 真谱 相关 Pearson {pr[0]:+.2f} / Spearman {sr[0]:+.2f}; 跨曲标准差之比 {ratio[0]:.2f}; 中位 生成 {np.nanmedian(gen[sel, 0]):.2f} 真谱 {np.nanmedian(real[sel, 0]):.2f}")
            print(f"   drag 同列率: 相关 Pearson {pr[1]:+.2f} / Spearman {sr[1]:+.2f}; 跨曲标准差之比 {ratio[1]:.2f}; 中位 生成 {np.nanmedian(gen[sel, 1]):.2f} 真谱 {np.nanmedian(real[sel, 1]):.2f}")
            print(f"   自有曲风下新门通过 {np.mean(gate):.2f}")
    print("\n验收 (v6, 校准后): drag 两项的 Spearman 相关 >= 0.5, 跨曲标准差之比 >= 0.7, 新门 >= 0.95; 三项都要比 v5b 明显好。")


if __name__ == '__main__':
    main()
