#!/usr/bin/env python
"""rule_eval: 两条解码规则有没有被训进模型 —— 对任意检查点 (v5b / v7 / v7h) 用同一把尺子量。
(1) teacher forcing 下模型落在两条禁带里的概率质量 (测试曲的块, 没见过): 同拍重叠禁带 / 近距 Tap-Hold 禁带 (230ms, 0.15–1 格)
(2) 自由生成 45 首测试曲: 屏蔽全关 → 违规率 (同拍重叠对/千note, 错开 0.15–1 格的近距相邻 Tap/Hold 对/千note), 新门, 非随机;
    屏蔽全开 → 同上 (对照)。真谱参照一并打印。
「学会了」的标准: 屏蔽全关时, 同拍重叠 ≈ 真谱 (0.02/千note), 近距错开对 ≤ 真谱 (约 2/千note), 且门不低于开屏蔽时。
用法: python3 scripts/rule_eval.py models/ar_v5b.pt models/ar_v7.pt [models/ar_v7h.pt]
      每个检查点可跟自己的校准表, 写成 权重:校准表 (如 models/ar_v5b_768x3.pt:models/v5bs_768x3_bundle.npz); 不写表则用 AR_CALIB / 生产默认表。
      换了权重必须配它自己估的表, 否则是用别的模型的生成分布当尺子。
"""
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(2)
import ar_core as ac, ar_core_cal as acc, diff_core as dc, feel_eval_lib as E
TAP, HLD = 0, 2


def near_offset_pairs(x, b, t, msb, T_ms=230.0):
    """相邻两条都是 Tap/Hold, 0 < 时间差 < T_ms, |dx| 在 0.15–1.0 格 —— 「不上不下」的对数"""
    k = 0
    for i in range(len(x) - 1):
        d = (b[i + 1] - b[i]) * msb
        if 1e-6 < d < T_ms and t[i] in (TAP, HLD) and t[i + 1] in (TAP, HLD) and 0.15 <= abs(x[i + 1] - x[i]) < 1.0: k += 1
    return k


def main():
    R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); tr, te = dc.split_songs([c['file'] for c in charts])
    bench_files = set(c['file'] for c in E.bench_set(charts)); am = pd.read_csv(os.path.join(E.W, 'tmp', 'audio_map_final.csv')).set_index('file')
    cs = [c for c in charts if c['file'] in te and c['file'] not in bench_files and c['diff'] == 'IN' and len(c['x']) >= 300 and c['file'] in am.index]
    Dte = ac.build_chunks(('test',), False, cache=os.path.join(E.W, 'tmp', 'ar_chunks_v7_test.npz'))
    styles = acc.load(os.path.join(E.W, 'models', 'ar_v3.pt'))[1]['style_table']
    print(f"测试块 {len(Dte[0])} (没见过); 自由生成 {len(cs)} 首测试曲")
    real = dict(ovl=np.median([M(c['x'], c['b'], c['t'], pooled)['ovl'] for c in cs]) if False else None)
    # 真谱参照
    ro = []; rn = []; rg = []
    for c in cs:
        msb = 60000.0 / am['bpm'][c['file']]; mm = E.metrics_of(c['x'], c['b'], c['t'], pooled)
        ro.append(mm['ovl']); rn.append(near_offset_pairs(c['x'], c['b'], c['t'], msb) / len(c['x']) * 1000); rg.append(E.judge(mm, bands)['gates']['new_pass'])
    print(f"真谱参照 (逐曲中位): 同拍重叠 {np.median(ro):.3f} 对/千note | 近距错开 Tap/Hold 对 {np.median(rn):.2f} 对/千note | 新门 {np.mean(rg):.3f}")
    for spec in sys.argv[1:]:
        path, cal = (spec.split(':', 1) + [None])[:2] if ':' in spec else (spec, None)   # 「权重:校准表」; 不写表则用 AR_CALIB / 生产默认表
        m, ck = acc.load(path); calib = acc.load_calib(cal)
        fm = ac.forbidden_mass(m, Dte, n=4000)
        print(f"\n== {os.path.basename(path)} (pen={ck.get('pen_mode', '无')}, step {ck.get('step')}) | 校准表 {os.path.basename(calib.name) if calib is not None else '无表'}")
        print(f"  (1) 禁带里的概率质量 (TF, 测试块): 同拍重叠 平均 {fm['p1']:.3f} (质量>0.5 的步占 {fm['big1']:.3f}; 有禁带的步占全部 {fm['share1']:.3f})"
              f" | 近距 Tap/Hold 平均 {fm['p2']:.3f} (质量>0.5 的步占 {fm['big2']:.3f}; 有禁带的步占 {fm['share2']:.3f})")
        print(f"  验证 CE (训练时记录) {ck.get('val', {}).get('ce', float('nan')):.3f} (v5b 3.384) | 惩罚系数 同拍 {ck.get('lambda_sb', ck.get('pen_lambda', '无'))} / 近距 {ck.get('lambda_nt', ck.get('pen_lambda', '无'))}")
        for label, kw in (('屏蔽全关', dict(same_beat_mask=False, tap_sep_ms=0.0)), ('只关同拍屏蔽', dict(same_beat_mask=False)), ('屏蔽全开', dict())):
            ov = []; nr = []; gates = []; soft = []; dx = []
            for n, c in enumerate(cs):
                msb = 60000.0 / am['bpm'][c['file']]; o = np.lexsort((c['t'], c['b'])); bt = c['b'][o]; tt = c['t'][o]
                st = styles[np.random.RandomState(n).randint(len(styles))][2]
                x = acc.sample_chart_cal(m, ck, bt, tt, st, 1000 * n, calib, ms_per_beat=msb, **kw)
                mm = E.metrics_of(x, bt, tt, pooled); j = E.judge(mm, bands)
                ov.append(mm['ovl']); nr.append(near_offset_pairs(x, bt, tt, msb) / len(x) * 1000); gates.append(j['gates']['new_pass']); dx.append(mm['dxmed'])
                soft.append(j['gates']['near_soft'] and j['gates']['lag2_soft'])
            fail = [i for i, g_ in enumerate(gates) if not g_]   # 逐曲 new_pass 没过的 (最多列 5 首曲名, 再多只给数)
            print(f"  (2) {label}: 同拍重叠 {np.median(ov):.3f} 对/千note | 近距错开 Tap/Hold 对 {np.median(nr):.2f} 对/千note | 新门 {np.mean(gates):.3f} | 非随机 {np.mean(soft):.3f} | dxmed {np.median(dx):.2f}"
                  + f" | 挂曲 {len(fail)}/{len(gates)}" + (f" {[os.path.basename(cs[i]['file']) for i in fail]}" if 0 < len(fail) <= 5 else ''))
    print("\n怎么读: 「屏蔽全关」那行接近真谱 = 规则训进去了, 可以不开屏蔽; v7h (硬屏蔽对照) 预期与 v5b 差不多。")


if __name__ == '__main__':
    main()
