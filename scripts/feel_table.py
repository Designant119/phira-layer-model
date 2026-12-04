#!/usr/bin/env python
"""feel_table: 打印 bench 20 首上的同口径对比表。读 tmp/eval/base_summary.json 与 tmp/eval/<tag>_summary.json。
用法: python3 scripts/feel_table.py diff ar1 ar
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feel_eval_lib as E

W = E.W
tags = sys.argv[1:] or ['ar']
R, bands, charts = E.real_ref(); bench = E.bench_set(charts)


def fmt(v, nd=3):
    if v is None: return "  nan "
    v = float(v); return "  nan " if np.isnan(v) else f"{v:.{nd}f}"


rr = []
for c in bench:
    r = R[(R['file'] == c['file']) & (R['diff'] == 'IN')].iloc[0].to_dict(); rr.append(dict(name=c['file'], m=r, j=E.judge(r, bands)))
real = E.summarize(rr, R)
base = json.load(open(f"{W}/tmp/eval/base_summary.json")); S = {t: json.load(open(f"{W}/tmp/eval/{t}_summary.json")) for t in tags}
sets = [("真谱(这20首)", real), ("现有-规则", base['rules']), ("现有-全关", base['none'])]
for t in tags: sets += [(t, S[t][t]), (t + "·自有曲风", S[t][t + 'own'])]

print(f"bench = 测试曲 (seed42 前 20%) IN 谱 >=300 note 的前 {len(bench)} 首; 瓷岁不在其中")
print("\n== 门槛通过率 (逐曲比例) ==")
print(f"{'集合':16s} 四门   drag   lag2  近重复 精确复用 性状越界 离群>=3")
for nm, s in sets:
    print(f"{nm:16s} {s['pass4']:.3f}  {s['gate']['dragstep']:.3f}  {s['gate']['lag2']:.3f} {s['gate']['near']:.3f}  {s['gate']['ex']:.3f}   {s['hard_any']:.3f}    {s['soft3']:.3f}")
print("\n== 顺序门指标 (逐曲中位) | 真谱全库 p10–p90: drag 0.41–1.91  lag2 0.072–0.24  近重复 0.20–0.49  精确复用 0.065–0.38  复用8 0.34–0.65 ==")
print(f"{'集合':16s} {'drag步长':>8s} {'lag2':>7s} {'近重复':>7s} {'精确复用':>8s} {'复用8':>7s}")
for nm, s in sets: print(f"{nm:16s} {fmt(s['med']['dragstep'],2):>8s} {fmt(s['med']['lag2']):>7s} {fmt(s['med']['near']):>7s} {fmt(s['med']['ex']):>8s} {fmt(s['med']['reuse8']):>7s}")
print("\n== 性状 (逐曲中位) | 真谱全库 min–max: |dx| 1.56–6.13  lag1 0.005–0.32  mean|x| 1.88–3.84  紧双押 0–1  快跳 0–0.94 ==")
print(f"{'集合':16s} {'|dx|中位':>8s} {'lag1':>7s} {'mean|x|':>8s} {'紧双押':>7s} {'快跳':>7s}")
for nm, s in sets: print(f"{nm:16s} {fmt(s['med']['dxmed'],2):>8s} {fmt(s['med']['lag1']):>7s} {fmt(s['med']['meanabs'],2):>8s} {fmt(s['med']['tight']):>7s} {fmt(s['med']['fast3']):>7s}")
print("\n== 跨曲多样性: 生成 20 首 vs 真谱 387 首 的 KS (门槛 0.20) / 标准差之比 (1 = 一样散) ==")
for nm, s in sets[1:]:
    print(f"{nm:16s} " + "  ".join(f"{k[:5]} {s['ks'][k]:.2f}/{s['std_ratio'][k]:.2f}" for k in E.KS_TRAITS))
for t in tags:
    s = S[t]
    print(f"\n== 曲风可控性 ({t}): 条件曲风 → 生成谱实际性状 的相关系数 / 平均绝对误差 ==")
    for k in (t, t + 'own'):
        if k in s: print(f"{k:16s} " + "  ".join(f"{n[:5]} {s[k]['ctrl_corr'][n]:+.2f}/{s[k]['ctrl_mae'][n]:.2f}" for n in E.STYLE_TRAITS))
    if s[t].get('seed_std'):
        print("同曲风换种子 性状标准差: " + "  ".join(f"{n[:5]} {s[t]['seed_std'][n]:.3f}" for n in E.STYLE_TRAITS))
        print("同节奏换曲风 性状标准差: " + "  ".join(f"{n[:5]} {s['style_switch_std'][n]:.3f}" for n in E.STYLE_TRAITS))
        print("真谱曲间标准差:          " + "  ".join(f"{n[:5]} {np.nanstd(R[n].values):.3f}" for n in E.STYLE_TRAITS))
    if not np.isnan(s[t]['diversity']['div']):
        print(f"多样性 (前5首×6种子): 排法不同窗口占比 {s[t]['diversity']['div']:.2f}  两两排法距离 {s[t]['diversity']['dist']:.2f} 格 | 现有-规则 {base['rules']['diversity']:.2f} | 现有-全关 {base['none']['diversity']:.2f}")
for nm, s in sets[3:]:
    if s['hard_list']: print(f"\n{nm} 性状越界明细 (前 10): " + "; ".join(f"{n.split(':')[0]}:{h}" for n, h in s['hard_list'][:10]))
json.dump(dict(real=real, base=base, models=S), open(f"{W}/tmp/eval/final_table.json", "w"), indent=1, default=float)
