#!/usr/bin/env python
"""diff_bench: 扩散生成器在 bench 20 首测试曲节奏上的同口径评估（只用节奏, 不用测试曲的任何位置）。
A diff     随机曲风: 每首从训练曲风表抽一个曲风向量 → 主表
B diffown  自有曲风: 用该曲真谱算出的曲风向量 → 可控性参照
C 多样性:   前 5 首、同一曲风、6 个种子
输出 tmp/eval/{diff,diffown}/*.csv, tmp/eval/diff_summary.json, tmp/eval/fig_*.png
用法: python3 scripts/diff_bench.py [--model tmp/diff_model.pt] [--steps 50]
"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diff_core as dc, feel_eval_lib as E
from feel_metrics import TNAMES, song_traits

W = E.W; t0 = time.time()
ap = argparse.ArgumentParser(); ap.add_argument('--model', default=None); ap.add_argument('--steps', type=int, default=50)
ap.add_argument('--tag', default='diff'); ap.add_argument('--limit', type=int, default=20); a = ap.parse_args()
torch_threads = 2
import torch; torch.set_num_threads(torch_threads)
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts)[:a.limit]
model, ck = dc.load_model(a.model or os.path.join(W, 'tmp', 'diff_model.pt')); abar = ck['abar']; mu, sd = ck['mu'], ck['sd']; styles = ck['style_table']
rng = np.random.RandomState(0); pick = [styles[rng.randint(len(styles))] for _ in bench]
print(f"bench {len(bench)} 首, 模型 step {ck['step']}, 训练曲风表 {len(styles)} 条, 用时 {time.time()-t0:.0f}s", flush=True)
res = {}


def run_set(name, style_list):
    os.makedirs(f"{W}/tmp/eval/{name}", exist_ok=True); rows = []
    for k, c in enumerate(bench):
        for seed in range(6):
            if seed > 0 and k >= 5: break
            x = dc.sample_chart(model, abar, c['b'], c['t'], (np.asarray(style_list[k]) - mu) / sd, np.random.RandomState(1000 * k + seed), steps=a.steps)
            pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], x=x)).to_csv(f"{W}/tmp/eval/{name}/{k}_s{seed}.csv", index=False)
        x, b, t = E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s0.csv", c); m = E.metrics_of(x, b, t, pooled)
        rows.append(dict(name=f"{k}:{c['file'][:18]}", m=m, j=E.judge(m, bands)))
    S = E.summarize(rows, R)
    C = np.array(style_list); G = np.array([[r['m'][s] for s in E.STYLE_TRAITS] for r in rows])
    S['ctrl_corr'] = {s: float(np.corrcoef(C[:, i], G[:, i])[0, 1]) for i, s in enumerate(E.STYLE_TRAITS)}
    S['ctrl_mae'] = {s: float(np.mean(np.abs(C[:, i] - G[:, i]))) for i, s in enumerate(E.STYLE_TRAITS)}
    dv = [E.diversity([E.order(*E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s{s}.csv", c))[0] for s in range(6)], c['b'], c['t']) for k, c in enumerate(bench[:5])]
    S['diversity'] = dict(div=float(np.mean([d['div'] for d in dv])), dist=float(np.mean([d['dist'] for d in dv])))
    seedstd = []
    for k, c in enumerate(bench[:5]):
        ms = [E.metrics_of(*E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s{s}.csv", c), pooled) for s in range(6)]
        seedstd.append([np.std([m[s] for m in ms]) for s in E.STYLE_TRAITS])
    S['seed_std'] = dict(zip(E.STYLE_TRAITS, np.mean(seedstd, axis=0).tolist()))
    res[name] = S
    print(f"[{name}] 四门 {S['pass4']:.3f} 性状越界 {S['hard_any']:.3f} 多样性 div {S['diversity']['div']:.2f} dist {S['diversity']['dist']:.2f} 用时 {time.time()-t0:.0f}s", flush=True)
    return rows


run_set(a.tag, [p[2] for p in pick])
run_set(a.tag + 'own', [song_traits(c['x'], c['b'], c['t']) for c in bench])
# 对照: 同一节奏换曲风 → 每首 6 个不同曲风, 看性状随曲风变不变
os.makedirs(f"{W}/tmp/eval/{a.tag}styles", exist_ok=True); sw = []
for k, c in enumerate(bench[:5]):
    ms = []
    for s in range(6):
        x = dc.sample_chart(model, abar, c['b'], c['t'], (np.asarray(styles[rng.randint(len(styles))][2]) - mu) / sd, np.random.RandomState(1000 * k + s), steps=a.steps)
        pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], x=x)).to_csv(f"{W}/tmp/eval/{a.tag}styles/{k}_s{s}.csv", index=False)
        ms.append(E.metrics_of(x, c['b'], c['t'], pooled))
    sw.append([np.std([m[s] for m in ms]) for s in E.STYLE_TRAITS])
res['style_switch_std'] = dict(zip(E.STYLE_TRAITS, np.mean(sw, axis=0).tolist()))
json.dump(res, open(f"{W}/tmp/eval/{a.tag}_summary.json", "w"), indent=1, default=float)
for k in range(2):
    c = bench[k]; V = [("真谱", c['x'], c['b'], c['t'])]
    for nm, title in [('rules', "现有生成器"), (a.tag, "扩散模型")]:
        V.append((title,) + E.read_csv_x(f"{W}/tmp/eval/{nm}/{k}_s0.csv", c))
    E.plot_song(V, f"{W}/tmp/eval/fig_{k}.png")
print("done", flush=True)
