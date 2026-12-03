#!/usr/bin/env python
"""gen_bench: 生成器在 bench 20 首测试曲节奏上的同口径评估（只用节奏, 不用测试曲的任何位置）。
每个集合: 20 首 (主表) + 前 5 首各 6 个种子 (同曲风多样性) + 自有曲风 20 首 (可控性参照) + 前 5 首换 6 种曲风。
用法: python3 scripts/gen_bench.py --family {diff,ar} [--model tmp/xxx.pt] [--tag 名字] [--temp 1.0] [--limit 20]
输出 tmp/eval/<tag>/*.csv, tmp/eval/<tag>_summary.json, tmp/eval/fig_*_<tag>.png
"""
import os, sys, time, json, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(2)
import diff_core as dc, ar_core as ac, feel_eval_lib as E
from feel_metrics import TNAMES, song_traits

W = E.W; t0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument('--family', default='ar', choices=['diff', 'ar', 'ar1', 'ar2']); ap.add_argument('--model', default=None)
ap.add_argument('--steps', type=int, default=50); ap.add_argument('--temp', type=float, default=1.0)
ap.add_argument('--tag', default=None); ap.add_argument('--limit', type=int, default=20); a = ap.parse_args()
tag = a.tag or a.family
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts)[:a.limit]
mu, sd, styles = None, None, None


def load(family, path):
    global mu, sd, styles
    if family == 'diff':
        m, ck = dc.load_model(path or os.path.join(W, 'tmp', 'diff_model.pt')); abar = ck['abar']
        return (lambda b, t, st, rng: dc.sample_chart(m, abar, b, t, st, rng, steps=a.steps)), ck
    if family == 'ar1':
        import ar_core_v1 as a1
        m, ck = a1.load_ar(path or os.path.join(W, 'tmp', 'ar_v1_8k.pt'))
        return (lambda b, t, st, rng: a1.sample_chart_ar(m, b, t, st, rng, temp=a.temp)[0]), ck
    if family == 'ar2':
        import ar_core_v2 as a2
        m, ck = a2.load_ar(path or os.path.join(W, 'tmp', 'ar_v2_16k.pt'))
        return (lambda b, t, st, rng: a2.sample_chart_ar(m, b, t, st, rng, temp=a.temp)[0]), ck
    m, ck = ac.load_ar(path or os.path.join(W, 'tmp', 'ar_v3.pt'))
    def _sar(b, t, st, rng):
        x, stt = ac.sample_chart_ar(m, b, t, st, rng, temp=a.temp); TOKS.append(stt); return x
    return _sar, ck


sample, ck = load(a.family, a.model); mu, sd, styles = ck['mu'], ck['sd'], ck['style_table']
TOKS = []   # v2 token 模型的主表 run 用的 token 统计 (照抄上文 / 本块内 / 同节奏先例 / 新格子)
rng = np.random.RandomState(0); pick = [styles[rng.randint(len(styles))] for _ in bench]
print(f"bench {len(bench)} 首, {a.family} 模型 step {ck['step']}, 训练曲风表 {len(styles)} 条, 用时 {time.time()-t0:.0f}s", flush=True)
res = {}


def run_set(name, style_list, seeds=6, n_div=5):
    os.makedirs(f"{W}/tmp/eval/{name}", exist_ok=True); rows = []
    for k, c in enumerate(bench):
        for seed in range(seeds):
            if seed > 0 and k >= n_div: break
            x = sample(c['b'], c['t'], (np.asarray(style_list[k]) - mu) / sd, np.random.RandomState(1000 * k + seed))
            pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], x=x)).to_csv(f"{W}/tmp/eval/{name}/{k}_s{seed}.csv", index=False)
        x, b, t = E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s0.csv", c); m = E.metrics_of(x, b, t, pooled)
        rows.append(dict(name=f"{k}:{c['file'][:18]}", m=m, j=E.judge(m, bands)))
    S = E.summarize(rows, R)
    C = np.array(style_list); G = np.array([[r['m'][s] for s in E.STYLE_TRAITS] for r in rows])
    S['ctrl_corr'] = {s: float(np.corrcoef(C[:, i], G[:, i])[0, 1]) for i, s in enumerate(E.STYLE_TRAITS)}
    S['ctrl_mae'] = {s: float(np.mean(np.abs(C[:, i] - G[:, i]))) for i, s in enumerate(E.STYLE_TRAITS)}
    dv = [E.diversity([E.order(*E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s{s}.csv", c))[0] for s in range(seeds)], c['b'], c['t']) for k, c in enumerate(bench[:n_div])]
    S['diversity'] = dict(div=float(np.mean([d['div'] for d in dv])), dist=float(np.mean([d['dist'] for d in dv])))
    seedstd = [np.std([[E.metrics_of(*E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s{sd_}.csv", c), pooled)[s] for sd_ in range(seeds)] for s in E.STYLE_TRAITS], axis=1) for k, c in enumerate(bench[:n_div])]
    S['seed_std'] = dict(zip(E.STYLE_TRAITS, np.mean(seedstd, axis=0).tolist())) if seedstd else {}
    if TOKS: S['tokens'] = {k: float(np.mean([d[k] for d in TOKS])) for k in TOKS[0]}; TOKS.clear()
    res[name] = S
    print(f"[{name}] 四门 {S['pass4']:.3f} 性状越界 {S['hard_any']:.3f} 多样性 div {S['diversity']['div']:.2f} dist {S['diversity']['dist']:.2f} 用时 {time.time()-t0:.0f}s", flush=True)


run_set(tag, [p[2] for p in pick])
run_set(tag + 'own', [song_traits(c['x'], c['b'], c['t']) for c in bench], seeds=1, n_div=0)
# 同一节奏换曲风: 前 5 首 × 6 个不同曲风
os.makedirs(f"{W}/tmp/eval/{tag}styles", exist_ok=True); sw = []
for k, c in enumerate(bench[:5]):
    ms = []
    for s in range(6):
        x = sample(c['b'], c['t'], (np.asarray(styles[rng.randint(len(styles))][2]) - mu) / sd, np.random.RandomState(1000 * k + s))
        pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], x=x)).to_csv(f"{W}/tmp/eval/{tag}styles/{k}_s{s}.csv", index=False)
        ms.append(E.metrics_of(x, c['b'], c['t'], pooled))
    sw.append([np.std([m[s] for m in ms]) for s in E.STYLE_TRAITS])
res['style_switch_std'] = dict(zip(E.STYLE_TRAITS, np.mean(sw, axis=0).tolist()))
json.dump(res, open(f"{W}/tmp/eval/{tag}_summary.json", "w"), indent=1, default=float)
for k in range(min(2, len(bench))):
    c = bench[k]; V = [("真谱", c['x'], c['b'], c['t']), ("现有生成器",) + E.read_csv_x(f"{W}/tmp/eval/rules/{k}_s0.csv", c),
                       (f"新模型 {tag}",) + E.read_csv_x(f"{W}/tmp/eval/{tag}/{k}_s0.csv", c),
                       (f"新模型 另一种子",) + E.read_csv_x(f"{W}/tmp/eval/{tag}/{k}_s1.csv", c)]
    E.plot_song(V, f"{W}/tmp/eval/fig_{k}_{tag}.png")
print("done", flush=True)
