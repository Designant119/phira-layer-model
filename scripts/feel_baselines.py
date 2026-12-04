#!/usr/bin/env python
"""feel_baselines: 现有生成器 (chartgen, 手写规则 / 全关) 在 bench 20 首测试曲节奏上的同口径结果。
主表用 seed 0；前 5 首另跑 6 个种子用于多样性对照。输出 tmp/eval/{rules,none}/*.csv 与 tmp/eval/base_summary.json
用法: nohup python3 scripts/feel_baselines.py > tmp/eval_base.log 2>&1 &
"""
import os, sys, time, json, importlib.util, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feel_eval_lib as E
from feel_metrics import TNAMES, song_traits

W = E.W; t0 = time.time()
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts)
os.makedirs(f"{W}/tmp/eval", exist_ok=True)
spec = importlib.util.spec_from_file_location("cg", os.path.join(W, "chartgen.py")); cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)
model, feat_fn = cg.load_model_any(os.path.join(W, "tmp", "global_best.pt")); prior = cg.load_prior()
DEC = {'rules': dict(pcopy=0.4, reuse=0.8, repel=1.0), 'none': dict(pcopy=0.0, reuse=0.0, repel=0.0)}
for k, c in enumerate(bench):
    pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], multi=c['multi'])).to_csv(f"{W}/tmp/eval/rhythm_{k}.csv", index=False)
res = {}
for name, kw in DEC.items():
    os.makedirs(f"{W}/tmp/eval/{name}", exist_ok=True); rows = []
    for k, c in enumerate(bench):
        pdf = cg.parse_rhythm(f"{W}/tmp/eval/rhythm_{k}.csv"); rr = pdf.to_dict("records")
        seeds = range(6) if (k < 5) else range(1)
        for seed in seeds:
            pr = cg.gen_once(rr, model, prior, seed=seed, feat_fn=feat_fn, **kw); pr = cg.linear_scale(pr, prior)
            pd.DataFrame(dict(beat=pdf['beat'].values, type=pdf['type'].values, x=pr)).to_csv(f"{W}/tmp/eval/{name}/{k}_s{seed}.csv", index=False)
        x, b, t = E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s0.csv", c); m = E.metrics_of(x, b, t, pooled)
        rows.append(dict(name=f"{k}:{c['file'][:18]}", m=m, j=E.judge(m, bands)))
    S = E.summarize(rows, R)
    S['diversity'] = np.mean([E.diversity([E.order(*E.read_csv_x(f"{W}/tmp/eval/{name}/{k}_s{s}.csv", c))[0] for s in range(6)], c['b'], c['t'])['div'] for k, c in enumerate(bench[:5])])
    res[name] = S
    print(f"[{name}] 四门 {S['pass4']:.3f} 性状越界 {S['hard_any']:.3f} 多样性 {S['diversity']:.3f} 用时 {time.time()-t0:.0f}s", flush=True)
json.dump(res, open(f"{W}/tmp/eval/base_summary.json", "w"), indent=1, default=float)
print("done", flush=True)
