#!/usr/bin/env python
"""blind_test: 盲测的出题与判卷。

要回答的: 校准后的 token 生成器看起来像不像人排的; 旧规则版 / v3 / v5b / 曲风抖动版 哪个更像。

make:    每首歌 12 张 —— 真谱 1 / 随机散点 1 / 旧规则版 2 / v3+v3s 3 / v5b+v5bs 3 / v5+v5s+4小节曲风抖动 2。
         曲子取测试集里没调过参的 (不在 bench 20 首里, IN, >= 600 note)。同一首内打乱编号, 统一画法: 无标题、无坐标。
         所有 token 版本用这首真谱自己的曲风向量 (6 维性状) —— 生成器对这首歌能做到的上限, 排除曲风抽错的干扰。
analyze: 读 answer.csv → 各版本「像人排的」比例与 95% 置信区间、测试有效性、两两比较、按近重复 / 黏度分层。

用法:
  python3 scripts/blind_test.py make --songs 3 --out tmp/blind
  #   tmp/blind/img/*.png 给用户看 (按文件名顺序); 用户在 tmp/blind/answer.csv 的 like 列填 1/0, feel 列可填 黏/散/正常
  python3 scripts/blind_test.py analyze --dir tmp/blind
key.csv 是答案钥匙 (编号 → 版本 / 种子 / 指标), 不要给用户。
"""
import os, sys, argparse, importlib.util, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(2)
import ar_core_cal as acc, diff_core as dc, feel_eval_lib as E, seg_style as SS
from feel_metrics import TNAMES, song_traits

#          版本      种子数
VARIANTS = [('real', 1), ('none', 1), ('rules', 2), ('v3s', 3), ('v5b', 3), ('v5j', 2)]
TOKEN = {'v3s': ('ar_v3.pt', 'v3s_bundle.npz', False), 'v5b': ('ar_v5b.pt', 'v5bs_bundle.npz', False), 'v5j': ('ar_v5.pt', 'v5s_bundle.npz', True)}
LABEL = dict(real='真谱', none='随机散点', rules='旧规则版', v3s='v3 + v3s', v5b='v5b + v5bs', v5j='v5 + 曲风抖动')
COL = ['#26C6F0', '#F5C242', '#7FE0C8', '#FD2871']
STATS = ['near', 'reuse8', 'dsame', 'dxmed', 'dstep']


def render(x, b, t, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x = np.asarray(x, float); b = np.asarray(b, float); t = np.asarray(t, int)
    fig = plt.figure(figsize=(4.4, 11.0)); ax = fig.add_axes([0, 0, 1, 1])
    for ty in range(4):
        sel = t == ty; ax.scatter(x[sel], b[sel], s=11, c=COL[ty], linewidths=0)
    ax.set_xlim(-8.5, 8.5); ax.set_ylim(b.max() + 2, -2); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(path, dpi=100); plt.close(fig)


def make(a):
    R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts)
    bench_files = set(c['file'] for c in E.bench_set(charts)); tr, te = dc.split_songs([c['file'] for c in charts])
    songs = [c for c in charts if c['file'] in te and c['file'] not in bench_files and c['diff'] == 'IN' and len(c['x']) >= a.min_notes][:a.songs]
    os.makedirs(os.path.join(a.out, 'img'), exist_ok=True)
    for f in os.listdir(os.path.join(a.out, 'img')): os.remove(os.path.join(a.out, 'img', f))
    toks = {k: (acc.load(os.path.join(E.W, 'models', v[0])), acc.load_calib(os.path.join(E.W, 'models', v[1]))) for k, v in TOKEN.items()}
    sp = importlib.util.spec_from_file_location('cg', os.path.join(E.W, 'chartgen.py')); cg = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg)
    old, fn = cg.load_model_any(os.path.join(E.W, 'tmp', 'global_best.pt')); prior = cg.load_prior()
    key = []; n_id = 0
    for k, c in enumerate(songs):
        df = pd.DataFrame(dict(beat=c['b'], type=[TNAMES[v] for v in c['t']], multi=c['multi'])).sort_values(['beat', 'type'], kind='stable').reset_index(drop=True)
        b = df['beat'].values.astype(float); t = df['type'].map(dc.TYPES).values.astype(int); m = df['multi'].values.astype(float)
        # token 版本用这首真谱自己的曲风向量 (6 维性状): 这是生成器对这首歌能做到的上限, 排除「曲风抽错」的干扰
        st = song_traits(c['x'], c['b'], c['t']); items = []

        def add(variant, seed, x, xb, tt):
            mm = E.metrics_of(x, xb, tt, pooled)
            items.append(dict(variant=variant, seed=seed, x=np.asarray(x, float), b=np.asarray(xb, float), t=np.asarray(tt, int),
                              **{s: mm[s] for s in STATS}, gate=bool(E.judge(mm, bands)['gates'].get('new_pass', False))))

        add('real', 0, c['x'], c['b'], c['t'])
        rows = [dict(b=float(b[i]), t=int(t[i]), m=float(m[i]), at=0.0) for i in range(len(b))]
        add('none', 0, cg.linear_scale(cg.gen_once(rows, old, prior, seed=500 + k, reuse=0.0, repel=0.0, pcopy=0.0, feat_fn=fn), prior), b, t)
        for seed in range(2):
            add('rules', seed, cg.linear_scale(cg.gen_once(rows, old, prior, seed=600 + 10 * k + seed, reuse=0.8, repel=1.0, pcopy=0.4, feat_fn=fn), prior), b, t)
        for variant, nseed in VARIANTS[3:]:
            (mdl, ck), calib = toks[variant]
            for seed in range(nseed):
                sd_ = 700 + 10 * k + seed
                zq = SS.jitter_seq(b, acc.standardize(st, ck), sd_) if TOKEN[variant][2] else None
                add(variant, seed, acc.sample_chart_cal(mdl, ck, b, t, st, sd_, calib, z_seq=zq), b, t)
        for idx in np.random.RandomState(900 + k).permutation(len(items)):
            n_id += 1; it = items[idx]; name = f'{n_id:02d}.png'
            render(it['x'], it['b'], it['t'], os.path.join(a.out, 'img', name))
            key.append(dict(id=name, song=f'{k}:{c["file"][:20]}', variant=it['variant'], seed=it['seed'], gate=it['gate'], **{s: round(float(it[s]), 3) for s in STATS}))
    pd.DataFrame(key).to_csv(os.path.join(a.out, 'key.csv'), index=False)
    pd.DataFrame(dict(id=[r['id'] for r in key], like='', feel='')).to_csv(os.path.join(a.out, 'answer.csv'), index=False)
    print(f"盲测包: {len(songs)} 首, 共 {n_id} 张 → {a.out}/img/ ; 每首 {len(items)} 张为一个方块 (同一节奏)")
    print('版本构成 (每首): ' + ', '.join(f'{LABEL[v]} {n}' for v, n in VARIANTS))
    print('统计量中位 (核对用): '); kk = pd.DataFrame(key)
    print(kk.groupby('variant')[STATS].median().round(3).rename(index=LABEL).to_string())
    print(f"钥匙 {a.out}/key.csv (别给用户); 答题纸 {a.out}/answer.csv")


def analyze(a):
    from scipy.stats import beta, fisher_exact, spearmanr
    key = pd.read_csv(os.path.join(a.dir, 'key.csv'), dtype={'id': str}); ans = pd.read_csv(os.path.join(a.dir, 'answer.csv'), dtype={'id': str})
    df = key.merge(ans[['id', 'like', 'feel']], on='id', how='left')
    df = df[df['like'].notna() & (df['like'].astype(str).str.strip() != '')]
    if df.empty: raise SystemExit('answer.csv 还没有填 like (1/0)')
    df['like'] = df['like'].astype(float).astype(int); df['feel'] = df['feel'].astype(str)

    def ci(k, n): return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k == n else beta.ppf(0.975, k + 1, n - k))
    rate = {}
    print(f"已作答 {len(df)}/{len(key)} 张\n== 「像人排的」比例 [95% 置信区间] ==")
    for v, _ in VARIANTS:
        d = df[df['variant'] == v]; k = int(d['like'].sum()); n = len(d); lo, hi = ci(k, n); rate[v] = (k, n)
        per = ' '.join(f"{int(r['sum'])}/{int(r['count'])}" for _, r in d.groupby('song')['like'].agg(['sum', 'count']).iterrows())
        print(f"  {LABEL[v]:12s} {k:2d}/{n:2d} = {k/max(n,1):.2f} [{lo:.2f}, {hi:.2f}]  逐曲 {per}  | 标「黏」{d['feel'].str.contains('黏').mean() if n else 0:.2f} 「散」{d['feel'].str.contains('散').mean() if n else 0:.2f}")
    kr, nr = rate['real']; kn, nn = rate['none']
    ok_real = kr >= np.ceil(2 * nr / 3); ok_none = kn <= np.floor(nn / 3)
    print(f"\n== 测试有效性 ==  真谱 {kr}/{nr} {'过' if ok_real else '没过'} (要求 >= 2/3) | 随机散点 {kn}/{nn} {'过' if ok_none else '没过'} (要求 <= 1/3)")
    if not (ok_real and ok_none): print("  → 看图判不了手感: 真谱都认不出, 或散点也被当成真谱。图像盲测作废, 需要可打的谱面文件。")
    print('\n== 两两比较 (Fisher 精确检验, 看 p 和方向) ==')
    for u, v in [('v5b', 'rules'), ('v5b', 'v3s'), ('v5b', 'v5j'), ('v3s', 'rules'), ('v5b', 'real'), ('rules', 'none'), ('v5b', 'none')]:
        (ku, nu), (kv, nv) = rate[u], rate[v]; _, p = fisher_exact([[ku, nu - ku], [kv, nv - kv]])
        print(f"  {LABEL[u]:10s} {ku}/{nu}  对  {LABEL[v]:10s} {kv}/{nv}   p = {p:.3f}")
    gen = df[df['variant'].isin(['v3s', 'v5b', 'v5j'])]
    print(f"\n== 分层 (只看 token 生成版 {len(gen)} 张): 指标 与 「像人排的」 的 Spearman 相关 (rho, p) ==")
    for s in STATS:
        if gen[s].nunique() < 2: print(f"  {s:7s} 在 token 版里是常数, 无法计算"); continue
        rho, p = spearmanr(gen[s], gen['like']); print(f"  {s:7s} rho {rho:+.2f}  p {p:.3f}")
    print("\n怎么读: 有效的前提下, v5b 显著高于随机散点 = 校准生成器可用; v5b 对旧规则版不落下风 = 黏的问题解决了;")
    print("        近重复的 rho 显著为正 = 「不一定要复用」不成立, 排法提交 (④) 值得做; 不显著 = 该缺口可以先不管。")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('make'); p1.add_argument('--songs', type=int, default=3); p1.add_argument('--min-notes', type=int, default=600); p1.add_argument('--out', default=os.path.join(E.W, 'tmp', 'blind'))
    p2 = sub.add_parser('analyze'); p2.add_argument('--dir', default=os.path.join(E.W, 'tmp', 'blind'))
    a = ap.parse_args(); make(a) if a.cmd == 'make' else analyze(a)
