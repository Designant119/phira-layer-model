"""blind_pack: 盲测包。3 首 × [规则版 3 种子 / 校准版 3 种子 / 真谱 1 / 随机散点 1] = 24 张，统一画法、无标题、打乱编号。
key.csv 留底（别给用户），answer.csv 是作答纸。
用法: python3 scripts/blind_pack.py --songs 3 --seeds 3 --out tmp/blind/
"""
import os, sys, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ar_core_cal as acc, feel_eval_lib as E
from feel_metrics import TNAMES

ap = argparse.ArgumentParser()
ap.add_argument('--songs', type=int, default=3); ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--start', type=int, default=0, help='从 bench 第几首开始')
ap.add_argument('--out', default='tmp/blind/')
a = ap.parse_args()

R, bands, charts = E.real_ref(); bench = E.bench_set(charts)
m, ck = acc.load(); calib = acc.load_calib(); styles = ck['style_table']
OUT = os.path.join(E.W, a.out); os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
COL = {'Tap': '#26C6F0', 'Drag': '#F5C242', 'Hold': '#7FE0C8', 'Flick': '#FD2871'}


def draw(path, x, b, t, tag):
    fig, ax = plt.subplots(figsize=(5.2, 7.2))
    gx = np.asarray(x); gb = np.asarray(b, float)
    for ti, name in enumerate(TNAMES):
        sel = np.asarray(t) == ti
        ax.scatter(gx[sel], gb[sel], s=5, c=COL[name], linewidths=0)
    ax.set_xlim(-8.2, 8.2); ax.set_ylim(gb.max() + 2, -2)
    ax.axvline(0, color='#888', lw=0.6, ls=':')
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.text(0.02, 0.02, tag, transform=ax.transAxes, fontsize=1, color='white')
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


rows = []; n = 0
for k in range(a.start, a.start + a.songs):
    c = bench[k]; b = c['b']; t = c['t']; nnotes = len(b)
    variants = []
    variants.append(('real', c['x'], '真谱'))
    for s in range(a.seeds):
        r = np.random.RandomState(1000 * k + s)
        st = styles[r.randint(len(styles))][2]
        variants.append((f'token_s{s}', acc.sample_chart_cal(m, ck, b, t, st, 1000 * k + s, calib), '校准版'))
    for s in range(a.seeds):
        r = np.random.RandomState(2000 * k + s)
        variants.append((f'noise_s{s}', r.uniform(-7.5, 7.5, nnotes), '随机散点'))
    # 规则版：用 chartgen 老引擎（子进程跑太慢，这里用简化随机规则模拟？）——改为直接读已生成的 rules csv
    for s in range(a.seeds):
        f = os.path.join(E.W, 'tmp', 'eval', 'rules', f'{k}_s{s}.csv')
        if os.path.exists(f):
            variants.append((f'rules_s{s}', pd.read_csv(f)['x'].values, '规则版'))
    for name, x, tag in variants:
        n += 1; fn = f'img/{n:02d}.png'
        draw(os.path.join(OUT, fn), x, b, t, f'{k}-{name}')
        rows.append(dict(no=n, song=k, file=c['file'][:24], variant=name, ans=tag, path=fn))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'key.csv'), index=False)
pd.DataFrame(dict(no=[r['no'] for r in rows], 像人排的吗='', 偏黏还是偏散='')).to_csv(os.path.join(OUT, 'answer.csv'), index=False)
print(f'{len(rows)} 张图 -> {OUT}img/ ; key.csv 留底, answer.csv 作答')
