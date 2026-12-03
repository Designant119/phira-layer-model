"""blind_pack2: 5.4 盲测组成。每首 10 张: 真谱1 / 随机1 / 规则2 / v3c4(近重复高2低2) / v2 2"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ar_core_cal as acc, ar_core_v2 as a2, feel_eval_lib as E
from feel_metrics import TNAMES

SONGS = 3
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts)
m, ck = acc.load(); calib = acc.load_calib(); styles = ck['style_table']
m2, ck2 = a2.load_ar(os.path.join(E.W, 'tmp', 'ar_v2_16k.pt')); styles2 = ck2['style_table']
OUT = os.path.join(E.W, 'tmp/blind2'); os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
COL = {'Tap': '#26C6F0', 'Drag': '#F5C242', 'Hold': '#7FE0C8', 'Flick': '#FD2871'}


def draw(path, x, b, t):
    fig, ax = plt.subplots(figsize=(5.2, 7.2))
    gx = np.asarray(x); gb = np.asarray(b, float); tt = np.asarray(t)
    for ti, name in enumerate(TNAMES):
        sel = tt == ti
        ax.scatter(gx[sel], gb[sel], s=5, c=COL[name], linewidths=0)
    ax.set_xlim(-8.2, 8.2); ax.set_ylim(gb.max() + 2, -2)
    ax.axvline(0, color='#888', lw=0.6, ls=':')
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


rows = []; n = 0
for k in range(SONGS):
    c = bench[k]; b = c['b']; t = c['t']
    variants = [('real', c['x'])]
    r = np.random.RandomState(5000 + k); variants.append(('noise', r.uniform(-7.5, 7.5, len(b))))
    for s in range(2):
        f = os.path.join(E.W, 'tmp', 'eval', 'rules', f'{k}_s{s}.csv')
        if os.path.exists(f):
            variants.append((f'rules_s{s}', pd.read_csv(f)['x'].values))
    # v3c 8 个种子 -> 按近重复挑高 2 / 低 2
    cands = []
    for s in range(8):
        r = np.random.RandomState(1000 * k + s); st = styles[r.randint(len(styles))][2]
        x = acc.sample_chart_cal(m, ck, b, t, st, 1000 * k + s, calib)
        mm = E.metrics_of(x, b, t, pooled)
        cands.append((float(mm['near']), s, x))
    cands.sort()
    for tag, (nv, s, x) in [('lo', cands[0]), ('lo', cands[1]), ('hi', cands[-2]), ('hi', cands[-1])]:
        variants.append((f'v3c_{tag}_s{s}_n{nv:.2f}', x))
    # v2 两个种子
    for s in range(2):
        r = np.random.RandomState(2000 * k + s); st = styles2[r.randint(len(styles2))][2]
        x, _ = a2.sample_chart_ar(m2, b, t, st, np.random.RandomState(2000 * k + s))
        variants.append((f'v2_s{s}', x))
    for name, x in variants:
        n += 1
        draw(os.path.join(OUT, 'img', f'{n:02d}.png'), x, b, t)
        rows.append(dict(no=n, song=k, variant=name, path=f'img/{n:02d}.png'))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'key.csv'), index=False)
print(f'{n} 张 -> {OUT}/img/')
for k in range(SONGS):
    print(f'song{k}: ' + ', '.join(r['variant'] for r in rows if r['song'] == k))
