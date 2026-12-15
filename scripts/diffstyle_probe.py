#!/usr/bin/env python
"""diffstyle_probe: 同一首歌的 IN / AT 两套谱, 模型分得清吗。

对 58 首同时有 IN 和 AT 的歌:
  - 各自用自己的节奏 + 自己的曲风生成一版
  - 比较生成谱的性状与各自真谱的性状
  - 看模型是否只是「按风格参数调节」, 还是把两种难度写成一样
输出 tmp/diffstyle_probe.log
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
import ar_core as ac, ar_core_cal as acc, diff_core as dc, feel_eval_lib as E, feel_metrics as M

W = ac.dc.W
m, ck = acc.load(os.path.join(W, 'models', 'ar_v5b.pt'))
calib = acc.load_calib()
_, _, charts = E.real_ref()
byname = {}
for c in charts: byname.setdefault(c['file'], {})[c['diff']] = c
both = [f for f, d in byname.items() if 'IN' in d and 'AT' in d]
both.sort()
print('同时有 IN / AT 的歌:', len(both), flush=True)

rows = []
for i, f in enumerate(both):
    ci, ca = byname[f]['IN'], byname[f]['AT']
    out = {}
    for tag, c in (('IN', ci), ('AT', ca)):
        st = acc.own_style(c['x'], c['b'], c['t'], ck)
        x = acc.sample_chart_cal(m, ck, c['b'], c['t'], st, 4100 + i, calib)
        tr = M.song_traits(x, c['b'], c['t']); real = M.song_traits(c['x'], c['b'], c['t'])
        out[tag] = (tr, real, st)
    rows.append((f, out))
    if i % 10 == 0: print('  ', i, '/', len(both), flush=True)

def arr(k, which, j):
    return np.array([r[1][k][which][j] for r in rows], float)

names = ['dxmed', 'meanabs', 'reuse8', 'lag1', 'tight', 'center']
print('\n== 性状对照 (58 首, 逐曲) ==')
print(f"{'指标':8s} {'IN真谱':>8s} {'IN生成':>8s} {'AT真谱':>8s} {'AT生成':>8s} {'生成差(IN)':>10s} {'生成差(AT)':>10s}")
for j, nm in enumerate(names):
    ri, gi = arr('IN', 1, j), arr('IN', 0, j)
    ra, ga = arr('AT', 1, j), arr('AT', 0, j)
    print(f'{nm:8s} {np.nanmedian(ri):8.3f} {np.nanmedian(gi):8.3f} {np.nanmedian(ra):8.3f} {np.nanmedian(ga):8.3f} '
          f'{np.nanmean(np.abs(gi-ri)):10.3f} {np.nanmean(np.abs(ga-ra)):10.3f}')

print('\n== 模型对曲风的响应 ==')
for j, nm in enumerate(names[:4]):
    si = arr('IN', 2, j); sa = arr('AT', 2, j)
    gi = arr('IN', 0, j); ga = arr('AT', 0, j)
    print(f'{nm:8s} 曲风输入 IN/AT 中位 {np.nanmedian(si):.3f}/{np.nanmedian(sa):.3f} | '
          f'生成 IN/AT 中位 {np.nanmedian(gi):.3f}/{np.nanmedian(ga):.3f} | '
          f'输入差→生成差 相关 {np.corrcoef(sa-si, ga-gi)[0,1]:+.2f}')

d = np.array([r[1]['AT'][0][0] - r[1]['IN'][0][0] for r in rows])
dr = np.array([r[1]['AT'][1][0] - r[1]['IN'][1][0] for r in rows])
print(f'\ndxmed: 真谱 AT-IN 中位 {np.nanmedian(dr):+.2f} 格 | 生成 AT-IN 中位 {np.nanmedian(d):+.2f} 格 | 同向比例 {np.mean(np.sign(d)==np.sign(dr)):.2f}')
