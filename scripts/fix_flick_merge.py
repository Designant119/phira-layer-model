#!/usr/bin/env python3
"""fix_flick_merge: 修 Flick 双瓣被拆成两个音的问题。

事实（996.李化禹.png 逐像素核对）：
    Tap 贴图 = 40px 实心条
    Flick 贴图 = 40px，但中间挖白，左右各 15px 深粉瓣，间隔 10px（两瓣中心距 25px = 0.89 格）
    Drag 贴图 = 38~40px

extract_notes.py 里 Flick 的合并条件是 fl_gap=18 且 y0 相差 <=1，
实际有 40050/40086 个瓣没合上，被当成两个独立音写进了 CSV：
    44,520 行 Flick 里 40,027 行 w=15（单瓣），只有 4,404 行 w=40（完整）。

本脚本按 (file, diff, col, y_px) 找同一行、相距 25px±1.5 的两瓣，合成一个音：
    x_px = 两瓣中点，w = 两瓣总跨度(40)，multi 取或，beat 不变。

用法:
    python3 scripts/fix_flick_merge.py            # 写 step3_notes_dedup_v2.csv 并报告
    python3 scripts/fix_flick_merge.py --apply    # 备份旧表后覆盖 step3_notes_dedup.csv
"""
import sys, os, shutil
import numpy as np
import pandas as pd

W = '/home/user/Doubao/chats/38453392661469954/robot_chartimg_work'
SRC = os.path.join(W, 'step3_notes_dedup.csv')
DST = os.path.join(W, 'step3_notes_dedup_v2.csv')


def main(apply=False):
    df = pd.read_csv(SRC)
    n0 = len(df)
    fl = df[df['type'] == 'Flick']
    lobe_mask = (np.abs(fl['w'] - 15) <= 1)
    lobes = fl[lobe_mask].copy()
    keep = df.drop(index=lobes.index)

    merged = []
    used = pd.Series(False, index=lobes.index)
    unpaired = 0
    for _, sub in lobes.groupby(['file', 'diff', 'col', 'y_px'], sort=False):
        idx = list(sub.index)
        xs = sub['x_px'].values
        order = np.argsort(xs)
        for a in order:
            ia = idx[a]
            if used[ia]:
                continue
            cand = [(b, ib) for b in order for ib in [idx[b]]
                    if not used[ib] and b != a and abs((xs[b] - xs[a]) - 25.0) <= 1.5
                    and (xs[b] > xs[a] or (xs[b] == xs[a] and b > a))]
            if not cand:
                unpaired += 1
                continue  # 留 used=False，落单瓣原样保留
            b, ib = min(cand, key=lambda t: abs(t[0] - a))
            ra, rb = lobes.loc[ia], lobes.loc[ib]
            r = ra.copy()
            r['x_px'] = (ra['x_px'] + rb['x_px']) / 2.0
            r['x'] = (ra['x'] + rb['x']) / 2.0
            r['w'] = max(ra['x_px'], rb['x_px']) - min(ra['x_px'], rb['x_px']) + 15
            r['multi'] = max(ra['multi'], rb['multi'])
            r['top'] = min(ra.get('top', 0), rb.get('top', 0))
            r['bottom'] = min(ra.get('bottom', 0), rb.get('bottom', 0))
            merged.append(r)
            used[ia] = True
            used[ib] = True

    merged_df = pd.DataFrame(merged) if merged else pd.DataFrame(columns=df.columns)
    lone = lobes[~used]
    out = pd.concat([keep, merged_df, lone], ignore_index=True)
    out = out.sort_values(['diff', 'file', 'col', 'y_px', 'x_px'], kind='stable').reset_index(drop=True)

    print(f'输入 {n0} 行')
    print(f'  Flick 单瓣 {len(lobes)} 行 → 合成 {len(merged)} 个音，落单 {unpaired}，落单保留 {len(lone)}')
    print(f'  Flick 完整（w≈40）保留 {int((np.abs(fl["w"] - 40) <= 1).sum())} 行')
    print(f'输出 {len(out)} 行（少 {n0 - len(out)} 行）')
    fc = out[out['type'] == 'Flick']
    print(f'  修复后 Flick {len(fc)} 行，w 中位 {fc["w"].median():.0f}')

    # 逐谱抽查：996
    s = out[(out['file'].astype(str).str.startswith('996')) & (out['diff'] == 'IN')]
    print(f'  996 IN 音符 {len(s)}（原 1098），Flick {int((s["type"]=="Flick").sum())}')
    q = s[(s['type'] == 'Flick') & (np.abs(s['beat'] - 53.01) < 0.02)]
    print('  beat 53.01 的 Flick:', q[['x', 'w']].to_dict('records'))

    out.to_csv(DST, index=False)
    print('写出', DST)
    if apply:
        shutil.copy(SRC, os.path.join(W, 'step3_notes_dedup_old.csv'))
        shutil.copy(DST, SRC)
        print('已覆盖 step3_notes_dedup.csv（旧表备份 step3_notes_dedup_old.csv）')


if __name__ == '__main__':
    main(apply='--apply' in sys.argv)