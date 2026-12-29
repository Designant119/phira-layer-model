#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从官谱 RPE JSON 压缩包直接构建结构化训练 CSV（不走图片）。

口径：
  * 直接读 charts_by_song.zip 里的官方 EZ/HD/IN/AT/SP JSON
  * beat = time / 32；Hold 尾拍 = (time + holdTime) / 32
  * x = positionX（与旧 chartimg 提取的判定线本地格位口径一致，不走判定线移动）
  * 同一张谱里 time/positionX/type/holdTime 完全相同的重复事件只保留一份
    （官方 RPE 常见 notesAbove 与 notesBelow 或重叠判定线重复同一事件）
  * 只保留 |x| <= 7.9 的音符，和训练/采样安全边界一致
  * 曲级 file 名优先映射回旧 step3 文件名，保持 split_frozen 的冻结测试/验证不泄漏；
    新官谱曲（旧切分表里没有）用独立 file 名归入训练
"""
import argparse
import collections
import json
import os
import re
import unicodedata
import zipfile

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZIP = '/home/user/Doubao/chats/38457172795926018/噪域研究/charts_by_song.zip'
DEFAULT_OLD_CSV = os.path.join(PROJECT, 'step3_notes_dedup.csv')
DEFAULT_OUT = os.path.join(PROJECT, 'official_notes.csv')
DEFAULT_INFO = os.path.join(PROJECT, 'official_notes_info.json')
DIFFS = ('EZ', 'HD', 'IN', 'AT', 'SP')
RPE_TYPE = {1: 'Tap', 2: 'Drag', 3: 'Hold', 4: 'Flick'}


def norm(s):
    return ''.join(ch.lower() for ch in s if unicodedata.category(ch)[0] in 'LN')


def build_old_file_index(old_csv):
    """旧 CSV 的 file 列就是老切分表里的曲目名（song.charter.png）。"""
    df = pd.read_csv(old_csv, usecols=['file'])
    old_files = sorted(df['file'].dropna().astype(str).unique())
    full = collections.defaultdict(list)
    prefix = collections.defaultdict(list)
    for f in old_files:
        stem = f[:-4] if f.lower().endswith('.png') else f
        full[norm(stem)].append(f)
        prefix[norm(stem.split('.')[0])].append(f)
    aliases = {
        norm('Comet'): 'CometFeat符白牙.CNHKSS.png',
        norm('Cuvism³'): 'Cuvism.Fl00tvsHalv.png',
        norm('Poseidon'): 'Poseidon.1112vsStar.png',
        norm('Ποσειδών'): 'Poseidon.1112vsStar.png',
        norm('Verrückt'): 'Verruckt.Raimukun.png',
        norm('sølips'): 'slips.rintarosoma.png',
        norm('ρars_ey'): 'parsey.siqlo.png',
    }
    return old_files, full, prefix, aliases


def map_chart_file(chart_key, full, prefix, aliases):
    """把谱面包里的目录标识映射到旧切分的 file 名；映射不到就新造一个稳定 file 名。"""
    k = norm(chart_key)
    if k in aliases and aliases[k]:
        return aliases[k], 'alias'
    if len(full.get(k, [])) == 1:
        return full[k][0], 'full'
    if len(prefix.get(k, [])) == 1:
        return prefix[k][0], 'prefix'
    if chart_key in ('AnotherMe.DAAN', 'AnotherMe.NeutralMoon'):
        return chart_key + '.png', 'full'
    return '__new__' + chart_key + '.png', 'new'


def parse_rpe(d):
    """RPE dict -> 去重后的音符列表 [(beat, type, x, tail_beat)]。"""
    rows = []
    seen = set()
    for jl in d.get('judgeLineList', []) or []:
        if not isinstance(jl, dict):
            continue
        for side in ('notesAbove', 'notesBelow'):
            for n in jl.get(side) or []:
                try:
                    typ_raw = int(n.get('type', 1))
                    typ = RPE_TYPE.get(typ_raw)
                    if typ is None:
                        continue
                    tick = float(n.get('time', 0.0))
                    pos = float(n.get('positionX', 0.0))
                    hold = float(n.get('holdTime', 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
                if abs(pos) > 7.9:
                    continue
                # 同一谱内完全相同的事件（上下列表/重叠判定线）去重
                key = (round(tick, 4), round(pos, 3), typ_raw, round(hold, 4))
                if key in seen:
                    continue
                seen.add(key)
                beat = tick / 32.0
                tail = (tick + hold) / 32.0 if typ == 'Hold' and hold > 0 else float('nan')
                rows.append((beat, typ, pos, tail))
    # 同一拍若有多个音，multi 仅作兼容列（v4 特征不用它）
    beat_counts = collections.Counter(round(r[0], 6) for r in rows)
    rows.sort(key=lambda z: (z[0], z[2], z[1]))
    out = []
    for beat, typ, pos, tail in rows:
        out.append({
            'type': typ,
            'multi': 1 if beat_counts[round(beat, 6)] > 1 else 0,
            'x': pos,
            'beat': beat,
            'tail_beat': tail,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default=DEFAULT_ZIP)
    ap.add_argument('--old-csv', default=DEFAULT_OLD_CSV)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--info', default=DEFAULT_INFO)
    a = ap.parse_args()

    old_files, full, prefix, aliases = build_old_file_index(a.old_csv)
    all_rows = []
    info = []
    z = zipfile.ZipFile(a.zip)
    names = []
    for name in z.namelist():
        base = os.path.basename(name)
        diff = os.path.splitext(base)[0]
        if name.startswith('谱面_按曲名/') and diff in DIFFS:
            names.append((name, diff))
    names.sort()
    for i, (name, diff) in enumerate(names):
        parts = name.split('/')[1:-1]
        chart_key = parts[-1]
        try:
            with z.open(name) as fh:
                d = json.load(fh)
        except Exception as e:
            print(f'跳过坏文件 {name}: {e}', flush=True)
            continue
        notes = parse_rpe(d)
        if not notes:
            print(f'跳过空谱 {name}', flush=True)
            continue
        file_name, how = map_chart_file(chart_key, full, prefix, aliases)
        for n in notes:
            all_rows.append(dict(diff=diff, file=file_name, **n))
        info.append({
            'chart_id': chart_key, 'diff': diff, 'file': file_name,
            'mapping': how, 'n_notes': len(notes),
            'counts': dict(collections.Counter(n['type'] for n in notes)),
            'beat_min': min(n['beat'] for n in notes),
            'beat_max': max(n['beat'] for n in notes),
        })
        if (i + 1) % 100 == 0:
            print(f'解析 {i+1}/{len(names)} 张', flush=True)

    df = pd.DataFrame(all_rows, columns=['diff', 'file', 'type', 'multi', 'x', 'beat', 'tail_beat'])
    df.to_csv(a.out, index=False)
    meta = {
        'source_zip': a.zip,
        'n_charts': len(info),
        'n_notes': int(len(df)),
        'by_diff': {k: int(v) for k, v in df.groupby('diff').size().items()},
        'by_type': {k: int(v) for k, v in df.groupby('type').size().items()},
        'x_min': float(df['x'].min()), 'x_max': float(df['x'].max()),
        'beat_min': float(df['beat'].min()), 'beat_max': float(df['beat'].max()),
        'charts': info,
    }
    with open(a.info, 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in ('n_charts', 'n_notes', 'by_diff', 'by_type', 'x_min', 'x_max', 'beat_min', 'beat_max')}, ensure_ascii=False, indent=2))
    print('映射统计:', collections.Counter(x['mapping'] for x in info))
    print('新曲文件:', sorted({x['file'] for x in info if x['mapping'] == 'new'}))


if __name__ == '__main__':
    main()
