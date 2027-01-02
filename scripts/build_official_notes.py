#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从官谱 RPE JSON 压缩包直接构建结构化训练 CSV（不走图片）。

口径：
  * 直接读 charts_by_song.zip 里的官方 EZ/HD/IN/AT/SP JSON
  * 各线按本线 BPM 换算到全谱参考 BPM：beat = time / 32 * (reference_bpm / line_bpm)
    Hold 尾拍用 time + holdTime 同样换算。位置和旋转仍按原线 tick 插值。
  * x = 判定时刻的屏幕横坐标格位（不是裸 positionX）：
      - 判别线中心按 judgeLineMoveEvents 线性插值；旋转角按 judgeLineRotateEvents 线性插值
      - formatVersion=3：move 的 start/end 是水平位置（0~1 归一化屏宽，左下原点），
        start2/end2 是垂直位置；旋转角度单位度、逆时针
      - formatVersion=1：move 的 start/end 是 1000*x+y 打包值，x∈[0,880]、y∈[0,520]，
        读出 x 后再插值，x/880 得归一化屏宽
      - 其他 formatVersion：中心原点、单位 0.1H，水平坐标 x 先换算成归一化屏宽
      - 1X = 0.05625W，1 格 = W/16，所以音符沿判定线的 1X 位移折成格位是 0.9 格；
        旋转后屏幕横向投影 = positionX * 0.9 * cos(theta)
      - x_cell = 16*(line_x_norm - 0.5) + positionX * 0.9 * cos(theta)
    （此口径与旧 chartimg 原图提取的 x 做过逐音核对：全量 IN v3 谱中位误差 0.009 格，
     97.5% 误差 <1 格）
  * 同一张谱里对齐后的拍点/投影后屏幕 x/type/Hold 尾拍相同的重复事件只保留一份
    （官方 RPE 常见 notesAbove 与 notesBelow 或重叠判定线重复同一事件；
     不同判定线投影到不同屏幕 x 的音符即使原始 time/positionX/type 相同也保留，
     例如多条平移/旋转判定线同拍的对称多押）
  * 判定线旋转角超过 30° 的音符整条去掉（角度先归一到 [-180,180) 再取绝对值；
    Hold 检查头、尾、整个持续区间内所有旋转事件断点及段内跨 ±180° 的回绕，任一点超 30° 就整条去掉）
  * 投影后只保留 |x| <= 7.9 的音符，和训练/采样安全边界一致
  * 曲级 file 名优先映射回旧 step3 文件名，保持 split_frozen 的冻结测试/验证不泄漏；
    新官谱曲（旧切分表里没有）用独立 file 名归入训练
"""
import argparse
import bisect
import collections
import json
import math
import os
import unicodedata
import zipfile

import pandas as pd

if __package__:
    from .clearance import in_bounds
else:
    from clearance import in_bounds

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZIP = '/home/user/Doubao/chats/38457172795926018/噪域研究/charts_by_song.zip'
DEFAULT_OLD_CSV = os.path.join(PROJECT, 'step3_notes_dedup_v2.csv')
DEFAULT_OUT = os.path.join(PROJECT, 'official_notes_raw.csv')
DEFAULT_INFO = os.path.join(PROJECT, 'official_notes_raw_info.json')
DIFFS = ('EZ', 'HD', 'IN', 'AT', 'SP')
RPE_TYPE = {1: 'Tap', 2: 'Drag', 3: 'Hold', 4: 'Flick'}
WIDTH_CELLS = 16.0             # 横向 16 格，中线 0，边界 ±8
NOTE_X_CELLS = 0.9             # 1X=0.05625W；1 格=W/16 → 0.05625*16=0.9 格
MAX_ROT_DEG = 30.0             # 判定线旋转角超过 30° 的音符整条剔除
V1_X_DENOM = 880.0             # formatVersion=1 的 x 像素范围 0..880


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


def _decode_event_x(value, fmt):
    """把 move event 的 start/end 原始值解成归一化屏宽坐标（左下原点，0~1）。

    formatVersion=1：value = 1000*x + y，x∈[0,880]，y∈[0,520]。
    formatVersion=3：value 直接是水平位置（0~1）。
    其它版本：中心原点、单位 0.1H = 0.05625W，即 value*0.05625 得屏宽比例，加回 0.5。
    """
    v = float(value)
    if fmt == 1:
        iv = int(round(v))
        return (iv // 1000) / V1_X_DENOM
    if fmt == 3:
        return v
    return 0.5 + v * (0.1 * 9.0 / 16.0)


def _prep_curve(events, fmt, decode_x=False):
    """预排好一条事件轨，便于逐音 O(log n) 线性插值。"""
    evs = [e for e in (events or []) if isinstance(e, dict)]
    if not evs:
        return None
    evs.sort(key=lambda e: float(e.get('startTime', 0.0)))
    starts = [float(e.get('startTime', 0.0)) for e in evs]
    ends = [float(e.get('endTime', 0.0)) for e in evs]
    fn = (lambda v: _decode_event_x(v, fmt)) if decode_x else float
    va = [fn(e.get('start', 0.0)) for e in evs]
    vb = [fn(e.get('end', 0.0)) for e in evs]
    mono = all(ends[i] <= ends[i + 1] + 1e-9 for i in range(len(ends) - 1))
    return starts, ends, va, vb, mono


def _curve_val(curve, tick, default):
    """事件轨在 tick 时刻的线性插值；少量乱序/重叠事件轨用线性扫描兜底。"""
    if not curve:
        return default
    starts, ends, va, vb, mono = curve
    if mono:
        i = bisect.bisect_left(ends, tick)
        if i >= len(ends):
            i = len(ends) - 1
    else:
        cand = [k for k in range(len(ends)) if starts[k] <= tick <= ends[k]]
        if cand:
            i = max(cand, key=lambda k: starts[k])
        else:
            before = [k for k in range(len(ends)) if starts[k] <= tick]
            i = before[-1] if before else 0
    st, en = starts[i], ends[i]
    if en <= st:
        return vb[i]
    u = (tick - st) / (en - st)
    if u < 0.0:
        u = 0.0
    elif u > 1.0:
        u = 1.0
    return va[i] + (vb[i] - va[i]) * u


def _norm_deg(a):
    """把角度归一到 [-180, 180)，避免 450° 这种累计角被误当成大角度。"""
    return ((float(a) + 180.0) % 360.0) - 180.0


def _screen_x_cells(line_x_norm, theta_deg, position_x):
    """判定时刻的屏幕横向格位：线中心 + 旋转后的 positionX 横向投影。"""
    return (WIDTH_CELLS * (line_x_norm - 0.5)
            + float(position_x) * NOTE_X_CELLS * math.cos(math.radians(theta_deg)))


def _max_abs_rot_deg(curve, t0, t1):
    """区间 [t0,t1] 内归一化旋转角绝对值的最大值。

    旋转轨是分段线性；除事件断点外，还要检查每段内部是否跨过 180° 的奇数倍
    （例如原始角度从 350° 匀速转到 10°，端点归一化后只有 ±10°，中间却经过 180°）。
    """
    if not curve:
        return 0.0
    starts, ends = curve[0], curve[1]
    pts = [float(t0), float(t1)]
    pts.extend(float(s) for s in starts if t0 < s < t1)
    pts.extend(float(e) for e in ends if t0 < e < t1)
    pts = sorted(set(pts))
    mx = 0.0
    for t in pts:
        mx = max(mx, abs(_norm_deg(_curve_val(curve, t, 0.0))))
    for a, b in zip(pts, pts[1:]):
        if b - a <= 1e-9:
            continue
        eps = (b - a) * 1e-7
        ya = _curve_val(curve, a + eps, 0.0)
        yb = _curve_val(curve, b - eps, 0.0)
        lo, hi = (ya, yb) if ya <= yb else (yb, ya)
        # 是否存在奇数 m 使 lo <= 180*m <= hi；存在则归一化角在这段内达到 ±180°
        m0 = math.ceil(lo / 180.0 - 1e-12)
        if m0 % 2 == 0:
            m0 += 1
        m1 = math.floor(hi / 180.0 + 1e-12)
        if m0 <= m1:
            return 180.0
        mx = max(mx, abs(_norm_deg(ya)), abs(_norm_deg(yb)))
    return mx


def _line_bpm(value):
    if isinstance(value, bool):
        return None
    try:
        bpm = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return bpm if math.isfinite(bpm) and bpm > 0 else None


def _project_notes(d):
    """在各自判定线的原始 tick 域完成插值和筛选，暂不跨线排序或去重。"""
    fmt = int(d.get('formatVersion', 3) or 3)
    for jl in d.get('judgeLineList', []) or []:
        if not isinstance(jl, dict):
            continue
        bpm = _line_bpm(jl.get('bpm'))
        mv = _prep_curve(jl.get('judgeLineMoveEvents'), fmt, decode_x=True)
        rt = _prep_curve(jl.get('judgeLineRotateEvents'), fmt, decode_x=False)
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
                if not (math.isfinite(tick) and math.isfinite(pos) and math.isfinite(hold)):
                    continue
                theta = _norm_deg(_curve_val(rt, tick, 0.0))
                if abs(theta) > MAX_ROT_DEG:
                    continue
                if typ == 'Hold' and hold > 0 and _max_abs_rot_deg(rt, tick, tick + hold) > MAX_ROT_DEG:
                    continue
                line_x = _curve_val(mv, tick, 0.5)
                x = _screen_x_cells(line_x, theta, pos)
                if not in_bounds(x):
                    continue
                yield bpm, tick, typ, x, hold


def parse_rpe_with_timing(d):
    """返回对齐后的音符和计时元数据。按筛选后、去重前的音符数选主 BPM，同票取较小者。"""
    notes = list(_project_notes(d))
    counts = collections.Counter(n[0] for n in notes)
    missing = counts.pop(None, 0)
    ref = min(counts, key=lambda bpm: (-counts[bpm], bpm), default=None)
    timing = {
        'reference_bpm': ref,
        'bpm_note_counts': {str(bpm): counts[bpm] for bpm in sorted(counts)},
        'notes_without_bpm': missing,
    }
    rows = []
    seen = set()
    for bpm, tick, typ, x, hold in notes:
        # 无有效 BPM 的线保留原拍点，不参与主 BPM 投票。
        scale = ref / bpm if bpm is not None else 1.0
        beat = (tick / 32.0) * scale
        tail = ((tick + hold) / 32.0) * scale if typ == 'Hold' and hold > 0 else None
        key = (round(beat, 6), round(x, 4), typ, round(tail, 6) if tail is not None else None)
        if key in seen:
            continue
        seen.add(key)
        rows.append((beat, typ, x, tail if tail is not None else float('nan')))
    # 同一拍若有多个音，multi 仅作兼容列（v4 特征不用它）
    beat_counts = collections.Counter(round(r[0], 6) for r in rows)
    rows.sort(key=lambda z: (z[0], z[1] != 'Hold', z[1]))
    out = []
    for beat, typ, x, tail in rows:
        out.append({
            'type': typ,
            'multi': 1 if beat_counts[round(beat, 6)] > 1 else 0,
            'x': x,
            'beat': beat,
            'tail_beat': tail,
        })
    return out, timing


def parse_rpe(d):
    """RPE dict -> 去重后的音符列表，保留原调用接口。"""
    return parse_rpe_with_timing(d)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default=DEFAULT_ZIP)
    ap.add_argument('--old-csv', default=DEFAULT_OLD_CSV)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--info', default=DEFAULT_INFO)
    ap.add_argument('--overwrite', action='store_true', help='explicitly replace existing raw outputs')
    a = ap.parse_args()
    outputs = [os.path.realpath(p) for p in (a.out, a.info)]
    if set(outputs) & {os.path.realpath(a.zip), os.path.realpath(a.old_csv)}:
        ap.error('outputs cannot overwrite inputs')
    if len(set(outputs)) != 2 or any(os.path.basename(p) == 'official_notes.csv' for p in outputs):
        ap.error('use distinct raw output paths and run clean_hold_overlaps.py for official_notes.csv')
    for path in outputs:
        if os.path.exists(path) and not a.overwrite:
            ap.error(f'{path} already exists (use --overwrite to replace raw output)')

    old_files, full, prefix, aliases = build_old_file_index(a.old_csv)
    all_rows = []
    info = []
    fmt_counts = collections.Counter()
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
        fmt = int(d.get('formatVersion', 3) or 3)
        notes, timing = parse_rpe_with_timing(d)
        if not notes:
            print(f'跳过空谱 {name}', flush=True)
            continue
        fmt_counts[fmt] += 1
        file_name, how = map_chart_file(chart_key, full, prefix, aliases)
        for n in notes:
            all_rows.append(dict(diff=diff, file=file_name, **n))
        info.append({
            'chart_id': chart_key, 'diff': diff, 'file': file_name,
            'mapping': how, 'formatVersion': fmt, 'n_notes': len(notes),
            **timing,
            'counts': dict(collections.Counter(n['type'] for n in notes)),
            'beat_min': min(n['beat'] for n in notes),
            'beat_max': max(n['beat'] for n in notes),
        })
        if (i + 1) % 100 == 0:
            print(f'解析 {i+1}/{len(names)} 张', flush=True)

    df = pd.DataFrame(all_rows, columns=['diff', 'file', 'type', 'multi', 'x', 'beat', 'tail_beat'])
    if df.empty:
        raise ValueError('no notes parsed, refusing to write empty outputs')
    df.to_csv(a.out, index=False, mode='w' if a.overwrite else 'x')
    meta = {
        'source_zip': a.zip,
        'n_charts': len(info),
        'n_notes': int(len(df)),
        'by_diff': {k: int(v) for k, v in df.groupby('diff').size().items()},
        'by_type': {k: int(v) for k, v in df.groupby('type').size().items()},
        'by_format_version': {str(k): int(v) for k, v in sorted(fmt_counts.items())},
        'x_min': float(df['x'].min()), 'x_max': float(df['x'].max()),
        'beat_min': float(df['beat'].min()), 'beat_max': float(df['beat'].max()),
        'timing': {
            'reference_bpm': 'Most notes per valid line BPM after geometry filters, before deduplication. Lowest BPM wins ties.',
            'beat': '(time / 32) * (reference_bpm / line_bpm)',
            'tail_beat': '((time + holdTime) / 32) * (reference_bpm / line_bpm) for positive Holds',
            'seconds': 'beat * 60 / reference_bpm = (time / 32) * 60 / line_bpm, excluding chart offset',
            'fallback': 'Missing or invalid BPM keeps local beats and is counted in notes_without_bpm. If no valid BPM remains, reference_bpm is null.',
            'geometry': 'Movement, rotation and Hold checks use original line ticks.',
        },
        'coord': {
            'units': 'screen horizontal cells; width=16 cells, center=0, |x|<=7.9 kept',
            'formula': 'x = 16*(line_x_norm - 0.5) + positionX * 0.9 * cos(theta)',
            'note_x_cells_per_X': NOTE_X_CELLS,
            'line_x': 'judgeLineMoveEvents linear interp of start/end (v3 normalized 0..1; v1 1000*x+y decoded x/880; other center-origin 0.1H)',
            'theta': 'judgeLineRotateEvents linear interp of start/end, degrees counterclockwise; normalized to [-180,180)',
            'filter': '|projected screen x| <= 7.9; |normalized theta| <= 30 (Holds checked at head/tail, all rotate-event breakpoints inside duration, and wrap crossings through odd multiples of 180)',
            'max_rot_deg': MAX_ROT_DEG,
        },
        'charts': info,
    }
    with open(a.info, 'w' if a.overwrite else 'x', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in ('n_charts', 'n_notes', 'by_diff', 'by_type', 'x_min', 'x_max', 'beat_min', 'beat_max')}, ensure_ascii=False, indent=2))
    print('映射统计:', collections.Counter(x['mapping'] for x in info))
    print('新曲文件:', sorted({x['file'] for x in info if x['mapping'] == 'new'}))


if __name__ == '__main__':
    main()
