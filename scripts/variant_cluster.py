#!/usr/bin/env python3
"""变体聚类：按 高度 / 绘图区宽 / 面板列距类 / 页脚 / 配色存在性 / 线色 分组，输出每变体数量与样本。"""
import json, sys
from collections import Counter, defaultdict

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
feats = json.load(open(f"{WORK}/variant_features.json"))

def key(f):
    if 'error' in f:
        return ('ERROR', f['file'])
    pitches = tuple(sorted({(p if p > 0 else -p) for p in f.get('panel_pitch', [])}))
    pitch_cls = tuple(sorted({'600' if p == 600 else 'wide' for p in pitches}))
    lc = f.get('line_colors', [])
    beat_color = lc[0][0][:3] if lc else None
    pal = (f['n_tap'] > 50, f['n_drag'] > 20, f['n_flick'] > 5, f['n_glow'] > 50, f['n_body'] > 50, f['n_holdhl_yellow'] > 20)
    return (f['H'], tuple(f.get('plot_widths', [])), pitch_cls, bool(f.get('footer_rows')), tuple(int(v) for v in pal), tuple(beat_color) if beat_color else None)

groups = defaultdict(list)
for f in feats:
    groups[key(f)].append(f)

rows = []
for k, fs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    H, pw, pc, foot, pal, bc = k if k[0] != 'ERROR' else (None,)*6
    in_ = sum(1 for f in fs if f['diff'] == 'IN'); at = len(fs) - in_
    widths = Counter(f['W'] for f in fs)
    rl = Counter(tuple(f.get('right_label_cols', [])) for f in fs)
    rows.append(dict(H=H, plot_widths=list(pw or []), pitch_cls=list(pc or []), footer=foot, palette=list(pal or []), beat_color=list(bc or []),
                     n=len(fs), IN=in_, AT=at, samples=[(f['diff'], f['file']) for f in fs[:6]],
                     n_panels=Counter(f.get('n_panels') for f in fs).most_common(3),
                     line_gap_ok=sum(1 for f in fs if f.get('line_gaps') and all(g in (95, 96) for g in f['line_gaps'])),
                     line_rows_ok=sum(1 for f in fs if f.get('line_rows_last') and abs(f['line_rows_last'][-1] - (f['H'] - 1)) <= 1)))
    print(f"== variant H={H} plot_w={list(pw or [])} pitch={list(pc or [])} footer={foot} pal={list(pal or [])} line={list(bc or [])}  n={len(fs)} (IN {in_}/AT {at})")
    print(f"   n_panels={rows[-1]['n_panels']}  line_gaps96:{rows[-1]['line_gap_ok']}/{len(fs)}  last_line_at_bottom:{rows[-1]['line_rows_ok']}/{len(fs)}")
    print(f"   samples: {rows[-1]['samples']}")
json.dump(rows, open(f"{WORK}/variant_clusters.json", 'w'), ensure_ascii=False, indent=1)
print('total', len(feats), 'groups', len(groups))
