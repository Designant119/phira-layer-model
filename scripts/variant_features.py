#!/usr/bin/env python3
"""变体特征提取：对全部 chartimg 提取布局/配色特征，用于变体聚类。内存友好（uint8，分行处理）。"""
import os, sys, json
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"
OUT = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work/variant_features.json"

def gray_runs_per_row(a, minlen):
    """返回 {(x0,x1): count} 灰线段统计（逐行），只统计长度>=minlen 的段。"""
    H, W = a.shape[:2]
    r = a[..., 0].astype(np.int16); g = a[..., 1].astype(np.int16); b = a[..., 2].astype(np.int16)
    al = a[..., 3]
    gray = (np.abs(r - g) <= 6) & (np.abs(g - b) <= 6) & (al >= 40) & (r < 235) & (r > 100)
    del r, g, b
    segs = {}
    rowcolors = {}
    for y in range(H):
        row = gray[y]
        if row.sum() < minlen:
            continue
        idx = np.where(row)[0]
        cuts = np.where(np.diff(idx) > 3)[0]
        st = np.r_[idx[0], idx[cuts + 1]]; en = np.r_[idx[cuts], idx[-1]] + 1
        for s, e in zip(st, en):
            if e - s >= minlen:
                key = (int(s), int(e - s))
                segs[key] = segs.get(key, 0) + 1
                # 记录该段中心像素颜色
                c = a[y, (s + e) // 2]
                ck = tuple(int(v) for v in c[:3]) + (int(c[3]),)
                rowcolors.setdefault(key, {})
                rowcolors[key][ck] = rowcolors[key].get(ck, 0) + 1
    return segs, rowcolors

def features(diff, fn):
    a = np.asarray(Image.open(os.path.join(SRC, diff, fn)).convert("RGBA"))
    H, W = a.shape[:2]
    al = a[..., 3]
    f = dict(diff=diff, file=fn, W=W, H=H, nonempty=float((al > 0).mean()))
    segs, rowcolors = gray_runs_per_row(a, 449)
    # 面板 x0：按起点聚类
    starts = sorted(segs)
    panels = []
    for s, L in starts:
        if panels and s - panels[-1]['x0'] <= 2:
            panels[-1]['n'] += segs[(s, L)]; panels[-1]['L'].add(L)
        else:
            panels.append(dict(x0=s, n=segs[(s, L)], L={L}))
    for p in panels:
        p['L'] = sorted(p['L'])
    f['n_panels'] = len(panels)
    f['panel_x0'] = [p['x0'] for p in panels]
    f['panel_pitch'] = [int(b - a_) for a_, b in zip(f['panel_x0'][1:], f['panel_x0'])]
    f['plot_widths'] = sorted({L for p in panels for L in p['L']})
    # 线颜色
    colcount = {}
    for key, cc in rowcolors.items():
        for c, n in cc.items():
            colcount[c] = colcount.get(c, 0) + n
    f['line_colors'] = sorted(colcount.items(), key=lambda kv: -kv[1])[:4]
    # 行位置（用于验证 96/384 节距）：取最长面板的段出现的行
    # 配色：对非透明像素的量化颜色直方图
    m = al > 0
    px = a[m][:, :3]
    q = (px // 4 * 4).astype(np.int32)
    keys = q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2]
    u, cnt = np.unique(keys, return_counts=True)
    order = np.argsort(-cnt)[:40]
    f['palette'] = [(int(u[i] // 65536) * 1, int((u[i] // 256) % 256), int(u[i] % 256), int(cnt[i])) for i in order]
    # 关键色像素数（宽松匹配）
    def near(c, tol):
        return int((np.abs(px.astype(np.int16) - np.array(c)).max(-1) <= tol).sum())
    f['n_tap'] = near((0, 192, 255), 12)
    f['n_drag'] = near((255, 253, 133), 8)
    f['n_flick'] = near((253, 40, 79), 14)
    f['n_glow'] = near((255, 255, 186), 10) + near((255, 255, 102), 10)
    f['n_holdhl_yellow'] = near((255, 255, 0), 12)
    f['n_body'] = near((160, 234, 255), 14)
    # 右侧标签列：每个面板右边距内白色文字像素的 x 聚类
    r16 = a[..., 0].astype(np.int16); g16 = a[..., 1].astype(np.int16); b16 = a[..., 2].astype(np.int16)
    white = (r16 >= 200) & (g16 >= 200) & (b16 >= 200) & (al >= 100)
    del r16, g16, b16
    labcols = []
    x0s = f['panel_x0']
    for i, x0 in enumerate(x0s):
        xe = x0s[i + 1] if i + 1 < len(x0s) else W
        sub = white[:, x0 + 452:xe]
        colsum = sub.sum(0)
        xs = np.where(colsum > 0)[0]
        groups = []
        for x in xs:
            if groups and x - groups[-1][-1] <= 6: groups[-1].append(x)
            else: groups.append([x])
        groups = [gr for gr in groups if len(gr) >= 3]
        labcols.append(len(groups))
    f['right_label_cols'] = labcols
    # 左侧标签列
    f['left_label'] = int(white[:, :60].sum())
    f['footer_white'] = int(white[H - 40:, 60:400].sum())
    # 页脚 BPM 文字区域行范围
    rows = np.where(white[H - 60:, 60:400].sum(1) > 0)[0]
    f['footer_rows'] = [int(H - 60 + rows.min()), int(H - 60 + rows.max())] if len(rows) else None
    del white
    # 线的行位置（第一个面板）
    if x0s:
        x0 = x0s[0]; sub = al[:, x0:x0 + 451] > 0
        rs = sub.sum(1)
        rows = np.where(rs >= 400)[0]
        groups = []
        for y in rows:
            if groups and y - groups[-1][-1] <= 1: groups[-1].append(y)
            else: groups.append([y])
        yc = [round(float(np.mean(g)), 1) for g in groups]
        f['line_rows_first'] = yc[:12]
        f['line_rows_last'] = yc[-4:]
        f['n_lines'] = len(yc)
        d = np.diff(yc)
        f['line_gaps'] = [int(v) for v in d[:10]]
    return f

if __name__ == "__main__":
    # 断点续跑：已有结果按 (diff,file) 跳过，逐张落盘
    done = {}
    if os.path.exists(OUT):
        try:
            for f in json.load(open(OUT)):
                if 'error' not in f:
                    done[(f['diff'], f['file'])] = f
        except Exception:
            done = {}
    files = []
    for d in ['IN', 'AT']:
        for fn in sorted(os.listdir(os.path.join(SRC, d))):
            if fn.endswith('.png'):
                files.append((d, fn))
    if len(sys.argv) > 1:
        files = files[:int(sys.argv[1])]
    out = [done[k] for k in sorted(done)]
    todo = [(d, fn) for d, fn in files if (d, fn) not in done]
    print(f"resume: {len(done)} done, {len(todo)} todo", file=sys.stderr, flush=True)
    def flush():
        json.dump(out, open(OUT, 'w'), ensure_ascii=False)
    for i, (d, fn) in enumerate(todo):
        try:
            out.append(features(d, fn))
        except Exception as e:
            out.append(dict(diff=d, file=fn, error=repr(e)))
        if i % 10 == 0:
            print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)
        flush()
    print("written", OUT, len(out))
