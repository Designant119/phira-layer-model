#!/usr/bin/env python3
"""布局探测：找横向灰线段 (beat/measure line) → 推面板 x 范围 / 行距 / 列距。"""
import sys, os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"

def gray_line_mask(a):
    r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    isgray = (np.abs(r - g) <= 6) & (np.abs(g - b) <= 6)
    return isgray & (al > 40) & (r < 235) & (r > 100)

def segments(a):
    """每行找灰线段，返回 {(y0,y1): [(x0,x1),...]}"""
    m = gray_line_mask(a)
    H, W = m.shape
    segs = {}
    for y in range(H):
        row = m[y]
        if row.sum() < 100:
            continue
        idx = np.where(row)[0]
        # 分段：间隔 > 3 视为断开
        cuts = np.where(np.diff(idx) > 3)[0]
        starts = np.r_[idx[0], idx[cuts + 1]]
        ends = np.r_[idx[cuts], idx[-1]] + 1
        lst = [(int(s), int(e)) for s, e in zip(starts, ends) if e - s > 100]
        if lst:
            segs[y] = lst
    return segs

def probe(diff, fn, verbose=True):
    a = np.asarray(Image.open(os.path.join(SRC, diff, fn)).convert("RGBA")).astype(np.int16)
    H, W = a.shape[:2]
    segs = segments(a)
    ys = sorted(segs)
    # 把相邻行合并成线 (同一组 x 范围)
    lines = []
    for y in ys:
        if lines and y - lines[-1]['y1'] <= 1 and len(segs[y]) == len(lines[-1]['segs']):
            lines[-1]['y1'] = y + 1
        else:
            lines.append(dict(y0=y, y1=y + 1, segs=segs[y]))
    if verbose:
        print(f"== {diff}/{fn} size={W}x{H}  n_lines={len(lines)}")
        # 列范围：取最常见的 segs 模式
        from collections import Counter
        pat = Counter(tuple(s['segs']) for s in lines)
        for p, n in pat.most_common(3):
            print(f"   seg pattern x{n}: {p[:14]}")
            xs0 = [s[0] for s in p]; xs1 = [s[1] for s in p]
            if len(xs0) > 1:
                print(f"      pitch(start)={np.diff(xs0)[:12]}  plot width={np.array(xs1)-np.array(xs0)}")
        # 行位置
        ycen = [(l['y0'] + l['y1']) / 2 for l in lines]
        print(f"   line y (first 14): {ycen[:14]}")
        print(f"   line y (last 6): {ycen[-6:]}")
        d = np.diff(ycen)
        print(f"   y gaps: {d[:20]}")
    return a, lines

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        d, f = arg.split("/", 1)
        probe(d, f)
