#!/usr/bin/env python3
"""step1: 连通域分类。把非灰(彩色)像素做连通域，统计每个域的 bbox / 主色，归纳元素类型。"""
import sys, os
import numpy as np
from PIL import Image
from scipy import ndimage
from collections import Counter

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"

def load(diff, fn):
    im = Image.open(os.path.join(SRC, diff, fn)).convert("RGBA")
    return np.asarray(im).astype(np.int16)

def color_classes(a):
    r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    sat = mx - mn
    solid = al > 0
    colored = solid & (sat > 24)
    return colored, solid

def dominant_colors(sub_rgb, sub_alpha, n=4):
    m = sub_alpha > 0
    px = sub_rgb[m]
    if len(px) == 0:
        return []
    cnt = Counter(map(tuple, px.tolist()))
    return cnt.most_common(n)

def analyze(a, region=None, label=""):
    H, W = a.shape[:2]
    colored, solid = color_classes(a)
    if region:
        x0, y0, x1, y1 = region
        cm = np.zeros_like(colored); cm[y0:y1, x0:x1] = colored[y0:y1, x0:x1]
    else:
        cm = colored
    lab, n = ndimage.label(cm, structure=np.ones((3, 3)))
    objs = ndimage.find_objects(lab)
    out = []
    for i, sl in enumerate(objs, 1):
        ys, xs = sl
        h = ys.stop - ys.start; w = xs.stop - xs.start
        cnt = (lab[sl] == i).sum()
        dom = dominant_colors(a[sl][..., :3], a[sl][..., 3])
        out.append(dict(id=i, x0=xs.start, x1=xs.stop, y0=ys.start, y1=ys.stop, w=w, h=h, npx=int(cnt), dom=dom))
    return out

if __name__ == "__main__":
    diff, fn = sys.argv[1], sys.argv[2]
    a = load(diff, fn)
    comps = analyze(a)
    print(f"{diff}/{fn}: {len(comps)} colored components")
    # 按 (w,h) 分桶，看典型尺寸
    buckets = Counter()
    for c in comps:
        buckets[(c['w'] // 4 * 4, c['h'] // 2 * 2)] += 1
    print("size buckets (w,h)->count (top 30):")
    for k, v in buckets.most_common(30):
        print("  ", k, v)
    # 面板2 (x 665..1115, y 0..900) 内的组件明细
    print("\npanel2 components (x 600..1200, y 0..400):")
    for c in comps:
        if 600 <= c['x0'] <= 1200 and c['y0'] < 400:
            print(f"  x[{c['x0']},{c['x1']}) y[{c['y0']},{c['y1']}) w={c['w']} h={c['h']} n={c['npx']} dom={c['dom']}")
