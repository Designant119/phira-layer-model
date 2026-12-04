#!/usr/bin/env python3
"""step1b: 按颜色签名给所有彩色连通域分类，统计全图元素类型清单。"""
import sys, os
import numpy as np
from PIL import Image
from scipy import ndimage
from collections import Counter, defaultdict

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"

def near(rgb, c, tol=12):
    return (np.abs(rgb[..., 0] - c[0]) <= tol) & (np.abs(rgb[..., 1] - c[1]) <= tol) & (np.abs(rgb[..., 2] - c[2]) <= tol)

def classify(a):
    r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    sat = mx - mn
    solid = al > 0
    colored = solid & (sat > 24)
    lab, n = ndimage.label(colored, structure=np.ones((3, 3)))
    objs = ndimage.find_objects(lab)
    sig = {
        'tapA':    near(a, (0, 192, 255), 10),
        'edgeA':   near(a, (210, 255, 255), 10),
        'coreB':   near(a, (1, 192, 252), 10),
        'edgeB':   near(a, (195, 243, 255), 10),
        'pink':    near(a, (255, 135, 160), 12),
        'yfill':   near(a, (255, 253, 133), 10),
        'yrim':    near(a, (255, 255, 186), 10),
        'ybright': near(a, (247, 252, 75), 20) | near(a, (255, 255, 86), 14),
        'body':    near(a, (202, 243, 255), 12) | near(a, (189, 239, 255), 12) | near(a, (161, 234, 255), 12),
    }
    rows = []
    for i, sl in enumerate(objs, 1):
        m = lab[sl] == i
        npx = int(m.sum())
        ys, xs = sl
        fr = {}
        for k, sm in sig.items():
            c = int((sm[sl] & m).sum())
            if c:
                fr[k] = c
        # 主体色
        px = a[sl][..., :3][m]
        cnt = Counter(map(tuple, px.tolist()))
        dom = cnt.most_common(3)
        rows.append(dict(id=i, x0=xs.start, x1=xs.stop, y0=ys.start, y1=ys.stop,
                         w=xs.stop - xs.start, h=ys.stop - ys.start, npx=npx, fr=fr, dom=dom))
    return rows

def label_of(c):
    fr = c['fr']; n = c['npx']
    def f(k): return fr.get(k, 0) / n
    w, h = c['w'], c['h']
    if f('pink') > 0.05 or 'pink' in fr:
        return 'FLICK'
    if 'coreB' in fr and f('coreB') > 0.05:
        return 'CAPSULE_B'          # 黄框 + 青(1,192,252) 核
    if 'tapA' in fr and f('tapA') > 0.08 and h <= 6:
        return 'TAP_A'
    if 'yfill' in fr and f('yfill') > 0.3 and h <= 6:
        return 'YBAR'               # 黄色细条
    if 'body' in fr and h >= 20:
        return 'HBODY'              # 渐变长条
    if 'yrim' in fr or 'ybright' in fr:
        return 'YRIM_OTHER'
    if 'tapA' in fr:
        return 'CYAN_OTHER'
    return 'OTHER'

if __name__ == "__main__":
    diff, fn = sys.argv[1], sys.argv[2]
    a = np.asarray(Image.open(os.path.join(SRC, diff, fn)).convert("RGBA")).astype(np.int16)
    rows = classify(a)
    by = defaultdict(list)
    for c in rows:
        by[label_of(c)].append(c)
    print(f"{diff}/{fn}: total comps={len(rows)}")
    for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        ws = Counter((c['w'] // 4 * 4, c['h'] // 4 * 4) for c in v)
        print(f"  {k:12s} n={len(v):5d}  size buckets={ws.most_common(6)}")
    # 非 TAP/CAPSULE/FLICK/YBAR 的明细
    for k in by:
        if k in ('TAP_A', 'CAPSULE_B', 'FLICK', 'YBAR'):
            continue
        print(f"\n--- {k} samples (up to 12):")
        for c in by[k][:12]:
            print(f"   x[{c['x0']},{c['x1']}) y[{c['y0']},{c['y1']}) w={c['w']} h={c['h']} n={c['npx']} fr={c['fr']} dom={c['dom']}")
