#!/usr/bin/env python3
"""step1 结构分析：色相分族 + 连通域形状 + 网格线检测，弄清布局与 note 形态。"""
import numpy as np
from PIL import Image
from scipy import ndimage

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"
import os
p = os.path.join(SRC, "IN", "996.李化禹.png")
im = Image.open(p).convert("RGBA")
a = np.asarray(im).astype(np.int16)
H, W = a.shape[:2]
r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
solid = al > 0

mx = np.maximum(np.maximum(r, g), b)
mn = np.minimum(np.minimum(r, g), b)
sat = mx - mn

gray = solid & (sat <= 16)          # 灰系（含白）
colored = solid & (sat > 16)

print(f"W={W} H={H}")
print(f"gray px={gray.sum()}  colored px={colored.sum()}")

# 色相分桶（只看彩色像素）
import colorsys
hsv_h = np.zeros((H, W), np.float32)
rr, gg, bb = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)
mx_f = np.maximum(np.maximum(rr, gg), bb); mn_f = np.minimum(np.minimum(rr, gg), bb)
d = mx_f - mn_f + 1e-6
h = np.where(mx_f == rr, ((gg - bb) / d) % 6, np.where(mx_f == gg, (bb - rr) / d + 2, (rr - gg) / d + 4)) * 60
bins = {}
mask_c = colored
hh = h[mask_c]
for lo, hi, name in [(0, 30, "red"), (30, 90, "yellow"), (90, 150, "green"),
                     (150, 210, "cyan"), (210, 270, "blue"), (270, 330, "purple"), (330, 360, "red2")]:
    m = (hh >= lo) & (hh < hi)
    if m.sum() > 0:
        bins[name] = int(m.sum())
print("hue bins:", bins)

# 每个彩色色相族中取最常见精确颜色
for lo, hi, name in [(30, 90, "yellow"), (150, 210, "cyan"), (90, 150, "green"), (270, 330, "purple"), (330, 360, "magenta")]:
    m = colored & (h >= lo) & (h < hi)
    if m.sum() == 0:
        continue
    px = np.stack([r[m], g[m], b[m]], 1)
    from collections import Counter
    cnt = Counter(map(tuple, px))
    top = cnt.most_common(6)
    print(f"--- {name}: {m.sum()} px, top colors: {[(c, n) for c, n in top]}")

# 网格线检测：逐列统计灰像素数，逐行统计灰像素数
graycount_col = gray.sum(axis=0)
graycount_row = gray.sum(axis=1)
# 垂直线：列灰像素 > 30% 高
vlines = np.where(graycount_col > H * 0.3)[0]
hlines = np.where(graycount_row > W * 0.3)[0]
def group(idxs):
    out = []
    for i in idxs:
        if out and i - out[-1][-1] <= 2:
            out[-1].append(i)
        else:
            out.append([i])
    return [int(np.mean(g_)) for g_ in out]
vg = group(vlines); hg = group(hlines)
print(f"v-grid lines (x): {vg[:40]}  ... total {len(vg)}")
print(f"v spacing diffs: {[vg[i+1]-vg[i] for i in range(min(30,len(vg)-1))]}")
print(f"h-grid lines (y): {hg[:40]}  ... total {len(hg)}")
print(f"h spacing diffs: {[hg[i+1]-hg[i] for i in range(min(30,len(hg)-1))]}")

# 白色像素 (248,248,248) 的分布：是网格还是 note？
white = solid & (r >= 240) & (g >= 240) & (b >= 240) & (sat <= 16)
white_col = white.sum(axis=0)
print("white col peaks:", np.where(white_col > H * 0.3)[0][:20])
white_row = white.sum(axis=1)
print("white row peaks:", np.where(white_row > W * 0.3)[0][:20])
