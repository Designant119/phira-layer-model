#!/usr/bin/env python3
"""step1: 对若干张图做精确 RGB 直方图（只统计 alpha>0 的像素），找 note 主体色。"""
import sys, os, json
from collections import Counter
from PIL import Image
import numpy as np

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"

files = [
    ("IN", "996.李化禹.png"),
    ("IN", "000AinSophAur.Yumeji.png"),
    ("IN", "70MinutesFighters.かたぎり.png"),
    ("IN", "AboutTheUniverse.SOTUIMissIonary.png"),
    ("AT", "996.李化禹.png"),
]

def qclean(c):
    return tuple(int(round(v)) for v in c)

for diff, fn in files:
    p = os.path.join(SRC, diff, fn)
    if not os.path.exists(p):
        # 文件名可能有细微差别，模糊找一下
        base = fn.split(".")[0]
        cand = [f for f in os.listdir(os.path.join(SRC, diff)) if f.startswith(base)]
        if not cand:
            print(f"MISS {p}")
            continue
        p = os.path.join(SRC, diff, cand[0])
        fn = cand[0]
    im = Image.open(p).convert("RGBA")
    a = np.asarray(im)
    rgb = a[..., :3].reshape(-1, 3)
    alpha = a[..., 3].reshape(-1)
    m = alpha > 0
    rgb = rgb[m]
    # 量化到 8 的倍数看聚类
    q = (rgb // 8 * 8)
    cnt = Counter(map(tuple, q))
    print(f"== {diff}/{fn} size={im.size} nontransparent={m.sum()} ({m.mean()*100:.2f}%)")
    for c, n in cnt.most_common(18):
        print(f"   {c}  n={n}")
    print()
