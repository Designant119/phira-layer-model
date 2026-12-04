#!/usr/bin/env python3
"""zz_diag_common: 诊断脚本共用的数据加载。严格复用 step4h 的 build() 与划分，保证同口径。"""
import sys
import numpy as np, pandas as pd

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
sys.path.insert(0, f"{WORK}/scripts")
from step4h_prevgroup import build, TYPES, to_bin  # noqa: E402

C = 16
K_NEXT = 4
# build() 的 99 维里所有「含 x」的列：历史 x、hist 均值/标准差、同类型上一位置、dx、上一组/同组统计、pad
X_COLS = sorted(set(range(0, 64, 8)) | {71, 72, 73, 75, 76, 79, 80, 81, 82, 85, 86, 87, 88, 89, 91, 92, 93, 94})
SKEL_COLS = [i for i in range(99) if i not in X_COLS]
assert len(X_COLS) == 26 and len(SKEL_COLS) == 73


def load_all(csv="step3_notes.csv"):
    df = pd.read_csv(f"{WORK}/{csv}")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    test_songs = set(songs[:max(1, int(len(songs) * 0.2))])
    X, meta = build(df)
    te = meta['song'].isin(test_songs).values
    return df, X, meta, te, test_songs


def chart_struct(df, test_songs):
    """按 build() 的同一顺序遍历谱面，返回：
    charts{key: dict}  —— 每张谱的 note 数组与分组结构
    aux                —— 与 meta 行对齐的辅助数组（每行对应谱内第 i 个 note, i>=1）
    present (8 维)     —— 只依赖当前时刻骨架、不含 x：hold 时长 / 正在持续的其他 hold 数 / 组大小 / 组内排在我之后的数量 / 组内其他 note 的类型构成
    future  (35 维)    —— 依赖未来骨架、不含 x：后 4 个 note 的 (类型, 多押, dt, 同刻) + 下一组 (大小, 类型构成, dt) + 下一 note 的 hold 时长
    """
    charts = {}
    P, F, xprev2, gid, ng_all, key_of_row, i_of_row = [], [], [], [], [], [], []
    for (dif, fname), g in df.groupby(['diff', 'file'], sort=False):
        g = g.sort_values(['beat', 'x']).reset_index(drop=True)
        n = len(g)
        if n < 2:
            continue
        b = g['beat'].values; x = g['x'].values; t = g['type'].map(TYPES).values
        m = g['multi'].values.astype(float); tail = g['tail_beat'].values
        starts = np.r_[0, np.where(b[1:] != b[:-1])[0] + 1]; ends = np.r_[starts[1:], n]
        gid_a = np.repeat(np.arange(len(starts)), ends - starts); ng = len(starts)
        onehot = np.eye(4)[t]
        comp_g = np.stack([np.bincount(gid_a, weights=onehot[:, c], minlength=ng) for c in range(4)], 1)  # ng x 4
        gsz = ends - starts
        # hold：时长 + 当前时刻正在持续的其他 hold 数
        is_h = (t == 2); tail0 = np.nan_to_num(tail, nan=0.0)
        hl = np.where(is_h, np.clip(tail0 - b, 0, 8), 0.0) / 8.0
        n_act = np.zeros(n)
        if is_h.any():
            cover = (b[:, None] >= b[is_h][None, :] - 1e-9) & (b[:, None] < tail0[is_h][None, :] - 1e-9)
            n_act = np.clip(cover.sum(1) - is_h, 0, 3) / 3.0
        gafter = np.zeros(n)
        for s, e in zip(starts, ends):
            gafter[s:e] = np.arange(e - s)[::-1]
        pres = np.zeros((n, 8))
        pres[:, 0] = hl; pres[:, 1] = n_act; pres[:, 2] = np.minimum(gsz, 4)[gid_a] / 4.0
        pres[:, 3] = np.minimum(gafter, 4) / 4.0
        pres[:, 4:8] = np.minimum(comp_g[gid_a] - onehot, 2) / 2.0
        fut = np.zeros((n, 7 * K_NEXT + 7))
        for j in range(1, K_NEXT + 1):
            k = np.arange(n) + j; ok = k < n; kk = np.clip(k, 0, n - 1); o = 7 * (j - 1)
            fut[ok, o:o + 4] = onehot[kk[ok]]; fut[ok, o + 4] = m[kk[ok]]
            fut[ok, o + 5] = np.minimum(b[kk[ok]] - b[ok], 8) / 8.0; fut[ok, o + 6] = (b[kk[ok]] == b[ok])
            fut[~ok, o + 5] = 1.0
        o = 7 * K_NEXT
        has = (gid_a + 1) < ng; nf = np.where(has, gid_a + 1, 0)           # 逐 note：下一组的组号（末组无）
        fut[:, o] = np.where(has, np.minimum(gsz, 4)[nf] / 4.0, 0)
        fut[:, o + 1:o + 5] = np.where(has[:, None], np.minimum(comp_g[nf], 4) / 4.0, 0)
        fut[:, o + 5] = np.where(has, np.minimum(b[starts[nf]] - b, 8) / 8.0, 1.0)
        k = np.arange(n) + 1; ok = k < n; kk = np.clip(k, 0, n - 1)
        fut[:, o + 6] = np.where(ok, hl[kk], 0.0)
        charts[(dif, fname)] = dict(x=x, b=b, t=t, m=m, starts=starts, ends=ends, gid=gid_a,
                                    is_test=fname.split('.')[0] in test_songs, hl=hl,
                                    gafter=gafter.astype(int), gsz=gsz)
        P.append(pres[1:]); F.append(fut[1:]); gid.append(gid_a[1:]); ng_all.append(np.full(n - 1, ng))
        xprev2.append(np.r_[np.nan, x[:-2]][1:])
        key_of_row.extend([(dif, fname)] * (n - 1)); i_of_row.extend(range(1, n))
    keys = np.empty(len(key_of_row), dtype=object); keys[:] = key_of_row   # 保持元组，避免被摊成二维
    aux = dict(xprev2=np.concatenate(xprev2), gid=np.concatenate(gid), ng=np.concatenate(ng_all),
               key=keys, i=np.array(i_of_row))
    return charts, aux, np.concatenate(P).astype(np.float32), np.concatenate(F).astype(np.float32)
