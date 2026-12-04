#!/usr/bin/env python3
"""step4: 用 step3_notes.csv 训练 x 位置模型。
任务：给定历史 note（x/类型/多押/时间差）+ 当前 note 的类型与时序，预测当前 note 的 x（离散桶）。
切分：按歌曲分组（曲名 = 文件名第一个 '.' 之前），同曲 IN/AT 不跨集。
"""
import sys, json, time, math
import numpy as np, pandas as pd, torch, torch.nn as nn
from collections import Counter

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
BIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5     # 桶宽(格)
K = 8
TYPES = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
XB_MIN, XB_MAX = -8.0, 8.0
C = int(round((XB_MAX - XB_MIN) / BIN))

def to_bin(x):
    return np.clip(((x - XB_MIN) / BIN).astype(int), 0, C - 1)

def build(df):
    df = df.sort_values(['file', 'beat', 'x']).reset_index(drop=True)
    bpm = {}
    feats = []; ys = []; meta = []
    grp = df.groupby(['diff', 'file'], sort=False)
    all_rows = []
    for (dif, fname), g in grp:
        g = g.reset_index(drop=True)
        n = len(g)
        if n < 2: continue
        x = g['x'].values; t = g['type'].map(TYPES).values; m = g['multi'].values.astype(float); b = g['beat'].values
        is_at = 1.0 if dif == 'AT' else 0.0
        for i in range(1, n):
            f = []
            for j in range(1, K + 1):
                if i - j >= 0:
                    k = i - j
                    db = min(b[i] - b[k], 8.0) / 8.0
                    f += [x[k] / 8, t[k] == 0, t[k] == 1, t[k] == 2, t[k] == 3, m[k], db, float(b[i] == b[k])]
                else:
                    f += [0, 0, 0, 0, 0, 0, 1.0, 0]
            hist = x[max(0, i - 4):i]
            ctx_mean = hist.mean() / 8 if len(hist) else 0.0
            ctx_std = hist.std() / 8 if len(hist) else 0.0
            db1 = min(b[i] - b[i - 1], 8.0) / 8.0
            f += [t[i] == 0, t[i] == 1, t[i] == 2, t[i] == 3, db1, float(b[i] == b[i - 1]), is_at, ctx_mean, ctx_std]
            feats.append(f); ys.append(to_bin(x[i:i + 1])[0])
            all_rows.append(dict(file=fname, type=g['type'][i], same_time=bool(b[i] == b[i - 1]), x_prev=x[i - 1], x=x[i], beat=b[i]))
    X = np.array(feats, dtype=np.float32); y = np.array(ys, dtype=np.int64)
    return X, y, pd.DataFrame(all_rows)

def metrics(y_true, y_pred, C):
    d = np.abs(y_true - y_pred)
    return dict(top1=float((d == 0).mean()), pm1=float((d <= 1).mean()), pm2=float((d <= 2).mean()), n=int(len(y_true)))

def main():
    df = pd.read_csv(f"{WORK}/step3_notes.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42)
    rng.shuffle(songs)
    n_test = max(1, int(len(songs) * 0.2))
    test_songs = set(songs[:n_test])
    df['is_test'] = df['song'].isin(test_songs)
    X, y, meta = build(df)
    test_song = df.drop_duplicates('file').set_index('file')['song'].isin(test_songs)
    test_mask = test_song.loc[meta['file']].values.astype(bool)
    Xtr, ytr, Xte, yte = X[~test_mask], y[~test_mask], X[test_mask], y[test_mask]
    meta_te = meta[test_mask].reset_index(drop=True)
    print(f"bin={BIN} C={C} songs={len(songs)} (test {len(test_songs)}) train={len(ytr)} test={len(yte)} feats={X.shape[1]}")
    # ---------- 基线 ----------
    res = {}
    pb = to_bin(meta_te['x_prev'].values)
    res['baseline_stay(prev x)'] = metrics(yte, pb, C)
    mode = Counter(ytr.tolist()).most_common(1)[0][0]
    res['baseline_global_mode'] = metrics(yte, np.full_like(yte, mode), C)
    # per (type, same_time) mode
    tr_types = df[~test_mask]['type'].values if False else None
    yp = np.zeros_like(yte)
    tr_meta = meta[~test_mask].reset_index(drop=True)
    for (tp, st), idx in meta_te.groupby(['type', 'same_time']).groups.items():
        sel = (tr_meta['type'] == tp) & (tr_meta['same_time'] == st)
        md = Counter(ytr[sel.values].tolist()).most_common(1)[0][0] if sel.any() else mode
        yp[list(idx)] = md
    res['baseline_type_mode'] = metrics(yte, yp, C)
    # ---------- MLP ----------
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, C))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr); Xte_t = torch.from_numpy(Xte)
    epochs = 60; bs = 2048; N = len(Xtr_t)
    t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(); out = model(Xtr_t[idx]); loss = lossf(out, ytr_t[idx]); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pr = model(Xte_t).argmax(1).numpy()
        print(f"epoch {ep+1} loss {tot/N:.4f} test top1 {(pr == yte).mean():.4f} pm1 {(np.abs(pr-yte)<=1).mean():.4f} {time.time()-t0:.0f}s", flush=True)
    model.eval()
    with torch.no_grad():
        logits = model(Xte_t).numpy()
    pr = logits.argmax(1)
    res['MLP'] = metrics(yte, pr, C)
    # 分类型 / 同时刻
    by = {}
    for tp in ['Tap', 'Drag', 'Hold', 'Flick']:
        sel = (meta_te['type'] == tp).values
        by[tp] = metrics(yte[sel], pr[sel], C)
        by[tp + '_baseline_stay'] = metrics(yte[sel], pb[sel], C)
    sel = meta_te['same_time'].values
    by['same_time'] = metrics(yte[sel], pr[sel], C); by['diff_time'] = metrics(yte[~sel], pr[~sel], C)
    out = dict(bin=BIN, C=C, n_train=int(len(ytr)), n_test=int(len(yte)), n_songs=len(songs), n_test_songs=len(test_songs),
               epochs=epochs, results=res, breakdown=by)
    json.dump(out, open(f"{WORK}/step4_model_bin{BIN}.json", 'w'), indent=1)
    torch.save(model.state_dict(), f"{WORK}/tmp/mlp_bin{BIN}.pt")
    print(json.dumps(res, indent=1)); print(json.dumps(by, indent=1))

if __name__ == "__main__":
    main()
