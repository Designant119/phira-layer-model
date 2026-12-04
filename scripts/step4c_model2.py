#!/usr/bin/env python3
"""step4c: 加镜像增强 + 便宜特征，桶宽 1.0（16 类）。
新增特征：同类型上一位置x、距同类型上一 note 的 dt、dx1、dx2、小节相位、拍内细分。
镜像增强：每首歌 x -> -x 复制一份。
"""
import sys, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from collections import Counter

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
BIN = 1.0
K = 8
TYPES = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
XB_MIN, XB_MAX = -8.0, 8.0
C = int(round((XB_MAX - XB_MIN) / BIN))

def to_bin(x):
    return np.clip(((x - XB_MIN) / BIN).astype(int), 0, C - 1)

def build_one(x, t, m, b, is_at, bpm_bar=4.0):
    """给一首歌生成特征。x 已是当前方向（可被镜像过）。"""
    n = len(x)
    feats, rows = [], []
    last_same = {0: None, 1: None, 2: None, 3: None}
    for i in range(1, n):
        f = []
        for j in range(1, K + 1):
            if i - j >= 0:
                k = i - j
                f += [x[k]/8, t[k]==0, t[k]==1, t[k]==2, t[k]==3, m[k], min(b[i]-b[k],8.0)/8.0, float(b[i]==b[k])]
            else:
                f += [0,0,0,0,0,0,1.0,0]
        hist = x[max(0,i-4):i]
        f += [t[i]==0, t[i]==1, t[i]==2, t[i]==3, min(b[i]-b[i-1],8.0)/8.0, float(b[i]==b[i-1]), is_at,
              hist.mean()/8 if len(hist) else 0.0, hist.std()/8 if len(hist) else 0.0]
        # ---- 新特征 ----
        prevs = last_same.get(int(t[i]), None)
        if prevs is not None:
            px, pb = prevs
            f += [px/8, min(b[i]-pb, 8.0)/8.0]
        else:
            f += [0.0, 1.0]
        dx1 = (x[i-1]-x[i-2])/8 if i >= 2 else 0.0
        dx2 = (x[i-2]-x[i-3])/8 if i >= 3 else 0.0
        f += [dx1, dx2]
        ph = b[i] % bpm_bar
        f += [ph / bpm_bar]
        sub = (b[i] * 4.0) % 1.0
        f += [sub]                    # 0=整拍 0.25/0.5/0.75=四分之一拍
        feats.append(f)
        rows.append(dict(i=i, type_t=t[i], same_time=bool(b[i]==b[i-1]), x_true=x[i], x_prev=x[i-1], beat=b[i]))
        last_same[int(t[i])] = (x[i], b[i])
    return feats, rows

def main():
    df = pd.read_csv(f"{WORK}/step3_notes.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    n_test = max(1, int(len(songs)*0.2)); test_songs = set(songs[:n_test])

    Xtr_list, ytr_list = [], []
    Xte, yte, meta_te = None, None, []
    t0 = time.time()
    for (dif, fname), g in df.groupby(['diff','file'], sort=False):
        g = g.sort_values(['beat','x']).reset_index(drop=True)
        if len(g) < 2: continue
        x = g['x'].values.copy(); t = g['type'].map(TYPES).values
        m = g['multi'].values.astype(float); b = g['beat'].values.copy()
        is_at = 1.0 if dif=='AT' else 0.0
        excl = 0
        for mirror in (0, 1):
            xx = -x if mirror else x
            bb = b   # 时间轴不变
            feats, rows = build_one(xx, t, m, bb, is_at)
            if not feats: continue
            Xa = np.array(feats, dtype=np.float32)
            ya = to_bin(np.array([r['x_true'] for r in rows]))
            if g['song'].iloc[0] in test_songs:
                # 镜像的那份不进训练，但测试只算原始方向（避免和原测试重复计分）
                if mirror == 0:
                    Xte = Xa if Xte is None else np.vstack([Xte, Xa])
                    yte = ya if yte is None else np.concatenate([yte, ya])
                    dfr = pd.DataFrame(rows); dfr['file'] = fname
                    meta_te.append(dfr)
            else:
                Xtr_list.append(Xa); ytr_list.append(ya)
    Xtr = np.vstack(Xtr_list); ytr = np.concatenate(ytr_list)
    meta_te = pd.concat(meta_te, ignore_index=True)
    print(f"增强后 train={len(ytr)} (原299961 约×2) test={len(yte)} 构建耗时 {time.time()-t0:.0f}s")
    print(f"bin={BIN} C={C} feats={Xtr.shape[1]}")

    pb = to_bin(meta_te['x_prev'].values)
    res = {}
    d = np.abs(yte-pb); res['baseline_stay(prev x)'] = dict(top1=float((d==0).mean()), pm1=float((d<=1).mean()), n=int(len(yte)))

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(Xtr.shape[1],384), nn.ReLU(), nn.Dropout(0.15),
                          nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384,C))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr); Xte_t = torch.from_numpy(Xte)
    epochs = 40; bs = 4096; N = len(ytr_t)
    t0 = time.time()
    centers = XB_MIN + (np.arange(C)+0.5)*BIN
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s+bs]
            opt.zero_grad(); out = model(Xtr_t[idx]); loss = lossf(out, ytr_t[idx]); loss.backward(); opt.step()
            tot += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            pr = model(Xte_t).argmax(1).numpy()
        err = np.abs(centers[pr] - meta_te['x_true'].values)
        print(f"epoch {ep+1} loss {tot/N:.4f} top1 {(pr==yte).mean():.4f} pm1 {(np.abs(pr-yte)<=1).mean():.4f} "
              f"| <=0.5格 {(err<=0.5).mean():.4f} <=1格 {(err<=1.0).mean():.4f} <=2格 {(err<=2.0).mean():.4f} "
              f"MAE {err.mean():.3f} {time.time()-t0:.0f}s", flush=True)
    model.eval()
    with torch.no_grad(): pr = model(Xte_t).argmax(1).numpy()
    err = np.abs(centers[pr] - meta_te['x_true'].values)
    res['MLP'] = dict(top1=float((pr==yte).mean()), pm1=float((np.abs(pr-yte)<=1).mean()),
                      le05=float((err<=0.5).mean()), le1=float((err<=1.0).mean()), le2=float((err<=2.0).mean()),
                      mae=float(err.mean()), n=int(len(yte)))
    by = {}
    for tp_n, tp_i in TYPES.items():
        sel = (meta_te['type_t']==tp_i).values
        by[tp_n] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    for key, sel in [('same_time', meta_te['same_time'].values), ('diff_time', ~meta_te['same_time'].values)]:
        by[key] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    json.dump(dict(bin=BIN, C=C, n_train=int(len(ytr)), n_test=int(len(yte)), epochs=epochs, results=res, breakdown=by),
              open(f"{WORK}/step4_model_v2_mirror.json",'w'), indent=1)
    torch.save(model.state_dict(), f"{WORK}/tmp/mlp_v2_mirror.pt")
    print(json.dumps(res, indent=1)); print(json.dumps(by, indent=1))

if __name__ == '__main__': main()
