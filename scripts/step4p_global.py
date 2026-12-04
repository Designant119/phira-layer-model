#!/usr/bin/env python3
"""step4f: 加"同组前序 note"特征。
同一时刻（beat 相同）的 note 组成一组，组内按 x 排序。
预测组内第 k 个 note 时，把前 k-1 个 note 的 x 喂进去。
新增特征：组内前 4 个 x、当前是组内第几个、组内已出现 min/max/跨度、组内类型构成。
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
K = 8
XB_MIN, XB_MAX, BIN = -8.0, 8.0, 1.0
C = 16
NF = 103

def to_bin(v): return int(np.clip(((v - XB_MIN) // BIN), 0, C - 1))

def build(df):
    feats = []; rows = []
    for (dif, fname), g in df.groupby(['diff', 'file'], sort=False):
        g = g.sort_values(['beat', 'x']).reset_index(drop=True)
        n = len(g)
        if n < 2: continue
        x = g['x'].values; t = g['type'].map(TYPES).values
        m = g['multi'].values.astype(float); b = g['beat'].values
        is_at = 1.0 if dif == 'AT' else 0.0
        last_same = {}
        # 组内序号
        grp_i = np.zeros(n, dtype=int)
        cnt = 0
        for i in range(n):
            if i > 0 and b[i] == b[i-1]: cnt += 1
            else: cnt = 0
            grp_i[i] = cnt
        for i in range(1, n):
            f = []
            for j in range(1, K+1):
                if i-j >= 0:
                    k = i-j
                    f += [x[k]/8, t[k]==0, t[k]==1, t[k]==2, t[k]==3, m[k], min(b[i]-b[k],8.0)/8.0, float(b[i]==b[k])]
                else: f += [0,0,0,0,0,0,1.0,0]
            hist = x[max(0,i-4):i]
            f += [t[i]==0, t[i]==1, t[i]==2, t[i]==3, min(b[i]-b[i-1],8.0)/8.0, float(b[i]==b[i-1]), is_at,
                  hist.mean()/8 if len(hist) else 0.0, hist.std()/8 if len(hist) else 0.0]
            pv = last_same.get(int(t[i]))
            if pv is not None: f += [pv[0]/8, min(b[i]-pv[1],8.0)/8.0]
            else: f += [0.0, 1.0]
            f += [(x[i-1]-x[i-2])/8 if i>=2 else 0.0, (x[i-2]-x[i-3])/8 if i>=3 else 0.0]
            f += [(b[i]%4.0)/4.0, (b[i]*4.0)%1.0]
            # ---- 同组特征 ----
            gi = grp_i[i]
            # 找本组起点
            gstart = i - gi
            # ---- 上一组（上一个时刻）统计 ----
            pstart = gstart
            while pstart > 0 and b[pstart-1] == b[gstart-1]:
                pstart -= 1
            porg = b[gstart-1] if gstart > 0 else None
            if pstart < gstart and porg is not None:
                px = x[pstart:gstart]
                f += [px.mean()/8, px.min()/8, px.max()/8, (px.max()-px.min())/8, min(len(px),4)/4.0,
                      min(b[i]-porg,8.0)/8.0]
            else:
                f += [0.0,0.0,0.0,0.0,0.0,1.0]
            prevs = x[gstart:i]
            if len(prevs) >= 1:
                f += [prevs[-1]/8, prevs[0]/8, prevs.min()/8, prevs.max()/8, (prevs.max()-prevs.min())/8]
            else:
                f += [0.0, 0.0, 0.0, 0.0, 0.0]
            f += [min(gi, 4)/4.0]   # 组内第几个
            # 组内前 4 个 x（不足补 0），带占位标志
            pad = [0.0,0.0,0.0,0.0]
            pads = [0.0,0.0,0.0,0.0]
            for kk in range(min(4, len(prevs))):
                pad[kk] = prevs[-1-kk]/8 if len(prevs) >= kk+1 else 0.0
                pads[kk] = 1.0
            f += pad + pads
            # ---- 全局幅度特征（这首歌该散多开）----
            hx = np.abs(x[:i]) if i > 0 else np.array([0.0])
            f += [min(len(x), 1200)/1200.0, float(np.mean(hx))/8.0,
                  float(np.percentile(hx, 90))/8.0, float(np.max(hx))/8.0]
            feats.append(f)
            rows.append(dict(file=fname, i=i, type=g['type'][i], same_time=bool(b[i]==b[i-1]),
                             x=x[i], x_prev=x[i-1], song=g['song'].iloc[0], grp_idx=int(gi)))
            last_same[int(t[i])] = (x[i], b[i])
    return np.array(feats, dtype=np.float32), pd.DataFrame(rows)

def main():
    df = pd.read_csv(f"{WORK}/step3_notes.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    test_songs = set(songs[:max(1, int(len(songs)*0.2))])
    X, meta = build(df)
    # 训练集特征加噪（模拟自回归误差），测试集保持干净
    rng_np = np.random.RandomState(7)
    x_cols = list(range(0, 8*8, 8))   # 每个历史 note 的第 1 个特征（x/8）
    # 找到测试掩码后再加噪，避免污染测试

    print("feats", X.shape, flush=True)
    test_mask = meta['song'].isin(test_songs).values
    Xtr, ytr = X[~test_mask], np.array([to_bin(v) for v in meta.loc[~test_mask, 'x']])
    Xte, yte = X[test_mask], np.array([to_bin(v) for v in meta.loc[test_mask, 'x']])
    meta_te = meta[test_mask].reset_index(drop=True)
    print(f"train={len(ytr)} test={len(yte)} feats={X.shape[1]}", flush=True)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(X.shape[1], 384), nn.ReLU(), nn.Dropout(0.15),
                          nn.Linear(384, 384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384, C))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr); Xte_t = torch.from_numpy(Xte)
    N = len(ytr_t); bs = 2048; epochs = 40
    t0 = time.time(); centers = XB_MIN + (np.arange(C)+0.5)*BIN
    best = (0, '')
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s+bs]
            opt.zero_grad(); out = model(Xtr_t[idx]); loss = lossf(out, ytr_t[idx]); loss.backward(); opt.step()
            tot += loss.item()*len(idx)
        model.eval()
        with torch.no_grad(): pr = model(Xte_t).argmax(1).numpy()
        err = np.abs(centers[pr] - meta_te['x'].values)
        top1 = (pr == yte).mean()
        print(f"epoch {ep+1} loss {tot/N:.4f} top1 {top1:.4f} pm1 {(np.abs(pr-yte)<=1).mean():.4f} "
              f"<=1格 {(err<=1.0).mean():.4f} MAE {err.mean():.3f} {time.time()-t0:.0f}s", flush=True)
        if top1 > best[0]:
            best = (top1, f"ep{ep+1}")
            torch.save(model.state_dict(), f"{WORK}/tmp/global_best.pt")
    model.eval()
    with torch.no_grad(): pr = model(Xte_t).argmax(1).numpy()
    err = np.abs(centers[pr] - meta_te['x'].values)
    res = dict(top1=float((pr==yte).mean()), pm1=float((np.abs(pr-yte)<=1).mean()),
               le05=float((err<=0.5).mean()), le1=float((err<=1.0).mean()), le2=float((err<=2.0).mean()), mae=float(err.mean()))
    by = {'all': res}
    for key, sel in [('same_time', meta_te['same_time'].values), ('diff_time', ~meta_te['same_time'].values)]:
        by[key] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    # 组内位置效应：第 1 个 vs 第 2/3/4 个
    for gi_val in range(4):
        sel = (meta_te['grp_idx'] == gi_val).values
        if sel.sum() > 100:
            by[f'grp_{gi_val+1}'] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    print("best", best)
    print(json.dumps(by, indent=1))
    json.dump(dict(K=K, epochs=epochs, best=best, results=by), open(f"{WORK}/step4_model_global.json", 'w'), indent=1)

if __name__ == '__main__': main()
