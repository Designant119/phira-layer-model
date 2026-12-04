#!/usr/bin/env python3
"""step4i: 两阶段 组中心 + 相对偏移。
阶段A：预测每个 note 所在"时刻组"的中心 x（桶）
阶段B：给定组中心，预测 note 相对中心的偏移（桶）
推理：中心 + 偏移 = note x
对照 step4h 的直接预测。
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
K = 8
XB_MIN, XB_MAX, BIN = -8.0, 8.0, 1.0
C = 16
# 偏移范围：组内 max-min 一般不超过 8 格，取 [-4,4]
OFF_MIN, OFF_MAX, OFF_BIN = -4.0, 4.0, 0.5
OC = int(round((OFF_MAX - OFF_MIN) / OFF_BIN))   # 16 类

def to_bin(v): return int(np.clip(((v - XB_MIN) // BIN), 0, C - 1))
def to_off(v): return int(np.clip(((v - OFF_MIN) // OFF_BIN), 0, OC - 1))

def build(df):
    """返回 (X, y_center, y_off, meta)"""
    feats = []; yc = []; yo = []; rows = []
    for (dif, fname), g in df.groupby(['diff', 'file'], sort=False):
        g = g.sort_values(['beat', 'x']).reset_index(drop=True)
        n = len(g)
        if n < 2: continue
        x = g['x'].values; t = g['type'].map(TYPES).values
        m = g['multi'].values.astype(float); b = g['beat'].values
        is_at = 1.0 if dif == 'AT' else 0.0
        last_same = {}
        grp_i = np.zeros(n, dtype=int); cnt = 0
        for i in range(n):
            if i > 0 and b[i] == b[i-1]: cnt += 1
            else: cnt = 0
            grp_i[i] = cnt
        # 每组中心：组内 x 均值
        gcenter = np.zeros(n)
        gstart_arr = np.zeros(n, dtype=int)
        i = 0
        while i < n:
            s = i
            while i+1 < n and b[i+1] == b[s]: i += 1
            c = x[s:i+1].mean()
            gcenter[s:i+1] = c; gstart_arr[s:i+1] = s
            i += 1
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
            gi = grp_i[i]; gstart = gstart_arr[i]
            prevs = x[gstart:i]
            if len(prevs) >= 1:
                f += [prevs[-1]/8, prevs[0]/8, prevs.min()/8, prevs.max()/8, (prevs.max()-prevs.min())/8]
            else: f += [0.0,0.0,0.0,0.0,0.0]
            f += [min(gi,4)/4.0]
            pad = [0.0,0.0,0.0,0.0]; pads=[0.0,0.0,0.0,0.0]
            for kk in range(min(4,len(prevs))):
                pad[kk] = prevs[-1-kk]/8; pads[kk]=1.0
            f += pad + pads
            # 上一组统计
            pstart = gstart
            while pstart > 0 and b[pstart-1] == b[gstart-1]: pstart -= 1
            if pstart < gstart:
                px = x[pstart:gstart]
                f += [px.mean()/8, px.min()/8, px.max()/8, (px.max()-px.min())/8, min(len(px),4)/4.0,
                      min(b[i]-b[gstart-1],8.0)/8.0]
            else: f += [0.0,0.0,0.0,0.0,0.0,1.0]
            feats.append(f)
            yc.append(to_bin(gcenter[i]))
            yo.append(to_off(x[i] - gcenter[i]))
            rows.append(dict(file=fname, i=i, type=g['type'][i], same_time=bool(b[i]==b[i-1]),
                             x=x[i], x_prev=x[i-1], song=g['song'].iloc[0], grp_idx=int(gi),
                             center=gcenter[i], off=x[i]-gcenter[i]))
            last_same[int(t[i])] = (x[i], b[i])
    return (np.array(feats,dtype=np.float32), np.array(yc,dtype=np.int64),
            np.array(yo,dtype=np.int64), pd.DataFrame(rows))

class TwoStage(nn.Module):
    def __init__(s, nf):
        super().__init__()
        s.body = nn.Sequential(nn.Linear(nf,384), nn.ReLU(), nn.Dropout(0.15),
                               nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.15))
        s.head_c = nn.Linear(384, C)     # 组中心
        s.head_o = nn.Linear(384, OC)    # 相对偏移
    def forward(s, x):
        h = s.body(x)
        return s.head_c(h), s.head_o(h)

def main():
    df = pd.read_csv(f"{WORK}/step3_notes.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    test_songs = set(songs[:max(1, int(len(songs)*0.2))])
    X, yc, yo, meta = build(df)
    print("feats", X.shape, flush=True)
    test_mask = meta['song'].isin(test_songs).values
    Xtr, yctr, yotr = X[~test_mask], yc[~test_mask], yo[~test_mask]
    Xte, ycte, yote = X[test_mask], yc[test_mask], yo[test_mask]
    meta_te = meta[test_mask].reset_index(drop=True)
    print(f"train={len(yctr)} test={len(ycte)}", flush=True)

    torch.manual_seed(0)
    model = TwoStage(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lc, lo = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); Xte_t = torch.from_numpy(Xte)
    yctr_t = torch.from_numpy(yctr); yotr_t = torch.from_numpy(yotr)
    N = len(Xtr_t); bs = 2048; epochs = 40
    t0 = time.time()
    centers_x = XB_MIN + (np.arange(C)+0.5)*BIN
    offs_x = OFF_MIN + (np.arange(OC)+0.5)*OFF_BIN
    best = (0, '')
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s+bs]
            opt.zero_grad()
            oc, oo = model(Xtr_t[idx])
            loss = lc(oc, yctr_t[idx]) + lo(oo, yotr_t[idx])
            loss.backward(); opt.step(); tot += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            pc, po = model(Xte_t)
            pc = pc.argmax(1).numpy(); po = po.argmax(1).numpy()
        pred_x = centers_x[pc] + offs_x[po]
        err = np.abs(pred_x - meta_te['x'].values)
        # 对照：只看中心头的 top1（不乘偏移）
        err_c = np.abs(centers_x[pc] - meta_te['x'].values)
        top1 = (err <= 0.5).mean()
        print(f"epoch {ep+1} loss {tot/N:.4f} | 两段 <=0.5格 {top1:.4f} <=1格 {(err<=1.0).mean():.4f} "
              f"<=2格 {(err<=2.0).mean():.4f} MAE {err.mean():.3f} | 中心头 <=1格 {(err_c<=1.0).mean():.4f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if top1 > best[0]:
            best = (top1, f"ep{ep+1}")
            torch.save(model.state_dict(), f"{WORK}/tmp/twostage_best.pt")
    model.eval()
    with torch.no_grad(): pc, po = model(Xte_t); pc = pc.argmax(1).numpy(); po = po.argmax(1).numpy()
    pred_x = centers_x[pc] + offs_x[po]
    err = np.abs(pred_x - meta_te['x'].values)
    res = dict(le05=float((err<=0.5).mean()), le1=float((err<=1.0).mean()),
               le2=float((err<=2.0).mean()), mae=float(err.mean()), best=best)
    by = {}
    for tp_n, tp_i in TYPES.items():
        sel = (meta_te['type']==tp_n).values
        by[tp_n] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    for key, sel in [('same_time', meta_te['same_time'].values), ('diff_time', ~meta_te['same_time'].values)]:
        by[key] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    for gi_val in range(4):
        sel = (meta_te['grp_idx']==gi_val).values
        if sel.sum() > 100:
            by[f'grp_{gi_val+1}'] = dict(le05=float((err[sel]<=0.5).mean()), le1=float((err[sel]<=1.0).mean()), n=int(sel.sum()))
    print("best", best); print(json.dumps(res, indent=1)); print(json.dumps(by, indent=1))
    json.dump(dict(results=res, breakdown=by), open(f"{WORK}/step4_model_twostage.json",'w'), indent=1)

if __name__ == '__main__': main()
