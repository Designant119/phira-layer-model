#!/usr/bin/env python3
"""step4b_eval.py: 把不同桶宽的模型换算到统一连续误差标尺上比较。
每个桶 -> 桶中心 x；误差 = |桶中心 - 真值 x|；统计 <=0.5 / <=1 / <=2 格的命中率。
"""
import sys, json
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
K = 8
TYPES = {'Tap': 0, 'Drag': 1, 'Hold': 2, 'Flick': 3}
XB_MIN, XB_MAX = -8.0, 8.0

def build(df):
    df = df.sort_values(['file', 'beat', 'x']).reset_index(drop=True)
    feats = []; ys = []; meta = []
    for (dif, fname), g in df.groupby(['diff', 'file'], sort=False):
        g = g.reset_index(drop=True); n = len(g)
        if n < 2: continue
        x = g['x'].values; t = g['type'].map(TYPES).values; m = g['multi'].values.astype(float); b = g['beat'].values
        is_at = 1.0 if dif == 'AT' else 0.0
        for i in range(1, n):
            f = []
            for j in range(1, K + 1):
                if i - j >= 0:
                    k = i - j
                    f += [x[k]/8, t[k]==0, t[k]==1, t[k]==2, t[k]==3, m[k], min(b[i]-b[k],8.0)/8.0, float(b[i]==b[k])]
                else: f += [0,0,0,0,0,0,1.0,0]
            hist = x[max(0,i-4):i]
            f += [t[i]==0, t[i]==1, t[i]==2, t[i]==3, min(b[i]-b[i-1],8.0)/8.0, float(b[i]==b[i-1]), is_at,
                  hist.mean()/8 if len(hist) else 0.0, hist.std()/8 if len(hist) else 0.0]
            feats.append(f); ys.append(x[i])
            meta.append(dict(file=fname, type=g['type'][i], same_time=bool(b[i]==b[i-1])))
    return np.array(feats, dtype=np.float32), np.array(ys, dtype=np.float32), pd.DataFrame(meta)

def main():
    df = pd.read_csv(f"{WORK}/step3_notes.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    n_test = max(1, int(len(songs)*0.2)); test_songs = set(songs[:n_test])
    X, ycont, meta = build(df)
    test_song = df.drop_duplicates('file').set_index('file')['song'].isin(test_songs)
    test_mask = test_song.loc[meta['file']].values.astype(bool)
    Xte, yte, meta_te = X[test_mask], ycont[test_mask], meta[test_mask].reset_index(drop=True)

    rows = []
    for BIN in [0.5, 1.0, 2.0]:
        C = int(round((XB_MAX - XB_MIN) / BIN))
        model = nn.Sequential(nn.Linear(X.shape[1],256), nn.ReLU(), nn.Dropout(0.1),
                              nn.Linear(256,256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256,C))
        sd = torch.load(f"{WORK}/tmp/mlp_bin{BIN}.pt", map_location='cpu')
        model.load_state_dict(sd); model.eval()
        with torch.no_grad():
            pr = model(torch.from_numpy(Xte)).argmax(1).numpy()
        # 桶中心
        centers = XB_MIN + (np.arange(C) + 0.5) * BIN
        pred_x = centers[pr]
        err = np.abs(pred_x - yte)
        rows.append(dict(bin=BIN, C=C,
                         le05=float((err<=0.5).mean()), le1=float((err<=1.0).mean()),
                         le2=float((err<=2.0).mean()), mae=float(err.mean()), n=int(len(err))))
        # 分类型 le1
        for tp in ['Tap','Drag','Hold','Flick']:
            sel = (meta_te['type']==tp).values
            rows[-1][f'le1_{tp}'] = float((err[sel]<=1.0).mean())
        sel = meta_te['same_time'].values
        rows[-1]['le1_same'] = float((err[sel]<=1.0).mean())
        rows[-1]['le1_diff'] = float((err[~sel]<=1.0).mean())
    out = dict(rows=rows)
    json.dump(out, open(f"{WORK}/step4_eval_unified.json",'w'), indent=1)
    for r in rows:
        print(f"bin={r['bin']} C={r['C']} <=0.5格 {r['le05']:.4f}  <=1格 {r['le1']:.4f}  <=2格 {r['le2']:.4f}  MAE {r['mae']:.3f}格")

if __name__ == '__main__': main()
