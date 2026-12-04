#!/usr/bin/env python3
"""step4j: 时刻级 multi-hot 集合预测。
输入：前 K 个时刻的组统计（中心x/宽度/大小/时间差/类型分布）
输出：当前时刻 16 桶 multi-hot（每组有哪些位置）
损失 BCE。指标：集合精确匹配、recall、按"组内每 note 是否命中"折算 top1。
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES = {'Tap':0,'Drag':1,'Hold':2,'Flick':3}
XB_MIN, XB_MAX, BIN = -8.0, 8.0, 1.0
C = 16
K = 8
def to_bin(v): return int(np.clip(((v - XB_MIN) // BIN), 0, C - 1))

def build_groups(df):
    """把 note 按 (file, beat) 聚成时刻组，返回组序列"""
    groups = []
    for (dif, fname), g in df.groupby(['diff', 'file'], sort=False):
        g = g.sort_values(['beat', 'x']).reset_index(drop=True)
        n = len(g)
        if n < 2: continue
        x = g['x'].values; t = g['type'].map(TYPES).values; b = g['beat'].values
        is_at = 1.0 if dif == 'AT' else 0.0
        i = 0
        while i < n:
            s = i
            while i+1 < n and b[i+1] == b[s]: i += 1
            seg_x = x[s:i+1]; seg_t = t[s:i+1]
            groups.append(dict(file=fname, song=g['song'].iloc[0], beat=float(b[s]),
                               x=seg_x.copy(), t=seg_t.copy(), is_at=is_at))
            i += 1
    return groups

def main():
    df = pd.read_csv(f"{WORK}/step3_notes.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    test_songs = set(songs[:max(1,int(len(songs)*0.2))])
    G = build_groups(df)
    print('组数', len(G), flush=True)

    # 构造样本：对每组，用前 K 组做输入
    NF = 11   # 每组特征维度
    X=[]; Y=[]; meta=[]
    byfile = {}
    for gi, g in enumerate(G):
        byfile.setdefault((g['file'], g['beat']), []).append(gi)
    # 按文件顺序遍历
    from collections import defaultdict
    files = defaultdict(list)
    for gi, g in enumerate(G): files[g['file']].append(gi)
    for fname, idxs in files.items():
        idxs = sorted(idxs, key=lambda i: G[i]['beat'])
        for pos in range(1, len(idxs)):
            cur = G[idxs[pos]]; prev_list = [G[idxs[k]] for k in range(max(0,pos-K), pos)]
            f = []
            for j in range(K-1, -1, -1):  # 最近的在前
                if j < len(prev_list):
                    p = prev_list[-1-j]
                    f += [p['x'].mean()/8, p['x'].min()/8, p['x'].max()/8, (p['x'].max()-p['x'].min())/8,
                          min(len(p['x']),4)/4.0,
                          float((p['t']==0).any()), float((p['t']==1).any()), float((p['t']==2).any()), float((p['t']==3).any()),
                          min(cur['beat']-p['beat'],8.0)/8.0, p['is_at']]
                else:
                    f += [0.0]*NF
            X.append(f)
            y = np.zeros(C, dtype=np.float32)
            for xv in cur['x']: y[to_bin(xv)] = 1.0
            Y.append(y)
            meta.append(dict(file=fname, beat=cur['beat'], song=cur['song'],
                             n=len(cur['x']), x=cur['x'].tolist(), is_test=cur['song'] in test_songs))
    X = np.array(X, dtype=np.float32); Y = np.array(Y, dtype=np.float32)
    meta = pd.DataFrame(meta)
    print('样本', X.shape, '正例率 %.3f'%(Y.mean()), flush=True)
    test_mask = meta['is_test'].values
    Xtr, Ytr = X[~test_mask], Y[~test_mask]; Xte, Yte = X[test_mask], Y[test_mask]
    print(f'train={len(Xtr)} test={len(Xte)}', flush=True)

    pos_w = (1-Ytr.mean())/(Ytr.mean()+1e-6)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(X.shape[1],384), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.2), nn.Linear(384,C))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    Xtr_t = torch.from_numpy(Xtr); Ytr_t = torch.from_numpy(Ytr); Xte_t = torch.from_numpy(Xte)
    N=len(Xtr_t); bs=1024; epochs=40; t0=time.time()
    best=(0,'')
    for ep in range(epochs):
        model.train(); perm=torch.randperm(N); tot=0.0
        for s in range(0,N,bs):
            idx=perm[s:s+bs]
            opt.zero_grad()
            logit = model(Xtr_t[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logit, Ytr_t[idx], pos_weight=torch.tensor(pos_w))
            loss.backward(); opt.step(); tot+=loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(Xte_t)).numpy()
            Yn = Yte
            # 指标1：每个真位置是否被 top-k 覆盖（k=组大小）
            recall_hit = []; exact=0
            for i in range(len(prob)):
                k = min(int(Yn[i].sum()), C)
                topk = np.argsort(-prob[i])[:k]
                ok = Yn[i][topk].sum() / max(1, Yn[i].sum())
                recall_hit.append(ok)
                # 精确匹配：topk 集合 == 真集合
                if Yn[i][topk].sum() == Yn[i].sum(): exact += 1
            rec = float(np.mean(recall_hit)); ex = exact/len(prob)
        print(f"epoch {ep+1} loss {tot/N:.4f} | 集合精确 {ex:.4f} 位置recall {rec:.4f} {time.time()-t0:.0f}s", flush=True)
        if rec > best[0]:
            best=(rec,f'ep{ep+1}')
            torch.save(model.state_dict(), f"{WORK}/tmp/multihot_best.pt")
    print('best',best)
    json.dump(dict(best=best, n_test=int(len(Xte))), open(f"{WORK}/step4_model_multihot.json",'w'), indent=1)

if __name__ == '__main__': main()
