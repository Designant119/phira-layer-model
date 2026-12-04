#!/usr/bin/env python3
"""算 MLP(v2) 在 kNN 覆盖子集上的 top1，与查表 0.5556 对比。
同时更新任务状态文件。"""
import json
import numpy as np, pandas as pd, torch, torch.nn as nn
from collections import defaultdict, Counter

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
K=8; XB_MIN,XB_MAX,BIN=-8.0,8.0,1.0; C=16
def to_bin(v): return int(np.clip(((v-XB_MIN)/BIN).astype(int) if hasattr(v,'astype') else (v-XB_MIN)//BIN, 0, C-1))
def dt_bucket(d):
    for i,th in enumerate([0.0,0.125,0.25,0.5,1.0]):
        if d<=th: return i
    return 5

def build(df):
    """与 step4c 完全一致的 79 维特征（仅原始方向，不镜像）"""
    feats=[]; rows=[]
    for (dif,fname),g in df.groupby(['diff','file'],sort=False):
        g=g.sort_values(['beat','x']).reset_index(drop=True); n=len(g)
        if n<2: continue
        x=g['x'].values; t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float); b=g['beat'].values
        is_at=1.0 if dif=='AT' else 0.0
        last_same={}
        for i in range(1,n):
            f=[]
            for j in range(1,K+1):
                if i-j>=0:
                    k=i-j
                    f+=[x[k]/8,t[k]==0,t[k]==1,t[k]==2,t[k]==3,m[k],min(b[i]-b[k],8.0)/8.0,float(b[i]==b[k])]
                else: f+=[0,0,0,0,0,0,1.0,0]
            hist=x[max(0,i-4):i]
            f+=[t[i]==0,t[i]==1,t[i]==2,t[i]==3,min(b[i]-b[i-1],8.0)/8.0,float(b[i]==b[i-1]),is_at,
                hist.mean()/8 if len(hist) else 0.0, hist.std()/8 if len(hist) else 0.0]
            pv=last_same.get(int(t[i]))
            if pv is not None: f+=[pv[0]/8, min(b[i]-pv[1],8.0)/8.0]
            else: f+=[0.0,1.0]
            f+=[(x[i-1]-x[i-2])/8 if i>=2 else 0.0, (x[i-2]-x[i-3])/8 if i>=3 else 0.0]
            f+=[(b[i]%4.0)/4.0, (b[i]*4.0)%1.0]
            feats.append(f); rows.append(dict(file=fname,i=i,x=x[i],beat=b[i],type=g['type'][i],song=g['song'].iloc[0]))
            last_same[int(t[i])]=(x[i],b[i])
    return np.array(feats,dtype=np.float32), pd.DataFrame(rows)

df=pd.read_csv(f"{WORK}/step3_notes.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])

# 1) 建 knn 表 + 标出覆盖的测试note
table=defaultdict(Counter); X,meta=build(df)
meta['covered']=False
for r in meta.itertuples():
    pass
# 需要按顺序遍历每首歌的 note 来构造 key，单独来
covered_idx={}
for (dif,fname),g in df.groupby(['diff','file'],sort=False):
    g=g.sort_values(['beat','x']).reset_index(drop=True)
    if len(g)<4: continue
    x=g['x'].values; t=g['type'].map(TYPES).values; b=g['beat'].values
    is_test=g['song'].iloc[0] in test_songs
    keyidx={}
    for i in range(3,len(g)):
        key=(to_bin(x[i-1]),dt_bucket(b[i]-b[i-1]),int(t[i-1]),
             to_bin(x[i-2]),dt_bucket(b[i-1]-b[i-2]),int(t[i-2]),
             to_bin(x[i-3]),dt_bucket(b[i-2]-b[i-3]),int(t[i-3]))
        nxt=to_bin(x[i])
        if is_test:
            cnt=table.get(key)
            if cnt and sum(cnt.values())>=20: covered_idx[(fname,i)]=True
        else: table[key][nxt]+=1

# 2) 找 meta 里测试集 + covered 的行
test_mask=meta['song'].isin(test_songs).values
cov_mask=np.array([ (r.file,r.i) in covered_idx for r in meta.itertuples()])
sel=test_mask & cov_mask
print(f"测试集 note {test_mask.sum()}，knn覆盖 {sel.sum()}")

model=nn.Sequential(nn.Linear(X.shape[1],384),nn.ReLU(),nn.Dropout(0.15),
                    nn.Linear(384,384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,C))
model.load_state_dict(torch.load(f"{WORK}/tmp/mlp_v2_mirror.pt",map_location='cpu')); model.eval()
with torch.no_grad():
    pr=model(torch.from_numpy(X[sel])).argmax(1).numpy()
yte=np.array([to_bin(v) for v in meta.loc[sel,'x'].values])
print(f"MLP 在 knn 覆盖子集 top1 {(pr==yte).mean():.4f}   (查表 0.5556)")
with torch.no_grad():
    pr2=model(torch.from_numpy(X[test_mask])).argmax(1).numpy()
yte2=np.array([to_bin(v) for v in meta.loc[test_mask,'x'].values])
print(f"MLP 全测试集 top1 {(pr2==yte2).mean():.4f}")
json.dump(dict(mlp_in_cov=float((pr==yte).mean()), mlp_all=float((pr2==yte2).mean()),
               knn_in_cov=0.5556, cov=int(sel.sum())), open(f"{WORK}/tmp/knn_vs_mlp.json",'w'), indent=1)
