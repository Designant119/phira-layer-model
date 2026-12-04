#!/usr/bin/env python3
"""step4e: K=24 长历史窗口 MLP（不镜像省内存），桶宽1.0。
对照 K=8 的 v2，看更长历史有没有额外信息。
特征 = 24×8 + 9 (当前) + 6 (便宜特征) = 207 维。
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
K=24; XB_MIN,XB_MAX,BIN=-8.0,8.0,1.0; C=16
def to_bin(v): return int(np.clip((v-XB_MIN)//BIN,0,C-1))

def build(df):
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
            feats.append(f); rows.append(dict(file=fname,i=i,type=g['type'][i],same_time=bool(b[i]==b[i-1]),x=x[i],x_prev=x[i-1],song=g['song'].iloc[0]))
            last_same[int(t[i])]=(x[i],b[i])
    return np.array(feats,dtype=np.float32), pd.DataFrame(rows)

df=pd.read_csv(f"{WORK}/step3_notes.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])
X,meta=build(df)
print("feats",X.shape,"建完",flush=True)
test_mask=meta['song'].isin(test_songs).values
Xtr,ytr=X[~test_mask],np.array([to_bin(v) for v in meta.loc[~test_mask,'x']])
Xte,yte=X[test_mask],np.array([to_bin(v) for v in meta.loc[test_mask,'x']])
meta_te=meta[test_mask].reset_index(drop=True)
print(f"train={len(ytr)} test={len(yte)} feats={X.shape[1]}",flush=True)

torch.manual_seed(0)
model=nn.Sequential(nn.Linear(X.shape[1],384),nn.ReLU(),nn.Dropout(0.15),
                    nn.Linear(384,384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,C))
opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
lossf=nn.CrossEntropyLoss()
Xtr_t=torch.from_numpy(Xtr);ytr_t=torch.from_numpy(ytr);Xte_t=torch.from_numpy(Xte)
N=len(ytr_t);bs=2048;epochs=40;t0=time.time()
centers=XB_MIN+(np.arange(C)+0.5)*BIN
best=(0,'')
for ep in range(epochs):
    model.train();perm=torch.randperm(N);tot=0.0
    for s in range(0,N,bs):
        idx=perm[s:s+bs]
        opt.zero_grad();out=model(Xtr_t[idx]);loss=lossf(out,ytr_t[idx]);loss.backward();opt.step()
        tot+=loss.item()*len(idx)
    model.eval()
    with torch.no_grad():pr=model(Xte_t).argmax(1).numpy()
    err=np.abs(centers[pr]-meta_te['x'].values)
    top1=(pr==yte).mean()
    print(f"epoch {ep+1} loss {tot/N:.4f} top1 {top1:.4f} pm1 {(np.abs(pr-yte)<=1).mean():.4f} <=1格 {(err<=1.0).mean():.4f} MAE {err.mean():.3f} {time.time()-t0:.0f}s",flush=True)
    if top1>best[0]:
        best=(top1,f"ep{ep+1}")
        torch.save(model.state_dict(),f"{WORK}/tmp/k24_best.pt")
model.eval()
with torch.no_grad():pr=model(Xte_t).argmax(1).numpy()
err=np.abs(centers[pr]-meta_te['x'].values)
res=dict(top1=float((pr==yte).mean()),pm1=float((np.abs(pr-yte)<=1).mean()),
         le05=float((err<=0.5).mean()),le1=float((err<=1.0).mean()),le2=float((err<=2.0).mean()),mae=float(err.mean()))
print("best",best,res)
json.dump(dict(K=K,epochs=epochs,best=best,res=res),open(f"{WORK}/step4_model_k24.json",'w'),indent=1)
