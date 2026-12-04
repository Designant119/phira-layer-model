"""封顶认证：120 轮，同时记录训练集/测试集精度，看收敛与过拟合；再跑同特征 GBDT 对照。"""
import json, importlib.util, time
import numpy as np, pandas as pd, torch, torch.nn as nn
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4p",f"{WORK}/scripts/step4p_global.py")
s4p=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4p)
C=16; XB=-8.0; BIN=1.0; centers=XB+(np.arange(C)+0.5)*BIN

df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(s4p.TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
X,meta=s4p.build(df)
songs=sorted(meta['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
te=meta['song'].isin(set(songs[:max(1,int(len(songs)*0.2))])).values
y=np.array([s4p.to_bin(v) for v in meta['x'].values])
Xtr,ytr=X[~te],y[~te]; Xte,yte=X[te],y[te]
xte_true=meta.loc[te,'x'].values
print(f"train {len(Xtr)} test {len(Xte)} feats {X.shape[1]}",flush=True)

torch.manual_seed(0)
model=nn.Sequential(nn.Linear(X.shape[1],384),nn.ReLU(),nn.Dropout(0.15),
                    nn.Linear(384,384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,C))
opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
lossf=nn.CrossEntropyLoss()
Xt=torch.from_numpy(Xtr); Yt=torch.from_numpy(ytr)
Xev=torch.from_numpy(Xte); Yev=torch.from_numpy(yte)
N=len(Xt); bs=2048; EPOCHS=120; t0=time.time()
hist=[]; best=(0,'')
for ep in range(EPOCHS):
    model.train(); perm=torch.randperm(N); tot=0.0
    for st in range(0,N,bs):
        idx=perm[st:st+bs]; opt.zero_grad()
        loss=lossf(model(Xt[idx]),Yt[idx]); loss.backward(); opt.step(); tot+=loss.item()*len(idx)
    if (ep+1)%5==0 or ep<5:
        model.eval()
        with torch.no_grad():
            pr_tr=model(Xt).argmax(1).numpy() if ep%10==9 else None
            pr_te=model(Xev).argmax(1).numpy()
        e=np.abs(centers[pr_te]-xte_true)
        rec=dict(ep=ep+1, tr_loss=round(tot/N,4),
                 te_top1=round(float((pr_te==yte).mean()),4), te_le1=round(float((e<=1).mean()),4),
                 te_mae=round(float(e.mean()),3))
        if pr_tr is not None:
            rec['tr_top1']=round(float((pr_tr==ytr).mean()),4)
            rec['tr_le1']=round(float((np.abs(centers[pr_tr]-meta.loc[~te,'x'].values)<=1).mean()),4)
        hist.append(rec)
        print(json.dumps(rec),f"{time.time()-t0:.0f}s",flush=True)
        if rec['te_top1']>best[0]: best=(rec['te_top1'],f"ep{ep+1}")
print("best",best)
json.dump(dict(hist=hist,best=list(best)),open(f"{WORK}/step4_converge.json","w"),indent=1,ensure_ascii=False)
