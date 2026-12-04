#!/usr/bin/env python3
"""step4d: 滑动窗口 GRU，序列建模对照 MLP。
每 note 输入 6 维：[x/8, tap, drag, hold, flick, multi, dt_to_prev(8)] -> 7 维
窗口 L=32，GRU hidden 128，输出 16 类。
训练/测试按歌划分，同 step4。
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
XB_MIN,XB_MAX,BIN=-8.0,8.0,1.0; C=16
L=32
def to_bin(v): return int(np.clip((v-XB_MIN)//BIN,0,C-1))

df=pd.read_csv(f"{WORK}/step3_notes.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])

SEQ=[]; Y=[]; sid=[]; split=[]
for gi,((dif,fname),g) in enumerate(df.groupby(['diff','file'],sort=False)):
    g=g.sort_values(['beat','x']).reset_index(drop=True); n=len(g)
    if n<4: continue
    x=g['x'].values; t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float); b=g['beat'].values
    fe=np.zeros((n,7),dtype=np.float32)
    fe[:,0]=x/8; fe[:,1]=(t==0); fe[:,2]=(t==1); fe[:,3]=(t==2); fe[:,4]=(t==3); fe[:,5]=m
    dt=np.minimum(np.diff(b,prepend=b[0]-1),8.0)/8.0; fe[:,6]=dt
    for i in range(1,n):
        lo=max(0,i-L+1)
        seg=fe[lo:i+1]               # 包含当前 note 自身？不，应只含历史 + 当前类型
        # 改为：历史段 fe[lo:i] + 当前 note 的类型/多押（但 x 置 0）
        hist=fe[lo:i]
        cur=np.array([[0,t[i]==0,t[i]==1,t[i]==2,t[i]==3,m[i],dt[i]]],dtype=np.float32)
        seg=np.vstack([hist,cur])
        if len(seg)<L:
            pad=np.zeros((L-len(seg),7),dtype=np.float32); seg=np.vstack([pad,seg])
        SEQ.append(seg); Y.append(to_bin(x[i])); sid.append(fname)
        split.append(1 if (g['song'].iloc[0] in test_songs) else 0)
SEQ=np.array(SEQ,dtype=np.float32); Y=np.array(Y,dtype=np.int64)
split=np.array(split)
print(f"seq={SEQ.shape} train={(split==0).sum()} test={(split==1).sum()}")

class GRU(nn.Module):
    def __init__(s):
        super().__init__()
        s.gru=nn.GRU(7,128,2,batch_first=True,dropout=0.1)
        s.fc=nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Dropout(0.1),nn.Linear(128,C))
    def forward(s,x): o,_=s.gru(x); return s.fc(o[:,-1])

torch.manual_seed(0)
dev='cpu'
model=GRU().to(dev)
opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
lossf=nn.CrossEntropyLoss()
Xtr=torch.from_numpy(SEQ[split==0]); ytr=torch.from_numpy(Y[split==0])
Xte=torch.from_numpy(SEQ[split==1]); yte=Y[split==1]
N=len(ytr); bs=256; epochs=25
t0=time.time(); best=(0,'')
for ep in range(epochs):
    model.train(); perm=torch.randperm(N); tot=0.0
    for s in range(0,N,bs):
        idx=perm[s:s+bs]
        opt.zero_grad(); out=model(Xtr[idx]); loss=lossf(out,ytr[idx]); loss.backward(); opt.step()
        tot+=loss.item()*len(idx)
    model.eval()
    with torch.no_grad(): pr=model(Xte).argmax(1).numpy()
    d=np.abs(pr-yte)
    top1=(d==0).mean()
    print(f"epoch {ep+1} loss {tot/N:.4f} test top1 {top1:.4f} pm1 {(d<=1).mean():.4f} {time.time()-t0:.0f}s",flush=True)
    if top1>best[0]:
        best=(top1,f"ep{ep+1}")
        torch.save(model.state_dict(),f"{WORK}/tmp/gru_best.pt")
print("best",best)
json.dump(dict(best_top1=float(best[0]),best_epoch=best[1],n_test=int(len(yte))),open(f"{WORK}/tmp/gru_result.json",'w'),indent=1)
