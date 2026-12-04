#!/usr/bin/env python3
"""可视化：选几首测试集歌曲，画真值 x 与模型预测 x 的对比折线（按 beat）。"""
import json, glob
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
K=8; XB_MIN,XB_MAX,BIN=-8.0,8.0,1.0; C=16
def to_bin(v): return int(np.clip((v-XB_MIN)//BIN,0,C-1))

def build(df):
    feats=[];rows=[]
    for (dif,fname),g in df.groupby(['diff','file'],sort=False):
        g=g.sort_values(['beat','x']).reset_index(drop=True);n=len(g)
        if n<2: continue
        x=g['x'].values;t=g['type'].map(TYPES).values;m=g['multi'].values.astype(float);b=g['beat'].values
        is_at=1.0 if dif=='AT' else 0.0
        last_same={}
        for i in range(1,n):
            f=[]
            for j in range(1,K+1):
                if i-j>=0:
                    k=i-j
                    f+=[x[k]/8,t[k]==0,t[k]==1,t[k]==2,t[k]==3,m[k],min(b[i]-b[k],8.0)/8.0,float(b[i]==b[k])]
                else:f+=[0,0,0,0,0,0,1.0,0]
            hist=x[max(0,i-4):i]
            f+=[t[i]==0,t[i]==1,t[i]==2,t[i]==3,min(b[i]-b[i-1],8.0)/8.0,float(b[i]==b[i-1]),is_at,
                hist.mean()/8 if len(hist) else 0.0,hist.std()/8 if len(hist) else 0.0]
            pv=last_same.get(int(t[i]))
            if pv is not None:f+=[pv[0]/8,min(b[i]-pv[1],8.0)/8.0]
            else:f+=[0.0,1.0]
            f+=[(x[i-1]-x[i-2])/8 if i>=2 else 0.0,(x[i-2]-x[i-3])/8 if i>=3 else 0.0]
            f+=[(b[i]%4.0)/4.0,(b[i]*4.0)%1.0]
            feats.append(f);rows.append(dict(file=fname,beat=b[i],x=x[i],type=g['type'][i],song=g['song'].iloc[0]))
            last_same[int(t[i])]=(x[i],b[i])
    return np.array(feats,dtype=np.float32),pd.DataFrame(rows)

df=pd.read_csv(f"{WORK}/step3_notes.csv");df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique());rng=np.random.RandomState(42);rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])
X,meta=build(df)
model=nn.Sequential(nn.Linear(X.shape[1],384),nn.ReLU(),nn.Dropout(0.15),
                    nn.Linear(384,384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,C))
model.load_state_dict(torch.load(f"{WORK}/tmp/mlp_v2_mirror.pt",map_location='cpu'));model.eval()
with torch.no_grad():pr=model(torch.from_numpy(X)).argmax(1).numpy()
centers=XB_MIN+(np.arange(C)+0.5)*BIN
meta['pred']=centers[pr]

# 选 3 首较短的测试曲（note 100-400）
cand=[s for s in test_songs if 100<= (meta['song']==s).sum() <=400]
sel=cand[:3]
print("选中:",sel)
fig,axes=plt.subplots(len(sel),1,figsize=(16,4.2*len(sel)))
if len(sel)==1:axes=[axes]
for ax,ss in zip(axes,sel):
    m=meta[meta['song']==ss].sort_values('beat')
    ax.scatter(m['beat'],m['x'],s=14,label='真谱落点',color='#00a0d0')
    ax.scatter(m['beat'],m['pred'],s=14,label='模型预测',color='#ff5070',marker='x')
    ax.set_title(f"{ss}  （{len(m)} note，±1格命中 {np.mean(np.abs(m['pred']-m['x'])<=1.0):.1%}）",fontsize=11)
    ax.set_xlabel('beat');ax.set_ylabel('x（格）');ax.legend(fontsize=8,loc='upper right');ax.grid(alpha=0.25)
plt.tight_layout()
out=f"{WORK}/step4_predict_vs_truth.png"
plt.savefig(out,dpi=130)
print("saved",out)
