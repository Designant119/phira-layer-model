"""盲测：4 首曲子 × (真谱 / 生成) 拼成 4×4，随机编号，交给外部判断哪几张是生成的。"""
import json, importlib.util, os
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4n",f"{WORK}/scripts/step4n_softar.py")
s4n=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)
plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","WenQuanYi Zen Hei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
COL={"Tap":"#26C6F0","Drag":"#F5C242","Hold":"#7FE0C8","Flick":"#FD2871"}
TYPES=s4n.TYPES
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
ts=set(songs[:max(1,int(len(songs)*0.2))])
train=df[~df['song'].isin(ts)]
model=s4n.load_model(); cen=s4n.centers()
PRIOR=np.sort(train['x'].values.astype(np.float32))

def hist(x,lo=-8,hi=8,w=0.5):
    n=int((hi-lo)/w); idx=np.clip(((np.asarray(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(idx,minlength=n).astype(float); return h/h.sum()
def qmatch(gen,prior):
    r=np.argsort(np.argsort(gen)).astype(float)/max(len(gen)-1,1)
    return prior[np.clip((r*(len(prior)-1)).astype(int),0,len(prior)-1)]
def gen_once(rows,seed,reuse=0.8,repel=1.0,mem=12):
    r=np.random.RandomState(seed); preds=[]; seq=[]; used=[]; gx=[]; lb=None
    for i,row in enumerate(rows):
        if row['b']!=lb: gx=[]; lb=row['b']
        if i==0:
            x0=float(r.choice(np.arange(-8,8,0.5))); seq.append(dict(x=x0,**row)); preds.append(x0); used.append(x0); gx.append(x0); continue
        seq.append(dict(x=preds[-1],**row))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy()
        if reuse>0 and used:
            p=p*(1+reuse*np.exp(-np.abs(cen[:,None]-np.array(used[-mem:])[None,:])/0.45).max(1))
        if repel>0 and gx:
            p=p*np.exp(np.abs(cen[:,None]-np.array(gx)[None,:]).min(1)/repel)
        p=p/p.sum(); k=r.choice(len(cen),p=p)
        v=float(cen[k])+r.uniform(-0.5,0.5); preds.append(v); used.append(v); gx.append(v)
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:4]

panels=[]; meta=[]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    rows=[dict(t=int(t),m=float(m),b=float(b),is_at=(1.0 if g['diff'].iloc[0]=='AT' else 0.0))
          for t,m,b in zip(g['type'].map(TYPES).values,g['multi'].values,g['beat'].values)]
    best=None
    for s in range(3):
        pr=gen_once(rows,s,reuse=0.8,repel=1.0); tv=0.5*np.abs(hist(pr)-hist(PRIOR)).sum()
        if best is None or tv<best[0]: best=(tv,pr)
    gp=qmatch(best[1],PRIOR)
    panels.append((g['x'].values,gp,df[df['file']==fn]['type'].values,
                   df[df['file']==fn]['beat'].values,fn.split('.')[0][:18]))
    meta.append(dict(song=fn.split('.')[0][:18], n=len(g)))

order=list(range(len(panels)))*2
kind=['truth']*len(panels)+['gen']*len(panels)
idx=list(range(2*len(panels))); rng2=np.random.RandomState(5); rng2.shuffle(idx)
fig,axes=plt.subplots(2,4,figsize=(18,8.6),gridspec_kw={"wspace":0.04,"hspace":0.08})
answer={}
for slot,j in enumerate(idx):
    k=j%len(panels); is_gen=(j>=len(panels))
    xs,tps,bs,name=panels[k][(1 if is_gen else 0)],panels[k][2],panels[k][3],panels[k][4]
    ax=axes[slot//4][slot%4]
    for t in COL:
        mm=(tps==t)
        ax.scatter(xs[mm],bs[mm],s=3.5,c=COL[t],linewidths=0,alpha=0.85)
    ax.set_xlim(-8.2,8.2); ax.set_ylim(bs.max()+2,-2); ax.axvline(0,color="#888",lw=0.5,ls=":")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"#{slot+1}",fontsize=13,fontweight="bold")
    answer[f"#{slot+1}"]="生成" if is_gen else "真谱"
fig.suptitle("下面 8 张里，有 4 张是模型生成的、4 张是真谱。能分出来吗？",fontsize=14,fontweight="bold")
plt.tight_layout(rect=[0,0,1,0.94])
plt.savefig(f"{WORK}/tmp/blind_test2.png",dpi=120,bbox_inches="tight")
json.dump(answer,open(f"{WORK}/tmp/blind_answer.json","w"),ensure_ascii=False,indent=1)
print("拼好了，答案已存 tmp/blind_answer.json")
print(json.dumps(answer,ensure_ascii=False))
