"""组内协调采样：同 (beat) 组的后续 note 被"组内已有位置"吸引，治多押比真谱宽 25%。
σ 扫描。"""
import json, importlib.util
import numpy as np, pandas as pd, torch
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4n",f"{WORK}/scripts/step4n_softar.py")
s4n=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)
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
def qmatch(g,p):
    r=np.argsort(np.argsort(g)).astype(float)/max(len(g)-1,1)
    return p[np.clip((r*(len(p)-1)).astype(int),0,len(p)-1)]

def gen(rows, seed, sigma, sign=1.0, reuse=0.8, mem=12):
    r=np.random.RandomState(seed); preds=[]; seq=[]; used=[]; group_x=[]; last_beat=None
    for i,row in enumerate(rows):
        if row['b']!=last_beat: group_x=[]; last_beat=row['b']
        if i==0:
            x0=float(r.choice(np.arange(-8,8,0.5))); seq.append(dict(x=x0,**row)); preds.append(x0); used.append(x0); group_x.append(x0); continue
        seq.append(dict(x=preds[-1],**row))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy()
        if reuse>0 and used:
            recent=np.array(used[-mem:])
            p=p*(1+reuse*np.exp(-np.abs(cen[:,None]-recent[None,:])/0.45).max(1))
        if sigma is not None and group_x:
            gx=np.array(group_x)
            p=p*np.exp( sign*np.abs(cen[:,None]-gx[None,:]).min(1)/sigma)   # sign=+1 排斥（组内拉开），-1 吸引
        p=p/p.sum()
        v=float(cen[r.choice(len(cen),p=p)])+r.uniform(-0.5,0.5)
        preds.append(v); used.append(v); group_x.append(v)
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:4]
cache={}
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    cache[fn]=[dict(t=int(t),m=float(m),b=float(b),is_at=(1.0 if g['diff'].iloc[0]=='AT' else 0.0))
               for t,m,b in zip(g['type'].map(TYPES).values,g['multi'].values,g['beat'].values)]

def grpstats(g, xs):
    sp=[]; 
    tmp=pd.DataFrame(dict(b=g['beat'].values, x=xs))
    for b,gg in tmp.groupby('b'):
        if len(gg)>=2: sp.append(float(gg['x'].max()-gg['x'].min()))
    return (float(np.median(sp)) if sp else np.nan), len(sp)

ref=[]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    ref.append(grpstats(g,g['x'].values)[0])
print("真谱组内跨度中位:",round(float(np.mean(ref)),3),flush=True)

for sg in [None,3.0,2.0,1.5,1.0,0.6]:
    a=[]
    for fn in sel:
        g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
        pr=gen(cache[fn], seed=7, sigma=sg, sign=1.0)
        gp=qmatch(pr,PRIOR)
        e=np.abs(gp-g['x'].values); sp,n=grpstats(g,gp)
        a.append(dict(le1=float((e<=1).mean()), mae=float(e.mean()), spread=sp,
                      tv=float(0.5*np.abs(hist(gp)-hist(g['x'].values)).sum())))
    m={k:float(np.nanmean([x[k] for x in a])) for k in a[0]}
    print(f"排斥 σ={str(sg):<5} ±1 {m['le1']:.3f}  MAE {m['mae']:.2f}  组内跨度 {m['spread']:.2f}  TV {m['tv']:.3f}",flush=True)
