"""Copy 头（后处理版）：采样时按概率从最近窗口复制一条真实用过的位置，
而不是每次都在新位置抖。真谱 8 条内精确复用 0.63，chartgen 只有 0.27。"""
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
    n=int((hi-lo)/w); i=np.clip(((np.asarray(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(i,minlength=n).astype(float); return h/h.sum()
def qmatch(g,p):
    r=np.argsort(np.argsort(g)).astype(float)/max(len(g)-1,1)
    return p[np.clip((r*(len(p)-1)).astype(int),0,len(p)-1)]

def gen(rows, seed, p_copy=0.0, win=8, reuse=0.8, repel=1.0):
    r=np.random.RandomState(seed); preds=[]; seq=[]; used=[]; ut=[]; gx=[]; lb=None
    for i,row in enumerate(rows):
        if row['b']!=lb: gx=[]; lb=row['b']
        if i==0:
            x=float(r.choice(np.arange(-8,8,0.5))); seq.append(dict(x=x,**row))
            preds.append(x); used.append(x); ut.append(row['t']); gx.append(x); continue
        # copy 头：按概率从窗口里挑同类型最近的一条原值
        copied=False
        if p_copy>0 and r.rand()<p_copy and used:
            cand=[j for j in range(max(0,len(used)-win),len(used)) if ut[j]==row['t']]
            if not cand: cand=list(range(max(0,len(used)-win),len(used)))
            j=cand[int(r.randint(0,len(cand)))]
            x=float(used[j]); copied=True
        if copied:
            seq.append(dict(x=x,**row)); preds.append(x); used.append(x); ut.append(row['t']); gx.append(x); continue
        seq.append(dict(x=preds[-1],**row))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy()
        if reuse>0 and used:
            p=p*(1+reuse*np.exp(-np.abs(cen[:,None]-np.array(used[-12:])[None,:])/0.45).max(1))
        if repel>0 and gx:
            p=p*np.exp(np.abs(cen[:,None]-np.array(gx)[None,:]).min(1)/repel)
        p=p/p.sum(); k=r.choice(len(cen),p=p)
        x=float(cen[k])+r.uniform(-0.5,0.5)
        preds.append(x); used.append(x); ut.append(row['t']); gx.append(x)
    return np.array(preds)

def reuse8(xs):
    out=[]
    for i in range(len(xs)):
        w=np.concatenate([xs[max(0,i-4):i], xs[i+1:i+5]])
        out.append(float(np.min(np.abs(w-xs[i]))<0.15) if len(w) else 0.0)
    return float(np.mean(out))

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:4]
cache={}
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    cache[fn]=([dict(t=int(t),m=float(m),b=float(b),is_at=(1.0 if g['diff'].iloc[0]=='AT' else 0.0))
                for t,m,b in zip(g['type'].map(TYPES).values,g['multi'].values,g['beat'].values)],
               g['x'].values, (g['type'].values=='Drag'))

tg=[reuse8(cache[f][1]) for f in sel]
td=[np.median(np.abs(np.diff(cache[f][1]))[cache[f][2][1:]]) for f in sel if cache[f][2][1:].any()]
print(f"真谱: 8条内复用 {np.mean(tg):.3f}  drag|dx| {np.nanmean(td):.2f}\n")
for pc in [0.0,0.15,0.3,0.45,0.6]:
    a=[]
    for fn in sel:
        rows,xt,isdrag=cache[fn]
        pr=qmatch(gen(rows,seed=5,p_copy=pc),PRIOR)
        e=np.abs(pr-xt)
        dd=np.median(np.abs(np.diff(pr))[isdrag[1:]]) if isdrag[1:].any() else np.nan
        a.append(dict(le1=float((e<=1).mean()), r8=reuse8(pr), dd=dd,
                      tv=float(0.5*np.abs(hist(pr)-hist(xt)).sum())))
    m={k:float(np.nanmean([x[k] for x in a])) for k in a[0]}
    print(f"复制概率 {pc:.2f}  ±1 {m['le1']:.3f}  8条内复用 {m['r8']:.3f}  drag|dx| {m['dd']:.2f}  TV {m['tv']:.3f}")
