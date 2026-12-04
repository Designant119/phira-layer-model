"""给采样加"位置记忆"偏置：最近用过的位置更可能被复用，治"散成一盘沙"。
对比 无偏置 / 偏置强度 λ 扫描。"""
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

def gen(rows, seed, lam, mem):
    r=np.random.RandomState(seed); preds=[]; seq=[]; used=[]
    for i,row in enumerate(rows):
        if i==0:
            x0=float(r.choice(np.arange(-8,8,0.5))); seq.append(dict(x=x0,**row)); preds.append(x0); used.append(x0); continue
        seq.append(dict(x=preds[-1],**row))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy()
        if lam>0 and used:
            recent=np.array(used[-mem:])
            bonus=np.exp(-np.abs(cen[:,None]-recent[None,:])/0.5).max(1)   # 离任一近期位置越近，加成越大
            p=p*(1+lam*bonus)
        p=p/p.sum()
        k=r.choice(len(cen),p=p); v=float(cen[k])+r.uniform(-0.5,0.5)
        preds.append(v); used.append(v)
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:4]
print(f"曲目 {len(sel)}",flush=True)

def score(g,pr):
    xt=g['x'].values
    e=np.abs(pr-xt)
    dx=np.abs(np.diff(pr))
    # 结构相似度：多少 note 的 x 与其前后 3 个 note 内的某个位置重合（容差 0.6 格）
    rep=0
    for i in range(len(pr)):
        nb=pr[max(0,i-3):i+4]
        nb=np.delete(nb, min(i,len(nb)-1)) if len(nb)>1 else nb
        if len(nb) and np.min(np.abs(nb-pr[i]))<0.6: rep+=1
    return dict(le1=float((e<=1).mean()), mae=float(e.mean()),
                absdx_med=float(np.median(dx)), rep_frac=float(rep/len(pr)))

for lam in [0.0,0.3,0.8,1.5,3.0]:
    for mem in ([8] if lam>0 else [0]):
        agg=[]
        for fn in sel:
            g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
            rows=[dict(t=int(t),m=float(m),b=float(b),is_at=(1.0 if g['diff'].iloc[0]=='AT' else 0.0))
                  for t,m,b in zip(g['type'].map(TYPES).values,g['multi'].values,g['beat'].values)]
            best=None
            for s in range(3):
                pr=gen(rows,s,lam,mem); tv=0.5*np.abs(hist(pr)-hist(PRIOR)).sum()
                if best is None or tv<best[0]: best=(tv,pr)
            gp=qmatch(best[1],PRIOR)
            agg.append(score(g,gp))
        m={k:float(np.mean([a[k] for a in agg])) for k in agg[0]}
        print(f"λ={lam:<4} mem={mem:<3} ±1 {m['le1']:.3f}  MAE {m['mae']:.2f}  |dx|中位 {m['absdx_med']:.2f}  邻域重合率 {m['rep_frac']:.3f}",flush=True)

# 真谱的邻域重合率作为参照
print("\n真谱参照:",flush=True)
ref=[]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    ref.append(score(g,g['x'].values))
print({k:round(float(np.mean([r[k] for r in ref])),3) for k in ref[0]})
