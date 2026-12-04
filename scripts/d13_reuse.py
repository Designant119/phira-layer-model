"""位置复用实验：λ 扫描，目标是压 x 唯一率（真谱 0.15）。
复用机制：采样时对"已用过的位置"加概率加成，让谱面自己形成竖条。"""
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
def uniq(x,tol=0.5): return len(np.unique(np.round(np.asarray(x)/0.5).astype(int)))/len(x)

def gen(rows, seed, lam, mem, kappa):
    """lam: 复用加成强度；mem: 记忆窗口；kappa: 库内位置的额外集中度"""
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
            bonus=np.exp(-np.abs(cen[:,None]-recent[None,:])/(0.25+kappa)).max(1)
            p=p*(1+lam*bonus)
        p=p/p.sum()
        k=r.choice(len(cen),p=p)
        # 落点直接取"最近的已用值"的概率，模拟谱师把 note 摆回同一位置
        if lam>0 and used and r.rand()<min(0.9, lam/ (lam+2)):
            v=float(recent[np.argmin(np.abs(recent-cen[k]))])
        else:
            v=float(cen[k])+r.uniform(-0.5,0.5)
        preds.append(v); used.append(v)
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:4]
rows_cache={}
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    rows_cache[fn]=[dict(t=int(t),m=float(m),b=float(b),is_at=(1.0 if g['diff'].iloc[0]=='AT' else 0.0))
                    for t,m,b in zip(g['type'].map(TYPES).values,g['multi'].values,g['beat'].values)]

print("真谱参照唯一率:", round(float(np.mean([uniq(df[df['file']==f]['x'].values) for f in sel])),3),flush=True)
best_rows=[]
for lam in [0.0,1.0,2.0,4.0,8.0]:
    for mem in [12]:
        agg=[]
        for fn in sel:
            g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
            best=None
            for s in range(3):
                pr=gen(rows_cache[fn],s,lam,mem,0.2); tv=0.5*np.abs(hist(pr)-hist(PRIOR)).sum()
                if best is None or tv<best[0]: best=(tv,pr)
            gp=best[1]                     # 先看原始（不 qmatch），因为 qmatch 会打散复用
            gp_q=qmatch(best[1],PRIOR)
            e=np.abs(gp-g['x'].values); eq=np.abs(gp_q-g['x'].values)
            agg.append(dict(le1=float((e<=1).mean()), le1q=float((eq<=1).mean()), mae=float(e.mean()),
                            u=uniq(gp), uq=uniq(gp_q), dx=float(np.median(np.abs(np.diff(gp)))),
                            tv=float(0.5*np.abs(hist(gp)-hist(g['x'].values)).sum()),
                            tvq=float(0.5*np.abs(hist(gp_q)-hist(g['x'].values)).sum())))
        m={k:float(np.mean([a[k] for a in agg])) for k in agg[0]}
        print(f"λ={lam:<4} | 原始: ±1 {m['le1']:.3f} 唯一率 {m['u']:.3f} |dx| {m['dx']:.2f} TV {m['tv']:.3f}  "
              f"|| qmatch: ±1 {m['le1q']:.3f} 唯一率 {m['uq']:.3f} TV {m['tvq']:.3f}",flush=True)
        best_rows.append(dict(lam=lam, **m))
json.dump(best_rows,open(f"{WORK}/d13_reuse_results.json","w"),indent=1,ensure_ascii=False)
