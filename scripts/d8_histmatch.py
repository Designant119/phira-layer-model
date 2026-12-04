"""生成后做分位匹配（直方图匹配），把生成谱的 |x| 幅度拉到训练集先验。"""
import importlib.util, json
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
PRIOR=np.sort(train['x'].values)          # 先验样本，用于分位映射

def hist(x,lo=-8,hi=8,w=0.5):
    n=int((hi-lo)/w); idx=np.clip(((np.asarray(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(idx,minlength=n).astype(float); return h/h.sum()

def match(gen):
    """把生成值按其自身分位映射到先验的对应分位"""
    g=np.sort(gen); r=np.argsort(np.argsort(gen)).astype(float)/(len(gen)-1)
    idx=np.clip((r*(len(PRIOR)-1)).astype(int),0,len(PRIOR)-1)
    return PRIOR[idx]

def gen_once(g,seed):
    t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float); b=g['beat'].values
    is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    r=np.random.RandomState(seed); preds=[]; seq=[]
    for i in range(len(g)):
        if i==0:
            x0=float(r.choice(np.arange(-8,8,0.5))); seq.append(dict(x=x0,t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at)); preds.append(x0); continue
        seq.append(dict(x=preds[-1],t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy(); p=p/p.sum(); k=r.choice(len(cen),p=p)
        preds.append(float(cen[k])+r.uniform(-0.5,0.5))
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=620]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:5]
print(f"曲目 {len(sel)}",flush=True)
rows=[]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    xt=g['x'].values; truth_h=hist(xt)
    best=None
    for s in range(4):
        pr=gen_once(g,s); tv=0.5*np.abs(hist(pr)-hist(PRIOR)).sum()
        if best is None or tv<best[0]: best=(tv,s,pr)
    pr=best[2]; pm=match(pr)
    r=dict(song=fn[:28], n=len(g),
           raw_absx=float(np.abs(pr).mean()), match_absx=float(np.abs(pm).mean()), truth_absx=float(np.abs(xt).mean()),
           raw_center=float((np.abs(pr)<=2).mean()), match_center=float((np.abs(pm)<=2).mean()), truth_center=float((np.abs(xt)<=2).mean()),
           raw_tv=float(0.5*np.abs(hist(pr)-truth_h).sum()), match_tv=float(0.5*np.abs(hist(pm)-truth_h).sum()),
           raw_le1=float((np.abs(pr-xt)<=1).mean()), match_le1=float((np.abs(pm-xt)<=1).mean()))
    rows.append(r)
    print(f"{r['song']:30s} |x| {r['raw_absx']:.2f}→{r['match_absx']:.2f} (真 {r['truth_absx']:.2f}) | "
          f"TV {r['raw_tv']:.3f}→{r['match_tv']:.3f} | ±1 {r['raw_le1']:.3f}→{r['match_le1']:.3f}", flush=True)

agg={k:float(np.mean([r[k] for r in rows])) for k in ['raw_absx','match_absx','truth_absx','raw_center','match_center','truth_center','raw_tv','match_tv','raw_le1','match_le1']}
print("\n汇总:",json.dumps({k:round(v,3) for k,v in agg.items()},ensure_ascii=False))
json.dump(dict(per_song=rows,agg=agg),open(f"{WORK}/d8_histmatch_results.json","w"),indent=1,ensure_ascii=False)
