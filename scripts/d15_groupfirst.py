"""人只放每拍组首（组内第一个 note），模型补同押其余。
这是「谱师排骨架、模型填多押」的真实形态。同时统计 top-3 候选覆盖率。"""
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
model=s4n.load_model(); cen=s4n.centers()

def run(g):
    n=len(g); xt=g['x'].values; t=g['type'].map(TYPES).values
    m=g['multi'].values.astype(float); b=g['beat'].values
    is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    # 组首给位置：每拍第一个 note 已知
    known=np.zeros(n,bool)
    prev=None
    for i in range(n):
        if b[i]!=prev: known[i]=True; prev=b[i]
    known[0]=True
    preds=np.zeros(n); seq=[]; top3=np.zeros((n,3))
    for i in range(n):
        ph=float(xt[i-1]) if i>0 else float(np.mean(xt))
        seq.append(dict(x=ph,t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at))
        if known[i]:
            xv=float(xt[i]); p3=[xv,xv,xv]
        else:
            with torch.no_grad(): lg=model(torch.from_numpy(s4n.feats_for(seq)[None,:]))[0]
            p3=[float(cen[j]) for j in lg.argsort(descending=True)[:3].tolist()]
            xv=p3[0]
        preds[i]=xv; seq[-1]['x']=xv; top3[i]=p3
    unk=~known; e=np.abs(preds[unk]-xt[unk])
    e3=np.min(np.abs(top3[unk]-xt[unk,None]),axis=1)
    return dict(n=int(unk.sum()), le05=float((e<=0.5).mean()), le1=float((e<=1).mean()),
                le2=float((e<=2).mean()), mae=float(e.mean()) if len(e) else 0.0,
                top3_1=float((e3<=1).mean()))

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=700]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:10]
agg=dict(n=0,le05=0.,le1=0.,le2=0.,mae=0.,top3_1=0.)
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    r=run(g)
    if r['n']>0:
        for k in ['le05','le1','le2','mae','top3_1']: agg[k]+=r[k]*r['n']
        agg['n']+=r['n']
for k in ['le05','le1','le2','mae','top3_1']: agg[k]=round(agg[k]/agg['n'],4)
print(f"曲目 {len(sel)}  待补 note {agg['n']}")
print(f"±0.5 {agg['le05']:.3f}  ±1 {agg['le1']:.3f}  ±2 {agg['le2']:.3f}  MAE {agg['mae']:.2f}  top3±1 {agg['top3_1']:.3f}")
json.dump(agg,open(f"{WORK}/d15_groupfirst_results.json","w"),indent=1,ensure_ascii=False)
