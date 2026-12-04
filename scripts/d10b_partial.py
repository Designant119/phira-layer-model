"""部分观测补全 v2（修 off-by-one：先把当前 note 以占位 x 追加进 seq，再取特征）。"""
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

def run(g,k,seed):
    rng=np.random.RandomState(seed)
    n=len(g); xt=g['x'].values; t=g['type'].map(TYPES).values
    m=g['multi'].values.astype(float); b=g['beat'].values
    is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    known=rng.rand(n)<k; known[0]=True
    preds=np.zeros(n); seq=[]
    for i in range(n):
        # 当前 note 先入 seq，x 先用上一位置占位（feats_for 也只用它算相邻差）
        ph = float(xt[i-1]) if i>0 else float(np.mean(xt))
        seq.append(dict(x=ph,t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at))
        if known[i]:
            xv=float(xt[i])
        else:
            with torch.no_grad(): lg=model(torch.from_numpy(s4n.feats_for(seq)[None,:]))[0]
            xv=float(cen[lg.argmax().item()])
        preds[i]=xv
        seq[-1]['x']=xv
    unk=~known
    e=np.abs(preds[unk]-xt[unk])
    return dict(n=int(unk.sum()), le05=float((e<=0.5).mean()), le1=float((e<=1).mean()),
                le2=float((e<=2).mean()), mae=float(e.mean()) if len(e) else 0.0)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=700]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:10]
print(f"曲目 {len(sel)}",flush=True)
for k in [0.0,0.1,0.25,0.4,0.6,0.8]:
    agg=dict(k=k,n=0,le05=0.0,le1=0.0,le2=0.0,mae=0.0)
    for fn in sel:
        g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
        r=run(g,k,seed=11)
        if r['n']>0:
            for key in ['le05','le1','le2','mae']: agg[key]+=r[key]*r['n']
            agg['n']+=r['n']
    if agg['n']>0:
        for key in ['le05','le1','le2','mae']: agg[key]=round(agg[key]/agg['n'],4)
    print(f"已知 {k*100:5.0f}%  待补 {agg['n']:5d}  ±0.5 {agg['le05']:.3f}  ±1 {agg['le1']:.3f}  ±2 {agg['le2']:.3f}  MAE {agg['mae']:.2f}",flush=True)
