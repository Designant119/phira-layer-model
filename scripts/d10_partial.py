"""部分观测补全：随机给出 k% 的 note 位置，其余靠模型补，看命中率随 k 的变化。
这条曲线就是「辅助排键」的实际价值曲线。"""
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

def run(g, k, seed):
    """k: 已知比例。返回 (预测 note 的误差统计)"""
    rng=np.random.RandomState(seed)
    n=len(g); xt=g['x'].values; t=g['type'].map(TYPES).values
    m=g['multi'].values.astype(float); b=g['beat'].values
    is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    known=rng.rand(n) < k
    known[0]=True                     # 曲首总是给
    preds=np.zeros(n); seq=[]
    errs=[]
    for i in range(n):
        if known[i]:
            xv=float(xt[i])
        else:
            f=s4n.feats_for(seq) if len(seq)>0 else None
            if f is None:
                xv=float(np.mean(xt))
            else:
                with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
                # argmax 解码：补全场景人类要的是"给一个位置"
                xv=float(cen[lg.argmax().item()])
        preds[i]=xv
        seq.append(dict(x=xv,t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at))
    unk=~known
    e=np.abs(preds[unk]-xt[unk])
    return dict(n=int(unk.sum()), le05=float((e<=0.5).mean()), le1=float((e<=1).mean()),
                le2=float((e<=2).mean()), mae=float(e.mean()) if len(e) else 0.0, preds=preds, known=known)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=700]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:10]
print(f"曲目 {len(sel)}",flush=True)
rows=[]
for k in [0.0,0.1,0.25,0.4,0.6,0.8,1.0]:
    agg=dict(k=k,n=0,le05=0.0,le1=0.0,le2=0.0,mae=0.0)
    for fn in sel:
        g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
        r=run(g,k,seed=11)
        if r['n']>0:
            agg['n']+=r['n']; agg['le05']+=r['le05']*r['n']; agg['le1']+=r['le1']*r['n']
            agg['le2']+=r['le2']*r['n']; agg['mae']+=r['mae']*r['n']
    if agg['n']>0:
        for key in ['le05','le1','le2','mae']: agg[key]=round(agg[key]/agg['n'],4)
    rows.append(agg)
    print(f"已知 {k*100:5.0f}%  →  待补 note {agg['n']:5d}  ±0.5 {agg['le05']:.3f}  ±1 {agg['le1']:.3f}  ±2 {agg['le2']:.3f}  MAE {agg['mae']:.2f}",flush=True)

json.dump(rows,open(f"{WORK}/d10_partial_results.json","w"),indent=1,ensure_ascii=False)
print("\n曲线已存 d10_partial_results.json")
