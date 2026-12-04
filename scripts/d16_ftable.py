"""一阶转移表：按类型的 |dx| 转移律，替代 chartgen 的三层手工校准。
key = (上一 note 0.5 格桶, 上类型, 本类型, 间隔桶)，value = 本 note 桶分布。"""
import json, importlib.util
import numpy as np, pandas as pd
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES=['Tap','Drag','Hold','Flick']
def bucket(x): return int(np.clip(np.round(x/0.5)+16,0,31))   # 0..31 对应 -8..+7.5 格
def dt_bucket(d): return int(min(max(np.floor(np.log2(max(d,0.03125))+5),0),9))

df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
ts=set(songs[:max(1,int(len(songs)*0.2))])
train=df[~df['song'].isin(ts)].sort_values(['file','beat','x'])

# 建表
tab={}
for f,g in train.groupby('file'):
    x=g['x'].values; t=g['type'].values; b=g['beat'].values; m=g['multi'].values
    prev=None
    for i in range(1,len(g)):
        k=(bucket(x[i-1]), TYPES.index(t[i-1]), TYPES.index(t[i]), dt_bucket(b[i]-b[i-1]) if b[i]>b[i-1] else 0)
        tab.setdefault(k, []).append(bucket(x[i]))
tab={k:np.array(v) for k,v in tab.items()}
print("表大小", len(tab), "总样本", sum(len(v) for v in tab.values()))

def sample(rows, rng):
    """rows: [{t,m,b}] 只给节奏，逐 note 从表里抽桶"""
    pred=[]; bt=[]; tt=[]; bb=[]
    x0=float(rng.choice(np.arange(-8,8,0.5)))
    pred.append(x0); bt.append(bucket(x0)); tt.append(rows[0]['t']); bb.append(rows[0]['b'])
    for i in range(1,len(rows)):
        k=(bt[-1], tt[-1], rows[i]['t'], dt_bucket(rows[i]['b']-bb[-1]) if rows[i]['b']>bb[-1] else 0)
        if k in tab:
            dist=tab[k]; v=rng.choice(dist)
        else:
            v=int(rng.randint(0,32))
        vv=(float(v)-16)*0.5 + rng.uniform(-0.25,0.25)
        pred.append(vv); bt.append(v); tt.append(rows[i]['t']); bb.append(rows[i]['b'])
    return np.array(pred)

def replay(rows, truth, mode):
    """teacher forcing：每步给真值，看表预测的桶对不对"""
    ok=0; ok1=0; n=0
    for i in range(1,len(rows)):
        k=(bucket(truth[i-1]), rows[i-1]['t'], rows[i]['t'],
           dt_bucket(rows[i]['b']-rows[i-1]['b']) if rows[i]['b']>rows[i-1]['b'] else 0)
        if k not in tab: continue
        dist=tab[k]; vals=np.bincount(dist,minlength=32)/len(dist)
        top=int(vals.argmax())
        n+=1
        if top==bucket(truth[i]): ok+=1
        if abs(top-bucket(truth[i]))<=2: ok1+=1
    return ok/max(n,1), ok1/max(n,1), n

cols=['type','multi','beat','x']
cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 100<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:4]
print(f"\n对照曲目 {len(sel)}")
tot_s={'tf':0,'tf1':0,'n':0}
gen_stats=[]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    rows=[dict(t=TYPES.index(t),m=float(m),b=float(b)) for t,m,b in zip(g['type'].values,g['multi'].values,g['beat'].values)]
    tf,tf1,n=replay(rows,g['x'].values,'tf'); tot_s['tf']+=tf*n; tot_s['tf1']+=tf1*n; tot_s['n']+=n
    r2=np.random.RandomState(3); pr=sample(rows,r2)
    xt=g['x'].values
    e=np.abs(pr-xt)
    # 连续 drag |dx|
    drag=np.array([g['type'].values[i] for i in range(len(g))])=='Drag'
    dxi=np.abs(np.diff(pr))
    stats=dict(le1=float((e<=1).mean()), reuse8=float(np.mean([(lambda w: np.min(np.abs(w-pr[i]))<0.15 if len(w)>0 else False)(np.concatenate([np.delete(pr[max(0,i-4):i],slice(None)), pr[i+1:i+5]]) if False else np.concatenate([np.delete(pr[max(0,i-4):i+1],-1) if i>0 else np.array([]), pr[i+1:i+5]])) for i in range(len(pr))])),
               drag_dx=float(np.median(dxi[drag[1:]])) if drag[1:].any() else np.nan,
               truth_drag_dx=float(np.median(np.abs(np.diff(xt))[drag[1:]])) if drag[1:].any() else np.nan,
               truth_reuse8=float(np.mean([(lambda w: np.min(np.abs(w-xt[i]))<0.15 if len(w)>0 else False)(np.concatenate([np.delete(xt[max(0,i-4):i+1],-1) if i>0 else np.array([]), xt[i+1:i+5]])) for i in range(len(xt))])))
    gen_stats.append(stats)

m={k:float(np.nanmean([s[k] for s in gen_stats])) for k in gen_stats[0]}
print(f"teacher forcing: 桶 top1 {tot_s['tf']/tot_s['n']:.3f}  ±2桶 {tot_s['tf1']/tot_s['n']:.3f}")
print(f"采样生成: ±1格 {m['le1']:.3f}  8条内精确复用 {m['reuse8']:.3f} (真谱 {m['truth_reuse8']:.3f})")
print(f"drag 连续|dx| 中位 {m['drag_dx']:.2f} (真谱 {m['truth_drag_dx']:.2f})")
json.dump(dict(replay=dict(tf=tot_s['tf']/tot_s['n'],tf2=tot_s['tf1']/tot_s['n'],n=tot_s['n']),gen=m),open(f"{WORK}/d16_ftable_results.json","w"),indent=1)
