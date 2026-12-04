"""按曲子自适应选 pcopy：用"同曲类型构成"预测该用什么复制强度。
真谱 8 条内精确复用是曲曲不同的，用全局常数必然错。"""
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
train=df[~df['song'].isin(ts)]; test=df[df['song'].isin(ts)]

def feats_of(g):
    t=g['type'].value_counts(normalize=True)
    return np.array([t.get('Tap',0),t.get('Drag',0),t.get('Hold',0),t.get('Flick',0),
                     len(g)/400.0, np.median(np.abs(np.diff(g.sort_values(['beat','x'])['x'].values)))])

def r8(x):
    o=[]
    for i in range(len(x)):
        w=np.concatenate([x[max(0,i-4):i],x[i+1:i+5]])
        o.append(float(np.min(np.abs(w-x[i]))<0.15) if len(w) else 0)
    return float(np.mean(o))

# 训练集：每首的类型构成 → 真谱复用率
tr=[]
for fn,g in train.groupby('file'):
    if 50<=len(g)<=700: tr.append((feats_of(g), r8(g.sort_values(['beat','x'])['x'].values), fn))
F=np.array([a for a,_,_ in tr]); Y=np.array([b for _,b,_ in tr])
print(f"训练集 {len(F)} 首，复用率 均值 {Y.mean():.3f} 范围 {Y.min():.3f}~{Y.max():.3f}")
# 类型构成预测复用率：只取 drag 占比 + 曲长
from sklearn.linear_model import Ridge
m=Ridge(alpha=1.0).fit(F[:,[1,4]], Y)
print(f"用 drag 占比+曲长预测复用率: 训练 R²={m.score(F[:,[1,4]],Y):.3f}")
json.dump(dict(n_train=len(F), reuse_mean=float(Y.mean()), r2=float(m.score(F[:,[1,4]],Y))),
          open(f"{WORK}/d18_autopcopy_results.json","w"),indent=1)
