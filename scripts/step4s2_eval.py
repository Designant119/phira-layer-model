"""step4s2: delta 模型的一步误差评测（真值历史 + 预测位移，不累加）。"""
import json, importlib.util
import numpy as np, pandas as pd, torch, torch.nn as nn
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4p", f"{WORK}/scripts/step4p_global.py")
s4p=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4p)
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(s4p.TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
X,meta=s4p.build(df)
x=meta['x'].values.astype(np.float32); dx=np.zeros_like(x); first=np.zeros(len(x),bool)
for fn,g in meta.groupby('file'):
    idx=g.index.values; dx[idx[0]]=x[idx[0]]; first[idx[0]]=True; dx[idx[1:]]=x[idx[1:]]-x[idx[:-1]]
songs=sorted(meta['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
te=meta['song'].isin(set(songs[:max(1,int(len(songs)*0.2))])).values
m=nn.Sequential(nn.Linear(X.shape[1],384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,2))
m.load_state_dict(torch.load(f"{WORK}/tmp/delta_best.pt",map_location='cpu')); m.eval()
with torch.no_grad(): mud=m(torch.from_numpy(X[te]))[:,0].numpy()
# 一步：非曲首用 x_{i-1}(真) + dx_pred
prev=np.zeros_like(mud)
sub=meta[te].reset_index(drop=True)
for fn,g in sub.groupby('file'):
    ii=g.index.values
    prev[ii[0]]=0.0
    prev[ii[1:]]=sub.loc[ii[:-1],'x'].values
xx=sub['x'].values
pred=np.where(first[te], mud, prev+mud)
err=np.abs(pred-xx)
r=dict(le05=float((err<=0.5).mean()),le1=float((err<=1.0).mean()),le2=float((err<=2.0).mean()),mae=float(err.mean()),n=int(te.sum()))
print("delta 一步:",json.dumps(r,ensure_ascii=False))
json.dump(r,open(f"{WORK}/step4_model_delta.json","w"),indent=1,ensure_ascii=False)
