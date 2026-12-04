"""同特征 GBDT 对照（HistGradientBoosting，16 类）。"""
import json, importlib.util, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4p",f"{WORK}/scripts/step4p_global.py")
s4p=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4p)
C=16; XB=-8.0; BIN=1.0; centers=XB+(np.arange(C)+0.5)*BIN
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(s4p.TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
X,meta=s4p.build(df)
songs=sorted(meta['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
te=meta['song'].isin(set(songs[:max(1,int(len(songs)*0.2))])).values
y=np.array([s4p.to_bin(v) for v in meta['x'].values])
Xtr,ytr=X[~te],y[~te]; Xte,yte=X[te],y[te]; xte=meta.loc[te,'x'].values
print(f"train {len(Xtr)} test {len(Xte)}",flush=True)
t0=time.time()
for it in [100,200]:
    m=HistGradientBoostingClassifier(max_iter=it,max_depth=6,learning_rate=0.1,
                                     early_stopping=False,l2_regularization=1e-4,random_state=0)
    m.fit(Xtr,ytr)
    pr=m.predict(Xte); e=np.abs(centers[pr]-xte)
    r=dict(max_iter=it,top1=round(float((pr==yte).mean()),4),le1=round(float((e<=1).mean()),4),
           le05=round(float((e<=0.5).mean()),4),mae=round(float(e.mean()),3),sec=round(time.time()-t0,1))
    print(json.dumps(r),flush=True)
    json.dump(r,open(f"{WORK}/step4_gbdt_{it}.json","w"),indent=1)
