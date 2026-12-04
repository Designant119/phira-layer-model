"""能不能从节奏特征预测一首曲子的位置幅度（mean|x|）？"""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold

WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]

rows=[]
for fn,g in df.groupby('file'):
    g=g.sort_values(['beat','x'])
    b=g['beat'].values; t=g['type'].map(TYPES).values; x=g['x'].values
    dt=np.diff(b); dt=dt[dt>0]
    n=len(g); span=float(b.max()-b.min()) if n>1 else 1.0
    rows.append(dict(file=fn, song=g['song'].iloc[0], n=n,
        density=n/max(span,1e-6),                  # 每拍多少 note
        tap_frac=(t==0).mean(), drag_frac=(t==1).mean(), hold_frac=(t==2).mean(), flick_frac=(t==3).mean(),
        multi_frac=float(g['multi'].mean()),
        dt_med=float(np.median(dt)) if len(dt) else 1.0,
        dt_mean=float(dt.mean()) if len(dt) else 1.0,
        span=span,
        at=1.0 if g['diff'].iloc[0]=='AT' else 0.0,
        mean_absx=float(np.abs(x).mean()), sd_x=float(x.std())))
M=pd.DataFrame(rows)
print("曲数",len(M))
print("mean|x| 分布: min %.2f p25 %.2f med %.2f p75 %.2f max %.2f" % (
  M.mean_absx.min(), M.mean_absx.quantile(.25), M.mean_absx.median(), M.mean_absx.quantile(.75), M.mean_absx.max()))

FEATS=['n','density','tap_frac','drag_frac','hold_frac','flick_frac','multi_frac','dt_med','dt_mean','span','at']
X=M[FEATS].values; y=M['mean_absx'].values
kf=KFold(5, shuffle=True, random_state=0)
pr=cross_val_predict(HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.08),
                     X, y, cv=kf)
r2=1-((y-pr)**2).sum()/((y-y.mean())**2).sum()
mae=np.abs(pr-y).mean()
base_mae=np.abs(y-y.mean()).mean()
print(f"GBDT 5折交叉: R2 {r2:.3f}  MAE {mae:.3f}  基线(全用均值) MAE {base_mae:.3f}")
print("降幅 %.1f%%" % (100*(1-mae/base_mae)))

# 特征重要性（用 permutation 近似）
from sklearn.inspection import permutation_importance
m=HistGradientBoostingRegressor(max_iter=200,max_depth=3,learning_rate=0.08).fit(X,y)
pi=permutation_importance(m,X,y,n_repeats=8,random_state=0)
for k,v in sorted(zip(FEATS,pi.importances_mean),key=lambda z:-z[1])[:6]:
    print(f"  {k:10s} {v:.3f}")
json.dump(dict(n=len(M), r2=float(r2), mae=float(mae), base_mae=float(base_mae),
               feats=FEATS, per_song=M[['file','n','mean_absx','sd_x']].to_dict('records')),
          open(f"{WORK}/d9_amplitude_results.json","w"), indent=1, ensure_ascii=False)
