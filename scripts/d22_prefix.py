"""前缀推段落：只看一首曲子的开头 N 条，预测后半段的"幅度性格"能有多准。
这是给"人先排一段、模型接着"这条路打地基。"""
import numpy as np, pandas as pd
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
df=df[df['type'].isin(['Tap','Drag','Hold','Flick'])].copy()
df['song']=df['file'].str.split('.').str[0]
rows=[]
for fn,g in df.groupby('file'):
    g=g.sort_values(['beat','x']).reset_index(drop=True)
    if len(g)<120: continue
    n=len(g); cut=n//3
    pre=g.iloc[:cut]; post=g.iloc[cut:]
    rows.append(dict(file=fn, mpre=float(np.abs(pre['x']).mean()), mpost=float(np.abs(post['x']).mean()),
                     spre=float(np.abs(pre['x']).std()), spost=float(np.abs(post['x']).std())))
R=pd.DataFrame(rows)
print(f"曲目 {len(R)}")
for a,b in [('mpre','mpost'),('spre','spost')]:
    print(f"  {a} vs {b}: corr {np.corrcoef(R[a],R[b])[0,1]:.3f}")
print(f"\n  全体 mpre 范围 {R['mpre'].min():.2f}~{R['mpre'].max():.2f}")
print(f"  全体 mpost 范围 {R['mpost'].min():.2f}~{R['mpost'].max():.2f}")
# 分档：前1/3给出的幅度，能不能把后2/3的档位分对
R['bin_pre']=pd.qcut(R['mpre'],4,labels=False,duplicates='drop')
R['bin_post']=pd.qcut(R['mpost'],4,labels=False,duplicates='drop')
print(f"\n  用前1/3幅度分4档、看后2/3落同档的比例: {np.mean(R['bin_pre']==R['bin_post']):.3f}（随机 0.25）")
print(f"  相邻档内(±1档)比例: {np.mean(np.abs(R['bin_pre']-R['bin_post'])<=1):.3f}（随机 0.625）")
