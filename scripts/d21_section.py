"""分段校准：证明"每段单独调幅度"能救回多少。
这是 oracle 上界测试（用真谱的分段幅度），用来量化"段落信息"值多少分。"""
import importlib.util
import numpy as np, pandas as pd
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4n",f"{WORK}/scripts/step4n_softar.py")
s4n=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)
TYPES=s4n.TYPES
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
ts=set(songs[:max(1,int(len(songs)*0.2))])
def hist(x,lo=-8,hi=8,w=0.5):
    n=int((hi-lo)/w); i=np.clip(((np.asarray(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(i,minlength=n).astype(float); return h/h.sum()
cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in ts and 200<=len(g)<=640]
sel=sorted(cand,key=lambda f: len(df[df['file']==f]))[:6]
print(f"曲目 {len(sel)}\n")
tot={'raw':[], 'seg4':[], 'seg8':[]}
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    xt=g['x'].values
    # 模拟"全曲一把尺子"的生成：按真谱顺序随机打乱位置（保持边缘分布、破坏顺序）
    r=np.random.RandomState(1)
    raw=r.permutation(xt)
    # oracle：按段单独把 |x| 校准到真谱该段水平
    out4=raw.copy(); out8=raw.copy()
    for k,arr in [(4,out4),(8,out8)]:
        for seg_idx in np.array_split(np.arange(len(raw)), k):
            tgt=np.abs(xt[seg_idx]).mean(); cur=np.abs(arr[seg_idx]).mean()
            if cur>1e-6: arr[seg_idx]*=tgt/cur
    for key, gen in [('raw', raw), ('seg4', out4), ('seg8', out8)]:
        r8 = []
        for i in range(len(gen)):
            w = np.concatenate([gen[max(0, i - 4):i], gen[i + 1:i + 5]])
            r8.append(float(np.min(np.abs(w - gen[i])) < 0.15) if len(w) else 0.0)
        tot[key].append(dict(tv=float(0.5 * np.abs(hist(gen) - hist(xt)).sum()),
                             r8=float(np.mean(r8)),
                             dx=float(np.median(np.abs(np.diff(gen))))))
for k in tot:
    m={kk:float(np.mean([a[kk] for a in tot[k]])) for kk in tot[k][0]}
    print(f"{k:6s}  对真谱 TV {m['tv']:.3f}   8条内复用 {m['r8']:.3f}   |dx| {m['dx']:.2f}")
print("\n真谱基准: TV 0, 复用 0.63(全局), |dx| 3.0 左右（逐曲差异大）")
