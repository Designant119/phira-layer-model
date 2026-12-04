"""验证：MERT 音频特征能不能区分「不同的乐段」——即不同特征聚类下的位置规律是否不同。
第一首配对样本：ハテ（谱面有 IN/AT，音频 + MERT 特征都在）。"""
import numpy as np, pandas as pd
F="/home/user/Doubao/chats/38454082869360130/noteforge/features/test_hate/features/24faf281c7c82e7a76c83043581c33d46843540bad4e05e3c16b639aba856794"
L=np.load(f"{F}/L12.npy").astype(np.float32)   # (T,1024)
T=np.load(f"{F}/times_s.npy")
BPM=217.4
df=pd.read_csv("step3_notes_dedup.csv")
g=df[df['file'].str.contains('ハテ')&(df['diff']=='IN')].sort_values(['beat','x'])
t_sec = g['beat'].values / BPM * 60.0
idx = np.clip(np.searchsorted(T, t_sec), 0, len(T)-1)
feat = L[idx]                                  # 每个 note 对应的音频特征
x = g['x'].values
print("配对成功:", len(x), "note  特征", feat.shape)

# 用特征做 KMeans 聚类，看每一簇的位置规律是否不同
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
fs = StandardScaler().fit_transform(feat)
km = KMeans(n_clusters=8, n_init=10, random_state=0).fit(fs)
lab = km.labels_
rows=[]
for c in range(8):
    m=lab==c
    if m.sum()<15: continue
    rows.append(dict(cluster=c, n=int(m.sum()), mx=float(np.abs(x[m]).mean()),
                     mid=float((np.abs(x[m])<=2).mean()),
                     dx=float(np.median(np.abs(np.diff(x[m]))) if m.sum()>3 else np.nan)))
R=pd.DataFrame(rows)
print("\n按音频特征聚类，各簇的位置规律：")
print(R.to_string(index=False))
print(f"\n簇间 mean|x| 的极差: {R['mx'].max()-R['mx'].min():.2f} 格")
print(f"簇间 中间占比 极差: {R['mid'].max()-R['mid'].min():.2f}")
print("\n对照：全曲 mean|x| %.2f" % np.abs(x).mean())
# 也看：特征能否预测「接下来 16 条的平均宽度」
wid = pd.Series(np.abs(x)).rolling(32,center=True,min_periods=8).mean().bfill().ffill().values
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
sc = cross_val_score(Ridge(alpha=10), fs, wid, cv=5, scoring='r2')
print(f"\n音频特征预测【局部宽度】的交叉验证 R²: {sc.mean():.3f}")
