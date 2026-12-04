#!/usr/bin/env python3
"""k-NN 查表探底：用最近 3 个 note 的 (格点 x, 类型, dt 桶) 作 key，
查训练集同 key 的下一位置经验分布，看 top1 对比 MLP，判断历史信息是否用尽。
"""
import json
import numpy as np, pandas as pd
from collections import defaultdict, Counter

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES = {'Tap':0,'Drag':1,'Hold':2,'Flick':3}
XB_MIN, XB_MAX, BIN = -8.0, 8.0, 1.0
C = 16

def to_bin(v): return int(np.clip((v - XB_MIN)//BIN, 0, C-1))

def dt_bucket(d):
    for i, th in enumerate([0.0, 0.125, 0.25, 0.5, 1.0]):
        if d <= th: return i
    return 5

df = pd.read_csv(f"{WORK}/step3_notes.csv")
df = df[df['type'].isin(TYPES)].copy()
df['song'] = df['file'].str.split('.').str[0]
songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
test_songs = set(songs[:max(1,int(len(songs)*0.2))])

table = defaultdict(Counter)   # key -> Counter(next_bin)
minsup = Counter()
n_eval = 0; hit = 0; cov = 0; sup_hits = []

for (dif, fname), g in df.groupby(['diff','file'], sort=False):
    g = g.sort_values(['beat','x']).reset_index(drop=True)
    if len(g) < 4: continue
    x = g['x'].values; t = g['type'].map(TYPES).values; b = g['beat'].values
    is_test = g['song'].iloc[0] in test_songs
    for i in range(3, len(g)):
        key = (to_bin(x[i-1]), dt_bucket(b[i]-b[i-1]), int(t[i-1]),
               to_bin(x[i-2]), dt_bucket(b[i-1]-b[i-2]), int(t[i-2]),
               to_bin(x[i-3]), dt_bucket(b[i-2]-b[i-3]), int(t[i-3]))
        nxt = to_bin(x[i])
        if is_test:
            n_eval += 1
            cnt = table.get(key)
            if cnt and sum(cnt.values()) >= 20:
                cov += 1
                pred = cnt.most_common(1)[0][0]
                if pred == nxt: hit += 1
                sup_hits.append(cnt)
        else:
            table[key][nxt] += 1

print(f"test note 数 {n_eval}，key 支持>=20 的覆盖 {cov} ({100*cov/max(1,n_eval):.1f}%)，覆盖内 top1 {hit/max(1,cov):.4f}")
# 同子集上 MLP 的 top1 需要另一脚本算，这里先给查表结果
json.dump(dict(n_eval=n_eval, covered=cov, cov_rate=cov/max(1,n_eval), top1_in_cov=hit/max(1,cov)), open(f"{WORK}/tmp/knn_probe.json",'w'), indent=1)
