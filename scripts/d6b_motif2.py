"""D6b 曲内动机检索 v2：按类型对齐、按窗口方向判镜像、支持组内最近邻分配。"""
import json
import numpy as np, pandas as pd
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])

def groups_of(g):
    g=g.sort_values(['beat','x']); out=[]
    for bt,gg in g.groupby('beat'):
        out.append(dict(beat=float(bt), t=list(gg['type'].map(TYPES).values), x=list(gg['x'].values)))
    return out

def sig(gs,i,L):
    if i-L+1<0: return None
    parts=[]
    for j in range(i-L+1,i+1):
        dt=0.0 if j==0 else min(gs[j]['beat']-gs[j-1]['beat'],8.0)
        parts.append((len(gs[j]['t']), tuple(gs[j]['t']), round(dt*4)/4))
    return tuple(parts)

def align_by_type(tgt_t, src_x, flip):
    """把源组 x 按类型分配给目标组；同类型多个时按顺序取"""
    pool={}
    for t,v in zip(sorted(tgt_t), src_x):
        pass
    # 按类型分桶
    buckets={}
    for t,v in zip([0]*len(src_x), src_x): pass
    return None

def build_pool(src_t, src_x, flip):
    b={}
    for t,v in zip(src_t, src_x):
        b.setdefault(t,[]).append(-v if flip else v)
    return b

def assign(tgt_t, pool):
    b={k:list(v) for k,v in pool.items()}
    out=[]
    for t in tgt_t:
        if b.get(t):
            out.append(b[t].pop(0))
        else:
            # 类型没有就退而取任意剩余
            any_left=[k for k in b if b[k]]
            out.append(b[any_left[0]].pop(0) if any_left else 0.0)
    return out

def run(L, flip_mode):
    cov=0; h1=0; h05=0; mae=0.0; per_song=[]
    for fn,g in df[df['song'].isin(test_songs)].groupby('file'):
        gs=groups_of(g)
        keys={}
        for i in range(len(gs)):
            s=sig(gs,i,L)
            if s is not None and i-L>=0:
                # 预测第 i 组（用 0..i 的签名不能看见第 i 组自己，所以用 0..i-1）
                pass
        # 正确做法：用 0..i-1 的签名去预测第 i 组
        keys={}
        for i in range(len(gs)):
            s_prev=sig(gs,i-1,L+1) if i>=L+1 else None
            if s_prev is not None:
                # 找更早的同样窗口
                cand=keys.get(s_prev)
                if cand:
                    src=cand[-1]
                    if src+L+1 <= i:
                        ref=gs[src+L+1]
                        # 方向：看匹配窗口末组与首组的 x 走向，与当前窗口比
                        flip = flip_mode and (np.mean(gs[i-1]['x']) * np.mean(ref['x']) < 0)
                        pool=build_pool(ref['t'], ref['x'], flip)
                        pv=assign(gs[i]['t'], pool)
                        if pv:
                            tg=np.array(gs[i]['x']); e=np.abs(np.array(pv)-tg)
                            cov+=len(tg); h1+=(e<=1).sum(); h05+=(e<=0.5).sum(); mae+=e.sum()
            keys.setdefault(s_prev if s_prev is not None else (), []).append(i)
    return dict(n=int(cov), le1=float(h1/max(cov,1)), le05=float(h05/max(cov,1)), mae=float(mae/max(cov,1)))

for L in [2,4,6]:
    for fm in [False,True]:
        r=run(L,fm); print(f"L={L} flip={fm}  {json.dumps(r,ensure_ascii=False)}", flush=True)
