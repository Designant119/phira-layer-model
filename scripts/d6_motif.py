"""D6 曲内动机级检索：用「最近 L 个时刻组的可观测签名」在本曲更早处找重复乐句，
匹配上就把那段的下一个组 x 抄过来（可镜像）。只用过去，不看未来。"""
import json
import numpy as np, pandas as pd

WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}

df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])

def groups_of(g):
    """返回 list of dict(beat, types(list), xs(list))，按 beat 升序"""
    g=g.sort_values(['beat','x'])
    out=[]
    for bt,gg in g.groupby('beat'):
        out.append(dict(beat=float(bt), t=list(gg['type'].map(TYPES).values), x=list(gg['x'].values)))
    return out

def sig(gs, i, L):
    """第 i 组往前 L 组的签名：类型多重集 + 组大小 + 与前组 dt(量化 1/4 拍)"""
    if i-L+1 < 0: return None
    parts=[]
    for j in range(i-L+1, i+1):
        dt = 0.0 if j==0 else min(gs[j]['beat']-gs[j-1]['beat'], 8.0)
        parts.append((len(gs[j]['t']), tuple(sorted(gs[j]['t'])), round(dt*4)/4))
    return tuple(parts)

def predict(gs, L, use_mirror=False):
    """对每个组给出预测 x 列表（或 None）"""
    preds=[None]*len(gs)
    keys={}
    for i in range(len(gs)):
        s=sig(gs,i,L)
        if s is None: continue
        cand=keys.get(s)
        if cand:
            # 取最近一次不重叠的匹配
            src=cand[-1]
            if src+L < i:
                tgt=gs[i]; ref=gs[src+L]
                px=ref['x']
                px_sorted=sorted(px)
                xs=[]
                for t in tgt['t']:
                    xs.append(px_sorted[0] if len(px_sorted)==1 else px_sorted[min(len(px_sorted)-1, len(xs))])
                best=None; bestd=1e9
                # 两种对齐：按顺序 或 按镜像
                opt1=px_sorted[:len(tgt['t'])] if len(px_sorted)>=len(tgt['t']) else px_sorted
                opt2=[-v for v in opt1]
                score=0
                if use_mirror:
                    # 选与最近已知 x 走势更接近的一侧（用同曲历史均值判方向）
                    score=1
                preds[i]=dict(x=opt1, src=src, mirrored=False, alt=opt2)
        keys.setdefault(s, []).append(i)
    return preds

res={}
for L in [2,4,6,8]:
    for mir in [False, True]:
        cov=0; tot=0; hit1=0; hit1m=0; hit05=0; mae_sum=0.0
        for fn,g in df[df['song'].isin(test_songs)].groupby('file'):
            gs=groups_of(g); pr=predict(gs,L,use_mirror=mir)
            for i,p in enumerate(pr):
                if p is None: continue
                tg=np.array(gs[i]['x']); 
                if len(p['x'])<len(tg): continue
                pv=np.array(p['x'])[:len(tg)]
                e=np.abs(pv-tg); em=np.abs(np.array(p['alt'])[:len(tg)]-tg)
                cov+=len(tg); tot+=len(tg)
                hit1+=(e<=1).sum(); hit05+=(e<=0.5).sum(); mae_sum+=e.sum()
                if mir: hit1m+=(em<=1).sum()
        res[f"L{L}_mir{int(mir)}"]=dict(n=cov, le1=float(hit1/max(cov,1)), le05=float(hit05/max(cov,1)),
                                        mae=float(mae_sum/max(cov,1)), le1_mirror=float(hit1m/max(cov,1)))
        print(f"L={L} mirror={mir} 覆盖 {cov}  note  ±1格 {hit1/max(cov,1):.4f}  ±0.5 {hit05/max(cov,1):.4f}  MAE {mae_sum/max(cov,1):.2f}", flush=True)

json.dump(res, open(f"{WORK}/d6_motif_results.json","w"), indent=1, ensure_ascii=False)
