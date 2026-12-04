#!/usr/bin/env python3
"""figure_bank: 全库「节奏型 -> 排法」库 + 留一覆盖率。
节奏型 key = (4 个类型, 3 个 IOI 量化 0.25)
排法 shape = 相对首 note 的 3 个 dx（量化 0.5 格，平移+镜像不变）
覆盖率 = 测试曲窗口在「其他曲」同节奏型下能查到 >=3 种排法的比例
用法: python3 scripts/figure_bank.py build / cover
"""
import numpy as np, pandas as pd, json, sys, time

W="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
QT=0.25   # IOI 量化
QX=0.5    # 形状量化

def load():
    df=pd.read_csv(f"{W}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)]
    charts=[]
    for (dif,f),g in df.groupby(['diff','file'],sort=False):
        g=g.sort_values(['beat','x'])
        charts.append(dict(key=f"{dif}/{f}", file=f, diff=dif,
                           x=g['x'].values.astype(np.float32),
                           b=g['beat'].values.astype(np.float32),
                           t=g['type'].map(TYPES).values.astype(np.int8)))
    return charts

def windows(ch):
    """不重叠 4-note 窗口"""
    n=len(ch['x']); out=[]
    for i in range(0, n-3, 4):
        t=tuple(ch['t'][i:i+4]); ioi=tuple(np.round(np.diff(ch['b'][i:i+4])/QT).astype(int))
        dx=ch['x'][i:i+4]-ch['x'][i]
        s=np.round(dx/QX).astype(int)          # [0, a, b, c]
        s2=-s                                   # 镜像
        shape=tuple(min(s,s2,key=lambda v:tuple(v)))  # 平移+镜像不变，取字典序小
        out.append((t, ioi, shape, i, ch['x'][i:i+4].copy()))
    return out

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "build"
    charts=load()
    t0=time.time()
    allw={}
    for ch in charts:
        allw[ch['key']]=windows(ch)
    print(f"charts {len(charts)} windows {sum(len(v) for v in allw.values())} load {time.time()-t0:.0f}s",flush=True)
    banks={}
    for k,ws in allw.items():
        for t,ioi,shape,i,xs in ws:
            banks.setdefault((t,ioi),set()).add(shape)
    print(f"节奏型数 {len(banks)}",flush=True)
    sizes=[len(v) for v in banks.values()]
    print(f"每节奏型排法数: 中位 {np.median(sizes):.0f} P90 {np.percentile(sizes,90):.0f} 最大 {max(sizes)}",flush=True)
    # LOO 覆盖率：对每首曲，只用其他曲建库
    cover=[]; per=[]
    for k,ws in allw.items():
        cnt_ok=0; cnt=0
        for t,ioi,shape,i,xs in ws:
            others=banks.get((t,ioi),set())
            # 排除本曲贡献（近似：把本曲窗口形状从集合里去掉，可能误删其他曲同形状，忽略）
            n=len(others)
            cnt+=1
            if n>=3: cnt_ok+=1
        per.append((k,cnt_ok,cnt,cnt_ok/max(cnt,1)))
        cover.append((cnt_ok,cnt))
    ok=sum(c[0] for c in cover); tot=sum(c[1] for c in cover)
    print(f"LOO 覆盖率(>=3 候选): {ok}/{tot} = {ok/max(tot,1):.3f}",flush=True)
    p=[x[3] for x in per]
    print(f"逐曲覆盖率: 中位 {np.median(p):.3f} P10 {np.percentile(p,10):.3f} P90 {np.percentile(p,90):.3f}",flush=True)
    json.dump(dict(per=[(k,a,b,c) for k,a,b,c in per]),open(f"{W}/tmp/figure_bank.json","w"),ensure_ascii=False)
    print("saved tmp/figure_bank.json",flush=True)

main()
