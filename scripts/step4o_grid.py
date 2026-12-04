#!/usr/bin/env python3
"""step4k: 自回归生成测试。
对比两种模式：
  A. teacher forcing：历史用真值 x
  B. 自回归：历史用模型自己预测的 x
选几首测试曲，看生成时误差会不会累积崩掉。
"""
import json
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES = {'Tap':0,'Drag':1,'Hold':2,'Flick':3}
INERTIA = 0.0
K = 8; XB_MIN, XB_MAX, BIN = -8.0, 8.0, 1.0; C = 16
def to_bin(v): return int(np.clip(((v - XB_MIN)//BIN), 0, C-1))
def centers(): return XB_MIN + (np.arange(C)+0.5)*BIN

def load_model():
    model = nn.Sequential(nn.Linear(99,384), nn.ReLU(), nn.Dropout(0.15),
                          nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384,C))
    model.load_state_dict(torch.load(f"{WORK}/tmp/mlp_prevgroup_best.pt", map_location='cpu'))
    model.eval(); return model

def feats_for(seq):
    """seq: list of dict(x, t, m, b, is_at)，返回最后一条的特征向量(99维)"""
    n = len(seq); i = n-1
    f = []
    for j in range(1, K+1):
        if i-j >= 0:
            k = i-j
            f += [seq[k]['x']/8, seq[k]['t']==0, seq[k]['t']==1, seq[k]['t']==2, seq[k]['t']==3, seq[k]['m'],
                  min(seq[i]['b']-seq[k]['b'], 8.0)/8.0, float(seq[i]['b']==seq[k]['b'])]
        else: f += [0,0,0,0,0,0,1.0,0]
    hist = [s['x'] for s in seq[max(0,i-4):i]]
    cur = seq[i]
    f += [cur['t']==0, cur['t']==1, cur['t']==2, cur['t']==3, min(cur['b']-seq[i-1]['b'],8.0)/8.0 if i>=1 else 1.0,
          float(cur['b']==seq[i-1]['b']) if i>=1 else 0.0, cur['is_at'],
          (sum(hist)/len(hist))/8 if hist else 0.0, (float(np.std(hist)) if hist else 0.0)/8]
    # 同类型上一位置
    pv = None
    for k in range(i-1, -1, -1):
        if seq[k]['t'] == cur['t']: pv = seq[k]; break
    if pv: f += [pv['x']/8, min(cur['b']-pv['b'],8.0)/8.0]
    else: f += [0.0,1.0]
    f += [(seq[i-1]['x']-seq[i-2]['x'])/8 if i>=2 else 0.0, (seq[i-2]['x']-seq[i-3]['x'])/8 if i>=3 else 0.0]
    f += [(cur['b']%4.0)/4.0, (cur['b']*4.0)%1.0]
    # 同组
    gs = i
    while gs > 0 and seq[gs-1]['b'] == seq[i]['b']: gs -= 1
    prevs = [s['x'] for s in seq[gs:i]]
    if prevs: f += [prevs[-1]/8, prevs[0]/8, min(prevs)/8, max(prevs)/8, (max(prevs)-min(prevs))/8]
    else: f += [0.0]*5
    f += [min(i-gs,4)/4.0]
    pad=[0.0]*4; pads=[0.0]*4
    for kk in range(min(4,len(prevs))):
        pad[kk]=prevs[-1-kk]/8; pads[kk]=1.0
    f += pad+pads
    # 上一组
    ps = gs
    while ps > 0 and seq[ps-1]['b'] == seq[gs-1]['b']: ps -= 1
    if ps < gs and gs > 0:
        px = [s['x'] for s in seq[ps:gs]]
        f += [sum(px)/len(px)/8, min(px)/8, max(px)/8, (max(px)-min(px))/8, min(len(px),4)/4.0,
              min(cur['b']-seq[gs-1]['b'],8.0)/8.0]
    else: f += [0.0,0.0,0.0,0.0,0.0,1.0]
    return np.array(f, dtype=np.float32)

def run_song(g, mode, model, dec='argmax', temp=1.0):
    """mode='tf' 用真值历史；'ar' 用预测历史；'sic' 定时换回真值(teacher forcing 课程)
       dec='argmax' 硬取桶；'soft' 用 softmax 期望值（连续解码，避免硬跳格）"""
    x_true = g['x'].values; t = g['type'].map(TYPES).values
    m = g['multi'].values.astype(float); b = g['beat'].values
    is_at = 1.0 if g['diff'].iloc[0]=='AT' else 0.0
    preds = []; seq = []
    cen = centers()
    for i in range(len(g)):
        seq.append(dict(x=x_true[i] if (mode=='tf' or i==0) else preds[-1], t=int(t[i]), m=float(m[i]), b=float(b[i]), is_at=is_at))
        if i == 0:
            preds.append(float(x_true[0]))
            continue
        f = feats_for(seq)
        with torch.no_grad():
            lg = model(torch.from_numpy(f[None,:]))[0] / max(temp,1e-6)
            if dec=='argmax':
                v = float(cen[lg.argmax().item()])
            else:
                p = torch.softmax(lg,0).numpy()
                v = float((p*cen).sum())
        if mode!='tf' and INERTIA>0 and len(preds)>0:
            v = (1-INERTIA)*v + INERTIA*preds[-1]
        preds.append(v)
    return np.array(preds)

def main():
    df = pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
    df = df[df['type'].isin(TYPES)].copy()
    df['song'] = df['file'].str.split('.').str[0]
    songs = sorted(df['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
    test_songs = set(songs[:max(1,int(len(songs)*0.2))])
    model = load_model()
    cand=[]
    for fn,g in df.groupby('file'):
        if g['song'].iloc[0] in test_songs and 150<=len(g)<=500: cand.append(fn)
    sel=cand[:6]
    gs=[df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True) for fn in sel]
    print('曲目', len(sel), flush=True)
    grid=[]
    for temp in [1.0,1.5,2.0,3.0]:
        for inertia in [0.0,0.15,0.3,0.45]:
            global INERTIA
            le1=[]; mae=[]; le05=[]
            for g in gs:
                INERTIA=inertia
                pr=run_song(g,'ar',model,dec='soft',temp=temp)
                e=np.abs(pr-g['x'].values)
                le1.append((e<=1).mean()); mae.append(e.mean()); le05.append((e<=0.5).mean())
            r=dict(temp=temp,inertia=inertia,le1=float(np.mean(le1)),mae=float(np.mean(mae)),le05=float(np.mean(le05)))
            grid.append(r)
            print(f"T={temp} I={inertia}  ±1格 {r['le1']:.3f}  ≤0.5格 {r['le05']:.3f}  MAE {r['mae']:.2f}", flush=True)
    best=max(grid,key=lambda r:r['le1'])
    print("\n最佳:",best)
    json.dump(dict(grid=grid,best=best,songs=sel),open(f"{WORK}/step4_softar_grid.json","w"),indent=1,ensure_ascii=False)

if __name__=='__main__': main()
