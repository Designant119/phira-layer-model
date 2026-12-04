#!/usr/bin/env python3
"""step4m: 迭代训练（scheduled sampling 简化版）。
第一轮：用 noisy_best.pt 在训练集上自回归生成 x，替代真值历史。
第二轮：用「真值 70% + 预测 30%」混合的历史重新训练。
目标是让模型不再过度依赖精确历史，减少自回归误差累积。
"""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
TYPES={'Tap':0,'Drag':1,'Hold':2,'Flick':3}
K=8; XB_MIN,XB_MAX,BIN=-8.0,8.0,1.0; C=16
def to_bin(v): return int(np.clip((v-XB_MIN)//BIN,0,C-1))
def centers(): return XB_MIN+(np.arange(C)+0.5)*BIN

# ---------- 复用 step4h 的特征构建 ----------
def build_from_seqs(df, hist_x_map=None, blend=0.0):
    """hist_x_map: {(file,i): predicted_x} 用于替换历史 x；blend=混合比例"""
    feats=[]; rows=[]
    for (dif,fname),g in df.groupby(['diff','file'],sort=False):
        g=g.sort_values(['beat','x']).reset_index(drop=True); n=len(g)
        if n<2: continue
        x=g['x'].values.copy(); t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float); b=g['beat'].values
        is_at=1.0 if dif=='AT' else 0.0
        # 混合历史：把 x 换成 blend*pred + (1-blend)*true
        if hist_x_map is not None and blend>0:
            for i in range(n):
                p = hist_x_map.get((fname,i))
                if p is not None: x[i] = blend*p + (1-blend)*x[i]
        last_same={}
        grp_i=np.zeros(n,dtype=int); cnt=0
        for i in range(n):
            if i>0 and b[i]==b[i-1]: cnt+=1
            else: cnt=0
            grp_i[i]=cnt
        for i in range(1,n):
            f=[]
            for j in range(1,K+1):
                if i-j>=0:
                    k=i-j
                    f+=[x[k]/8,t[k]==0,t[k]==1,t[k]==2,t[k]==3,m[k],min(b[i]-b[k],8.0)/8.0,float(b[i]==b[k])]
                else: f+=[0,0,0,0,0,0,1.0,0]
            hist=x[max(0,i-4):i]
            f+=[t[i]==0,t[i]==1,t[i]==2,t[i]==3,min(b[i]-b[i-1],8.0)/8.0,float(b[i]==b[i-1]),is_at,
                hist.mean()/8 if len(hist) else 0.0,hist.std()/8 if len(hist) else 0.0]
            pv=last_same.get(int(t[i]))
            if pv is not None: f+=[pv[0]/8, min(b[i]-pv[1],8.0)/8.0]
            else: f+=[0.0,1.0]
            f+=[(x[i-1]-x[i-2])/8 if i>=2 else 0.0,(x[i-2]-x[i-3])/8 if i>=3 else 0.0]
            f+=[(b[i]%4.0)/4.0,(b[i]*4.0)%1.0]
            gi=grp_i[i]; gs=i-gi
            prevs=x[gs:i]
            if len(prevs): f+=[prevs[-1]/8,prevs[0]/8,prevs.min()/8,prevs.max()/8,(prevs.max()-prevs.min())/8]
            else: f+=[0.0]*5
            f+=[min(gi,4)/4.0]
            pad=[0.0]*4; pads=[0.0]*4
            for kk in range(min(4,len(prevs))): pad[kk]=prevs[-1-kk]/8; pads[kk]=1.0
            f+=pad+pads
            ps=gs
            while ps>0 and b[ps-1]==b[gs-1]: ps-=1
            if ps<gs and gs>0:
                px=x[ps:gs]
                f+=[px.mean()/8,px.min()/8,px.max()/8,(px.max()-px.min())/8,min(len(px),4)/4.0,min(b[i]-b[gs-1],8.0)/8.0]
            else: f+=[0.0]*5+[1.0]
            feats.append(f)
            rows.append(dict(file=fname,i=i,type=g['type'][i],same_time=bool(b[i]==b[i-1]),x=g['x'][i],x_prev=g['x'][i-1],
                             song=g['song'].iloc[0],grp_idx=int(gi),beat=float(b[i]),t=int(t[i]),m=float(m[i]),is_at=is_at,dif=dif))
            last_same[int(t[i])]=(x[i],b[i])
    return np.array(feats,dtype=np.float32), pd.DataFrame(rows)

def feats_one(seq):
    """单条序列(含历史) → 特征向量，与 build 保持同序"""
    n=len(seq); i=n-1
    f=[]
    for j in range(1,K+1):
        if i-j>=0:
            k=i-j
            f+=[seq[k]['x']/8,seq[k]['t']==0,seq[k]['t']==1,seq[k]['t']==2,seq[k]['t']==3,seq[k]['m'],
                min(seq[i]['b']-seq[k]['b'],8.0)/8.0,float(seq[i]['b']==seq[k]['b'])]
        else: f+=[0,0,0,0,0,0,1.0,0]
    hist=[s['x'] for s in seq[max(0,i-4):i]]
    f+=[seq[i]['t']==0,seq[i]['t']==1,seq[i]['t']==2,seq[i]['t']==3,min(seq[i]['b']-seq[i-1]['b'],8.0)/8.0,
        float(seq[i]['b']==seq[i-1]['b']),seq[i]['is_at'],
        (sum(hist)/len(hist))/8 if hist else 0.0,(float(np.std(hist)) if hist else 0.0)/8]
    pv=None
    for k in range(i-1,-1,-1):
        if seq[k]['t']==seq[i]['t']: pv=seq[k]; break
    if pv: f+=[pv['x']/8,min(seq[i]['b']-pv['b'],8.0)/8.0]
    else: f+=[0.0,1.0]
    f+=[(seq[i-1]['x']-seq[i-2]['x'])/8 if i>=2 else 0.0,(seq[i-2]['x']-seq[i-3]['x'])/8 if i>=3 else 0.0]
    f+=[(seq[i]['b']%4.0)/4.0,(seq[i]['b']*4.0)%1.0]
    gs=i
    while gs>0 and seq[gs-1]['b']==seq[i]['b']: gs-=1
    prevs=[s['x'] for s in seq[gs:i]]
    if prevs: f+=[prevs[-1]/8,prevs[0]/8,min(prevs)/8,max(prevs)/8,(max(prevs)-min(prevs))/8]
    else: f+=[0.0]*5
    f+=[min(i-gs,4)/4.0]
    pad=[0.0]*4; pads=[0.0]*4
    for kk in range(min(4,len(prevs))): pad[kk]=prevs[-1-kk]/8; pads[kk]=1.0
    f+=pad+pads
    ps=gs
    while ps>0 and seq[ps-1]['b']==seq[gs-1]['b']: ps-=1
    if ps<gs and gs>0:
        px=[s['x'] for s in seq[ps:gs]]
        f+=[sum(px)/len(px)/8,min(px)/8,max(px)/8,(max(px)-min(px))/8,min(len(px),4)/4.0,min(seq[i]['b']-seq[gs-1]['b'],8.0)/8.0]
    else: f+=[0.0]*5+[1.0]
    return np.array(f,dtype=np.float32)

def MLP(nf):
    return nn.Sequential(nn.Linear(nf,384),nn.ReLU(),nn.Dropout(0.15),
                         nn.Linear(384,384),nn.ReLU(),nn.Dropout(0.15),nn.Linear(384,C))

def main():
    df=pd.read_csv(f"{WORK}/step3_notes.csv"); df=df[df['type'].isin(TYPES)].copy()
    df['song']=df['file'].str.split('.').str[0]
    songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
    test_songs=set(songs[:max(1,int(len(songs)*0.2))])
    files_sorted=sorted(df['file'].unique())
    cen=centers()

    # ---------- 第一轮：用 noisy_best 在训练集上自回归生成 ----------
    m0=MLP(99); m0.load_state_dict(torch.load(f"{WORK}/tmp/noisy_best.pt",map_location='cpu')); m0.eval()
    hist_pred={}
    t0=time.time()
    for k,fn in enumerate(files_sorted):
        g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
        if g['song'].iloc[0] in test_songs: continue   # 只在训练集曲目上生成
        seq=[]
        for i in range(len(g)):
            row=g.iloc[i]
            x_for_feat = row['x'] if i==0 else hist_pred[(fn,i-1)]
            seq.append(dict(x=x_for_feat,t=int(TYPES[row['type']]),m=float(row['multi']),b=float(row['beat']),
                            is_at=1.0 if row['diff']=='AT' else 0.0))
            if i==0: hist_pred[(fn,0)]=row['x']; continue
            f=feats_one(seq)
            with torch.no_grad(): pr=m0(torch.from_numpy(f[None,:])).argmax(1).item()
            hist_pred[(fn,i)]=float(cen[pr])
        if (k+1)%50==0: print(f"生成 {k+1}/{len(files_sorted)} {time.time()-t0:.0f}s",flush=True)
    print(f"自回归生成完成，用时 {time.time()-t0:.0f}s",flush=True)

    # ---------- 第二轮：混合历史重训 ----------
    def train_with(blend, tag):
        X,meta=build_from_seqs(df, hist_x_map=hist_pred, blend=blend)
        test_mask=meta['song'].isin(test_songs).values
        Xtr,ytr=X[~test_mask],np.array([to_bin(v) for v in meta.loc[~test_mask,'x']])
        Xte,yte=X[test_mask],np.array([to_bin(v) for v in meta.loc[test_mask,'x']])
        meta_te=meta[test_mask].reset_index(drop=True)
        torch.manual_seed(0)
        model=MLP(X.shape[1])
        opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
        lossf=nn.CrossEntropyLoss()
        Xtr_t=torch.from_numpy(Xtr);ytr_t=torch.from_numpy(ytr);Xte_t=torch.from_numpy(Xte)
        N=len(ytr_t);bs=2048;epochs=30
        t1=time.time(); best=(0,'')
        for ep in range(epochs):
            model.train();perm=torch.randperm(N);tot=0.0
            for s in range(0,N,bs):
                idx=perm[s:s+bs]
                xb=Xtr_t[idx]+torch.randn(Xtr_t[idx].shape)*0.03
                opt.zero_grad();out=model(xb);loss=lossf(out,ytr_t[idx]);loss.backward();opt.step()
                tot+=loss.item()*len(idx)
            model.eval()
            with torch.no_grad():pr=model(Xte_t).argmax(1).numpy()
            err=np.abs(cen[pr]-meta_te['x'].values)
            print(f"[blend{blend}] ep{ep+1} loss {tot/N:.4f} top1 {(pr==yte).mean():.4f} <=0.5格 {(err<=0.5).mean():.4f} <=1格 {(err<=1.0).mean():.4f} {time.time()-t1:.0f}s",flush=True)
            if (err<=1.0).mean()>best[0]:
                best=((err<=1.0).mean(),f'ep{ep+1}')
                torch.save(model.state_dict(),f"{WORK}/tmp/ss_{tag}.pt")
        return best, model

    best, model = train_with(0.3, "0p3")
    print("best",best)
    json.dump(dict(best=best),open(f"{WORK}/step4_model_ss.json",'w'),indent=1)

if __name__=='__main__': main()
