"""用 MERT 特征训练排键模型的第一版：对比「只用节奏」vs「节奏+MERT」。
数据：ハテ IN+AT（唯一配对样本），5 折交叉验证，看方向对不对。"""
import importlib.util
import numpy as np, pandas as pd, torch, torch.nn as nn
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4n",f"{WORK}/scripts/step4n_softar.py")
s4n=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)
TYPES=s4n.TYPES; C=len(s4n.centers()); CEN=s4n.centers()
F="/home/user/Doubao/chats/38454082869360130/noteforge/features/test_hate/features/24faf281c7c82e7a76c83043581c33d46843540bad4e05e3c16b639aba856794"
L12=np.load(f"{F}/L12.npy").astype(np.float32); L23=np.load(f"{F}/L23.npy").astype(np.float32)
TS=np.load(f"{F}/times_s.npy"); BPM=217.4

df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
seqs=[]
for diff in ['IN','AT']:
    g=df[df['file'].str.contains('ハテ')&(df['diff']==diff)].sort_values(['beat','x']).reset_index(drop=True)
    if len(g)<50: continue
    t=g['beat'].values/BPM*60; idx=np.clip(np.searchsorted(TS,t),0,len(TS)-1)
    # 音频特征降维到 32（PCA 在整首上拟合，避免 1024 维压垮 987 个样本）
    from sklearn.decomposition import PCA
    f32=PCA(n_components=32).fit_transform(np.hstack([L12[idx],L23[idx]]))
    rows=[dict(t=int(TYPES[tp]),m=float(m),b=float(b),is_at=(1.0 if diff=='AT' else 0.0),
               au=f32[i]) for i,(tp,m,b) in enumerate(zip(g['type'].values,g['multi'].values,g['beat'].values))]
    seqs.append((g['x'].values.astype(np.float32), rows))

def build(use_audio):
    X=[];Y=[]
    for xs,rows in seqs:
        seq=[]
        for i,r in enumerate(rows):
            ph=float(xs[i-1]) if i>0 else 0.0
            seq.append(dict(x=ph,t=r['t'],m=r['m'],b=r['b'],is_at=r['is_at']))
            f=s4n.feats_for(seq)
            if use_audio: f=np.concatenate([f,r['au']])
            X.append(f); Y.append(int(np.argmin(np.abs(CEN-xs[i]))))
        # 训练时用真值当历史（teacher forcing）
        for i,r in enumerate(rows):
            seq[i]['x']=float(xs[i])
    return np.array(X,dtype=np.float32), np.array(Y,dtype=np.int64)

def mlp(nf):
    return nn.Sequential(nn.Linear(nf,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,C))

def cv(use_audio, folds=5, epochs=40):
    X,Y=build(use_audio)
    n=len(X); rng=np.random.RandomState(0); idx=rng.permutation(n)
    accs=[]
    for k in range(folds):
        te=idx[k::folds]; tr=np.setdiff1d(idx,te)
        net=mlp(X.shape[1]); opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4)
        lossf=nn.CrossEntropyLoss()
        for e in range(epochs):
            net.train(); opt.zero_grad()
            out=net(torch.from_numpy(X[tr])); l=lossf(out,torch.from_numpy(Y[tr]))
            l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred=net(torch.from_numpy(X[te])).argmax(1).numpy()
        accs.append(float((np.abs(pred-Y[te])<=1).mean()))
    return float(np.mean(accs)), X.shape[1], n

print("=== ハテ 单曲 5 折交叉验证（±1 桶即 ±1 格）===")
for ua,label in [(False,"只用节奏(99维)"),(True,"节奏+MERT(99+32维)")]:
    a,nf,n=cv(ua)
    print(f"{label:22s}  ±1格 {a:.3f}   特征 {nf:4d}   样本 {n}")
