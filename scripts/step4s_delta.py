"""step4s: 预测 x 的相对位移 dx = x_i - x_{i-1}，而不是绝对 x。
动机：绝对 x 的自回归误差会累积成整体漂移；dx 分布集中、更稳。"""
import json, importlib.util, time
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec = importlib.util.spec_from_file_location("s4p", f"{WORK}/scripts/step4p_global.py")
s4p = importlib.util.module_from_spec(spec); spec.loader.exec_module(s4p)

df = pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
df = df[df['type'].isin(s4p.TYPES)].copy()
df['song'] = df['file'].str.split('.').str[0]
X, meta = s4p.build(df)
x = meta['x'].values.astype(np.float32)
dx = np.zeros_like(x)
for fn, g in meta.groupby('file'):
    idx = g.index.values
    dx[idx[0]] = x[idx[0]]                      # 曲首没有上一个，就预测绝对位置
    dx[idx[1:]] = x[idx[1:]] - x[idx[:-1]]
print("dx stats abs mean %.3f p90 %.3f max %.2f" % (np.abs(dx).mean(), np.percentile(np.abs(dx),90), np.abs(dx).max()), flush=True)

songs = sorted(meta['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
test_songs = set(songs[:max(1,int(len(songs)*0.2))])
te = meta['song'].isin(test_songs).values
Xtr, dtr = X[~te], dx[~te]; Xte, dte = X[te], dx[te]
xte = x[te]
print("train", len(Xtr), "test", len(Xte), flush=True)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(X.shape[1],384), nn.ReLU(), nn.Dropout(0.15),
                      nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384,2))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
Xt = torch.from_numpy(Xtr); dt = torch.from_numpy(dtr); Xev = torch.from_numpy(Xte)
N=len(Xt); bs=2048; epochs=40; t0=time.time(); best=(1e9,'')
for ep in range(epochs):
    model.train(); perm=torch.randperm(N); tot=0.0
    for st in range(0,N,bs):
        idx=perm[st:st+bs]; opt.zero_grad()
        out=model(Xt[idx]); mu=out[:,0]; lv=torch.clamp(out[:,1],-6,3)
        loss=(0.5*(lv+(dt[idx]-mu)**2/torch.exp(lv))).mean()
        loss.backward(); opt.step(); tot+=loss.item()*len(idx)
    model.eval()
    with torch.no_grad(): mu=model(Xev)[:,0].numpy()
    e_dx=np.abs(mu-dte)
    print(f"ep{ep+1} nll {tot/N:.4f} |dx|MAE {e_dx.mean():.3f} <=0.5 {(e_dx<=0.5).mean():.4f} {time.time()-t0:.0f}s", flush=True)
    if e_dx.mean()<best[0]:
        best=(e_dx.mean(), f"ep{ep+1}"); torch.save(model.state_dict(), f"{WORK}/tmp/delta_best.pt")

# 还原成绝对位置做真评测（按 file 累加）
model.eval()
with torch.no_grad(): mud=model(Xev)[:,0].numpy()
pred_x = np.zeros_like(xte); true_x=xte
for fn, g in meta[te].groupby('file'):
    pos = g.index.values
    loc = np.where(te)[0]
    # 该文件在测试数组里的局部下标
    sub = [np.where(loc==p)[0][0] for p in pos]
    prev = true_x[sub[0]]
    pred_x[sub[0]] = mud[sub[0]]    # 曲首学的是绝对
    for k in range(1,len(sub)):
        pred_x[sub[k]] = pred_x[sub[k-1]] + mud[sub[k]]
err=np.abs(pred_x-true_x)
r=dict(le05=float((err<=0.5).mean()), le1=float((err<=1.0).mean()), le2=float((err<=2.0).mean()), mae=float(err.mean()))
print("还原绝对位置:", json.dumps(r, ensure_ascii=False), "best", best)
json.dump(dict(results=r, best=list(best), dx_mae=float(np.abs(mud-dte).mean())), open(f"{WORK}/step4_model_delta.json","w"), indent=1, ensure_ascii=False)
