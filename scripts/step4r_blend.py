"""step4r: 分类（桶概率期望） + 回归（连续均值）融合。
两者输入同一套 103 维特征，权重分别 tmp/global_best.pt（分类16类）与 tmp/regress_best.pt（mu/logvar）。"""
import json, importlib.util
import numpy as np, pandas as pd, torch, torch.nn as nn

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec = importlib.util.spec_from_file_location("s4p", f"{WORK}/scripts/step4p_global.py")
s4p = importlib.util.module_from_spec(spec); spec.loader.exec_module(s4p)

C = 16; XB_MIN, XB_MAX, BIN = -8.0, 8.0, 1.0
centers = XB_MIN + (np.arange(C)+0.5)*BIN

df = pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
df = df[df['type'].isin(s4p.TYPES)].copy()
df['song'] = df['file'].str.split('.').str[0]
X, meta = s4p.build(df)
songs = sorted(meta['song'].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
test_songs = set(songs[:max(1,int(len(songs)*0.2))])
te = meta['song'].isin(test_songs).values
Xte = torch.from_numpy(X[te]); yte = meta.loc[te,'x'].values.astype(np.float32)
print("test", len(yte), "feats", X.shape[1], flush=True)

cls = nn.Sequential(nn.Linear(X.shape[1],384), nn.ReLU(), nn.Dropout(0.15),
                    nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384,C))
cls.load_state_dict(torch.load(f"{WORK}/tmp/global_best.pt", map_location='cpu')); cls.eval()

reg = nn.Sequential(nn.Linear(X.shape[1],384), nn.ReLU(), nn.Dropout(0.15),
                    nn.Linear(384,384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384,2))
reg.load_state_dict(torch.load(f"{WORK}/tmp/regress_best.pt", map_location='cpu')); reg.eval()

with torch.no_grad():
    lg = cls(Xte); p = torch.softmax(lg, 1).numpy()
    mu_cls = (p * centers).sum(1)
    pred_cls_arg = centers[lg.argmax(1).numpy()]
    mu_reg = reg(Xte)[:,0].numpy()

def rep(name, pr):
    e = np.abs(pr - yte)
    r = dict(name=name, le05=float((e<=0.5).mean()), le1=float((e<=1.0).mean()),
             le2=float((e<=2.0).mean()), mae=float(e.mean()))
    print(f"{name:26s} <=0.5格 {r['le05']:.4f}  <=1格 {r['le1']:.4f}  <=2格 {r['le2']:.4f}  MAE {r['mae']:.3f}", flush=True)
    return r

rows=[rep("分类-argmax", pred_cls_arg), rep("分类-概率期望", mu_cls), rep("连续回归", mu_reg)]
grid=[]
for a in [0.3,0.45,0.6,0.75,0.9,1.0]:
    pr = a*mu_cls + (1-a)*mu_reg
    r = rep(f"融合 a={a:.2f}", pr); r['alpha']=a; grid.append(r)
best = max(grid, key=lambda r:(r['le05'], r['le1']))
print("最佳融合:", best)
json.dump(dict(rows=rows, grid=grid, best=best, n_test=int(len(yte))),
          open(f"{WORK}/step4_blend_eval.json","w"), indent=1, ensure_ascii=False)
