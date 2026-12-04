import importlib.util, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4n",f"{WORK}/scripts/step4n_softar.py")
s4n=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)
plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","WenQuanYi Zen Hei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
COL={"Tap":"#26C6F0","Drag":"#F5C242","Hold":"#7FE0C8","Flick":"#FD2871"}
TYPES=s4n.TYPES

df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])
model=s4n.load_model(); cen=s4n.centers()

def gen(g, seed=0):
    x_true=g['x'].values; t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float)
    b=g['beat'].values; is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    r=np.random.RandomState(seed); preds=[]; seq=[]
    for i in range(len(g)):
        seq.append(dict(x=x_true[i] if i==0 else preds[-1], t=int(t[i]), m=float(m[i]), b=float(b[i]), is_at=is_at))
        if i==0: preds.append(float(x_true[0])); continue
        f=s4n.feats_for(seq)
        with __import__("torch").no_grad():
            lg=model(__import__("torch").from_numpy(f[None,:]))[0]
        p=__import__("torch").softmax(lg,0).numpy()
        k=r.choice(len(cen),p=p/p.sum()); preds.append(float(cen[k])+r.uniform(-0.5,0.5))
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in test_songs and 160<=len(g)<=380]
sel=cand[:2]
fig,axes=plt.subplots(2,2,figsize=(13,10),gridspec_kw={"wspace":0.05,"hspace":0.12})
for idx,fn in enumerate(sel):
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    xt=g['x'].values; bt=g['beat'].values
    pr=gen(g, seed=7)
    for k,(xv,title) in enumerate([(xt,"真谱"),(pr,"采样生成（保留多峰）")]):
        ax=axes[k][idx]
        for t in ["Tap","Drag","Hold","Flick"]:
            mm=(g['type']==t).values
            ax.scatter(xv[mm],bt[mm],s=5,c=COL[t],linewidths=0,alpha=0.9)
        ax.set_xlim(-8.2,8.2); ax.set_ylim(bt.max()+2,-2); ax.axvline(0,color="#888",lw=0.7,ls=":")
        ax.set_title(f"{fn.split('.')[0][:22]} · {title}",fontsize=10.5,fontweight="bold" if k else "normal")
        ax.tick_params(labelsize=8)
        if idx==0: ax.set_ylabel("beat（时间）",fontsize=9)
        if k==1: ax.set_xlabel("x 位置（格）",fontsize=9)
fig.suptitle("采样生成 vs 真谱：分布形态已经对上了",fontsize=14.5,fontweight="bold")
handles=[plt.Line2D([],[],marker="o",ls="",color=COL[t],label=t,markersize=6) for t in COL]
fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,fontsize=10,bbox_to_anchor=(0.5,0.005))
plt.tight_layout(rect=[0,0.035,1,0.945])
plt.savefig(f"{WORK}/step4_sample_vs_truth.png",dpi=155,bbox_inches="tight")
print("saved")
