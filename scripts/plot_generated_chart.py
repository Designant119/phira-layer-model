import importlib.util, json
import numpy as np, pandas as pd, torch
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
train_df=df[~df['song'].isin(test_songs)]
model=s4n.load_model(); cen=s4n.centers()

def hist(x,lo=-8,hi=8,w=0.5):
    n=int((hi-lo)/w); idx=np.clip(((np.asarray(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(idx,minlength=n).astype(float); return h/h.sum()
PRIOR=hist(train_df['x'].values)

def gen_once(g,seed):
    t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float); b=g['beat'].values
    is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    r=np.random.RandomState(seed); preds=[]; seq=[]
    for i in range(len(g)):
        if i==0:
            x0=float(r.choice(np.arange(-8,8,0.5),p=PRIOR)); seq.append(dict(x=x0,t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at)); preds.append(x0); continue
        seq.append(dict(x=preds[-1],t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy(); p=p/p.sum(); k=r.choice(len(cen),p=p)
        preds.append(float(cen[k])+r.uniform(-0.5,0.5))
    return np.array(preds)

def generate(g,n_try=8):
    best=None
    for s in range(n_try):
        pr=gen_once(g,s); tv=0.5*np.abs(hist(pr)-PRIOR).sum()
        if best is None or tv<best[0]: best=(tv,s,pr)
    return best

res=json.load(open(f"{WORK}/generate_chart_results.json"))
sel=list(res['per_song'].keys())[:3]
fig,axes=plt.subplots(len(sel),2,figsize=(13,4.6*len(sel)),gridspec_kw={"wspace":0.05})
for k,fn in enumerate(sel):
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    xt=g['x'].values; bt=g['beat'].values
    tv,s,pr=generate(g,8)
    for j,(xv,title) in enumerate([(xt,"真谱"),(pr,f"模型生成（仅给节奏，第 {s} 号采样)")]):
        ax=axes[k][j]
        for t in ["Tap","Drag","Hold","Flick"]:
            mm=(g['type']==t).values
            ax.scatter(xv[mm],bt[mm],s=5,c=COL[t],linewidths=0,alpha=0.9)
        ax.set_xlim(-8.2,8.2); ax.set_ylim(bt.max()+2,-2); ax.axvline(0,color="#888",lw=0.7,ls=":")
        ax.set_title(f"{fn.split('.')[0][:20]} · {title}",fontsize=10.5)
        ax.tick_params(labelsize=8)
        if j==0: ax.set_ylabel("beat（时间）",fontsize=9)
        if k==len(sel)-1: ax.set_xlabel("x 位置（格）",fontsize=9)
fig.suptitle("谱面草稿生成器：只给节奏和类型，位置全靠模型采样",fontsize=14.5,fontweight="bold")
handles=[plt.Line2D([],[],marker="o",ls="",color=COL[t],label=t,markersize=6) for t in COL]
fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,fontsize=10)
plt.tight_layout(rect=[0,0.03,1,0.95])
plt.savefig(f"{WORK}/step4_generator_output.png",dpi=150,bbox_inches="tight")
print("saved")
