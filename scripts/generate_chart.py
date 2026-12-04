"""谱面草稿生成器：输入只有节奏+类型（没有 x），模型逐 note 采样生成位置，
多次采样后用「与训练集位置先验的分布距离」选最优。"""
import json, importlib.util
import numpy as np, pandas as pd, torch
WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec=importlib.util.spec_from_file_location("s4n",f"{WORK}/scripts/step4n_softar.py")
s4n=importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)
TYPES=s4n.TYPES

df=pd.read_csv(f"{WORK}/step3_notes_dedup.csv"); df=df[df['type'].isin(TYPES)].copy()
df['song']=df['file'].str.split('.').str[0]
songs=sorted(df['song'].unique()); rng=np.random.RandomState(42); rng.shuffle(songs)
test_songs=set(songs[:max(1,int(len(songs)*0.2))])
train_df=df[~df['song'].isin(test_songs)]
model=s4n.load_model(); cen=s4n.centers()

def hist(x, lo=-8, hi=8, w=0.5):
    n=int((hi-lo)/w); idx=np.clip(((np.asarray(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(idx,minlength=n).astype(float); return h/h.sum()

PRIOR = hist(train_df['x'].values)          # 训练集位置先验（生成时唯一允许用的"目标分布"）

def gen_once(g, seed):
    """只用 (beat, type, multi)，x 全部靠模型自己采样出来"""
    t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float); b=g['beat'].values
    is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    r=np.random.RandomState(seed); preds=[]; seq=[]
    for i in range(len(g)):
        if i==0:
            # 曲首没有任何历史，从训练集先验里抽
            x0=float(r.choice(np.arange(-8,8,0.5), p=PRIOR))
            seq.append(dict(x=x0,t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at)); preds.append(x0); continue
        seq.append(dict(x=preds[-1],t=int(t[i]),m=float(m[i]),b=float(b[i]),is_at=is_at))
        f=s4n.feats_for(seq)
        with torch.no_grad(): lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy(); p=p/p.sum()
        k=r.choice(len(cen),p=p); preds.append(float(cen[k])+r.uniform(-0.5,0.5))
    return np.array(preds)

def generate(g, n_try=4):
    best=None
    for s in range(n_try):
        pr=gen_once(g,s)
        tv=0.5*np.abs(hist(pr)-PRIOR).sum()
        if best is None or tv<best[0]: best=(tv,s,pr)
    return best

def stats(x):
    x=np.asarray(x); dx=np.abs(np.diff(x)) if len(x)>1 else np.array([0.0])
    return dict(mean_absx=float(np.abs(x).mean()), sd=float(x.std()),
                frac_center=float((np.abs(x)<=2).mean()), absdx_med=float(np.median(dx)))

res={}
cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in test_songs and 100<=len(g)<=620]
sel=sorted(cand, key=lambda f: len(df[df['file']==f]))[:5]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    tv,s,pr=generate(g, n_try=4)
    st=stats(pr); tr=stats(g['x'].values)
    e=np.abs(pr-g['x'].values)
    res[fn]=dict(n=len(g), best_tv=float(tv), seed=int(s),
                 gen=st, truth=tr,
                 le05=float((e<=0.5).mean()), le1=float((e<=1.0).mean()), mae=float(e.mean()),
                 tv_vs_truth=float(0.5*np.abs(hist(pr)-hist(g['x'].values)).sum()))
    print(f"{fn[:26]:28s} TV(选优) {tv:.3f} | 生成 |x| {st['mean_absx']:.2f} 真 {tr['mean_absx']:.2f} | "
          f"中间 {st['frac_center']:.2f}/{tr['frac_center']:.2f} | 对真谱TV {res[fn]['tv_vs_truth']:.3f} | ±1格 {res[fn]['le1']:.3f}", flush=True)

agg={k:float(np.mean([v['gen'][k] for v in res.values()])) for k in ['mean_absx','frac_center','absdx_med']}
truth_agg={k:float(np.mean([v['truth'][k] for v in res.values()])) for k in ['mean_absx','frac_center','absdx_med']}
tv_agg=float(np.mean([v['tv_vs_truth'] for v in res.values()]))
print("\n汇总 生成:", json.dumps(agg), "\n汇总 真谱:", json.dumps(truth_agg), "\n平均对真谱TV:", round(tv_agg,3))
json.dump(dict(per_song=res, gen_agg=agg, truth_agg=truth_agg, mean_tv=tv_agg),
          open(f"{WORK}/generate_chart_results_big.json","w"), indent=1, ensure_ascii=False)
