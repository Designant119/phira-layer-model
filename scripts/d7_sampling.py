"""D7 采样生成：自回归时 argmax / 期望 / 从 softmax 采样三种解码，
评「分布是否像真谱」而不是逐 note 对齐。用 0.5 格宽直方图 + |x| 统计 + |dx| 中位数。"""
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
model=s4n.load_model(); cen=s4n.centers()

def hist(x, lo=-8, hi=8, w=0.5):
    n=int((hi-lo)/w); idx=np.clip(((np.array(x)-lo)//w).astype(int),0,n-1)
    h=np.bincount(idx,minlength=n).astype(float); return h/h.sum()

def stats(x,label):
    x=np.asarray(x); dx=np.abs(np.diff(x)) if len(x)>1 else np.array([0.0])
    return dict(label=label, mean_absx=float(np.abs(x).mean()), sd=float(x.std()),
                absdx_med=float(np.median(dx)), frac_center=float((np.abs(x)<=2).mean()),
                hist=hist(x).round(3).tolist())

def gen(g, mode, seed=0):
    x_true=g['x'].values; t=g['type'].map(TYPES).values; m=g['multi'].values.astype(float)
    b=g['beat'].values; is_at=1.0 if g['diff'].iloc[0]=='AT' else 0.0
    rng=np.random.RandomState(seed); preds=[]; seq=[]
    for i in range(len(g)):
        seq.append(dict(x=x_true[i] if i==0 else preds[-1], t=int(t[i]), m=float(m[i]),
                        b=float(b[i]), is_at=is_at))
        if i==0: preds.append(float(x_true[0])); continue
        f=s4n.feats_for(seq)
        with torch.no_grad():
            lg=model(torch.from_numpy(f[None,:]))[0]
        p=torch.softmax(lg,0).numpy()
        if mode=='argmax': v=float(cen[lg.argmax().item()])
        elif mode=='expect': v=float((p*cen).sum())
        else:
            k=rng.choice(len(cen), p=p/p.sum()); v=float(cen[k]) + rng.uniform(-0.5,0.5)
        preds.append(v)
    return np.array(preds)

cand=[fn for fn,g in df.groupby('file') if g['song'].iloc[0] in test_songs and 120<=len(g)<=450]
sel=cand[:8]
rows=[]; per=[]
for fn in sel:
    g=df[df['file']==fn].sort_values(['beat','x']).reset_index(drop=True)
    truth=stats(g['x'].values,'truth'); rows.append(truth)
    for mode in ['argmax','expect','sample']:
        pr=gen(g,mode)
        st=stats(pr,mode)
        tv=0.5*np.abs(np.array(st['hist'])-np.array(truth['hist'])).sum()
        st['TV']=round(float(tv),3); st['song']=fn.split('.')[0][:22]; rows.append(st)
        per.append((fn,mode,st['mean_absx'],truth['mean_absx'],st['TV'],st['frac_center'],truth['frac_center']))
        print(f"{fn[:24]:26s} {mode:7s} |x|均值 {st['mean_absx']:.2f} (真 {truth['mean_absx']:.2f}) TV {tv:.3f} 中间占比 {st['frac_center']:.2f}(真 {truth['frac_center']:.2f})", flush=True)

agg={}
for mode in ['argmax','expect','sample']:
    ms=[r for r in rows if r['label']==mode]
    agg[mode]=dict(mean_absx=float(np.mean([r['mean_absx'] for r in ms])),
                   TV=float(np.mean([r['TV'] for r in ms])),
                   frac_center=float(np.mean([r['frac_center'] for r in ms])),
                   absdx_med=float(np.mean([r['absdx_med'] for r in ms])))
tr=[r for r in rows if r['label']=='truth']
agg['truth']=dict(mean_absx=float(np.mean([r['mean_absx'] for r in tr])),
                  frac_center=float(np.mean([r['frac_center'] for r in tr])),
                  absdx_med=float(np.mean([r['absdx_med'] for r in tr])))
print("\n汇总:",json.dumps(agg,ensure_ascii=False,indent=1))
json.dump(dict(agg=agg,per_song=rows),open(f"{WORK}/d7_sampling_results.json","w"),indent=1,ensure_ascii=False)
