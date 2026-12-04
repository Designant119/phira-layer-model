"""全量节奏指纹匹配：336 音频 vs 329 谱面，输出配对表。"""
import sys, json, numpy as np, pandas as pd, glob
sys.path.insert(0,'/tmp')
from rhythm_match import audio_env, chart_env
from scipy.optimize import linear_sum_assignment
WORK="/home/user/Doubao/chats/38453392661469954"
df=pd.read_csv(f"{WORK}/robot_chartimg_work/step3_notes_dedup.csv")
idx=json.load(open('/tmp/audio_index.json')); mus=[o for o in idx if o['name']=='music']
A_DIR=f"{WORK}/../38457172795926018/安装包_4.1.0.1/解压_StreamingAssets/assets/aa/Android"
files=sorted(glob.glob(f"{WORK}/robot_chartimg_work/step3_notes_dedup.csv"))  # placeholder
charts=sorted(df['file'].unique())
N=512
CH=np.zeros((len(charts),N)); AE=np.zeros((len(mus),N))
for i,c in enumerate(charts):
    CH[i]=chart_env(df[df['file']==c].sort_values('beat'), N)
print(f"谱面指纹 {CH.shape}", flush=True)
bad=0
for j,m in enumerate(mus):
    f=glob.glob(f"{A_DIR}/{m['bundle']}")[0]
    try:
        e=audio_env(f, N)
        if e is None: raise ValueError
        AE[j]=e
    except Exception:
        bad+=1; AE[j]=0
    if j%50==0: print(f"  音频 {j}/{len(mus)} (失败{bad})", flush=True)
print(f"音频指纹 {AE.shape} 失败{bad}", flush=True)
C=-np.corrcoef(np.vstack([CH,AE]))[:len(charts),len(charts):]
ri,ci=linear_sum_assignment(C)
res=[]
for i,j in zip(ri,ci):
    res.append(dict(file=charts[i], song=charts[i].split('.')[0], bundle=mus[j]['bundle'],
                    dur=mus[j]['length'], corr=float(-C[i,j]),
                    maxbeat=float(df[df['file']==charts[i]]['beat'].max())))
R=pd.DataFrame(res)
R.to_csv(f"{WORK}/robot_chartimg_work/tmp/audio_pairs_rhythm.csv", index=False)
print(f"\n配对 {len(R)}，相关中位 {R['corr'].median():.3f} 最大 {R['corr'].max():.3f} 最小 {R['corr'].min():.3f}")
print("\n相关最高的 8 对:")
for _,r in R.nlargest(8,'corr').iterrows():
    print(f"  {r['song'][:24]:<26} {r['dur']:>6.1f}s  corr {r['corr']:.3f}")
np.savez_compressed(f"{WORK}/robot_chartimg_work/tmp/fingerprints.npz", CH=CH, AE=AE, charts=charts, bundles=[m['bundle'] for m in mus])
