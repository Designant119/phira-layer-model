import json, importlib.util, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
spec = importlib.util.spec_from_file_location("s4n", f"{WORK}/scripts/step4n_softar.py")
s4n = importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COL = {"Tap": "#26C6F0", "Drag": "#F5C242", "Hold": "#7FE0C8", "Flick": "#FD2871"}
TYPES = s4n.TYPES
df = pd.read_csv(f"{WORK}/step3_notes_dedup.csv")
df = df[df["type"].isin(TYPES)].copy()
df["song"] = df["file"].str.split(".").str[0]
songs = sorted(df["song"].unique()); rng = np.random.RandomState(42); rng.shuffle(songs)
test_songs = set(songs[:max(1,int(len(songs)*0.2))])
model = s4n.load_model()
cand=[fn for fn,g in df.groupby("file") if g["song"].iloc[0] in test_songs and 150<=len(g)<=400]
sel = cand[:2]

fig, axes = plt.subplots(1, 4, figsize=(17, 7.2), gridspec_kw={"wspace": 0.06})
for idx, fn in enumerate(sel):
    g = df[df["file"]==fn].sort_values(["beat","x"]).reset_index(drop=True)
    xt = g["x"].values; bt = g["beat"].values
    s4n.INERTIA = 0.15
    pr = s4n.run_song(g, "ar", model, dec="soft", temp=1.0)
    for k,(xv,title) in enumerate([(xt,"真谱（chartimg 提取）"),(pr,"模型自回归生成")]):
        ax = axes[idx*2+k]
        for t in ["Tap","Drag","Hold","Flick"]:
            m = (g["type"]==t).values
            ax.scatter(xv[m], bt[m], s=5.5, c=COL[t], label=t, linewidths=0, alpha=0.9)
        ax.set_xlim(-8.2, 8.2); ax.set_ylim(bt.max()+2, -2)
        ax.axvline(0, color="#888", lw=0.7, ls=":")
        for yy in range(0, int(bt.max())+1, 4): ax.axhline(yy, color="#bbb", lw=0.35, alpha=0.4)
        name = fn.split(".")[0][:22]
        ax.set_title(f"{name}\n{title}", fontsize=10.5, fontweight="bold" if k else "normal")
        ax.set_xlabel("x 位置（格）", fontsize=9)
        if k==0: ax.set_ylabel("beat（时间）", fontsize=9)
        else: ax.set_yticklabels([])
        ax.tick_params(labelsize=8)

handles = [plt.Line2D([],[],marker="o",ls="",color=COL[t],label=t,markersize=6) for t in ["Tap","Drag","Hold","Flick"]]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5,0.008))
fig.suptitle("模型自回归生成 vs 真谱 · 横轴是位置，纵轴是时间（从上往下）", fontsize=14.5, fontweight="bold")
plt.tight_layout(rect=[0,0.045,1,0.945])
plt.savefig(f"{WORK}/step4_generated_vs_truth.png", dpi=155, bbox_inches="tight")
print("saved", len(sel))
