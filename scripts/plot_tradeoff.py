import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORK="/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","WenQuanYi Zen Hei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False

labels=["分类\n取最大概率桶","分类\n取概率加权均值","连续回归\n(均值)","最优融合\n(α=0.45)"]
le05=[0.3471,0.2713,0.2516,0.2619]
mae=[1.975,1.800,1.843,1.809]
colors=["#3DD68C","#4C9AFF","#FFB84C","#B37FEB"]

fig,ax1=plt.subplots(figsize=(11,5.6))
x=np.arange(len(labels))
b=ax1.bar(x,le05,width=0.55,color=colors,edgecolor="white",linewidth=1.2)
for r,v in zip(b,le05):
    ax1.text(r.get_x()+r.get_width()/2,v+0.008,f"{v:.3f}",ha="center",va="bottom",fontsize=12,fontweight="bold")
ax1.set_ylabel("±0.5 格精确命中率",fontsize=11.5,color="#222")
ax1.set_ylim(0,0.42); ax1.set_xticks(x); ax1.set_xticklabels(labels,fontsize=10.5)
ax1.grid(axis="y",alpha=0.2); ax1.spines[["top"]].set_visible(False)

ax2=ax1.twinx()
ax2.plot(x,mae,color="#FF5C5C",marker="o",markersize=9,linewidth=2.2,zorder=5)
for i,v in enumerate(mae):
    ax2.annotate(f"{v:.3f}", xy=(x[i],v), xytext=(0,14), textcoords="offset points",
                 ha="center", fontsize=11.5, fontweight="bold", color="#C9302C",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#FF5C5C", lw=1.0, alpha=0.95))
ax2.set_ylabel("平均绝对误差 MAE（格，越低越好）",fontsize=11.5,color="#FF5C5C")
ax2.set_ylim(1.72,2.02); ax2.tick_params(axis="y",colors="#FF5C5C")

ax1.set_title("同一个模型，两种取法：精确命中与平均误差此消彼长",fontsize=14,fontweight="bold",pad=14)
fig.text(0.5,0.015,"柱越高越「敢下判断」，折线越低越「整体偏得少」。两头不能兼得。数据：67,808 个测试 note",
         ha="center",fontsize=9.5,color="#555")
plt.tight_layout(rect=[0,0.04,1,1])
plt.savefig(f"{WORK}/step4_precision_tradeoff.png",dpi=170,bbox_inches="tight")
print("saved")
