import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

labels = ["喂真值历史\n(teacher forcing)", "自回归\n(硬取桶 argmax)", "自回归\n(概率期望)", "自回归\n(期望+惯性)"]
le1 = [0.471, 0.138, 0.183, 0.201]
mae = [1.90, 3.92, 2.79, 2.67]
colors = ["#4C9AFF", "#FF5C5C", "#FFB84C", "#3DD68C"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})

x = np.arange(len(labels))
b = ax1.bar(x, le1, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
for r, v in zip(b, le1):
    ax1.text(r.get_x()+r.get_width()/2, v+0.012, f"{v:.3f}", ha="center", va="bottom",
             fontsize=12, fontweight="bold", color="#222")
ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=10.5)
ax1.set_ylabel("±1 格命中率（三首测试曲平均）", fontsize=11)
ax1.set_ylim(0, 0.56)
ax1.set_title("自回归误差累积：三种解码对比", fontsize=13.5, fontweight="bold", pad=12)
ax1.axhline(0.471, color="#4C9AFF", ls="--", lw=1.1, alpha=0.55)
ax1.grid(axis="y", alpha=0.25)
ax1.spines[["top","right"]].set_visible(False)

b2 = ax2.bar(x, mae, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
for r, v in zip(b2, mae):
    ax2.text(r.get_x()+r.get_width()/2, v+0.06, f"{v:.2f}", ha="center", va="bottom",
             fontsize=12, fontweight="bold", color="#222")
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=10.5)
ax2.set_ylabel("平均绝对误差 MAE（格）", fontsize=11)
ax2.set_ylim(0, 4.5)
ax2.set_title("同一批曲子的位置误差", fontsize=13.5, fontweight="bold", pad=12)
ax2.grid(axis="y", alpha=0.25)
ax2.spines[["top","right"]].set_visible(False)

fig.suptitle("Phi 谱面排键 x 位置模型 · 自回归可用性实测", fontsize=15.5, fontweight="bold", y=0.99)
fig.text(0.5, 0.015, "越靠右两种技巧只能把自回归从「完全不可用」拉到「看趋势」，抬不到可生产；"
                     "天花板约 0.20。数据源仅 chartimg（IN+AT，368,153 note）",
         ha="center", fontsize=9.2, color="#555")
plt.tight_layout(rect=[0, 0.035, 1, 0.945])
plt.savefig(f"{WORK}/step4_autoregressive_summary.png", dpi=170, bbox_inches="tight")
print("saved")
