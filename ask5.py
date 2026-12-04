import json, subprocess, os, sys, time
Q = """接着上次的聊。你上次指出的三件事我都做了，现在卡在新地方，想让你看看还能从哪挤。

一、d10 的 off-by-one 我修了（scripts/d10b_partial.py），完全复现你的数字：0% 0.220、25% 0.293、40% 0.321、60% 0.368、80% 0.429。没有悬崖，半自动成立。你说的「人只排组首」我也测了（scripts/d15_groupfirst.py，10 首测试曲 966 个待补 note）：±1 格 0.641、top-3 覆盖 0.848、MAE 1.32。

二、你说我三层校准调错层、0.5 桶唯一率是废指标，我认了。按你的建议建了一阶转移表（scripts/d16_ftable.py）：key 是 (上一 note 桶, 上类型, 本类型, 间隔桶)，30 万样本建了 3406 条。4 首测试曲结果：drag 连续 |dx| 1.78（真谱 1.37，chartgen 2.70），8 条内精确复用 0.268（真谱 0.631，chartgen 0.272），teacher forcing 桶 top1 0.225。drag 连续性确实往真谱靠了，但复用完全没起来。

三、我按你说的「copy 头」做了个后处理版（scripts/d17_copyhead.py）：采样时按概率 p 从最近 8 条里直接复制一条真实用过的位置（同类型优先）。4 首测试曲：p=0 复用 0.255 / drag 3.98；p=0.30 复用 0.507 / drag 1.75；p=0.45 复用 0.613（真谱 0.631）/ drag 2.50；p=0.60 复用 0.669 / drag 0.85（过粘）。逐 note ±1 从 0.193 掉到 0.168~0.190。已并入 chartgen.py（--pcopy 默认 0.4）。

四、还没解决的：单曲差异。瓷岁真谱 8 条内复用 0.825、|dx| 1.60，这首 drag 占 46%（全集 p90 才 33%）。用全局参数 p=0.4 生成，复用只到 0.421。你说 log(dx_med) 对类型构成回归 R²=0.43，我信，但没做这个回归。

现在的问题：

1. 你说「二阶表 + copy 头进模型内部」是下一步。我想知道：以我现在的算力（2 核 CPU、3GB 内存、无 GPU），二阶表 + copy 头是不是能在几小时内做完的实验？还是必须重训 MLP。如果必须重训，以我的算力现实吗。

2. copy 头我已经用后处理版吃到了 0.613 复用。把 copy 头做成模型内部的真头（P(复制窗口第 j 条) + P(新位置)），相比后处理版还能多榨出什么？值不值得花这个功夫。

3. 单曲差异那块，你说类型构成能解释 43%。剩下 57% 你说「做成用户滑杆，别猜」。滑杆调什么参数最省事、最不容易调坏？pcopy 还是 dx 目标。

4. 逐 note 精确度我 120 轮测到 0.4997 封顶，训练集 0.5998 但测试不跟涨。你说过这不是真上限（同族模型相关重跑不构成证据）。以你的判断，换模型类（比如小型 Transformer 或 GBDT）在 2 核 CPU 上有没有可能突破 0.50？如果可能，最省算力的做法是什么。

5. 有没有我完全没想到、但以现有数据零成本能试的方向。"""
Z=os.path.expanduser("~/.local/bin/zcode")
p=subprocess.run([Z,"-p",Q,"--model","glm-5.4","--reasoning","max","--json"],
                 capture_output=True, text=True, timeout=1800)
i=p.stdout.find("{")
if i<0:
    print("NO JSON:",p.stdout[:800],p.stderr[:400]); sys.exit(1)
o,_=json.JSONDecoder().raw_decode(p.stdout[i:])
print(o.get("response",""))
print("\n---\nin %s out %s sess %s"%(o.get("usage",{}).get("inputTokens"),o.get("usage",{}).get("outputTokens"),o.get("sessionId")))
open("zcode_advice5.log","w").write(o.get("response",""))
