import json, subprocess, os, sys
Q = """接着上次。你指出的三件事都做完了：d10 的 off-by-one 修了（0%→0.220、80%→0.429，无悬崖），组首实验 ±1 0.641、top3 0.848；一阶转移表让 drag 连续 |dx| 从 2.70 降到 1.78（真谱 1.37）但复用没动；后处理 copy 头把 8 条内精确复用从 0.255 拉到 0.613（真谱 0.631），代价是逐 note ±1 从 0.193 掉到 0.168~0.190。

新发现：用类型构成+曲长预测复用率，R² 只有 0.065；用节奏特征预测幅度之前也是 R² 负值。所以自适应调参这条路彻底不通，单曲差异只能靠人调滑杆。

三个问题，请简短直答：

1. 以 2 核 CPU / 3GB 内存无 GPU 的算力，把 copy 头做成模型内部的真头（P(复制窗口第 j 条)+P(新位置)），大概要多久、值不值得？相比我已经拿到的后处理版 0.613 复用，模型内部版还能多榨什么。

2. 逐 note 精确度 120 轮测到 0.4997 封顶、训练集 0.5998 但测试不涨。你说这不是真上限。以你的判断，换模型类在这台机器上有没有现实可能突破 0.50？最省算力的做法是什么。

3. 有没有零成本、我完全没想到的方向。"""
Z=os.path.expanduser("~/.local/bin/zcode")
p=subprocess.run([Z,"-p",Q,"--model","glm-5.4","--reasoning","max","--json"],
                 capture_output=True, text=True, timeout=None)   # 不设超时，等它想完
i=p.stdout.find("{")
if i<0:
    print("NO JSON:",p.stdout[:600],p.stderr[:300]); sys.exit(1)
o,_=json.JSONDecoder().raw_decode(p.stdout[i:])
print(o.get("response",""))
print("\n---\nin %s out %s sess %s"%(o.get("usage",{}).get("inputTokens"),o.get("usage",{}).get("outputTokens"),o.get("sessionId")))
open("zcode_advice6.log","w").write(o.get("response",""))
