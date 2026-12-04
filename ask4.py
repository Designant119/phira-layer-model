import json, subprocess, sys, time
Q = """我在做一个 Phi 谱面的「排键 x 位置模型」。数据是从 Phi 官方谱面长图（chartimg）提取的 368,153 条 note，硬约束是禁止用官谱 json 的 positionX、禁止用自制谱。机器只有 2 核 CPU / 3GB 内存，没有 GPU。

你之前给过三条活路。第一条「曲内动机检索」我实现了两版，±1 格只有 0.24（你设的死线是 0.45），判定失败。第二条「按分布评、按采样生成」成了。第三条「封顶认证」也做完：120 轮训练，测试集 ≤1 格 0.4997、top1 0.3587，训练集到 0.5998，过拟合在咬但真实指标不涨。

这轮新做了四件事，想请你判断现在这版生成器够不够格，以及还有没有我漏掉的关键方向。

一、部分观测补全。给 k% 的 note 已知位置，其余用 argmax 补，统计未给那些 note 的命中。10 首测试曲：0% 时 ±1 0.137，10% 0.163，25% 0.172，40% 0.193，60% 0.198，80% 0.197。单调升到 60% 就饱和。而 teacher forcing（每步给正确历史）是 0.50。所以从 80% 到 100% 会突然跳 0.20→0.50。我判断「半自动补全」这个产品形态不成立，你怎么看。

二、盲测。4 首曲子，真谱和生成谱随机编号拼 4×2 网格，我自己看 8 张能分出 6 张。真谱有明显竖条（同一位置跨 beat 反复出现）。量化：0.5 格桶唯一率真谱 0.064、生成 0.083，差距不大；但多押组内跨度真谱 5.22 格、生成只有 3.23 格，是生成太挤。

三、组内排斥。把同押的 note 互相推开，σ=1.0 时组内跨度 5.20（真谱 5.22），逐 note ±1 从 0.169 涨到 0.198，对真谱 TV 一点没退。σ 再大（0.6）跨度冲到 6.60 过头。

四、现在生成器 chartgen.py 是三层校准：位置复用偏置（reuse=0.8，让近期位置更容易被复用）+ 组内排斥（σ=1.0）+ 分位匹配（把生成值按分位映射到训练集先验）。瓷岁单曲实测：mean|x| 2.91 对真谱 2.96、|x|≤2 占比 0.339 对 0.30、多押跨度 6.47 对 7.22、对训练集先验 TV 0.184。

另外发现一个坑：|dx| 中位不能跨曲混用。瓷岁真谱按时间顺序只有 1.60 格，8 首测试曲平均 3.04，训练集同密度曲子 3.98。同一个 reuse 参数在瓷岁上显挤、在别的曲子上显跳。我加了 --autotune 按同密度目标挑参数，但瓷岁这类特殊曲会挑错。

具体问题：
1. 这个生成器现在算不算「能用的草稿工具」？如果不够，差在哪一步。
2. 还有哪些我没测的关键方向值得试？特别是「三层校准」这种手工加规则的做法，你觉得方向对吗，还是应该回到模型层面学。
3. 「半自动补全不成立」这个判断你同意吗，还是我的实验设计有问题。"""
t0=time.time()
import os
ZCODE=os.path.expanduser("~/.local/bin/zcode")
p=subprocess.run([ZCODE,"-p",Q,"--model","glm-5.4","--reasoning","max","--json"],
                 capture_output=True, text=True, timeout=1800)
raw=p.stdout
i=raw.find("{")
if i<0:
    print("NO JSON. stdout head:", raw[:2000]); print("stderr:", p.stderr[:2000]); sys.exit(1)
obj,_=json.JSONDecoder().raw_decode(raw[i:])
print(obj.get("response",""))
print("\n---\n%d s | in %s out %s | sess %s" % (time.time()-t0,
      obj.get("usage",{}).get("inputTokens"), obj.get("usage",{}).get("outputTokens"), obj.get("sessionId")))
open("zcode_advice4.log","w").write(obj.get("response",""))
