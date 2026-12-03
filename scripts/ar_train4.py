#!/usr/bin/env python3
"""ar_train4: 训练 v5 —— 防过拟合重训。

背景 (tmp/zc31_val.log): v3 在训练块上 token top-1 0.449 / CE 2.17, 在没见过的测试块上只有 0.168 / 4.85
      (边缘熵 3.85) —— 背下了训练曲。v4 的「CE 1.89」同理。
改动: 镜像增强 (每张谱加一份左右翻转, 数据翻倍) + dropout + AdamW 权重衰减
      + 曲级三分 (训练 224 曲 / 验证 40 曲 / 测试 65 曲不变), 每 1000 步在验证曲的块上评估 EMA 权重, 只存验证 CE 最低的检查点。
用法:
    nohup python3 scripts/ar_train4.py --out models/ar_v5.pt > tmp/ar_train_v5.log 2>&1 &     # 约 20 分钟 (3 万步, 2 核)
    python3 scripts/ar_eval_ckpt.py models/ar_v3.pt models/ar_v5.pt                           # 同一把尺子对比
可选: --dropout 0.25 --wd 1e-2 --no-mirror --steps 30000 --batch 64
"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=30000); ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--lr_min', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=1e-2); ap.add_argument('--dropout', type=float, default=0.25)
    ap.add_argument('--no-mirror', action='store_true'); ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--out', default=os.path.join(ac.dc.W, 'models', 'ar_v5.pt'))
    a = ap.parse_args()
    print(f"v5 训练 steps={a.steps} batch={a.batch} lr={a.lr}->{a.lr_min} wd={a.wd} dropout={a.dropout} mirror={not a.no_mirror} → {a.out}", flush=True)
    ac.train_ar_v4(steps=a.steps, B=a.batch, lr=a.lr, lr_min=a.lr_min, wd=a.wd, dropout=a.dropout, mirror=not a.no_mirror,
                   hidden=a.hidden, seed=a.seed, out=a.out, eval_every=a.eval_every)
    print("done", flush=True)
