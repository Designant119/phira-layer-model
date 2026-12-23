#!/usr/bin/env python3
"""ar_train4: 训练 v5 / v6 —— 防过拟合重训。

背景 (tmp/zc31_val.log): v3 在训练块上 token top-1 0.449 / CE 2.17, 在没见过的测试块上只有 0.168 / 4.85
      (边缘熵 3.85) —— 背下了训练曲。v4 的「CE 1.89」同理。
v5: 镜像增强 (每张谱加一份左右翻转, 数据翻倍) + dropout + AdamW 权重衰减
    + 曲级三分 (训练 224 曲 / 验证 40 曲 / 测试 65 曲不变), 每 1000 步在验证曲的块上评估 EMA 权重, 只存验证 CE 最低的检查点。
v6 (--recipe v6): v5b 的配方 (hidden 384, dropout 0.4, wd 5e-2) + 曲风 8 维 (6 维 + drag 步长中位 + drag 同列率) + 5 万步。
    目的: 让生成器的 drag 黏度能跟着歌走 (v5b: 生成 drag 步长 1.69 对真谱 0.90, 同列率 0.07 对 0.27, 即使用真谱曲风也拉不开)。
用法:
    nohup python3 scripts/ar_train4.py --recipe v6 > tmp/ar_train_v6.log 2>&1 &        # 约 35 分钟 (5 万步, 2 核)
    python3 scripts/ar_eval_ckpt.py models/ar_v5b.pt models/ar_v6.pt                   # 同一把尺子对比
    python3 scripts/drag_style_eval.py models/ar_v5b.pt models/ar_v6.pt                 # drag 黏度能不能跟着歌走
容量扩容 (--hidden / --layers 覆盖配方; 一定带 --out, 否则写回配方的默认文件):
    nohup python3 scripts/ar_train4.py --recipe v5 --hidden 768 --layers 3 --dropout 0.4 --wd 5e-2 --out ar_v5b_768x3.pt > tmp/ar_train_768x3.log 2>&1 &
    python3 scripts/check_capacity.py                                                  # 各档参数量 / 前向耗时 / 内存粗估, 不训练
可选: --steps --batch --lr --lr_min --wd --dropout --no-mirror --hidden --layers --threads --seed --eval_every --out (覆盖配方默认值)
"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac

RECIPE = dict(v5=dict(steps=30000, batch=64, lr=1e-3, lr_min=1e-4, wd=1e-2, dropout=0.25, hidden=512, layers=2, style8=False, out='ar_v5.pt'),
              v6=dict(steps=50000, batch=64, lr=1e-3, lr_min=1e-4, wd=5e-2, dropout=0.4, hidden=384, layers=2, style8=True, out='ar_v6.pt'),
              # v7 = v5b 配方 + unlikelihood 惩罚 (把两条解码规则训进模型); v7h = 训练时硬屏蔽 (对照臂)
              v7=dict(steps=30000, batch=64, lr=1e-3, lr_min=1e-4, wd=5e-2, dropout=0.4, hidden=384, layers=2, style8=False, out='ar_v7.pt', pen_mode='unlik'),
              v7h=dict(steps=30000, batch=64, lr=1e-3, lr_min=1e-4, wd=5e-2, dropout=0.4, hidden=384, layers=2, style8=False, out='ar_v7h.pt', pen_mode='hard'),
              # v7b = 只重罚同拍不重叠 (λ 20), 近距 Tap 轻罚 (λ 1): 看同拍这条能不能在不伤主目标的前提下训进去
              v7b=dict(steps=30000, batch=64, lr=1e-3, lr_min=1e-4, wd=5e-2, dropout=0.4, hidden=384, layers=2, style8=False, out='ar_v7b.pt', pen_mode='unlik',
                       lambda_sb=20.0, lambda_nt=1.0))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--recipe', choices=['v5', 'v6', 'v7', 'v7h', 'v7b'], default='v5')
    ap.add_argument('--steps', type=int); ap.add_argument('--batch', type=int); ap.add_argument('--lr', type=float)
    ap.add_argument('--lr_min', type=float); ap.add_argument('--wd', type=float); ap.add_argument('--dropout', type=float)
    ap.add_argument('--no-mirror', action='store_true'); ap.add_argument('--hidden', type=int)
    ap.add_argument('--layers', type=int, help='隐层数 (不给则用配方的 layers; 2 = 旧结构)'); ap.add_argument('--threads', type=int, default=2, help='torch 线程数')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--eval_every', type=int, default=1000); ap.add_argument('--out')
    ap.add_argument('--pen_lambda', type=float, default=5.0, help='v7: unlikelihood 惩罚系数 (两条禁带共用)')
    ap.add_argument('--pen_lambda_sb', type=float, default=None, help='只给同拍不重叠禁带的系数 (不给则用配方的)'); ap.add_argument('--pen_lambda_nt', type=float, default=None, help='只给近距 Tap/Hold 禁带的系数')
    ap.add_argument('--diff', default=None, help='只训指定难度, 逗号分隔 (如 IN 或 IN,AT); 不给 = 全部')
    ap.add_argument('--resume', default=None, help='续跑: 从该检查点的 step/state/ema 接着跑到 --steps')
    a = ap.parse_args(); rc = RECIPE[a.recipe]
    diffs = tuple(x.strip() for x in a.diff.split(',')) if a.diff else None
    g = lambda k, v: v if v is not None else rc[k]
    out = a.out if (a.out and os.path.isabs(a.out)) else os.path.join(ac.dc.W, 'models', g('out', a.out))
    print(f"{a.recipe} 训练 steps={g('steps', a.steps)} batch={g('batch', a.batch)} lr={g('lr', a.lr)}->{g('lr_min', a.lr_min)} "
          f"wd={g('wd', a.wd)} dropout={g('dropout', a.dropout)} hidden={g('hidden', a.hidden)} layers={g('layers', a.layers)} threads={a.threads} "
          f"mirror={not a.no_mirror} diff={diffs or '全部'} "
          f"曲风={'8 维 (含 drag 两维)' if rc['style8'] else '6 维'} → {out}", flush=True)
    if rc.get('pen_mode'):
        lsb = a.pen_lambda_sb if a.pen_lambda_sb is not None else rc.get('lambda_sb', a.pen_lambda); lnt = a.pen_lambda_nt if a.pen_lambda_nt is not None else rc.get('lambda_nt', a.pen_lambda)
        print(f"[{a.recipe}] 惩罚 {rc['pen_mode']}, λ 同拍 {lsb} / 近距 {lnt}", flush=True)
        ac.train_ar_v5(steps=g('steps', a.steps), B=g('batch', a.batch), lr=g('lr', a.lr), lr_min=g('lr_min', a.lr_min), wd=g('wd', a.wd),
                       dropout=g('dropout', a.dropout), mirror=not a.no_mirror, hidden=g('hidden', a.hidden), seed=a.seed,
                       out=out, eval_every=a.eval_every, pen_mode=rc['pen_mode'], pen_lambda=a.pen_lambda, pen_lambda_sb=lsb, pen_lambda_nt=lnt,
                       n_layers=g('layers', a.layers), threads=a.threads, diffs=diffs)
    else:
        ac.train_ar_v4(steps=g('steps', a.steps), B=g('batch', a.batch), lr=g('lr', a.lr), lr_min=g('lr_min', a.lr_min), wd=g('wd', a.wd),
                       dropout=g('dropout', a.dropout), mirror=not a.no_mirror, hidden=g('hidden', a.hidden), seed=a.seed,
                       out=out, eval_every=a.eval_every, style8=rc['style8'], n_layers=g('layers', a.layers), threads=a.threads, diffs=diffs, resume=a.resume)
    print("done", flush=True)
