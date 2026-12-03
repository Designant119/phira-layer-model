#!/usr/bin/env python3
"""ar_train: 训练整块自回归离散 token 生成器。用法: python3 scripts/ar_train.py --steps 8000 [--out tmp/ar_model.pt]"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--lr_min', type=float, default=0.0)
    a = ap.parse_args()
    print(f"AR 训练 steps={a.steps} batch={a.batch} lr={a.lr} hidden={a.hidden} seed={a.seed}", flush=True)
    ac.train_ar(steps=a.steps, B=a.batch, lr=a.lr, hidden=a.hidden, seed=a.seed, out=a.out, lr_min=a.lr_min)
    print("done", flush=True)
