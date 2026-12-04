#!/usr/bin/env python3
"""diff_train: 训练条件扩散生成器。用法: python3 scripts/diff_train.py --steps 20000 [--out tmp/diff_model.pt]"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diff_core as dc

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--hidden', type=int, default=384)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    print(f"训练 steps={a.steps} batch={a.batch} lr={a.lr} hidden={a.hidden} seed={a.seed}", flush=True)
    dc.train(steps=a.steps, batch=a.batch, lr=a.lr, hidden=a.hidden, seed=a.seed, out=a.out)
    print("done", flush=True)
