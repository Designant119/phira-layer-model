#!/usr/bin/env python3
"""check_capacity: 不训练, 只验证「扩容」改造对不对, 并给出各档参数量 / 前向耗时 / 内存粗估。

1) 旧结构 (n_layers=2) 的参数名必须仍是 mlp.0 / mlp.2 / mlp.4 → 旧检查点零改动可读
2) 旧权重 models/ar_v5b.pt 能不能加载
3) 各档参数量 / 前向耗时 (B=4 与 B=64)
4) 内存粗估: 参数 ×4B ×4 份 (model / ema / AdamW m,v) + 一档激活量
用法: python scripts/check_capacity.py [旧权重路径]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, ar_core as ac


def nparam(m):
    return sum(p.numel() for p in m.parameters())


def one_forward(m, B):
    cond = torch.zeros(B, ac.COND_DIM); y = torch.zeros(B, ac.L, dtype=torch.long)
    xr = torch.zeros(B, ac.L); valid = torch.zeros(B, ac.L)
    refx = torch.zeros(B, ac.L, m.n_ref); refok = torch.zeros(B, ac.L, m.n_ref)
    with torch.no_grad():
        t0 = time.time(); out = m(cond, y, xr, valid, refx, refok); dt = (time.time() - t0) * 1000
    return tuple(out.shape), dt


print("== 1. 旧结构参数名 (默认 n_layers=2) ==", flush=True)
m2 = ac.ARModel(384, ac.N_REF, 0.4)
names = [n for n, _ in m2.named_parameters() if n.startswith('mlp')]
print(names, flush=True)
expect = ['mlp.0.weight', 'mlp.0.bias', 'mlp.2.weight', 'mlp.2.bias', 'mlp.4.weight', 'mlp.4.bias']
print("键名和旧结构一致:", names == expect, flush=True)
print("旧结构参数量:", f"{nparam(m2):,}", flush=True)

print("== 2. 旧检查点能不能读 ==", flush=True)
ck_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ac.dc.W, 'models', 'ar_v5b.pt')
if os.path.exists(ck_path):
    m, ck = ac.load_ar(ck_path)
    print(f"加载成功: {os.path.basename(ck_path)} hidden {ck['hidden']} n_layers {ck.get('n_layers', 2)} 参数量 {nparam(m):,}", flush=True)
    print("旧权重前向:", one_forward(m, 4), flush=True)
else:
    print("找不到旧权重:", ck_path, "(跳过)", flush=True); raise SystemExit(1)

print("== 3. 各档参数 / 耗时 ==", flush=True)
in_dim = ac.COND_DIM + ac.L * (ac.EMB + 2) + ac.STEP_EMB + 2 * ac.N_REF
rows = []
for hidden, layers in [(384, 2), (512, 2), (768, 3), (1024, 3), (1024, 4)]:
    m = ac.ARModel(hidden, ac.N_REF, 0.4, ac.SB, layers)
    p = nparam(m)
    act = (hidden + in_dim) * 4 * ac.L * 64 / 2**30          # 粗估: 一个 batch 64 的激活 (隐层 + 输入)
    mem = p * 4 * 4 / 2**30 + act                            # 参数 4 份 (model/ema/AdamW m,v)
    s4, t4 = one_forward(m, 4); s64, t64 = one_forward(m, 64)
    rows.append((hidden, layers, p, t4, t64, mem))
    print(f"hidden {hidden} layers {layers}: 参数量 {p:,} 前向 {s64} B4 {t4:.0f}ms B64 {t64:.0f}ms 内存粗估 {mem:.2f} GB", flush=True)

print("== 4. 推荐档 ==", flush=True)
base = rows[0][2]
for hidden, layers, p, _, _, mem in rows:
    print(f"hidden {hidden} layers {layers}: 参数是 v5b 的 {p/base:.1f} 倍, 内存粗估 {mem:.2f} GB", flush=True)
print("OK", flush=True)
