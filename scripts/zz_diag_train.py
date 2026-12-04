#!/usr/bin/env python3
"""zz_diag_train.py — 四组对照训练，回答两个问题：
(1) 只给骨架（类型/时距/多押/拍位，不给任何 x）能做到多少 → 生成器逐 note 精度的上限；
(2) 未来骨架（下一 note 类型、下一组构成…）有没有信息 → 现有 99 维全是因果特征。
A  骨架·仅过去                 73 + 8  =  81 维
B  骨架·过去 + 未来             81 + 35 = 116 维
C  现有 99 维 + 当前/未来骨架   99 + 43 = 142 维
D  现有 99 维基线，训 120 轮（原实验固定 40 轮且训练损失仍在下降）
训练配方与 step4h 完全一致（Adam 1e-3, wd 1e-5, dropout .15, bs 2048, seed 0），测试集按曲划分同口径。"""
import json, time
import numpy as np, torch, torch.nn as nn
from zz_diag_common import WORK, C, SKEL_COLS, load_all, chart_struct, to_bin


def metrics(lg, y, x, same):
    ce = lg - lg.max(1, keepdims=True); ce = np.exp(ce); ce /= ce.sum(1, keepdims=True)
    ce = -np.log(ce[np.arange(len(y)), y] + 1e-12).mean()
    pr = -8.0 + (np.arange(C) + 0.5); pr = pr[lg.argmax(1)]; e = np.abs(pr - x)
    r4 = lambda v: round(float(v), 4)
    return dict(ce_bits=r4(ce / np.log(2)), top1=r4((lg.argmax(1) == y).mean()), le05=r4((e <= .5).mean()),
                le1=r4((e <= 1).mean()), le2=r4((e <= 2).mean()), mae=r4(e.mean()),
                le1_groupfirst=r4((e <= 1)[~same].mean()), le1_sametime=r4((e <= 1)[same].mean()))


def run(name, Xtr, ytr, Xte, yte, xte, same_te, xtr, same_tr, epochs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 384), nn.ReLU(), nn.Dropout(0.15),
                          nn.Linear(384, 384), nn.ReLU(), nn.Dropout(0.15), nn.Linear(384, C))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr); Xte_t = torch.from_numpy(Xte)
    N = len(ytr_t); bs = 2048; t0 = time.time(); curve = []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(); out = model(Xtr_t[idx]); loss = lossf(out, ytr_t[idx]); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if (ep + 1) % 10 == 0 or ep + 1 in (40, epochs):
            model.eval()
            with torch.no_grad():
                m = metrics(model(Xte_t).numpy(), yte, xte, same_te)
            m.update(ep=ep + 1, train_ce_bits=round(tot / N / np.log(2), 4))
            curve.append(m); print(name, m, f"{time.time()-t0:.0f}s", flush=True)
    model.eval()
    with torch.no_grad():
        lgtr = np.concatenate([model(Xtr_t[s:s + 65536]).numpy() for s in range(0, N, 65536)])
    out = dict(dims=int(Xtr.shape[1]), epochs=epochs,
               final_train_evalmode=metrics(lgtr, ytr, xtr, same_tr),
               final_test=metrics(model(Xte_t).numpy(), yte, xte, same_te), curve=curve)
    out['best_test_le1'] = max(c['le1'] for c in curve); out['le1_at_ep40'] = next((c['le1'] for c in curve if c['ep'] == 40), None)
    torch.save(model.state_dict(), f"{WORK}/tmp/zz_diag_{name}.pt")
    return out


def main():
    t0 = time.time()
    df, X, meta, te, test_songs = load_all()
    charts, aux, PRES, FUT = chart_struct(df, test_songs)
    assert len(PRES) == len(meta) and FUT.shape[1] == 35 and PRES.shape[1] == 8
    xt = meta['x'].values; yb = np.array([to_bin(v) for v in xt]); same = meta['same_time'].values
    A = np.hstack([X[:, SKEL_COLS], PRES]).astype(np.float32)
    B = np.hstack([A, FUT]).astype(np.float32)
    Cx = np.hstack([X, PRES, FUT]).astype(np.float32)
    tr = ~te
    args = (yb[tr], yb[te], xt[te], same[te], xt[tr], same[tr])
    print(f"data ready {time.time()-t0:.0f}s A={A.shape} B={B.shape} C={Cx.shape}", flush=True)
    res = {}
    res['A_skeleton_past_only'] = run('A_skeleton_past_only', A[tr], *args, epochs=60)
    json.dump(res, open(f"{WORK}/zz_diag_train.json", 'w'), indent=1)
    res['B_skeleton_past_and_future'] = run('B_skeleton_past_and_future', B[tr], *args, epochs=60)
    json.dump(res, open(f"{WORK}/zz_diag_train.json", 'w'), indent=1)
    res['C_full99_plus_present_future'] = run('C_full99_plus_present_future', Cx[tr], *args, epochs=60)
    json.dump(res, open(f"{WORK}/zz_diag_train.json", 'w'), indent=1)
    res['D_baseline99_120ep'] = run('D_baseline99_120ep', X[tr], *args, epochs=120)
    json.dump(res, open(f"{WORK}/zz_diag_train.json", 'w'), indent=1)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
