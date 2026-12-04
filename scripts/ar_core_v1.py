"""ar_core: 整块自回归离散 token 生成器。

每条 note 的输出是一个 token:
  照抄上文第 j 条 (j=0..C-1, 共 12)  |  照抄本块内第 k 条之前 (k=1..8)  |  新位置: 0.25 格, 64 格
照抄 = 精确复用; 新位置量化到 0.25 格 (误差 <= 0.125)。条件与扩散模型相同 (节奏 16 条 + 上文 12 条 + 前 64 条直方图 + 曲风)。
训练: teacher forcing, 16 步一次并行算; 生成: 块内逐条采样。曲级划分 seed42。
"""
import os, sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diff_core as dc
from diff_core import L, C, NB, SB, COND_DIM, chunk_cond, rhythm_feats, ctx_feats

N_LAG, N_NEW, NEW_W, EMB, STEP_EMB = 8, 64, 0.25, 16, 16
V = C + N_LAG + N_NEW
CTX0, LAG0, NEW0 = 0, C, C + N_LAG
DIN = COND_DIM + L * (EMB + 2) + STEP_EMB


def new_cell(x): return int(np.clip(np.round((x + 8.0) / NEW_W), 0, N_NEW - 1))
def new_x(c): return -8.0 + NEW_W * c


def encode_chunk(xs, ctx_x, ctx_ok):
    """真实位置 → token 序列。优先级: 本块内最近的一致位置 > 上文最近的一致位置 > 新格子。无效位 = -1"""
    m = len(xs); y = np.full(L, -1, int)
    for i in range(m):
        xi = xs[i]; tok = -1
        for k in range(1, min(N_LAG, i) + 1):
            if abs(xi - xs[i - k]) < 0.15: tok = LAG0 + k - 1; break
        if tok < 0:
            for j in range(C - 1, -1, -1):
                if ctx_ok[j] and abs(xi - ctx_x[j]) < 0.15: tok = CTX0 + j; break
        if tok < 0: tok = NEW0 + new_cell(xi)
        y[i] = tok
    return y


def ctx_from_cond(cond):
    ctx = cond[L * 8: L * 8 + C * 8].reshape(C, 8); return ctx[:, 0] * 8.0, ctx[:, 7] > 0.5


class ARModel(nn.Module):
    def __init__(self, hidden=512):
        super().__init__()
        self.emb = nn.Embedding(V, EMB)
        self.mlp = nn.Sequential(nn.Linear(DIN, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, V))
        i = np.arange(L); half = STEP_EMB // 2; fr = np.exp(np.arange(half) * (-np.log(100.0) / half))
        self.register_buffer('step_emb', torch.tensor(np.concatenate([np.sin(i[:, None] * fr[None]), np.cos(i[:, None] * fr[None])], 1), dtype=torch.float32))
        self.register_buffer('mask', torch.tensor(np.tril(np.ones((L, L)), -1).astype(np.float32)))   # [i,j]=1 当 j<i

    def prefix(self, y, xr, valid):
        """第 i 步只能看到 j<i 的 token。y [B,L] long, xr [B,L] 已解析位置/8, valid [B,L]"""
        e = self.emb(y.clamp(min=0)) * valid[..., None]
        feat = torch.cat([e, xr[..., None], valid[..., None]], -1)           # [B,L,EMB+2]
        return (self.mask[None, :, :, None] * feat[:, None, :, :]).reshape(y.shape[0], L, L * (EMB + 2))   # [B, 步 i, 槽 j, 维]

    def forward(self, cond, y, xr, valid):
        B = cond.shape[0]
        inp = torch.cat([cond[:, None, :].expand(B, L, COND_DIM), self.prefix(y, xr, valid),
                         self.step_emb[None].expand(B, L, STEP_EMB)], -1)
        return self.mlp(inp.reshape(B * L, DIN)).reshape(B, L, V)


def train_ar(steps=8000, B=48, lr=1e-3, hidden=512, seed=0, out=None, log_every=250, save_every=2000, lr_min=0.0):
    torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)
    out = out or os.path.join(dc.W, 'tmp', 'ar_model.pt')
    z = np.load(os.path.join(dc.W, 'tmp', 'diff_chunks.npz'), allow_pickle=True)
    X, Cd, Vd = z['X'], z['Cd'], z['Vd']; mu, sd, style_table = z['mu'], z['sd'], z['style_table']
    N = len(X); Y = np.full((N, L), -1, int)
    for n in range(N):
        m = int(Vd[n].sum()); ctx_x, ctx_ok = ctx_from_cond(Cd[n]); Y[n] = encode_chunk(X[n, :m] * 8.0, ctx_x, ctx_ok)
    vc = np.bincount(Y[Y >= 0], minlength=V); print(f"训练块 {N}; token 占比 照抄上文 {vc[:CTX0+C].sum()/vc.sum():.3f} 本块内 {vc[LAG0:LAG0+N_LAG].sum()/vc.sum():.3f} 新格子 {vc[NEW0:].sum()/vc.sum():.3f}", flush=True)
    Yt, Xt, Ct, Vt = (torch.from_numpy(a) for a in (Y, X, Cd, Vd))
    model = ARModel(hidden); ema = ARModel(hidden); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min) if lr_min > 0 else None
    t0 = time.time(); run = acc = 0.0
    for step in range(1, steps + 1):
        idx = torch.from_numpy(np.random.randint(0, N, B)); y = Yt[idx]; valid = (y >= 0).float(); xr = Xt[idx] * valid
        logits = model(Ct[idx], y, xr, valid); yt = y.clamp(min=0).reshape(-1)
        loss = lossf(logits.reshape(-1, V), yt)
        opt.zero_grad(); loss.backward(); opt.step()
        if sched is not None: sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += loss.item(); acc += (logits.argmax(-1) == y)[y >= 0].float().mean().item()
        if step % log_every == 0:
            print(f"step {step} CE {run/log_every:.4f} top1 {acc/log_every:.4f} {(time.time()-t0)/step*1000:.0f} ms/step", flush=True); run = acc = 0.0
        if step % save_every == 0 or step == steps:
            torch.save(dict(state=model.state_dict(), ema=ema.state_dict(), hidden=hidden, step=step, mu=mu, sd=sd,
                            style_table=style_table), out)
    return out


def load_ar(path=None, use_ema=True):
    path = path or os.path.join(dc.W, 'tmp', 'ar_model.pt')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ARModel(ck['hidden']); m.load_state_dict(ck['ema'] if use_ema else ck['state']); m.eval(); return m, ck


def sample_chunk_ar(model, cond, ctx_x, ctx_ok, m, rng, temp=1.0):
    """块内逐条采样。返回位置 (格) 与 token"""
    cond_t = torch.from_numpy(cond)[None]; toks = np.full(L, -1, int); xs = np.zeros(L)
    with torch.no_grad():
        for i in range(m):
            y = torch.from_numpy(toks)[None]; valid = torch.from_numpy((toks >= 0).astype(np.float32))[None]
            logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float(), valid)[0, i].numpy() / temp
            logits[CTX0: CTX0 + C][~ctx_ok] = -1e9
            if i < N_LAG: logits[LAG0 + i: LAG0 + N_LAG] = -1e9
            p = np.exp(logits - logits.max()); p /= p.sum(); tok = int(rng.choice(V, p=p))
            toks[i] = tok
            xs[i] = ctx_x[tok] if tok < CTX0 + C else (xs[i - (tok - LAG0) - 1] if tok < NEW0 else new_x(tok - NEW0))
    return xs[:m], toks[:m]


def sample_chart_ar(model, b, t, style, rng, temp=1.0):
    """按真实节奏骨架逐块生成。style = 已归一化 6 维曲风。返回位置 (格) 与 token 统计"""
    n = len(b); RF = rhythm_feats(b, t); out = np.zeros(n); cnt = np.zeros(3)
    for s in range(0, n, L):
        CF = ctx_feats(out, b, t); cond = chunk_cond(out, b, t, RF, CF, s, style)
        ctx_x, ctx_ok = ctx_from_cond(cond); m = min(L, n - s)
        xs, toks = sample_chunk_ar(model, cond, ctx_x, ctx_ok, m, rng, temp)
        out[s:s + m] = xs; cnt[0] += ((toks < CTX0 + C)).sum(); cnt[1] += ((toks >= LAG0) & (toks < NEW0)).sum(); cnt[2] += (toks >= NEW0).sum()
    return out, dict(ctx=cnt[0] / n, lag=cnt[1] / n, new=cnt[2] / n)
