"""diff_core: 条件扩散生成器的公共部分（数据块、网络、训练、采样）。

一次生成 L=16 条 note 的 x 向量（/8 归一化）。条件 = 节奏骨架 + 前 C 条已生成 note + 前 HW 条位置直方图 + 6 维曲风。
口径: 曲级划分 seed42（训练 80% 曲 / 测试 20% 曲），同 feel_metrics.split_songs。
"""
import os, time, numpy as np, torch, torch.nn as nn
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feel_metrics import TYPES, TNAMES, order, song_traits, split_songs, load_charts

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = int(os.environ.get('AR_L', '16'))     # 块长 (节奏窗 / 一次生成的音数); 2026-12-22 起可由环境变量覆盖, 默认 16 = 旧生产
C = int(os.environ.get('AR_C', '12'))     # 上文位置上下文条数 (前 C 条 note 的 x/类型/拍距...)
HW = int(os.environ.get('AR_HW', '64'))   # 位置直方图回看条数
NB, SB, T = 32, 6, 100
COND_DIM = L * 8 + C * 8 + 1 + NB + SB


def rhythm_feats(b, t):
    """逐 note 8 维: 类型 one-hot(4), 与前一条拍距/4(截 4), 同拍标志, 小节相位 sin/cos"""
    n = len(b); F = np.zeros((n, 8), np.float32); F[np.arange(n), t] = 1.0
    dtp = np.diff(b); F[1:, 4] = np.clip(dtp, 0, 4) / 4.0; F[0, 4] = 1.0
    F[1:, 5] = (dtp <= 1e-9); ph = 2 * np.pi * np.mod(b, 4.0) / 4.0
    F[:, 6] = np.sin(ph); F[:, 7] = np.cos(ph); return F


def ctx_feats(x, b, t):
    """上下文 note 8 维: x/8, 类型 one-hot(4), 拍距, 同拍标志, 有效位"""
    n = len(b); F = np.zeros((n, 8), np.float32); F[:, 0] = x / 8.0; F[np.arange(n), 1 + t] = 1.0
    dtp = np.diff(b); F[1:, 5] = np.clip(dtp, 0, 4) / 4.0; F[0, 5] = 1.0; F[1:, 6] = (dtp <= 1e-9); F[:, 7] = 1.0
    return F


def chunk_cond(x, b, t, RF, CF, s, style):
    """从 s 开始的块的条件。x 里 s 之后的内容不会被用到（生成时是未生成的 0）。"""
    n = len(b); e = min(s + L, n); m = e - s
    R = np.zeros((L, 8), np.float32); R[:m] = RF[s:e]
    ctx = np.zeros((C, 8), np.float32)
    for j in range(C):
        k = s - C + j
        if k >= 0: ctx[j] = CF[k]
    hist = np.zeros(NB, np.float32); hflag = 0.0
    if s > 0:
        w = x[max(0, s - HW):s] if HW > 0 else x[:s]   # HW=0 → 全曲 (从曲头到当前的全部位置)
        idx = np.clip(((w + 8.0) // 0.5).astype(int), 0, NB - 1)
        hist = np.bincount(idx, minlength=NB) / len(w); hflag = 1.0
    return np.concatenate([R.ravel(), ctx.ravel(), [hflag], hist, style]).astype(np.float32)


def cosine_schedule(T=T, s=0.008):
    u = np.arange(T + 1) / T; f = np.cos((u + s) / (1 + s) * np.pi / 2) ** 2; ab = f / f[0]
    betas = np.clip(1 - ab[1:] / ab[:-1], 1e-5, 0.999); alphas = 1 - betas
    return betas, alphas, np.cumprod(alphas)


class Denoiser(nn.Module):
    def __init__(self, hidden=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L + COND_DIM + 32, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, L))

    def forward(self, xt, cond, t):
        half = 16; freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-np.log(10000.0) / half))
        ang = t.float()[:, None] * freqs[None]
        return self.net(torch.cat([xt, cond, torch.sin(ang), torch.cos(ang)], 1))


def build_dataset():
    """训练块: 每曲每 8 条取一个起点 (含尾部补零块)。返回 numpy 数组 + 曲风归一化参数 + 曲风表"""
    charts = load_charts(os.path.join(W, 'step3_notes_dedup.csv'))
    for c in charts: c['x'], c['b'], c['t'] = order(c['x'], c['b'], c['t'])   # 统一成 (beat, x) 顺序
    tr, te = split_songs([c['file'] for c in charts])
    for c in charts: c['style'] = song_traits(c['x'], c['b'], c['t'])
    S = np.array([c['style'] for c in charts if c['file'] in tr]); mu = S.mean(0); sd = S.std(0) + 1e-6
    X, Cd, Vd = [], [], []
    for c in charts:
        if c['file'] not in tr: continue
        RF = rhythm_feats(c['b'], c['t']); CF = ctx_feats(c['x'], c['b'], c['t']); st = (c['style'] - mu) / sd
        n = len(c['x'])
        for s in range(0, n, L // 2):
            m = min(L, n - s); xx = np.zeros(L, np.float32); vv = np.zeros(L, np.float32)
            xx[:m] = c['x'][s:s + m] / 8.0; vv[:m] = 1.0
            X.append(xx); Vd.append(vv); Cd.append(chunk_cond(c['x'], c['b'], c['t'], RF, CF, s, st))
    style_table = [(c['file'], c['diff'], c['style'].tolist()) for c in charts if c['file'] in tr]
    return (np.array(X), np.array(Cd), np.array(Vd), mu, sd, style_table, sorted(tr), sorted(te))


def train(steps=20000, batch=256, lr=2e-4, hidden=384, seed=0, out=None, log_every=250, save_every=5000):
    torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)
    out = out or os.path.join(W, 'tmp', 'diff_model.pt')
    cache = os.path.join(W, 'tmp', 'diff_chunks.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); X, Cd, Vd, mu, sd, style_table = z['X'], z['Cd'], z['Vd'], z['mu'], z['sd'], z['style_table']
    else:
        t0 = time.time(); X, Cd, Vd, mu, sd, style_table, tr, te = build_dataset()
        np.savez(cache, X=X, Cd=Cd, Vd=Vd, mu=mu, sd=sd, style_table=np.array(style_table, dtype=object))
        print(f"数据块 X {X.shape} cond {Cd.shape} 用时 {time.time()-t0:.0f}s", flush=True)
    betas, alphas, abar = cosine_schedule()
    ab = torch.tensor(abar, dtype=torch.float32)
    Xt = torch.from_numpy(X); Ct = torch.from_numpy(Cd); Vt = torch.from_numpy(Vd); N = len(Xt)
    model = Denoiser(hidden); ema = Denoiser(hidden); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time(); run = 0.0
    for step in range(1, steps + 1):
        idx = torch.from_numpy(np.random.randint(0, N, batch))
        x0 = Xt[idx]; cond = Ct[idx]; valid = Vt[idx]
        t = torch.randint(T, (batch,)); noise = torch.randn_like(x0)
        xt = ab[t][:, None].sqrt() * x0 + (1 - ab[t][:, None]).sqrt() * noise
        loss = (((model(xt, cond, t) - noise) ** 2) * valid).sum() / valid.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += loss.item()
        if step % log_every == 0:
            print(f"step {step} loss {run/log_every:.4f} {(time.time()-t0)/step*1000:.0f} ms/step", flush=True); run = 0.0
        if step % save_every == 0 or step == steps:
            torch.save(dict(state=model.state_dict(), ema=ema.state_dict(), hidden=hidden, step=step, mu=mu, sd=sd,
                            style_table=style_table, abar=abar), out)
    return out


def load_model(path=None, use_ema=True):
    path = path or os.path.join(W, 'tmp', 'diff_model.pt')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = Denoiser(ck['hidden']); m.load_state_dict(ck['ema'] if use_ema else ck['state']); m.eval()
    return m, ck


def ddim(model, abar, cond, steps=50):
    """cond [B, COND_DIM] → x0 [B, L] (/8 归一化, 截到 [-1,1])"""
    B = cond.shape[0]; ab = torch.tensor(abar, dtype=torch.float32)
    x = torch.randn(B, L); taus = np.linspace(T - 1, 0, steps).round().astype(int)
    with torch.no_grad():
        for i, tau in enumerate(taus):
            t = torch.full((B,), int(tau)); eps = model(x, cond, t)
            x0 = ((x - (1 - ab[tau]).sqrt() * eps) / ab[tau].sqrt()).clamp(-1, 1)
            if i == len(taus) - 1: return x0
            p = taus[i + 1]; x = ab[p].sqrt() * x0 + (1 - ab[p]).sqrt() * eps


def sample_chart(model, abar, b, t, style, rng, steps=50):
    """按真实节奏骨架逐块生成 (16 条一块, 顺序依赖)。style = 已归一化的 6 维曲风。返回 x (格)"""
    n = len(b); RF = rhythm_feats(b, t); out = np.zeros(n); torch.manual_seed(int(rng.randint(1 << 30)))
    for s in range(0, n, L):
        CF = ctx_feats(out, b, t)
        cond = torch.from_numpy(chunk_cond(out, b, t, RF, CF, s, style)[None])
        x0 = ddim(model, abar, cond, steps).numpy()[0]
        m = min(L, n - s); out[s:s + m] = x0[:m] * 8.0
    return out
