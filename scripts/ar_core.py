"""ar_core (v3): 整块自回归离散 token 生成器 + 节奏自指 + 相对移动。

每条 note 的输出是一个 token:
  照抄上文第 j 条 (12) | 照抄本块内第 k 条之前 (k=1..8) | 同节奏先例 j + 偏移 δ (4 × 17, δ = 0.25k, k∈[-8,8])
  | 相对上一条移动 δ (24, δ = 0.25k, k∈±[1,12]) | 新位置: 0.25 格 (64)
「同节奏先例」= 本曲已生成部分里, 局部节奏上下文 (前/本/后类型, 前/后拍距) 相同的最近 4 条 note。
条件: 节奏 16 条 + 上文 12 条 + 前 64 条直方图 + 曲风 6 维 (+ 先例位置)。
训练: teacher forcing, 16 步并行; 生成: 块内逐条采样。曲级划分 seed42 (同 diff_core.build_dataset)。
"""
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diff_core as dc
import training_state as training
from pathlib import Path
import hashlib
from diff_core import L, C, HW, NB as NB, SB, COND_DIM, chunk_cond, rhythm_feats, ctx_feats
from feel_metrics import frozen_split, song_traits, song_traits8

DEV = torch.device(os.environ.get('AR_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))   # 有卡用卡, 无卡回 CPU; AR_DEVICE=cpu 可强制 CPU

N_LAG, N_REF, N_OFF, N_REL, N_NEW, NEW_W, EMB, STEP_EMB = 8, int(os.environ.get('AR_REF', '4')), 17, 24, 64, 0.25, 16, 16   # N_REF: 同节奏先例条数, AR_REF 可覆盖
CTX0, LAG0, REF0, REL0, NEW0 = 0, C, C + N_LAG, C + N_LAG + N_REF * N_OFF, C + N_LAG + N_REF * N_OFF + N_REL
V = NEW0 + N_NEW
DIN = COND_DIM + L * (EMB + 2) + STEP_EMB + 2 * N_REF
TOK_NAMES = ['照抄上文', '本块内照抄', '同节奏先例+偏移', '相对上一条', '新格子']


def new_cell(x): return int(np.clip(np.round((x + 8.0) / NEW_W), 0, N_NEW - 1))
def new_x(c): return -8.0 + NEW_W * c
def rel_encode(k): return k + 12 if k < 0 else k + 11          # k∈±[1,12] → 0..23
def rel_decode(idx): return idx - 12 if idx < 12 else idx - 11


def rhythm_refs(b, t, n_ref=N_REF):
    """每条 note 的同节奏先例索引 [n, n_ref] (最近的在前, 无则 -1)。只用节奏, 不用位置。"""
    n = len(b); dt = np.clip(np.diff(b), 0, 4)
    dtp = np.r_[4.0, dt]; dtn = np.r_[dt, 4.0]; tp = np.r_[t[0], t[:-1]]; tn = np.r_[t[1:], t[-1]]
    occ = {}; refs = np.full((n, n_ref), -1, int)
    for i in range(n):
        k = (int(tp[i]), int(t[i]), int(tn[i]), round(float(dtp[i]), 3), round(float(dtn[i]), 3))
        lst = occ.get(k, []); prev = lst[-n_ref:][::-1]
        if len(prev): refs[i, :len(prev)] = prev
        lst.append(i); occ[k] = lst
    return refs


def encode_chunk(xs, ctx_x, ctx_ok, ref_x, ref_ok):
    """真实位置 → token。优先级: 本块内一致位置 > 上文一致位置 > 同节奏先例±2格内 > 相对上一条±3格内 > 新格子。无效位 = -1"""
    m = len(xs); y = np.full(L, -1, int)
    for i in range(m):
        xi = xs[i]; tok = -1
        for k in range(1, min(N_LAG, i) + 1):
            if abs(xi - xs[i - k]) < 0.15: tok = LAG0 + k - 1; break
        if tok < 0:
            for j in range(C - 1, -1, -1):
                if ctx_ok[j] and abs(xi - ctx_x[j]) < 0.15: tok = CTX0 + j; break
        if tok < 0:
            for j in range(N_REF):
                if ref_ok[i, j]:
                    k = int(round((xi - ref_x[i, j]) / NEW_W))
                    if abs(k) <= 8 and abs(xi - ref_x[i, j] - k * NEW_W) < 0.15: tok = REF0 + j * N_OFF + (k + 8); break
        if tok < 0 and i >= 1:
            k = int(round((xi - xs[i - 1]) / NEW_W))
            if 1 <= abs(k) <= 12 and abs(xi - xs[i - 1] - k * NEW_W) < 0.15: tok = REL0 + rel_encode(k)
        if tok < 0: tok = NEW0 + new_cell(xi)
        y[i] = tok
    return y


def token_family(tok):
    tok = np.asarray(tok)
    return np.where(tok < CTX0 + C, 0, np.where(tok < REF0, 1, np.where(tok < REL0, 2, np.where(tok < NEW0, 3, 4))))


def resolve(i, tok, xs, ctx_x, ref_x):
    if tok < CTX0 + C: return ctx_x[tok]
    if tok < REF0: return xs[i - (tok - LAG0) - 1]
    if tok < REL0: j, k = divmod(tok - REF0, N_OFF); return ref_x[i, j] + (k - 8) * NEW_W
    if tok < NEW0: return xs[i - 1] + rel_decode(tok - REL0) * NEW_W
    return new_x(tok - NEW0)


def ctx_from_cond(cond):
    ctx = cond[L * 8: L * 8 + C * 8].reshape(C, 8); return ctx[:, 0] * 8.0, ctx[:, 7] > 0.5


class ARModel(nn.Module):
    def __init__(self, hidden=512, n_ref=N_REF, dropout=0.0, n_style=SB, n_layers=2):
        """dropout: 隐层 dropout 比例 (函数式实现, 不改变权重文件的结构, 旧检查点照常加载)。
        n_style: 曲风向量维数 (旧模型 6, v6 起 8: 多出 drag 步长中位 + drag 同列率), 决定输入宽度。
        n_layers: 隐层数 (一层 = Linear+SiLU)。2 = 旧结构 in→h→h→V, 键仍是 mlp.0 / mlp.2 / mlp.4; 更深时输出层下标 = 2·n_layers,
                  键随层数变, 由检查点的 n_layers 决定"""
        super().__init__(); self.n_ref = n_ref; self.V = V; self.p = float(dropout); self.n_style = n_style; n_layers = int(n_layers)
        if n_layers < 1: raise ValueError(f'n_layers 须 ≥ 1, 收到 {n_layers}')
        self.n_layers = n_layers
        self.emb = nn.Embedding(V, EMB)
        mlp = [nn.Linear(COND_DIM + (n_style - SB) + L * (EMB + 2) + STEP_EMB + 2 * n_ref, hidden), nn.SiLU()]
        mlp += [m for _ in range(n_layers - 1) for m in (nn.Linear(hidden, hidden), nn.SiLU())] + [nn.Linear(hidden, V)]
        self.mlp = nn.Sequential(*mlp)
        i = np.arange(L); half = STEP_EMB // 2; fr = np.exp(np.arange(half) * (-np.log(10000.0) / half))
        self.register_buffer('step_emb', torch.tensor(np.concatenate([np.sin(i[:, None] * fr[None]), np.cos(i[:, None] * fr[None])], 1), dtype=torch.float32))
        self.register_buffer('mask', torch.tensor(np.tril(np.ones((L, L)), -1).astype(np.float32)))   # [i,j]=1 当 j<i

    def forward(self, cond, y, xr, valid, refx, refok):
        """cond [B,COND_DIM]; y/xr/valid [B,L]; refx/refok [B,L,n_ref]。第 i 步只看 j<i 的 token。"""
        B = cond.shape[0]
        e = self.emb(y.clamp(min=0)) * valid[..., None]
        feat = torch.cat([e, xr[..., None], valid[..., None]], -1)
        pref = (self.mask[None, :, :, None] * feat[:, None, :, :]).reshape(B, L, L * (EMB + 2))
        parts = [cond[:, None, :].expand(-1, L, -1), pref, self.step_emb[None].expand(B, L, STEP_EMB), refx, refok]   # cond 宽度随曲风维数变
        h = torch.cat(parts, -1).reshape(B * L, -1)
        for k in range(self.n_layers):   # 每个隐层: silu(Linear) → dropout; 2 层时即 mlp[0] / mlp[2] → mlp[4], 与旧写法逐位相同
            h = nn.functional.dropout(nn.functional.silu(self.mlp[2 * k](h)), self.p, self.training)
        return self.mlp[2 * self.n_layers](h).reshape(B, L, V)


def chart_csv():
    """Prefer a locally rebuilt CSV, falling back to the tracked frozen corpus."""
    local = Path(dc.W, 'step3_notes_dedup.csv')
    return local if local.is_file() else Path(dc.W, 'step3_notes_dedup_v2.csv')


def build_ar_data(n_ref=N_REF):
    """训练块 + token 标签 + 同节奏先例位置。曲风归一化只用训练曲。"""
    charts = dc.load_charts(chart_csv())
    tr, _, _ = split3(c['file'] for c in charts)
    style_table = [(c['file'], c['diff'], song_traits(c['x'], c['b'], c['t']).tolist())
                   for c in charts if c['file'] in tr]
    styles = np.array([row[2] for row in style_table])
    mu, sd = styles.mean(0), styles.std(0) + 1e-6
    X, Cd, Vd, Y, RX, RK = [], [], [], [], [], []
    for c in charts:
        if c['file'] not in tr: continue
        RF = rhythm_feats(c['b'], c['t']); CF = ctx_feats(c['x'], c['b'], c['t']); st = (song_traits(c['x'], c['b'], c['t']) - mu) / sd
        refs = rhythm_refs(c['b'], c['t'], n_ref); n = len(c['x'])
        for s in range(0, n, L // 2):
            m = min(L, n - s); xx = np.zeros(L, np.float32); vv = np.zeros(L, np.float32); xx[:m] = c['x'][s:s + m] / 8.0; vv[:m] = 1.0
            cond = chunk_cond(c['x'], c['b'], c['t'], RF, CF, s, st); ctx_x, ctx_ok = ctx_from_cond(cond)
            rx = np.zeros((L, n_ref), np.float32); rk = np.zeros((L, n_ref), np.float32)
            for i in range(m):
                for j in range(n_ref):
                    k = refs[s + i, j]
                    if k >= 0: rx[i, j] = c['x'][k] / 8.0; rk[i, j] = 1.0
            X.append(xx); Vd.append(vv); Cd.append(cond); RX.append(rx); RK.append(rk)
            Y.append(encode_chunk(c['x'][s:s + m], ctx_x, ctx_ok, rx * 8.0, rk > 0.5))
    return (np.array(X), np.array(Cd), np.array(Vd), np.array(Y), np.array(RX), np.array(RK), mu, sd, style_table)


def train_ar(steps=30000, B=48, lr=1e-3, hidden=512, seed=0, out=None, log_every=250, save_every=2000, lr_min=0.0, cache='ar_chunks_v3.npz'):
    torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)
    out = out or os.path.join(dc.W, 'tmp', 'ar_model.pt')
    cache = os.path.join(dc.W, 'tmp', cache)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); X, Cd, Vd, Y, RX, RK, mu, sd, style_table = (z[k] for k in ['X', 'Cd', 'Vd', 'Y', 'RX', 'RK', 'mu', 'sd', 'style_table'])
    else:
        t0 = time.time(); X, Cd, Vd, Y, RX, RK, mu, sd, style_table = build_ar_data()
        np.savez(cache, X=X, Cd=Cd, Vd=Vd, Y=Y, RX=RX, RK=RK, mu=mu, sd=sd, style_table=np.array(style_table, dtype=object))
        print(f"数据块 {X.shape} 用时 {time.time()-t0:.0f}s", flush=True)
    N = len(X); vc = np.bincount(Y[Y >= 0], minlength=V).astype(float) / (Y >= 0).sum()
    shares = [vc[:CTX0 + C].sum(), vc[LAG0:REF0].sum(), vc[REF0:REL0].sum(), vc[REL0:NEW0].sum(), vc[NEW0:].sum()]
    print(f"训练块 {N}; token 家族占比 " + " ".join(f"{n} {s:.3f}" for n, s in zip(TOK_NAMES, shares)), flush=True)
    Xt, Ct, Vt, Yt, RXt, RKt = (torch.from_numpy(a) for a in (X, Cd, Vd, Y, RX, RK))
    model = ARModel(hidden); ema = ARModel(hidden); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min) if lr_min > 0 else None
    t0 = time.time(); run = acc = 0.0
    for step in range(1, steps + 1):
        idx = torch.from_numpy(np.random.randint(0, N, B)).to(DEV); y = Yt[idx]; valid = (y >= 0).float(); xr = Xt[idx] * valid
        logits = model(Ct[idx], y, xr, valid, RXt[idx], RKt[idx])
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-1)
        opt.zero_grad(); loss.backward(); opt.step()
        if sched is not None: sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += loss.item(); acc += (logits.argmax(-1) == y)[y >= 0].float().mean().item()
        if step % log_every == 0:
            print(f"step {step} CE {run/log_every:.4f} top1 {acc/log_every:.4f} {(time.time()-t0)/step*1000:.0f} ms/step", flush=True); run = acc = 0.0
        if step % save_every == 0 or step == steps:
            torch.save(dict(state=model.state_dict(), ema=ema.state_dict(), hidden=hidden, n_ref=N_REF, step=step, mu=mu, sd=sd,
                            style_table=style_table), out)
    return out


def load_ar(path=None, use_ema=True):
    path = path or os.path.join(dc.W, 'tmp', 'ar_model.pt')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ARModel(ck['hidden'], ck.get('n_ref', N_REF), ck.get('dropout', 0.0), ck.get('n_style', SB), ck.get('n_layers', 2)); m.load_state_dict(ck['ema'] if use_ema else ck['state']); m.eval(); m.to(DEV); return m, ck


def sample_chunk_ar(model, cond, ctx_x, ctx_ok, ref_x, ref_ok, m, rng, temp=1.0):
    """块内逐条采样。ref_x/ref_ok [L,n_ref]: 同节奏先例的位置 (格) 与有效位。返回位置 (格) 与 token"""
    cond_t = torch.from_numpy(cond)[None].to(DEV); toks = np.full(L, -1, int); xs = np.zeros(L); n_ref = model.n_ref
    with torch.no_grad():
        for i in range(m):
            y = torch.from_numpy(toks)[None].to(DEV); valid = torch.from_numpy((toks >= 0).astype(np.float32))[None].to(DEV)
            rx = torch.from_numpy(ref_x[:, :n_ref] / 8.0)[None].float().to(DEV); rk = torch.from_numpy(ref_ok[:, :n_ref].astype(np.float32))[None].to(DEV)
            logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float().to(DEV), valid, rx, rk)[0, i].cpu().numpy() / temp
            logits[CTX0: CTX0 + C][~ctx_ok] = -1e9
            if i < N_LAG: logits[LAG0 + i: LAG0 + N_LAG] = -1e9
            logits[REF0: REF0 + n_ref * N_OFF][np.repeat(~ref_ok[i, :n_ref], N_OFF)] = -1e9
            p = np.exp(logits - logits.max()); p /= p.sum(); tok = int(rng.choice(V, p=p))
            toks[i] = tok; xs[i] = resolve(i, tok, xs, ctx_x, ref_x)
    return xs[:m], toks[:m]


def sample_chart_ar(model, b, t, style, rng, temp=1.0):
    """按真实节奏骨架逐块生成。style = 已归一化 6 维曲风。返回位置 (格) 与 token 家族统计"""
    n = len(b); RF = rhythm_feats(b, t); refs = rhythm_refs(b, t, model.n_ref); out = np.zeros(n); fam = np.zeros(5, int)
    for s in range(0, n, L):
        m = min(L, n - s); CF = ctx_feats(out, b, t); cond = chunk_cond(out, b, t, RF, CF, s, style)
        ctx_x, ctx_ok = ctx_from_cond(cond); ref_x = np.zeros((L, model.n_ref)); ref_ok = np.zeros((L, model.n_ref), bool)
        for i in range(m):
            for j in range(model.n_ref):
                k = refs[s + i, j]
                if k >= 0: ref_x[i, j] = out[k]; ref_ok[i, j] = True
        xs, toks = sample_chunk_ar(model, cond, ctx_x, ctx_ok, ref_x, ref_ok, m, rng, temp); out[s:s + m] = xs
        fam += np.bincount(token_family(toks), minlength=5)
    return out, {k: fam[i] / n for i, k in enumerate(['ctx', 'lag', 'ref', 'rel', 'new'])}


# ============ v5: 防过拟合重训 (镜像增强 + dropout + 权重衰减 + 按验证集选检查点) ============
def split3(songs, manifest=None):
    """Preserve the frozen validation/test cohorts. New files only join training."""
    songs = set(songs)
    _, val, test = frozen_split(manifest)
    return songs - (val | test), songs & val, songs & test


def build_chunks(parts=('train',), mirror=False, cache=None, style8=False, diffs=None):
    """曲级三分后取块。mirror=True 时每张谱加一份左右镜像 (x→-x, 保持骨架顺序, 节奏不变)。
    曲风: style8=False 用 6 维, 归一化只用训练曲; style8=True 用 8 维 (6 维 + drag 步长中位 + drag 同列率),
    归一化参数与缺失填充值由训练曲估计并随缓存保存。
    返回 (X, Cd, Vd, Y, RX, RK, mu, sd, style_table, fill, msb); msb = 每块所属曲子的每拍毫秒数 (音频表 bpm, 没有则 nan)。"""
    W = dc.W
    from feel_metrics import _FROZEN_SPLIT
    # Invalidate old caches built with different split/style/order conventions.
    audio = Path(W, 'tmp', 'audio_map_final.csv')
    fingerprint = hashlib.sha256(repr(('skeleton-v2', parts, mirror, style8, diffs, L, C, HW, N_REF)).encode())
    for path in (Path(_FROZEN_SPLIT), chart_csv(), audio):
        if path != audio or path.exists():
            fingerprint.update(path.read_bytes())
    key = fingerprint.hexdigest()
    if cache and os.path.exists(cache):
        with np.load(cache, allow_pickle=True) as z:
            if z.get('key') == key:
                return tuple(z[q] for q in ['X', 'Cd', 'Vd', 'Y', 'RX', 'RK', 'mu', 'sd', 'style_table', 'fill', 'msb'])
    charts = dc.load_charts(chart_csv())
    if diffs: charts = [c for c in charts if c['diff'] in diffs]      # 只取指定难度 (如只训 IN)
    trc, va, te = split3([c['file'] for c in charts]); part = dict(train=trc, val=va, test=te)
    fill = np.array([np.nan, np.nan])
    if not trc:
        raise ValueError('no training charts for style normalization')
    if style8:   # 8 维曲风的归一化参数只由训练曲估计; 没有连续 drag 的谱, 两维取训练曲中位数
        S8 = np.array([song_traits8(c['x'], c['b'], c['t'], fill) for c in charts if c['file'] in trc])
        # A difficulty subset can contain no consecutive Drags at all.
        fill = np.array([np.nanmedian(col) if np.isfinite(col).any() else 0. for col in S8[:, 6:].T])
        S8 = np.array([song_traits8(c['x'], c['b'], c['t'], fill) for c in charts if c['file'] in trc]); mu, sd = S8.mean(0), S8.std(0) + 1e-6
    else:
        styles = np.array([song_traits(c['x'], c['b'], c['t']) for c in charts if c['file'] in trc])
        mu, sd = styles.mean(0), styles.std(0) + 1e-6
    trait = (lambda x, b, t: song_traits8(x, b, t, fill)) if style8 else song_traits
    am = pd.read_csv(audio).set_index('file')['bpm'] if audio.exists() else pd.Series(dtype=float)      # 曲名 -> bpm (msb 用)
    X, Cd, Vd, Y, RX, RK, style_table, MSB = [], [], [], [], [], [], [], []
    for c in charts:
        for p_ in parts:
            if c['file'] not in part[p_]: continue
            if p_ == 'train':
                style_table.append((c['file'], c['diff'], trait(c['x'], c['b'], c['t']).tolist()))
            variants = [(c['x'], c['b'], c['t'])] + ([(-c['x'], c['b'], c['t'])] if mirror else [])
            for xv, bv, tv in variants:
                RF = rhythm_feats(bv, tv); CF = ctx_feats(xv, bv, tv); st = (trait(xv, bv, tv) - mu) / sd if p_ == 'train' else np.zeros_like(mu)
                refs = rhythm_refs(bv, tv); n = len(xv)
                for s in range(0, n, L // 2):
                    m = min(L, n - s); xx = np.zeros(L, np.float32); vv = np.zeros(L, np.float32); xx[:m] = xv[s:s + m] / 8.0; vv[:m] = 1.0
                    cond = chunk_cond(xv, bv, tv, RF, CF, s, st); ctx_x, ctx_ok = ctx_from_cond(cond)
                    rx = np.zeros((L, N_REF), np.float32); rk = np.zeros((L, N_REF), np.float32)
                    for i in range(m):
                        for j in range(N_REF):
                            k = refs[s + i, j]
                            if k >= 0: rx[i, j] = xv[k] / 8.0; rk[i, j] = 1.0
                    X.append(xx); Vd.append(vv); Cd.append(cond); RX.append(rx); RK.append(rk)
                    MSB.append(60000.0 / float(am[c['file']]) if (c['file'] in am.index and 40 < float(am[c['file']]) < 600) else np.nan)
                    Y.append(encode_chunk(xv[s:s + m], ctx_x, ctx_ok, rx * 8.0, rk > 0.5))
    out = (np.array(X), np.array(Cd), np.array(Vd), np.array(Y), np.array(RX), np.array(RK), mu, sd, style_table)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, key=key, X=out[0], Cd=out[1], Vd=out[2], Y=out[3], RX=out[4], RK=out[5], mu=mu, sd=sd, fill=fill, msb=np.array(MSB, np.float32),
                 style_table=np.array(style_table, dtype=object))
    return out + (fill, np.array(MSB, np.float32))


def style_table_full(style8=False, fill=(np.nan, np.nan)):
    """采样用曲风表: 仅训练曲的全部谱, 顺序与 diff_core.build_dataset 的表一致 (测试曲不进)。
    style8=True 时用 build_chunks 估出的 8 维归一化参数 (传入 fill)。"""
    charts = dc.load_charts(chart_csv())
    trc, va, te = split3([c['file'] for c in charts])
    trait = (lambda x, b, t: song_traits8(x, b, t, fill)) if style8 else song_traits
    return [(c['file'], c['diff'], trait(c['x'], c['b'], c['t']).tolist()) for c in charts if c['file'] in trc]


def eval_chunks(model, D, batch=256):
    """块上的 teacher-forced 指标 (传入的权重, 通常用 EMA): CE / token top-1 (全部有效步) / 块内同押的位置 ±1 命中"""
    X, Cd, Vd, Y, RX, RK = (np.asarray(a) for a in D[:6]); N = len(X); model.eval()
    ce = hit = tot = mt = mh = 0.0
    with torch.no_grad():
        for s in range(0, N, batch):
            x0 = torch.from_numpy(X[s:s + batch]).to(DEV); v = torch.from_numpy(Vd[s:s + batch]).to(DEV); y = torch.from_numpy(Y[s:s + batch]).to(DEV)
            lg = model(torch.from_numpy(Cd[s:s + batch]).to(DEV), y, x0 * v, v, torch.from_numpy(RX[s:s + batch]).to(DEV), torch.from_numpy(RK[s:s + batch]).to(DEV))
            vv = (v.reshape(-1) > 0).cpu().numpy(); yn = y.cpu().numpy()
            ce += float((nn.functional.cross_entropy(lg.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none') * torch.from_numpy(vv).to(DEV)).sum().cpu())
            pred = lg.argmax(-1).cpu().numpy(); hit += float(((pred == yn) & vv.reshape(pred.shape)).sum()); tot += float(vv.sum())
            sb = Cd[s:s + batch][:, :L * 8].reshape(-1, L, 8)[:, :, 5] > 0.5
            for bi in range(len(pred)):
                ctx_x, _ = ctx_from_cond(Cd[s + bi])
                for i in range(1, L):
                    if vv.reshape(pred.shape)[bi, i] and sb[bi, i]:
                        mt += 1
                        try: mh += int(abs(resolve(i, int(pred[bi, i]), X[s + bi, :i] * 8.0, ctx_x, RX[s + bi] * 8.0) - X[s + bi, i] * 8.0) <= 1)
                        except Exception: pass
    return dict(ce=ce / max(tot, 1), top1=hit / max(tot, 1), mate=mh / max(mt, 1), n=int(tot), nm=int(mt))


def train_ar_v4(steps=30000, B=64, lr=1e-3, lr_min=1e-4, wd=1e-2, dropout=0.25, mirror=True, hidden=512, seed=0,
                 out=None, eval_every=1000, log_every=250, style8=False, n_layers=2, threads=2, diffs=None, resume=None):
    """v5/v6 训练: 镜像增强 + dropout + AdamW 权重衰减; 每 eval_every 步在验证曲的块上评估 EMA 权重, 只存验证 CE 最低的检查点。
    style8=True (v6): 曲风 8 维 (6 维 + drag 步长中位 + drag 同列率); 检查点记 n_style / fill, 采样曲风表 = 仅训练曲。
    n_layers: ARModel 隐层数 (2 = 旧结构, 记入检查点); threads: torch 线程数。"""
    ck0 = training.read_resume(resume, steps)
    start_step = int(ck0['step']) if ck0 else 0
    config = dict(B=B, dropout=dropout, mirror=mirror, style8=style8, diffs=diffs, lr=lr, lr_min=lr_min,
                  wd=wd, hidden=hidden, n_layers=n_layers, eval_every=eval_every, threads=threads)
    if min(B, log_every, eval_every, threads) <= 0:
        raise ValueError('batch size, threads and logging intervals must be positive')
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    print(f"设备: {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == 'cuda' else ''), flush=True)
    tag = 'v6' if style8 else 'v5'; n_style = 8 if style8 else SB
    if diffs: tag += '_' + ''.join(sorted(diffs))        # 只训指定难度时用独立缓存, 不覆盖全量缓存
    out = str(out or os.path.join(dc.W, 'models', f'ar_{tag}.pt'))
    sfx = '' if (L == 16 and C == 12 and HW == 64 and N_REF == 4) else f'_L{L}_C{C}_H{HW}_R{N_REF}'
    Dtr = build_chunks(('train',), mirror, cache=os.path.join(dc.W, 'tmp', f'ar_chunks_{tag}{sfx}_train{int(mirror)}.npz'), style8=style8, diffs=diffs)
    Dva = build_chunks(('val',), False, cache=os.path.join(dc.W, 'tmp', f'ar_chunks_{tag}{sfx}_val.npz'), style8=style8, diffs=diffs)
    if not len(Dva[0]):
        raise ValueError('no frozen validation charts for selected difficulties')
    table = Dtr[8]  # only training styles in the selected difficulties
    print(f"训练块 {len(Dtr[0])} (镜像={mirror}), 验证块 {len(Dva[0])}, 曲风 {n_style} 维, 采样曲风表 {len(table)} 条; dropout {dropout}, wd {wd}"
          + (f"; drag 缺失填充值 {np.round(Dtr[9], 3).tolist()}" if style8 else ''), flush=True)
    Xt, Ct, Vt, Yt, RXt, RKt = (torch.from_numpy(a).to(DEV) for a in Dtr[:6]); N = len(Xt)
    model = ARModel(hidden, N_REF, dropout, n_style, n_layers).to(DEV); ema = ARModel(hidden, N_REF, dropout, n_style, n_layers).to(DEV); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    best = (float('inf'), 0); t0 = time.time(); run = acc = 0.0; last = (float('nan'), float('nan')); ev = dict(ce=float('nan'), top1=float('nan'), mate=float('nan'))
    config.update(csv=hashlib.sha256(chart_csv().read_bytes()).hexdigest(),
                  split=tuple(sorted(fs) for fs in frozen_split()),
                  layout=(L, C, HW, N_REF))
    if ck0:
        model.load_state_dict(ck0['state'])
        ema.load_state_dict(ck0['ema'])
        if 'training' in ck0:
            sched, best = training.restore_training(ck0['training'], opt, sched, steps, start_step, config)
        else:
            best = (ck0.get('val', {}).get('ce', float('inf')), start_step)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps - start_step, eta_min=lr_min)
    count = 0
    for step in range(start_step + 1, steps + 1):
        idx = torch.from_numpy(np.random.randint(0, N, B)).to(DEV); y = Yt[idx]; valid = (y >= 0).float(); xr = Xt[idx] * valid
        logits = model(Ct[idx], y, xr, valid, RXt[idx], RKt[idx])
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += loss.item(); acc += float(((logits.argmax(-1) == y) & (y >= 0)).sum()) / max(float(valid.sum()), 1)
        count += 1
        if step % log_every == 0 or step == steps or step % eval_every == 0:
            last = (run / count, acc / count); count = 0; print(f"step {step} 训练 CE {last[0]:.3f} top1 {last[1]:.3f}  {(time.time()-t0)/step*1000:.0f} ms/step", flush=True); run = acc = 0.0
        if step % eval_every == 0 or step == steps:
            ev = eval_chunks(ema, Dva)
            print(f"  >> step {step} 验证 (EMA): CE {ev['ce']:.3f}  top1 {ev['top1']:.3f}  同押位置±1 {ev['mate']:.3f}   | 训练 CE {last[0]:.3f} top1 {last[1]:.3f}", flush=True)
            ck = dict(state=model.state_dict(), ema=ema.state_dict(), hidden=hidden, n_ref=N_REF, dropout=dropout, n_style=n_style, n_layers=n_layers, step=step, val=ev,
                      mu=Dtr[6], sd=Dtr[7], fill=Dtr[9], style_table=table, mirror=mirror)
            improved = ev['ce'] < best[0]
            if improved:
                best = (ev['ce'], step)
            ck['training'] = training.optimizer_state(opt, sched, best, config)
            if improved:
                training.atomic_save(ck, out)
            training.atomic_save(ck, out + '.last.pt')
    print(f"最佳验证 CE {best[0]:.3f} @ step {best[1]} → {out}; 末步另存 {out}.last.pt; 用时 {time.time()-t0:.0f}s", flush=True)
    return out if Path(out).is_file() else out + '.last.pt'


# ============ v7: 把两条解码规则训进模型 (unlikelihood 惩罚) ============
# 禁带 1 (同拍不重叠): 与本拍已有 note 相距 < 0.75 格的 token。真谱 70224 对同拍 note 里只有 7 对违反。
# 禁带 2 (近距 Tap/Hold): 本条是 Tap/Hold 时, 与前 230ms 内任一 Tap/Hold 相距 0.15–1.0 格的 token (同拍不算)。
#   真谱相邻 Tap/Hold 不足 0.15s 时落在这一带的只有 1%。
# 训练时硬屏蔽禁带是学不会的: 屏蔽后禁带 token 概率为 0, 交叉熵对它的梯度也是 0, 没有力把它压下去。
# 用 unlikelihood 惩罚 (对禁带内的概率质量加 −log(1 − 质量)), 模型才会自己学会认出上下文并压低这些 token。
def token_positions_batch(X, Cd, RX):
    """批量的「每个 token 解析出的位置」(格)。X [B,L] (/8), Cd [B,COND_DIM], RX [B,L,N_REF] (/8) → [B,L,V]。无效 token = nan"""
    B, _ = X.shape; P = np.full((B, L, V), np.nan, np.float32); x8 = X * 8.0
    ctx_x = Cd[:, L * 8: L * 8 + C * 8].reshape(B, C, 8)[:, :, 0] * 8.0
    P[:, :, CTX0: CTX0 + C] = ctx_x[:, None, :]
    for k in range(1, N_LAG + 1):
        if k < L: P[:, k:, LAG0 + k - 1] = x8[:, :-k]
    for j in range(N_REF):
        base = REF0 + j * N_OFF
        P[:, :, base: base + N_OFF] = (RX[:, :, j] * 8.0)[:, :, None] + (np.arange(N_OFF) - 8) * NEW_W
    P[:, 1:, REL0: REL0 + N_REL] = x8[:, :-1, None] + (np.array([rel_decode(k) for k in range(N_REL)]) * NEW_W)[None, None, :]
    P[:, :, NEW0:] = -8.0 + NEW_W * np.arange(N_NEW)[None, None, :]
    return P


def forbidden_batch(X, Cd, RX, msb, near_ms=230.0):
    """按真实前缀 (teacher forcing) 算每步的禁带。X [B,L] (/8), Cd [B,COND_DIM], RX [B,L,N_REF] (/8), msb [B] (每拍毫秒)。
    返回 F1, F2 [B,L,V] (float32 0/1)。"""
    B, _ = X.shape; ar = np.arange(L); R = Cd[:, :L * 8].reshape(B, L, 8)
    flags = R[:, :, 5] > 0.5; typ = R[:, :, :4].argmax(-1); x8 = X * 8.0
    ctx = Cd[:, L * 8: L * 8 + C * 8].reshape(B, C, 8)
    P = token_positions_batch(X, Cd, RX)
    # ---- 禁带 1: 同拍。g0 = 本步所在同拍组的起点 (块内); 组首若在上一块, 再看上下文末尾的同拍 note ----
    g0 = np.zeros((B, L), int)
    for i in range(1, L): g0[:, i] = np.where(flags[:, i], g0[:, i - 1], i)
    idx = g0[:, :, None] + ar[None, None, :]
    S = np.take_along_axis(np.broadcast_to(x8[:, None, :], (B, L, L)), np.minimum(idx, L - 1), 2); ok = idx < ar[None, :, None]
    cross = (g0 == 0) & flags[:, 0][:, None]
    S = np.concatenate([S, np.broadcast_to(np.stack([ctx[:, C - 1, 0], ctx[:, C - 2, 0]], 1)[:, None, :] * 8.0, (B, L, 2))], 2)
    okx = np.concatenate([ok, np.zeros((B, L, 2), bool)], 2)
    okx[:, :, L] = cross & (ctx[:, C - 1, 7] > 0.5)[:, None]; okx[:, :, L + 1] = cross & (ctx[:, C - 1, 6] > 0.5)[:, None] & (ctx[:, C - 2, 7] > 0.5)[:, None]
    with np.errstate(invalid='ignore'):
        dmin = np.where(okx[:, :, :, None], np.abs(P[:, :, None, :] - S[:, :, :, None]), np.inf).min(2)
    F1 = (dmin < 0.75) & okx.any(2)[:, :, None]
    # ---- 禁带 2: 前 near_ms 内的 Tap/Hold, 0.15–1.0 格 (同拍不算) ----
    K2 = 16; has_bpm = np.isfinite(msb) & (msb > 0) & (msb < 1e6)
    dtp = R[:, :, 4] * 4.0; T = np.cumsum(dtp, 1)                          # 块内各步的时间 (拍), 上一步末条记 0
    tc = np.zeros((B, C), np.float32)
    for j in range(C - 1, 0, -1): tc[:, j - 1] = tc[:, j] - ctx[:, j, 5] * 4.0
    Xc = np.concatenate([ctx[:, :, 0] * 8.0, x8], 1); Tc = np.concatenate([tc, T], 1)
    Yc = np.concatenate([ctx[:, :, 1:5].argmax(-1), typ], 1); Vc = np.concatenate([ctx[:, :, 7] > 0.5, np.ones((B, L), bool)], 1)
    S2 = np.zeros((B, L, K2), np.float32); ok2 = np.zeros((B, L, K2), bool)
    for k in range(K2):
        q = ar - 1 - k; valid = (q >= -C)[None, :]; qc = (q + C).clip(0, C + L - 1)       # 合并序列 [上下文 12 | 本块 16] 里的下标
        S2[:, :, k] = Xc[:, qc]
        dt_ms = (T - Tc[:, qc]) * msb[:, None]
        ok2[:, :, k] = valid & Vc[:, qc] & ((Yc[:, qc] == 0) | (Yc[:, qc] == 2)) & (dt_ms > 1e-6) & (dt_ms < near_ms) & has_bpm[:, None]
    with np.errstate(invalid='ignore'):
        d2 = np.where(ok2[:, :, :, None], np.abs(P[:, :, None, :] - S2[:, :, :, None]), np.inf)
    dmin2 = np.nan_to_num(d2, nan=np.inf, posinf=np.inf).min(2)
    this_th = ((typ == 0) | (typ == 2)) & has_bpm[:, None]
    F2 = (dmin2 >= 0.15) & (dmin2 < 1.0) & ok2.any(2)[:, :, None] & this_th[:, :, None]
    return F1.astype(np.float32), F2.astype(np.float32)


def forbidden_mass(model, D, n=2000, seed=0, near_ms=230.0, batch=128):
    """teacher forcing 下, 模型落在两条禁带里的概率质量 (有禁带的步上的平均)。D 的 cond 宽度须与模型一致 (曲风维数)。"""
    X, Cd, Vd, Y, RX, RK, MSB = (np.asarray(a) for a in (D[0], D[1], D[2], D[3], D[4], D[5], D[10]))
    rs = np.random.RandomState(seed); idx = rs.choice(len(X), min(n, len(X)), replace=False)
    m1 = []; m2 = []; f1n = 0; f2n = 0; tot = 0
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            ii = idx[s:s + batch]
            xb = torch.from_numpy(X[ii]); vb = torch.from_numpy(Vd[ii]); yb = torch.from_numpy(Y[ii])
            lg = model(torch.from_numpy(Cd[ii]), yb, xb * vb, vb, torch.from_numpy(RX[ii]), torch.from_numpy(RK[ii]))
            F1, F2 = forbidden_batch(X[ii], Cd[ii], RX[ii], MSB[ii], near_ms)
            has1 = F1.max(-1) > 0; has2 = F2.max(-1) > 0; vv = (Vd[ii] > 0.5)
            p = torch.softmax(lg, -1).numpy()
            a = (p * F1).sum(-1); b = (p * F2).sum(-1)
            m1 += a[has1 & vv].tolist(); m2 += b[has2 & vv].tolist(); f1n += int((has1 & vv).sum()); f2n += int((has2 & vv).sum()); tot += int(vv.sum())
    m1 = np.array(m1); m2 = np.array(m2)
    return dict(p1=float(m1.mean()) if len(m1) else np.nan, p2=float(m2.mean()) if len(m2) else np.nan,
                big1=float((m1 > 0.5).mean()) if len(m1) else np.nan, big2=float((m2 > 0.5).mean()) if len(m2) else np.nan,
                share1=f1n / max(tot, 1), share2=f2n / max(tot, 1))


def train_ar_v5(steps=30000, B=64, lr=1e-3, lr_min=1e-4, wd=5e-2, dropout=0.4, hidden=384, mirror=True, seed=0,
                 out=None, eval_every=1000, log_every=250, pen_mode='unlik', pen_lambda=5.0, near_ms=230.0, pen_lambda_sb=None, pen_lambda_nt=None,
                 n_layers=2, threads=2, diffs=None):
    """v7: v5b 配方 (镜像增强 + dropout 0.4 + wd 5e-2) + 把两条解码规则训进模型。
    pen_mode = 'unlik' (默认): 对落在禁带里的概率质量 m 加惩罚 −λ·log(1−m) (只在有禁带、且正确答案不在禁带里的步上);
              λ 可分开给: pen_lambda_sb (同拍不重叠) / pen_lambda_nt (近距 Tap/Hold), 不给则都用 pen_lambda;
              'hard': 训练时直接屏蔽禁带 token (对照臂 —— 预期学不进去: 禁带 token 拿不到梯度);
              'none': 不加 (即 v5b 配方)。
    每 eval_every 步在验证块上看: CE / top1 / 两条禁带里的概率质量 (EMA 权重); 存验证 CE 最低的检查点。
    n_layers: ARModel 隐层数 (2 = 旧结构, 记入检查点); threads: torch 线程数。"""
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    lsb = pen_lambda if pen_lambda_sb is None else pen_lambda_sb; lnt = pen_lambda if pen_lambda_nt is None else pen_lambda_nt
    tag = 'v7' if pen_mode == 'unlik' else 'v7_' + pen_mode
    out = out or os.path.join(dc.W, 'models', f'ar_{tag}.pt')
    Dtr = build_chunks(('train',), mirror, cache=os.path.join(dc.W, 'tmp', f'ar_chunks_v7_train{int(mirror)}.npz'))
    Dva = build_chunks(('val',), False, cache=os.path.join(dc.W, 'tmp', 'ar_chunks_v7_val.npz'))
    table = style_table_full(False)
    print(f"[{tag}] 训练块 {len(Dtr[0])} (镜像={mirror}), 验证块 {len(Dva[0])}; 惩罚 {pen_mode}, λ 同拍 {lsb} / 近距 {lnt}, 禁带时间窗 {near_ms:.0f}ms; dropout {dropout}, wd {wd}", flush=True)
    Xn, Cn, RXn, Mn = Dtr[0], Dtr[1], Dtr[4], Dtr[10]
    Xt, Ct, Vt, Yt, RXt, RKt = (torch.from_numpy(np.asarray(a)) for a in Dtr[:6])
    N = len(Xt); model = ARModel(hidden, N_REF, dropout, n_layers=n_layers); ema = ARModel(hidden, N_REF, dropout, n_layers=n_layers); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    best = (float('inf'), 0); t0 = time.time(); run = dict(ce=0.0, acc=0.0, m1=0.0, m2=0.0, k=0); last = (float('nan'), float('nan'))
    for step in range(1, steps + 1):
        idx = np.random.randint(0, N, B); y = Yt[idx]; valid = (y >= 0).float(); xr = Xt[idx] * valid
        logits = model(Ct[idx], y, xr, valid, RXt[idx], RKt[idx])
        F1, F2 = (torch.from_numpy(a) for a in forbidden_batch(Xn[idx], Cn[idx], RXn[idx], Mn[idx], near_ms))
        Fin = (F1 + F2).clamp(max=1.0); gold_in = Fin.gather(2, y.clamp(min=0)[:, :, None])[:, :, 0] > 0
        if pen_mode == 'hard': logits = logits.masked_fill((Fin > 0) & ~gold_in[:, :, None], -1e9)
        ce = (nn.functional.cross_entropy(logits.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none') * valid.reshape(-1)).sum() / valid.sum()
        p = torch.softmax(logits, -1); m1 = (p * F1).sum(-1); m2 = (p * F2).sum(-1)
        has1 = (F1.max(-1).values > 0) & (valid > 0.5) & ~gold_in; has2 = (F2.max(-1).values > 0) & (valid > 0.5) & ~gold_in
        pen = torch.zeros(())
        if pen_mode == 'unlik':
            if has1.any() and lsb > 0: pen = pen - lsb * torch.log1p(-m1[has1].clamp(max=1 - 1e-6)).mean()
            if has2.any() and lnt > 0: pen = pen - lnt * torch.log1p(-m2[has2].clamp(max=1 - 1e-6)).mean()
        loss = ce + pen
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run['ce'] += ce.detach().item(); run['acc'] += ((logits.detach().argmax(-1) == y) & (valid > 0.5)).sum().item() / max(float(valid.sum()), 1)
        run['m1'] += m1[has1].mean().item() if has1.any() else 0.0; run['m2'] += m2[has2].mean().item() if has2.any() else 0.0; run['k'] += 1
        if step % log_every == 0:
            k = run['k']; last = (run['ce'] / k, run['acc'] / k)
            print(f"step {step} 训练 CE {last[0]:.3f} top1 {last[1]:.3f} 禁带质量 同拍 {run['m1']/k:.3f} 近距tap {run['m2']/k:.3f}  {(time.time()-t0)/step*1000:.0f} ms/step", flush=True)
            run = dict(ce=0.0, acc=0.0, m1=0.0, m2=0.0, k=0)
        if step % eval_every == 0 or step == steps:
            ev = eval_chunks(ema, Dva); fm = forbidden_mass(ema, Dva, n=2000, near_ms=near_ms)
            print(f"  >> step {step} 验证 (EMA): CE {ev['ce']:.3f} top1 {ev['top1']:.3f} | 禁带质量 (TF) 同拍 {fm['p1']:.3f} 近距tap {fm['p2']:.3f}"
                  f" | 训练 CE {last[0]:.3f}", flush=True)
            ck = dict(state=model.state_dict(), ema=ema.state_dict(), hidden=hidden, n_ref=N_REF, dropout=dropout, n_style=SB, n_layers=n_layers, step=step, val=ev, fmass=fm,
                      mu=Dtr[6], sd=Dtr[7], fill=Dtr[9], style_table=table, mirror=mirror, pen_mode=pen_mode, pen_lambda=pen_lambda,
                      lambda_sb=lsb, lambda_nt=lnt, near_ms=near_ms)
            if ev['ce'] < best[0]: best = (ev['ce'], step); torch.save(ck, out)
    torch.save(ck, out + '.last.pt')
    print(f"最佳验证 CE {best[0]:.3f} @ step {best[1]} → {out}; 末步另存 {out}.last.pt; 用时 {time.time()-t0:.0f}s", flush=True)
    return out
