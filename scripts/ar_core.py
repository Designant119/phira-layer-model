"""ar_core (v3): 整块自回归离散 token 生成器 + 节奏自指 + 相对移动。

每条 note 的输出是一个 token:
  照抄上文第 j 条 (12) | 照抄本块内第 k 条之前 (k=1..8) | 同节奏先例 j + 偏移 δ (4 × 17, δ = 0.25k, k∈[-8,8])
  | 相对上一条移动 δ (24, δ = 0.25k, k∈±[1,12]) | 新位置: 0.25 格 (64)
「同节奏先例」= 本曲已生成部分里, 局部节奏上下文 (前/本/后类型, 前/后拍距) 相同的最近 4 条 note。
条件: 节奏 16 条 + 上文 12 条 + 前 64 条直方图 + 曲风 6 维 (+ 先例位置)。
训练: teacher forcing, 16 步并行; 生成: 块内逐条采样。曲级划分 seed42 (同 diff_core.build_dataset)。
"""
import os, sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diff_core as dc
from diff_core import L, C, NB, SB, COND_DIM, chunk_cond, rhythm_feats, ctx_feats
from feel_metrics import song_traits, song_traits8

N_LAG, N_REF, N_OFF, N_REL, N_NEW, NEW_W, EMB, STEP_EMB = 8, 4, 17, 24, 64, 0.25, 16, 16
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
    def __init__(self, hidden=512, n_ref=N_REF, dropout=0.0, n_style=SB):
        """dropout: 隐层 dropout 比例 (函数式实现, 不改变权重文件的结构, 旧检查点照常加载)。
        n_style: 曲风向量维数 (旧模型 6, v6 起 8: 多出 drag 步长中位 + drag 同列率), 决定输入宽度"""
        super().__init__(); self.n_ref = n_ref; self.V = V; self.p = float(dropout); self.n_style = n_style
        self.emb = nn.Embedding(V, EMB)
        self.mlp = nn.Sequential(nn.Linear(COND_DIM + (n_style - SB) + L * (EMB + 2) + STEP_EMB + 2 * n_ref, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, V))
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
        h = nn.functional.dropout(nn.functional.silu(self.mlp[0](h)), self.p, self.training)
        h = nn.functional.dropout(nn.functional.silu(self.mlp[2](h)), self.p, self.training)
        return self.mlp[4](h).reshape(B, L, V)


def build_ar_data(n_ref=N_REF):
    """训练块 + token 标签 + 同节奏先例位置。曲风归一化沿用 diff_chunks.npz。只用训练曲。"""
    W = dc.W
    z = np.load(os.path.join(W, 'tmp', 'diff_chunks.npz'), allow_pickle=True); mu, sd, style_table = z['mu'], z['sd'], z['style_table']
    charts = dc.load_charts(os.path.join(W, 'step3_notes_dedup.csv'))
    for c in charts: c['x'], c['b'], c['t'] = dc.order(c['x'], c['b'], c['t'])
    tr, te = dc.split_songs([c['file'] for c in charts])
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
    opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min) if lr_min > 0 else None
    t0 = time.time(); run = acc = 0.0
    for step in range(1, steps + 1):
        idx = torch.from_numpy(np.random.randint(0, N, B)); y = Yt[idx]; valid = (y >= 0).float(); xr = Xt[idx] * valid
        logits = model(Ct[idx], y, xr, valid, RXt[idx], RKt[idx])
        loss = lossf(logits.reshape(-1, V), y.clamp(min=0).reshape(-1))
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
    m = ARModel(ck['hidden'], ck.get('n_ref', N_REF), ck.get('dropout', 0.0), ck.get('n_style', SB)); m.load_state_dict(ck['ema'] if use_ema else ck['state']); m.eval(); return m, ck


def sample_chunk_ar(model, cond, ctx_x, ctx_ok, ref_x, ref_ok, m, rng, temp=1.0):
    """块内逐条采样。ref_x/ref_ok [L,n_ref]: 同节奏先例的位置 (格) 与有效位。返回位置 (格) 与 token"""
    cond_t = torch.from_numpy(cond)[None]; toks = np.full(L, -1, int); xs = np.zeros(L); n_ref = model.n_ref
    with torch.no_grad():
        for i in range(m):
            y = torch.from_numpy(toks)[None]; valid = torch.from_numpy((toks >= 0).astype(np.float32))[None]
            rx = torch.from_numpy(ref_x[:, :n_ref] / 8.0)[None].float(); rk = torch.from_numpy(ref_ok[:, :n_ref].astype(np.float32))[None]
            logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float(), valid, rx, rk)[0, i].numpy() / temp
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
def split3(songs):
    """曲级三分: 测试 = seed42 前 20% (与 diff_core.split_songs 完全一致); 其余里按 seed7 取 15% 作验证, 剩下为训练"""
    songs = sorted(set(songs)); rng = np.random.RandomState(42); rng.shuffle(songs)
    k = max(1, len(songs) // 5); te = set(songs[:k]); rest = songs[k:]
    r2 = np.random.RandomState(7); r2.shuffle(rest); kv = max(1, int(len(rest) * 0.15))
    return set(rest[kv:]), set(rest[:kv]), te


def build_chunks(parts=('train',), mirror=False, cache=None, style8=False):
    """曲级三分后取块。mirror=True 时每张谱加一份左右镜像 (x→-x, 同拍内重新升序, 节奏不变)。
    曲风: style8=False 用 6 维, 归一化沿用 diff_chunks.npz; style8=True 用 8 维 (6 维 + drag 步长中位 + drag 同列率),
    归一化参数与缺失填充值由训练曲估计并随缓存保存。返回 (X, Cd, Vd, Y, RX, RK, mu, sd, style_table, fill)。"""
    W = dc.W
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return tuple(z[q] for q in ['X', 'Cd', 'Vd', 'Y', 'RX', 'RK', 'mu', 'sd']) + (z['style_table'], z['fill'] if 'fill' in z.files else np.array([np.nan, np.nan]))
    z = np.load(os.path.join(W, 'tmp', 'diff_chunks.npz'), allow_pickle=True); mu, sd = z['mu'], z['sd']
    charts = dc.load_charts(os.path.join(W, 'step3_notes_dedup.csv'))
    for c in charts: c['x'], c['b'], c['t'] = dc.order(c['x'], c['b'], c['t'])
    trc, va, te = split3([c['file'] for c in charts]); part = dict(train=trc, val=va, test=te)
    fill = np.array([np.nan, np.nan])
    if style8:   # 8 维曲风的归一化参数只由训练曲估计; 没有连续 drag 的谱, 两维取训练曲中位数
        S8 = np.array([song_traits8(c['x'], c['b'], c['t'], fill) for c in charts if c['file'] in trc])
        fill = np.array([np.nanmedian(S8[:, 6]), np.nanmedian(S8[:, 7])])
        S8 = np.array([song_traits8(c['x'], c['b'], c['t'], fill) for c in charts if c['file'] in trc]); mu, sd = S8.mean(0), S8.std(0) + 1e-6
    trait = (lambda x, b, t: song_traits8(x, b, t, fill)) if style8 else song_traits
    X, Cd, Vd, Y, RX, RK, style_table = [], [], [], [], [], [], []
    for c in charts:
        for p_ in parts:
            if c['file'] not in part[p_]: continue
            style_table.append((c['file'], c['diff'], trait(c['x'], c['b'], c['t']).tolist()))
            variants = [(c['x'], c['b'], c['t'])] + ([dc.order(-c['x'], c['b'], c['t'])] if mirror else [])
            for xv, bv, tv in variants:
                RF = rhythm_feats(bv, tv); CF = ctx_feats(xv, bv, tv); st = (trait(xv, bv, tv) - mu) / sd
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
                    Y.append(encode_chunk(xv[s:s + m], ctx_x, ctx_ok, rx * 8.0, rk > 0.5))
    out = (np.array(X), np.array(Cd), np.array(Vd), np.array(Y), np.array(RX), np.array(RK), mu, sd, style_table)
    if cache:
        np.savez(cache, X=out[0], Cd=out[1], Vd=out[2], Y=out[3], RX=out[4], RK=out[5], mu=mu, sd=sd, fill=fill,
                 style_table=np.array(style_table, dtype=object))
    return out + (fill,)


def style_table_full(style8=False, fill=(np.nan, np.nan)):
    """采样用曲风表: 训练曲 + 验证曲的全部谱, 顺序与 diff_core.build_dataset 的表一致 (测试曲不进)。
    style8=True 时用 build_chunks 估出的 8 维归一化参数 (传入 fill)。"""
    charts = dc.load_charts(os.path.join(dc.W, 'step3_notes_dedup.csv'))
    for c in charts: c['x'], c['b'], c['t'] = dc.order(c['x'], c['b'], c['t'])
    trc, va, te = split3([c['file'] for c in charts])
    trait = (lambda x, b, t: song_traits8(x, b, t, fill)) if style8 else song_traits
    return [(c['file'], c['diff'], trait(c['x'], c['b'], c['t']).tolist()) for c in charts if c['file'] in trc or c['file'] in va]


def eval_chunks(model, D, batch=256):
    """块上的 teacher-forced 指标 (传入的权重, 通常用 EMA): CE / token top-1 (全部有效步) / 块内同押的位置 ±1 命中"""
    X, Cd, Vd, Y, RX, RK = (np.asarray(a) for a in D[:6]); N = len(X); model.eval()
    ce = hit = tot = mt = mh = 0.0
    with torch.no_grad():
        for s in range(0, N, batch):
            x0 = torch.from_numpy(X[s:s + batch]); v = torch.from_numpy(Vd[s:s + batch]); y = torch.from_numpy(Y[s:s + batch])
            lg = model(torch.from_numpy(Cd[s:s + batch]), y, x0 * v, v, torch.from_numpy(RX[s:s + batch]), torch.from_numpy(RK[s:s + batch]))
            vv = (v.reshape(-1) > 0).numpy(); yn = y.numpy()
            ce += float((nn.functional.cross_entropy(lg.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none') * torch.from_numpy(vv)).sum())
            pred = lg.argmax(-1).numpy(); hit += float(((pred == yn) & vv.reshape(pred.shape)).sum()); tot += float(vv.sum())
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
                 out=None, eval_every=1000, log_every=250, style8=False):
    """v5/v6 训练: 镜像增强 + dropout + AdamW 权重衰减; 每 eval_every 步在验证曲的块上评估 EMA 权重, 只存验证 CE 最低的检查点。
    style8=True (v6): 曲风 8 维 (6 维 + drag 步长中位 + drag 同列率); 检查点记 n_style / fill, 采样曲风表 = 训练曲 + 验证曲。"""
    torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)
    tag = 'v6' if style8 else 'v5'; n_style = 8 if style8 else SB
    out = out or os.path.join(dc.W, 'models', f'ar_{tag}.pt')
    Dtr = build_chunks(('train',), mirror, cache=os.path.join(dc.W, 'tmp', f'ar_chunks_{tag}_train{int(mirror)}.npz'), style8=style8)
    Dva = build_chunks(('val',), False, cache=os.path.join(dc.W, 'tmp', f'ar_chunks_{tag}_val.npz'), style8=style8)
    table = style_table_full(style8, Dtr[9])     # 采样用曲风表: 训练曲 + 验证曲, 顺序同 v3 的表 (测试曲不进)
    print(f"训练块 {len(Dtr[0])} (镜像={mirror}), 验证块 {len(Dva[0])}, 曲风 {n_style} 维, 采样曲风表 {len(table)} 条; dropout {dropout}, wd {wd}"
          + (f"; drag 缺失填充值 {np.round(Dtr[9], 3).tolist()}" if style8 else ''), flush=True)
    Xt, Ct, Vt, Yt, RXt, RKt = (torch.from_numpy(a) for a in Dtr[:6]); N = len(Xt)
    model = ARModel(hidden, N_REF, dropout, n_style); ema = ARModel(hidden, N_REF, dropout, n_style); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd); lossf = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    best = (float('inf'), 0); t0 = time.time(); run = acc = 0.0; last = (float('nan'), float('nan')); ev = dict(ce=float('nan'), top1=float('nan'), mate=float('nan'))
    for step in range(1, steps + 1):
        idx = torch.from_numpy(np.random.randint(0, N, B)); y = Yt[idx]; valid = (y >= 0).float(); xr = Xt[idx] * valid
        logits = model(Ct[idx], y, xr, valid, RXt[idx], RKt[idx])
        loss = lossf(logits.reshape(-1, V), y.clamp(min=0).reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += loss.item(); acc += float(((logits.argmax(-1) == y) & (y >= 0)).sum()) / max(float(valid.sum()), 1)
        if step % log_every == 0:
            last = (run / log_every, acc / log_every); print(f"step {step} 训练 CE {last[0]:.3f} top1 {last[1]:.3f}  {(time.time()-t0)/step*1000:.0f} ms/step", flush=True); run = acc = 0.0
        if step % eval_every == 0 or step == steps:
            ev = eval_chunks(ema, Dva)
            print(f"  >> step {step} 验证 (EMA): CE {ev['ce']:.3f}  top1 {ev['top1']:.3f}  同押位置±1 {ev['mate']:.3f}   | 训练 CE {last[0]:.3f} top1 {last[1]:.3f}", flush=True)
            ck = dict(state=model.state_dict(), ema=ema.state_dict(), hidden=hidden, n_ref=N_REF, dropout=dropout, n_style=n_style, step=step, val=ev,
                      mu=Dtr[6], sd=Dtr[7], fill=Dtr[9], style_table=table, mirror=mirror)
            if ev['ce'] < best[0]: best = (ev['ce'], step); torch.save(ck, out)
    torch.save(ck, out + '.last.pt')
    print(f"最佳验证 CE {best[0]:.3f} @ step {best[1]} → {out}; 末步另存 {out}.last.pt; 用时 {time.time()-t0:.0f}s", flush=True)
    return out
