#!/usr/bin/env python3
"""ar_attn: 全曲因果注意力 (causal Transformer) 版 x 位置模型 (2026-12-23)。

和 v5 系 (ar_core.ARModel: 16 音一块, MLP + 前缀拼接) 的区别:
  - 输入是整首歌: 位置 i 的表示经因果自注意力看 0..i 的全部历史 (不是只看前 12 条 + 直方图);
  - 仍是同一个 176 词的位置写法 (token) 词表: 标签用 ar_core.encode_chunk 按 16 音一块编码 (与 v5 完全同口径);
  - 采样时的掩码/规则 (ctx/lag/ref 合法位, 边界 ±7.9, 同拍最小间距 sb_min, 校准表) 与 sample_chart_cal 一致。

每个位置 i 的输入特征 (F_DIM=192, 另加 16 维“上一条 token 嵌入”):
  rhythm window : 未来 L=16 个音的节奏特征 RF[i:i+L] (8 维/音)       = 128
  style         : 6 维曲风 z 分数 (同 v5 的 mu/sd 归一化)              = 6
  hist          : 32 桶 (0.5 格一桶) 前 i 条位置直方图 (全曲累计)      = 32
  refs          : 同节奏先例 4 条 位置/8 + 有效位                      = 8
  prev_x/8, prev_valid                                                 = 2
  step_in_chunk : (i % L) one-hot                                      = 16
  prev token emb: 上一条 token 的嵌入 (176×16; 第 0 条为 0)            = 16
→ Linear(208→d) + 正弦绝对位置编码 → N 层 因果 Transformer (attn + FFN, pre-LN) → LayerNorm → Linear(d→176)

用法:
  python3 scripts/ar_attn.py smoke                       # CPU 小尺寸冒烟 (训练 + 采样)
  python3 scripts/ar_attn.py train --d 256 --heads 4 --layers 4 --dropout 0.2 --steps 30000 --out ar_attn_d256.pt
  python3 scripts/ar_attn.py sample --ckpt models/ar_attn_d256.pt --song DerSchneid --out tmp/attn_ds.csv
"""
import os, sys, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac, ar_core_cal as acc, diff_core as dc
from feel_metrics import song_traits

DEV = ac.DEV
V = ac.V
EMB = ac.EMB
F_DIM = ac.L * 8 + 6 + ac.NB + 2 * ac.N_REF + 2 + ac.L      # 192 (L=16)


# ------------------------------------------------------------------ 数据
def song_features(c, mu, sd):
    """一首谱 → 逐位置特征 feats [n,F_DIM] + token 标签 y [n] (None 位置 = -1)。"""
    x = np.asarray(c['x'], np.float64); b = np.asarray(c['b'], np.float64); t = np.asarray(c['t'], np.int64)
    n = len(x); L = ac.L; C = ac.C; NB = ac.NB; N_REF = ac.N_REF
    RF = dc.rhythm_feats(b, t).astype(np.float32)
    RW = np.zeros((n, L, 8), np.float32)
    for i in range(n):
        e = min(n, i + L); RW[i, :e - i] = RF[i:e]
    RW = RW.reshape(n, L * 8)
    z = ((song_traits(x, b, t) - mu) / sd).astype(np.float32)
    Z = np.tile(z[None], (n, 1))
    binit = np.clip(((x + 8.0) // 0.5).astype(int), 0, NB - 1)
    oh = np.zeros((n, NB), np.float32); oh[np.arange(n), binit] = 1.0
    cs = np.cumsum(oh, 0)
    H = np.zeros((n, NB), np.float32)
    if n > 1: H[1:] = cs[:-1] / np.arange(1, n, dtype=np.float32)[:, None]
    refs = ac.rhythm_refs(b, t, N_REF)
    rk = (refs >= 0).astype(np.float32)
    rx = np.zeros((n, N_REF), np.float32)
    ok = refs >= 0
    rx[ok] = (x[refs[ok]] / 8.0).astype(np.float32)
    px = np.zeros((n, 1), np.float32); px[1:, 0] = (x[:-1] / 8.0).astype(np.float32)
    pv = np.zeros((n, 1), np.float32); pv[1:, 0] = 1.0
    SO = np.eye(L, dtype=np.float32)[np.arange(n) % L]
    feats = np.concatenate([RW, Z, H, rx, rk, px, pv, SO], 1).astype(np.float32)
    assert feats.shape[1] == F_DIM, feats.shape
    # 标签: 与 v5 同口径, 16 音一块 encode_chunk (ctx = 前 C 条, refs = 全曲同节奏先例)
    y = np.full(n, -1, np.int64)
    for s in range(0, n, L):
        m = min(L, n - s)
        ctx_x = np.zeros(C); ctx_ok = np.zeros(C, bool)
        for j in range(C):
            k = s - C + j
            if k >= 0: ctx_x[j] = x[k]; ctx_ok[j] = True
        rx_ = np.zeros((m, N_REF)); rk_ = np.zeros((m, N_REF), bool)
        for i in range(m):
            for j in range(N_REF):
                k = refs[s + i, j]
                if k >= 0: rx_[i, j] = x[k]; rk_[i, j] = True
        y[s:s + m] = ac.encode_chunk(x[s:s + m], ctx_x, ctx_ok, rx_, rk_)[:m]   # encode_chunk 固定返回长 L 的数组
    return dict(feats=feats, y=y)


# ------------------------------------------------------------------ 模型
class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads; self.dh = d // heads
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 4 * d); self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None, past=None, use_cache=False):
        B, T, D = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh)
        q = qkv[:, :, 0].transpose(1, 2); k = qkv[:, :, 1].transpose(1, 2); v = qkv[:, :, 2].transpose(1, 2)
        if past is not None:
            k = torch.cat([past[0], k], 2); v = torch.cat([past[1], v], 2)   # [B,h,T,dh] 的时间轴是 dim 2
        npair = (k, v) if use_cache else None
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        if mask is not None: att = att + mask
        att = self.drop(torch.softmax(att, -1))
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x))))))
        return x, npair


class AttnChartModel(nn.Module):
    def __init__(self, feat_dim=F_DIM, d=256, heads=4, layers=4, dropout=0.2, max_len=8192):
        super().__init__()
        self.feat_dim = feat_dim; self.d = d; self.heads = heads; self.layers = layers; self.dropout = dropout
        self.tok = nn.Embedding(V, EMB)
        self.inp = nn.Linear(feat_dim + EMB, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, V); self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d); pos = torch.arange(max_len)[:, None].float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)
        self.grad_ckpt = False     # True 时每个 Block 用梯度检查点 (用算力换内存; 4GB 的 CPU 机必需)

    def _inp(self, feats, ptok):
        e = self.tok(ptok.clamp(min=0)) * (ptok >= 0).unsqueeze(-1).float()
        return self.inp(torch.cat([feats, e], -1))

    def forward(self, feats, ptok):
        B, T, _ = feats.shape
        x = self._inp(feats, ptok) + self.pe[:T][None]
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = checkpoint(lambda xx, b=blk: b(xx, mask)[0], x, use_reentrant=False)
            else:
                x, _ = blk(x, mask)
        return self.head(self.ln(self.drop(x)))

    def forward_step(self, feats, ptok, past=None):
        """feats [B,1,F], ptok [B,1] → logits [B,1,V], 新 past"""
        pos = past[0][0].shape[2] if past is not None else 0
        x = self._inp(feats, ptok) + self.pe[pos:pos + 1][None]
        new = []
        for k, blk in enumerate(self.blocks):
            x, nk = blk(x, None, past=past[k] if past is not None else None, use_cache=True); new.append(nk)
        return self.head(self.ln(self.drop(x))), tuple(new)


def save_attn(path, model, ema, step, val, mu, sd, style_table=None):
    torch.save(dict(kind='attn', state=model.state_dict(), ema=ema.state_dict(), d=model.d, heads=model.heads,
                    layers=model.layers, dropout=model.dropout, feat_dim=model.feat_dim, step=step, val=val,
                    mu=np.asarray(mu), sd=np.asarray(sd),
                    style_table=style_table if style_table is not None else []), path)


def load_attn(path, dev=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = AttnChartModel(ck['feat_dim'], ck['d'], ck['heads'], ck['layers'], ck.get('dropout', 0.0), max_len=8192)
    m.load_state_dict(ck['ema'] if 'ema' in ck else ck['state']); m.eval(); m.to(dev or DEV); return m, ck


# ------------------------------------------------------------------ 训练
def _pad_batch(songs):
    B = len(songs); nmax = max(len(s['y']) for s in songs); Fd = songs[0]['feats'].shape[1]
    feats = np.zeros((B, nmax, Fd), np.float32); pt = np.full((B, nmax), -1, np.int64)
    y = np.full((B, nmax), -1, np.int64); msk = np.zeros((B, nmax), bool)
    for k, s in enumerate(songs):
        n = len(s['y']); feats[k, :n] = s['feats']; y[k, :n] = s['y']; pt[k, 1:n] = s['y'][:-1]; msk[k, :n] = True
    return feats, pt, y, msk


def _eval_attn(model, songs, batch=2):
    model.eval(); ce = tot = hit = 0.0
    with torch.no_grad():
        for s in range(0, len(songs), batch):
            f, pt, y, msk = _pad_batch(songs[s:s + batch])
            f = torch.from_numpy(f).to(DEV); pt = torch.from_numpy(pt).to(DEV); y = torch.from_numpy(y).to(DEV); msk = torch.from_numpy(msk).to(DEV)
            lg = model(f, pt)
            ce += float((F.cross_entropy(lg.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none').reshape_as(y) * msk).sum().cpu())
            hit += float(((lg.argmax(-1) == y) & msk).sum().cpu()); tot += float(msk.sum().cpu())
    model.train(); return dict(ce=ce / max(tot, 1), top1=hit / max(tot, 1), n=int(tot))


def train_attn(steps=30000, B=2, lr=1e-3, lr_min=1e-4, wd=1e-2, dropout=0.2, d=256, heads=4, layers=4,
               seed=0, out=None, eval_every=500, log_every=25, threads=2, max_song=None, save_last=True, resume=None, grad_ckpt=False, mirror=False):
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    out = out or os.path.join(dc.W, 'models', 'ar_attn.pt')
    z = np.load(os.path.join(dc.W, 'tmp', 'diff_chunks.npz'), allow_pickle=True); mu, sd = z['mu'], z['sd']
    charts = dc.load_charts(os.path.join(dc.W, 'step3_notes_dedup.csv'))
    for c in charts: c['x'], c['b'], c['t'] = dc.order(c['x'], c['b'], c['t'])
    trc, va, te = ac.split3([c['file'] for c in charts])
    t0 = time.time()
    tr = [dict(file=c['file'], diff=c['diff'], **song_features(c, mu, sd)) for c in charts if c['file'] in trc]
    if mirror:      # 左右镜像增强: x→-x, 同拍内重排; 曲风不变, 特征/标签重算 (v5d 靠的就是它)
        trm = []
        for c in charts:
            if c['file'] in trc:
                cm = dict(x=-np.asarray(c['x'], float), b=c['b'], t=c['t'])
                trm.append(dict(file=c['file'] + '#M', diff=c['diff'], **song_features(cm, mu, sd)))
        tr = tr + trm
    va = [dict(file=c['file'], diff=c['diff'], **song_features(c, mu, sd)) for c in charts if c['file'] in va]
    if max_song: tr = sorted(tr, key=lambda s: len(s['y']))[:max_song]; va = sorted(va, key=lambda s: len(s['y']))[:2]
    print(f'设备: {DEV}; 训练曲 {len(tr)} (总音 {sum(len(s["y"]) for s in tr)}), 验证曲 {len(va)}; 特征 {F_DIM} 维; 建特征 {time.time()-t0:.0f}s', flush=True)
    model = AttnChartModel(F_DIM, d, heads, layers, dropout).to(DEV)
    ema = AttnChartModel(F_DIM, d, heads, layers, dropout).to(DEV); ema.load_state_dict(model.state_dict())
    if grad_ckpt: model.grad_ckpt = True; print('梯度检查点: 开', flush=True)
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    best = (float('inf'), 0); run = acc = 0.0; tt = time.time()
    print(f'参数 {sum(p.numel() for p in model.parameters()):,}', flush=True)
    start_step = 0
    if resume and os.path.exists(resume):
        ck0 = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck0['state']); ema.load_state_dict(ck0['ema']); start_step = int(ck0.get('step', 0)); best = (float('inf'), start_step)
        for _ in range(start_step): sched.step()
        print(f'续跑: 从 {resume} 载入 step {start_step} 继续到 {steps}', flush=True)
    for step in range(start_step + 1, steps + 1):
        ss = [tr[int(np.random.randint(len(tr)))] for _ in range(B)]
        f, pt, y, msk = _pad_batch(ss)
        f = torch.from_numpy(f).to(DEV); pt = torch.from_numpy(pt).to(DEV); y = torch.from_numpy(y).to(DEV); msk = torch.from_numpy(msk).to(DEV)
        lg = model(f, pt)
        loss = (F.cross_entropy(lg.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none').reshape_as(y) * msk).sum() / msk.sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += float(loss.detach()); acc += float(((lg.argmax(-1) == y) & msk).sum().cpu()) / max(float(msk.sum().cpu()), 1)
        if step % log_every == 0:
            print(f'step {step} 训练 CE {run/log_every:.3f} top1 {acc/log_every:.3f} {(time.time()-tt)/step*1000:.0f} ms/step', flush=True); run = acc = 0.0
        if step % eval_every == 0 or step == steps:
            ev = _eval_attn(ema, va)
            print(f'  >> step {step} 验证 (EMA): CE {ev["ce"]:.3f} top1 {ev["top1"]:.3f}', flush=True)
            if ev['ce'] < best[0]:
                best = (ev['ce'], step); save_attn(out, model, ema, step, ev, mu, sd)
                print(f'     saved {out} (best CE {best[0]:.3f})', flush=True)
    if save_last:
        save_attn(out + '.last.pt', model, ema, steps, ev, mu, sd)
    print(f'最佳验证 CE {best[0]:.3f} @ {best[1]} → {out}; 用时 {time.time()-t0:.0f}s', flush=True)
    return out


# ------------------------------------------------------------------ 采样
def _resolve(i, tok, out, ctx_x, ref_x):
    if tok < ac.CTX0 + ac.C: return float(ctx_x[tok])
    if tok < ac.REF0: return float(out[i - (tok - ac.LAG0 + 1)])
    if tok < ac.REL0:
        j, k = divmod(tok - ac.REF0, ac.N_OFF); return float(ref_x[j] + (k - 8) * ac.NEW_W)
    if tok < ac.NEW0: return float(out[i - 1] + ac.rel_decode(tok - ac.REL0) * ac.NEW_W)
    return float(ac.new_x(tok - ac.NEW0))


def sample_chart_attn(model, ck, b, t, style, seed, calib=None, temp=1.0, sb_min=3.0, same_beat_mask=True):
    """全曲逐音采样。b/t: 节奏骨架; style: 原始 6 维曲风; calib: acc.Calib 或 None。返回位置 x [n]。"""
    b = np.asarray(b, float); t = np.asarray(t, int); n = len(b)
    mu = np.asarray(ck['mu'], float); sd = np.asarray(ck['sd'], float)
    z = ((np.asarray(style, float) - mu) / sd).astype(np.float32)
    L = ac.L; C = ac.C; NB = ac.NB; N_REF = ac.N_REF
    RF = dc.rhythm_feats(b, t).astype(np.float32)
    refs = ac.rhythm_refs(b, t, N_REF)
    RW = np.zeros((n, L, 8), np.float32)
    for i in range(n):
        e = min(n, i + L); RW[i, :e - i] = RF[i:e]
    RW = RW.reshape(n, L * 8)
    stepoh = np.eye(L, dtype=np.float32)
    drag_bit = bool(calib is not None and calib.drag_bit)
    bk = acc.style_bucket(z, drag_bit)
    ls = acc.LocalState(calib.cw) if calib is not None else None
    rng = np.random.RandomState(seed); torch.manual_seed(int(rng.randint(1 << 30)))
    out = np.zeros(n); toks = np.full(n, -1, int); hcount = np.zeros(NB, np.float32); past = None
    for i in range(n):
        ii = i % L
        ref_x = np.zeros(N_REF, np.float32); ref_ok = np.zeros(N_REF, bool)
        for j in range(N_REF):
            k = refs[i, j]
            if k >= 0: ref_x[j] = out[k]; ref_ok[j] = True
        hist = hcount / i if i > 0 else np.zeros(NB, np.float32)
        px = out[i - 1] / 8.0 if i > 0 else 0.0
        pv = 1.0 if i > 0 else 0.0
        f = np.concatenate([RW[i], z, hist, ref_x / 8.0, ref_ok.astype(np.float32), [px, pv], stepoh[ii]]).astype(np.float32)
        feat_t = torch.from_numpy(f)[None, None].to(DEV)
        pt = int(toks[i - 1]) if i > 0 else -1
        with torch.no_grad():
            logits_t, past = model.forward_step(feat_t, torch.tensor([[pt]], dtype=torch.long, device=DEV), past)
        logits = logits_t[0, 0].detach().cpu().numpy() / temp
        ctx_x = np.zeros(C); ctx_ok = np.zeros(C, bool)
        for j in range(C):
            k = i - C + j
            if k >= 0: ctx_x[j] = out[k]; ctx_ok[j] = True
        logits[ac.CTX0:ac.CTX0 + C][~ctx_ok] = -1e9
        if ii < ac.N_LAG: logits[ac.LAG0 + ii: ac.LAG0 + ac.N_LAG] = -1e9
        logits[ac.REF0: ac.REF0 + N_REF * ac.N_OFF][np.repeat(~ref_ok, ac.N_OFF)] = -1e9
        p = np.exp(logits - logits.max())
        lag_pos = np.array([out[i - k] if i - k >= 0 else 0.0 for k in range(1, ac.N_LAG + 1)])
        refpos = np.concatenate([ref_x[j] + (np.arange(ac.N_OFF) - 8) * ac.NEW_W for j in range(N_REF)])
        relpos = (out[i - 1] if i > 0 else 0.0) + np.array([ac.rel_decode(k) for k in range(ac.N_REL)]) * ac.NEW_W
        xt = np.concatenate([ctx_x, lag_pos, refpos, relpos, ac.new_x(np.arange(ac.N_NEW))])
        if i >= 1 or ctx_ok[-1]:
            p[np.abs(xt) > 7.9] = 0.0
            if calib is not None:
                prev = out[i - 1] if i >= 1 else ctx_x[-1]
                p = p * calib.mult(ls.index(), bk, acc.DRAG1 if (i >= 1 and t[i] == 1 and t[i - 1] == 1) else acc.DRAG0, acc.bin_of(np.abs(xt - prev)))
            if same_beat_mask and i >= 1 and abs(b[i] - b[i - 1]) <= 1e-9:
                j = i - 1; same = []
                while j >= 0 and abs(b[j] - b[i]) <= 1e-9: same.append(out[j]); j -= 1
                if same: p[np.abs(xt[None, :] - np.asarray(same)[:, None]).min(0) < sb_min] = 0.0
        p /= p.sum(); tok = int(rng.choice(V, p=p))
        toks[i] = tok; out[i] = _resolve(i, tok, out, ctx_x, ref_x)
        if ls is not None and i >= 1: ls.push(out[i - 1], out[i], bool(abs(b[i] - b[i - 1]) <= 1e-9))
        hcount[int(np.clip((out[i] + 8.0) // 0.5, 0, NB - 1))] += 1.0
    return out


# ------------------------------------------------------------------ CLI
def _cmd_smoke(args):
    """小尺寸冒烟: 3 首最短的歌, d=64, 1 层, 5 步 → 采样一遍"""
    out = os.path.join(dc.W, 'tmp', 'attn_smoke.pt')
    train_attn(steps=5, B=2, d=64, heads=2, layers=1, dropout=0.1, eval_every=5, log_every=1, max_song=6, out=out, threads=2)
    m, ck = load_attn(out)
    charts = dc.load_charts(os.path.join(dc.W, 'step3_notes_dedup.csv'))
    c = [c for c in charts if c['file'].startswith('DerSchneid') and c['diff'] == 'IN'][0]
    st = ck['style_table'][0][2] if len(ck.get('style_table', [])) else np.zeros(6)
    x = sample_chart_attn(m, ck, c['b'], c['t'], st, 1, calib=None)
    print('smoke sample ok:', len(x), np.round(x[:6], 2), flush=True)


def _cmd_train(args):
    train_attn(steps=args.steps, B=args.batch, lr=args.lr, lr_min=args.lr_min, wd=args.wd, dropout=args.dropout,
               d=args.d, heads=args.heads, layers=args.layers, seed=args.seed, out=args.out,
               eval_every=args.eval_every, log_every=args.log_every, threads=args.threads, resume=args.resume, grad_ckpt=args.grad_ckpt, mirror=args.mirror)


def _cmd_sample(args):
    m, ck = load_attn(args.ckpt)
    charts = dc.load_charts(os.path.join(dc.W, 'step3_notes_dedup.csv'))
    c = [c for c in charts if c['file'].startswith(args.song) and c['diff'] == (args.diff or 'IN')][0]
    charts_all = charts
    st = ck['style_table'][0][2] if len(ck.get('style_table', [])) else np.zeros(6)
    if args.style_from_song:
        st = song_traits(c['x'], c['b'], c['t']).tolist()
    calib = acc.load_calib(args.calib) if args.calib else None
    x = sample_chart_attn(m, ck, c['b'], c['t'], st, args.seed, calib=calib, sb_min=args.sb_min)
    import pandas as pd
    d = pd.DataFrame(dict(beat=c['b'], type=[['Tap', 'Drag', 'Hold', 'Flick'][int(k)] for k in c['t']], x=x))
    d['tail_beat'] = np.where(c['t'] == 2, c['b'] + 0.35, np.nan)
    d[['beat', 'type', 'x', 'tail_beat']].to_csv(args.out, index=False)
    print('wrote', args.out, len(x), 'notes', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd')
    ap.add_argument('--threads', type=int, default=2)
    s1 = sub.add_parser('smoke'); s1.set_defaults(fn=_cmd_smoke)
    s2 = sub.add_parser('train')
    s2.add_argument('--steps', type=int, default=30000); s2.add_argument('--batch', type=int, default=2)
    s2.add_argument('--lr', type=float, default=1e-3); s2.add_argument('--lr_min', type=float, default=1e-4)
    s2.add_argument('--wd', type=float, default=1e-2); s2.add_argument('--dropout', type=float, default=0.2)
    s2.add_argument('--d', type=int, default=256); s2.add_argument('--heads', type=int, default=4); s2.add_argument('--layers', type=int, default=4)
    s2.add_argument('--seed', type=int, default=0); s2.add_argument('--out', default=os.path.join(dc.W, 'models', 'ar_attn.pt'))
    s2.add_argument('--eval_every', type=int, default=500); s2.add_argument('--log_every', type=int, default=25)
    s2.add_argument('--threads', type=int, default=2); s2.add_argument('--resume', default=None); s2.add_argument('--grad_ckpt', action='store_true'); s2.add_argument('--mirror', action='store_true')
    s2.set_defaults(fn=_cmd_train)
    s3 = sub.add_parser('sample')
    s3.add_argument('--ckpt', default=os.path.join(dc.W, 'models', 'ar_attn.pt')); s3.add_argument('--song', default='DerSchneid')
    s3.add_argument('--diff', default=None); s3.add_argument('--seed', type=int, default=9100)
    s3.add_argument('--calib', default=None); s3.add_argument('--sb_min', type=float, default=3.0)
    s3.add_argument('--style_from_song', action='store_true'); s3.add_argument('--out', default=os.path.join(dc.W, 'tmp', 'attn_ds.csv'))
    s3.set_defaults(fn=_cmd_sample)
    a = ap.parse_args()
    if not getattr(a, 'fn', None): ap.print_help(); sys.exit(0)
    a.fn(a)