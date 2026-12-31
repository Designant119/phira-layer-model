#!/usr/bin/env python3
"""ar_attn: 全曲因果注意力 (causal Transformer) 版 x 位置模型 (2026-12-23)。

和 v5 系 (ar_core.ARModel: 16 音一块, MLP + 前缀拼接) 的区别:
  - 输入是整首歌: 位置 i 的表示经因果自注意力看 0..i 的全部历史 (不是只看前 12 条 + 直方图);
  - 仍是同一个 176 词的位置写法 (token) 词表: 标签用 ar_core.encode_chunk 按 16 音一块编码 (与 v5 完全同口径);
  - 采样时的掩码/规则 (ctx/lag/ref 合法位, 边界 ±7.9, 同拍最小间距 sb_min, 校准表) 与 sample_chart_cal 一致。

每个位置 i 的 v4 输入特征 (F_DIM=85, 另加 16 维“上一条 token 嵌入” + 64 维全曲 type 上下文; v3 旧权重仍按 feat_ver=3 兼容):
  全曲type : 模型内双向 Transformer 编码完整 type 骨架 (每个音看全曲前后 type) = 64
  同拍关系: log1p(同拍总数-1), log1p(同拍内前面几个音), 不封顶            = 2
  连串长度: log1p(当前音起同 type 连续音数), 不封顶                        = 1
  乐段sec  : 过去 8/32 音统计 + type 占比/同类型同列率                   = 24
  hist     : 32 桶 (0.5 格一桶) 前 i 条位置直方图                       = 32
  refs     : 同节奏先例 4 条 位置/8 + 有效位                            = 8
  prev_x/8, prev_valid                                                   = 2
  step_in_chunk: (i % 16) one-hot                                        = 16
→ 再拼接 16 维上一条 token 嵌入, 加当前 type 嵌入; Linear(165→d) → N 层因果 Transformer → 分 type 输出头 (176 词)
v4 已不喂拍距、小节相位、固定 8 音未来窗和全曲真值曲风统计; 未来 type 由双向 type 编码器看全曲 (无定长截断),
位置注意力仍严格因果, 只看已生成前文, 当前/未来位置绝不进输入.
短歌演练样本 (`_build_short_pool`) 只从训练曲抽: 前后空 >=2 拍的孤立单音, 以及同拍 Tap+Drag 双音; 特征仍只用因果历史和给定 type,
目标 x 只作标签, 不参与输入统计.

用法:
  python3 scripts/ar_attn.py smoke                       # CPU 小尺寸冒烟 (训练 + 采样)
  python3 scripts/ar_attn.py train --steps 30000 --out models/ar_attn_v4.pt   # 默认 d256/4头/4层 + 64维双向 Transformer type 编码器 (按数据量配容量)
  python3 scripts/ar_attn.py sample --ckpt models/ar_attn_v4.pt --song DerSchneid --out tmp/attn_ds.csv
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
DATA_CSV = os.environ.get('AR_CHART_CSV', 'official_notes.csv')
V = ac.V
EMB = ac.EMB
BASE_F_DIM = ac.L * 8 + 6 + ac.NB + 2 * ac.N_REF + 2 + ac.L  # 192 (旧模型)
SEC_DIM = 24                                                    # 局部乐段上下文 (只看已生成/真谱过去)
FEAT_VER = 4                                                    # v4: 节奏只当小提示, 强化位置历史/type/连续走向
FEAT_V3 = 3
F_DIM_V3 = BASE_F_DIM + SEC_DIM                                 # 216 (v3 权重兼容)
# v4 特征块: 不喂拍距/小节相位/全曲真值曲风; 完整 type 骨架交给模型内双向 Transformer,
# 不再放“最近 8 步走位/过去 8 音 type”这种定长局部补丁; 完整过去位置由因果注意力和全曲直方图承载.
TYPE_CTX_DIM = 64                                               # 全曲 type 编码器输出维度 (双向 Transformer / GRU)
SAME_DIM = 2                                                    # 同拍关系: log1p(同拍总数-1), log1p(同拍内前面几个音)
RUN_DIM = 1                                                     # log1p(当前音起同 type 连续音数), 不封顶
F_DIM = SAME_DIM + RUN_DIM + SEC_DIM + ac.NB + 2 * ac.N_REF + 2 + ac.L  # 85 (v4; 另由模型内 type 编码器加 TYPE_CTX_DIM 维全曲 type 上下文)
HOLD_CLEAR = 2.5                                                # 长条身体禁落半宽(格): 按实际渲染宽度, 长条半宽~1.1 + note半宽~1.1 + 余量0.3 = 2.5
PAIR_STACK = 0.5                                                # 同拍 Tap+Drag 叠放对的允许偏离(格): 官方 498 对同 x, 74 对在 0~0.5 格内


# ------------------------------------------------------------------ 局部乐段上下文
def _sec_vec_from_hist(xh, th, q=0.02):
    """过去至多 32 条 note 的局部状态 → 24 维 (不含任何硬规则, 纯给模型看的上下文):
       W=8  : 均值x/8, 均|x|/8, std/8, 同列率, 步长中位/8                          = 5
       W=32 : 均值x/8, 均|x|/8, std/8, 同列率, 步长中位/8, 换向率, 平均步/8        = 7
       过去32条的类型占比 (Tap/Drag/Hold/Flick)                                    = 4
       过去32条“同类型内部同列率” (4) + 是否有足够样本 (4)                        = 8
    """
    xh = np.asarray(xh, float); th = np.asarray(th, int); f = np.zeros(SEC_DIM, np.float32)
    m = len(xh)
    if m < 2: return f
    for base, W in ((0, 8), (5, 32)):
        seg = xh[-W:]
        if len(seg) < 2: continue
        dx = np.diff(seg); adx = np.abs(dx)
        f[base] = seg.mean() / 8.0
        f[base + 1] = np.abs(seg).mean() / 8.0
        f[base + 2] = seg.std() / 8.0
        f[base + 3] = float((adx < q).mean())
        f[base + 4] = float(np.median(adx)) / 8.0
        if W == 32:
            f[base + 5] = float((dx[:-1] * dx[1:] < 0).mean()) if len(dx) > 1 else 0.0
            f[base + 6] = float(dx.mean()) / 8.0
    t32 = th[-32:]
    for k in range(4): f[12 + k] = float((t32 == k).mean())
    if len(t32) > 1:
        dx32 = np.diff(xh[-32:]); pair_t = t32[1:]
        for k in range(4):
            mk = pair_t == k; cnt = int(mk.sum())
            if cnt >= 3:
                f[16 + k] = float((np.abs(dx32[mk]) < q).mean()); f[20 + k] = 1.0
    return f


def sec_features(x, b, t, q=0.02):
    """逐 note 的局部乐段上下文 [n,24]; 第 i 条只看真谱 0..i-1 的位置和类型 (因果)。"""
    x = np.asarray(x, float); t = np.asarray(t, int); n = len(x)
    S = np.zeros((n, SEC_DIM), np.float32)
    for i in range(1, n):
        s = max(0, i - 32); S[i] = _sec_vec_from_hist(x[s:i], t[s:i], q)
    return S


def sec_vec_at(x_all, t_all, i, q=0.02):
    """采样时第 i 条用的局部乐段上下文, 只看已生成的 0..i-1。"""
    if i <= 0: return np.zeros(SEC_DIM, np.float32)
    s = max(0, i - 32)
    return _sec_vec_from_hist(np.asarray(x_all[s:i], float), np.asarray(t_all[s:i], int), q)


# ------------------------------------------------------------------ 数据
def same_beat_v4(b, tick_tol=0.02):
    """同拍关系 2 维: [log1p(同拍音总数-1), log1p(同拍中排在自己前面的音数)].
    只用骨架拍点判断同时刻, 不喂拍距/相位; 区分同拍双押与先后两音 (不封顶)."""
    b = np.asarray(b, float); n = len(b); S = np.zeros((n, SAME_DIM), np.float32)
    i = 0
    while i < n:
        j = i + 1
        while j < n and b[j] - b[i] <= tick_tol: j += 1
        c = j - i
        lc = math.log1p(c - 1)
        for k in range(i, j):
            S[k, 0] = lc; S[k, 1] = math.log1p(k - i)
        i = j
    return S


def type_run_ahead_v4(t):
    """当前音起同 type 连续有多少个音 (含当前), 用 log1p 压缩但不封顶, 1 维.
    只看 type 骨架, 不碰拍距; 8 音窗外多长的连串都能看见总长度."""
    t = np.asarray(t, int); n = len(t); A = np.zeros((n, RUN_DIM), np.float32)
    if n == 0: return A
    run = 1; A[n - 1, 0] = math.log1p(1.0)
    for i in range(n - 2, -1, -1):
        run = run + 1 if t[i] == t[i + 1] else 1
        A[i, 0] = math.log1p(run)
    return A


def _token_labels(x, b, t, refs):
    n = len(x); L = ac.L; C = ac.C; N_REF = ac.N_REF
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
        y[s:s + m] = ac.encode_chunk(x[s:s + m], ctx_x, ctx_ok, rx_, rk_)[:m]
    return y


def _song_features_v3(c, mu, sd, use_sec=True):
    """v3 旧特征 (216/192 维), 仅为旧权重可继续 load/eval/采样保留, 口径完全不变."""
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
    if use_sec: feats = np.concatenate([feats, sec_features(x, b, t)], 1).astype(np.float32)
    assert feats.shape[1] == (F_DIM_V3 if use_sec else BASE_F_DIM), feats.shape
    return dict(feats=feats, y=_token_labels(x, b, t, refs))


def _song_features_v4(c, mu, sd):
    """v4 特征 (85 维): 无固定未来窗、无定长局部走位/过去type补丁, 不喂拍距/相位/全曲真值曲风统计;
    全曲前后 type 由模型内双向 Transformer 编码 (64维); 完整过去位置由因果注意力和全曲直方图承载.
    顺序: 同拍关系2 + 连串1 + 乐段sec24 + 直方图32 + 同节奏先例8 + 上一条2 + 块进度16.
    mu/sd 仅为兼容旧调用保留; v4 不再使用任何全曲 x 摘要 (避免训练偷看答案, 也让采样与训练同分布).
    """
    x = np.asarray(c['x'], np.float64); b = np.asarray(c['b'], np.float64); t = np.asarray(c['t'], np.int64)
    n = len(x); L = ac.L; C = ac.C; NB = ac.NB; N_REF = ac.N_REF
    SB = same_beat_v4(b)
    RA = type_run_ahead_v4(t)
    SEC = sec_features(x, b, t)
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
    feats = np.concatenate([SB, RA, SEC, H, rx, rk, px, pv, SO], 1).astype(np.float32)
    assert feats.shape[1] == F_DIM, feats.shape
    return dict(feats=feats, y=_token_labels(x, b, t, refs))


def song_features(c, mu, sd, use_sec=True, feat_ver=FEAT_VER):
    """一首谱 → 逐位置特征 feats + token 标签 y; feat_ver=3 兼容旧权重, 默认 4 新特征."""
    if int(feat_ver) == FEAT_V3:
        return _song_features_v3(c, mu, sd, use_sec=use_sec)
    if int(feat_ver) != FEAT_VER:
        raise ValueError(f'未知 feat_ver: {feat_ver}')
    return _song_features_v4(c, mu, sd)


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


class TypeBiEncoder(nn.Module):
    """只吃 type 骨架的双向 GRU: 每个位置看全曲前后 type, 不看任何位置 x. 无定长窗口截断."""
    def __init__(self, out_dim=TYPE_CTX_DIM, emb_dim=16, hidden=None):
        if hidden is None: hidden = out_dim // 2
        super().__init__()
        assert out_dim == 2 * hidden, (out_dim, hidden)
        self.emb = nn.Embedding(4, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.out_dim = out_dim

    def forward(self, ntype, mask=None):
        B, T = ntype.shape
        x = self.emb(ntype.clamp(0, 3).long())
        if mask is None:
            mask = torch.ones((B, T), dtype=torch.bool, device=ntype.device)
        else:
            mask = mask.bool()
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        return out * mask[..., None].float()


class TypeTransformerEncoder(nn.Module):
    """只吃 type 骨架的双向 Transformer: 每个位置直接看全曲前后 type, 不看任何位置 x. 无定长窗口截断."""
    def __init__(self, out_dim=TYPE_CTX_DIM, emb_dim=32, d_model=None, heads=4, layers=4, ff=256, dropout=0.1, max_len=8192):
        super().__init__()
        if d_model is None: d_model = out_dim
        assert out_dim == d_model, (out_dim, d_model)
        self.emb = nn.Embedding(4, emb_dim)
        self.proj = nn.Linear(emb_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=ff,
                                           dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.max_len = int(max_len)
        pe = torch.zeros(max_len, d_model); pos = torch.arange(max_len)[:, None].float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, ntype, mask=None):
        B, T = ntype.shape
        assert T <= self.max_len, (T, self.max_len)
        x = self.proj(self.emb(ntype.clamp(0, 3).long())) + self.pe[:T][None]
        if mask is None:
            mask = torch.ones((B, T), dtype=torch.bool, device=ntype.device)
        else:
            mask = mask.bool()
        x = self.enc(x, src_key_padding_mask=~mask)
        return self.ln(x) * mask[..., None].float()


class AttnChartModel(nn.Module):
    def __init__(self, feat_dim=F_DIM, d=256, heads=4, layers=4, dropout=0.2, max_len=8192, type_aware=True, feat_ver=FEAT_VER, type_enc='transformer', type_ctx_dim=None):
        super().__init__()
        self.feat_dim = feat_dim; self.d = d; self.heads = heads; self.layers = layers; self.dropout = dropout
        self.feat_ver = int(feat_ver)
        self.type_aware = bool(type_aware)
        self.type_enc_kind = str(type_enc)
        assert self.type_enc_kind in ('transformer', 'gru'), self.type_enc_kind
        self.type_ctx_dim = (TYPE_CTX_DIM if type_ctx_dim is None else int(type_ctx_dim)) if self.feat_ver == FEAT_VER else 0
        self.tok = nn.Embedding(V, EMB)
        if self.type_ctx_dim > 0:
            self.type_enc = (TypeTransformerEncoder(self.type_ctx_dim, max_len=max_len) if self.type_enc_kind == 'transformer'
                             else TypeBiEncoder(self.type_ctx_dim))
        else:
            self.type_enc = None
        self.inp = nn.Linear(feat_dim + EMB + self.type_ctx_dim, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, V); self.drop = nn.Dropout(dropout)
        if self.type_aware:
            # 模型明确知道当前在排哪种 note: 类型嵌入进输入 + 每种类型一个专属输出残差头 (不共享同一个位置分布)
            self.type_emb = nn.Embedding(4, d)
            nn.init.normal_(self.type_emb.weight, mean=0.0, std=0.02)   # 小初始, 别一上来压过 inp 输出
            self.thead = nn.Linear(d, 4 * V)
            nn.init.zeros_(self.thead.weight); nn.init.zeros_(self.thead.bias)
        pe = torch.zeros(max_len, d); pos = torch.arange(max_len)[:, None].float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)
        self.grad_ckpt = False     # True 时每个 Block 用梯度检查点 (用算力换内存; 4GB 的 CPU 机必需)

    def encode_types(self, ntype, mask=None):
        if self.type_enc is None:
            return None
        return self.type_enc(ntype, mask)

    def _inp(self, feats, ptok, ntype=None, type_ctx=None):
        e = self.tok(ptok.clamp(min=0)) * (ptok >= 0).unsqueeze(-1).float()
        parts = [feats, e]
        if self.type_ctx_dim > 0:
            if type_ctx is None:
                type_ctx = feats.new_zeros(feats.shape[0], feats.shape[1], self.type_ctx_dim)
            parts.append(type_ctx)
        h = self.inp(torch.cat(parts, -1))
        if self.type_aware and ntype is not None:
            h = h + self.type_emb(ntype.clamp(0, 3).long())
        return h

    def _logits(self, h, ntype=None):
        z = self.ln(self.drop(h))
        out = self.head(z)
        if self.type_aware and ntype is not None:
            B, T, _ = z.shape
            allt = self.thead(z).view(B, T, 4, V)
            idx = ntype.clamp(0, 3).long()[..., None, None].expand(B, T, 1, V)
            out = out + allt.gather(2, idx).squeeze(2)
        return out

    def forward(self, feats, ptok, ntype=None, mask=None):
        B, T, _ = feats.shape
        tctx = self.encode_types(ntype, mask) if (self.type_ctx_dim > 0 and ntype is not None) else None
        x = self._inp(feats, ptok, ntype, tctx) + self.pe[:T][None]
        amask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = checkpoint(lambda xx, b=blk: b(xx, amask)[0], x, use_reentrant=False)
            else:
                x, _ = blk(x, amask)
        return self._logits(x, ntype)

    def forward_step(self, feats, ptok, past=None, ntype=None, type_ctx=None):
        """feats [B,1,F], ptok [B,1] → logits [B,1,V], 新 past; v4 的 type_ctx 由全曲 type 骨架预先编码好后逐音传入"""
        pos = past[0][0].shape[2] if past is not None else 0
        x = self._inp(feats, ptok, ntype, type_ctx) + self.pe[pos:pos + 1][None]
        new = []
        for k, blk in enumerate(self.blocks):
            x, nk = blk(x, None, past=past[k] if past is not None else None, use_cache=True); new.append(nk)
        return self._logits(x, ntype), tuple(new)


def save_attn(path, model, ema, step, val, mu, sd, style_table=None):
    torch.save(dict(kind='attn', state=model.state_dict(), ema=ema.state_dict(), d=model.d, heads=model.heads,
                    layers=model.layers, dropout=model.dropout, feat_dim=model.feat_dim,
                    feat_ver=int(getattr(model, 'feat_ver', FEAT_V3)), step=step, val=val,
                    type_aware=bool(getattr(model, 'type_aware', False)),
                    type_enc=str(getattr(model, 'type_enc_kind', 'gru')),
                    type_ctx_dim=int(getattr(model, 'type_ctx_dim', 0)),
                    use_sec=bool(model.feat_dim == F_DIM_V3),
                    mu=np.asarray(mu), sd=np.asarray(sd),
                    style_table=style_table if style_table is not None else []), path)


def load_attn(path, dev=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    feat_ver = int(ck.get('feat_ver', FEAT_V3))
    m = AttnChartModel(ck['feat_dim'], ck['d'], ck['heads'], ck['layers'], ck.get('dropout', 0.0), max_len=8192,
                       type_aware=ck.get('type_aware', False), feat_ver=feat_ver,
                       type_enc=ck.get('type_enc', 'gru'), type_ctx_dim=ck.get('type_ctx_dim', 32))
    m.load_state_dict(ck['ema'] if 'ema' in ck else ck['state']); m.eval(); m.to(dev or DEV); return m, ck


# ------------------------------------------------------------------ 重合禁带 (写进训练目标)
def _token_positions(x, refs):
    """teacher forcing 下, 每步 176 个 token 各自解析出来的位置 [n,V] (格). 前缀全部用真谱 x.

    CTX 必须按 16 音块起点取前 C 条 (与 song_features/encode_chunk 的训练口径一致),
    不能按当前 i 滚动取最近 C 条 —— 滚动会让 CTX 第 12 格永远等于上一条 x, 与 LAG1 重复计数.
    块内 LAG k 只在本块前 k 条有效, 越界 (含块首) 记 NaN; 块首 REL 也不可用.
    """
    x = np.asarray(x, float); n = len(x); P = np.full((n, V), np.nan, np.float32); ar = np.arange(n)
    L = ac.L; C = ac.C
    for i in range(n):
        s0 = (i // L) * L
        for j in range(C):
            k = s0 - C + j
            if k >= 0: P[i, ac.CTX0 + j] = x[k]
    ii = ar % L
    for k in range(1, ac.N_LAG + 1):
        idx = ar - k; ok = (idx >= 0) & (ii >= k)
        P[ok, ac.LAG0 + k - 1] = x[idx[ok]]
    offs = (np.arange(ac.N_OFF) - 8) * ac.NEW_W
    for j in range(ac.N_REF):
        b0 = refs[:, j]; ok = b0 >= 0
        P[np.ix_(ok, np.arange(ac.REF0 + j * ac.N_OFF, ac.REF0 + (j + 1) * ac.N_OFF))] = x[b0[ok]][:, None] + offs[None, :]
    rel = np.array([ac.rel_decode(k) for k in range(ac.N_REL)]) * ac.NEW_W
    rel_ok = (ar >= 1) & (ii >= 1)
    P[rel_ok, ac.REL0:ac.REL0 + ac.N_REL] = x[ar[rel_ok] - 1, None] + rel[None, :]
    P[:, ac.NEW0:] = ac.new_x(np.arange(ac.N_NEW))[None, :]
    return P


def _encode_tok_block(i, xi, x, refs):
    """采样得到 x_i 后, 按训练 encode_chunk 的同一优先级回填标准 token (块内 LAG > 块固定 CTX > REF > REL > NEW)."""
    L = ac.L; C = ac.C; ii = i % L; s0 = i - ii
    for k in range(1, min(ac.N_LAG, ii) + 1):
        if abs(xi - x[i - k]) < 0.15: return ac.LAG0 + k - 1
    for j in range(C - 1, -1, -1):
        k = s0 - C + j
        if k >= 0 and abs(xi - x[k]) < 0.15: return ac.CTX0 + j
    for j in range(ac.N_REF):
        b0 = refs[i, j]
        if b0 >= 0:
            kk = int(round((xi - x[b0]) / ac.NEW_W))
            if abs(kk) <= 8 and abs(xi - x[b0] - kk * ac.NEW_W) < 0.15: return ac.REF0 + j * ac.N_OFF + (kk + 8)
    if ii >= 1:
        kk = int(round((xi - x[i - 1]) / ac.NEW_W))
        if 1 <= abs(kk) <= 12 and abs(xi - x[i - 1] - kk * ac.NEW_W) < 0.15: return ac.REL0 + ac.rel_encode(kk)
    return ac.NEW0 + ac.new_cell(xi)


def _is_tap_drag_pair(t, b, i, tick_tol=0.02):
    """当前拍恰好是 1 Tap + 1 Drag 的叠放对? 这种 Drag 是配对的 note, 不是扫键, 允许和 Tap 同 x/贴很近."""
    n = len(t); g0 = i; g1 = i
    while g0 > 0 and abs(b[g0 - 1] - b[i]) <= tick_tol: g0 -= 1
    while g1 + 1 < n and abs(b[g1 + 1] - b[i]) <= tick_tol: g1 += 1
    return g1 - g0 + 1 == 2 and ((t[g0] == 0 and t[g1] == 1) or (t[g0] == 1 and t[g1] == 0))


def overlap_forbidden(x, b, t, tail=None, sb_min=3.0, hold_clear=HOLD_CLEAR, tick_tol=0.02):
    """每步的「重合禁带」token 掩码 [n,V] bool (teacher forcing, 只写真谱本身没犯规的步会用):
       1) 同拍 (<= tick_tol 拍) 已有音 < sb_min 格; 但同拍 Tap+Drag 叠放对允许贴到 <=PAIR_STACK 格
       2) 还立着的 Hold 身体 ±hold_clear 格内任何类型都不许落 (Drag 也一样挡; 按渲染宽度算, 不只算中心点)
    """
    x = np.asarray(x, float); b = np.asarray(b, float); t = np.asarray(t, int); n = len(x)
    refs = ac.rhythm_refs(b, t, ac.N_REF)
    P = _token_positions(x, refs)
    F = np.zeros((n, V), bool)
    for i in range(1, n):
        j = i - 1
        while j >= 0 and b[i] - b[j] <= tick_tol: j -= 1
        if j < i - 1:
            S = x[j + 1:i]
            dist = np.abs(P[i][None, :] - S[:, None]).min(0)
            if _is_tap_drag_pair(t, b, i, tick_tol):
                # Tap+Drag 叠放对: 允许贴在一起(<=PAIR_STACK)或正常双押(>=sb_min), 只罚中间尴尬距离
                F[i] |= (dist > PAIR_STACK) & (dist < sb_min)
            else:
                F[i] |= dist < sb_min
    if tail is not None:
        tail = np.asarray(tail, float); active = []
        for i in range(n):
            active = [h for h in active if b[i] < h[0] - 1e-9]
            if active:
                hx = np.asarray([h[1] for h in active])
                F[i] |= (np.abs(P[i][:, None] - hx[None, :]).min(1) < hold_clear)
            if t[i] == 2 and np.isfinite(tail[i]) and tail[i] > b[i]:
                active.append((float(tail[i]), float(x[i])))
    return F


# ------------------------------------------------------------------ 训练
def _pad_batch(songs):
    B = len(songs); nmax = max(len(s['y']) for s in songs); Fd = songs[0]['feats'].shape[1]
    feats = np.zeros((B, nmax, Fd), np.float32); pt = np.full((B, nmax), -1, np.int64)
    y = np.full((B, nmax), -1, np.int64); msk = np.zeros((B, nmax), bool)
    ts = np.zeros((B, nmax), np.int64)
    hasF = 'F' in songs[0]; hasP = 'P' in songs[0]
    Fp = np.zeros((B, nmax, V), bool) if hasF else None
    Pp = np.full((B, nmax, V), np.nan, np.float16) if hasP else None
    xg = np.zeros((B, nmax), np.float32) if hasP else None
    for k, s in enumerate(songs):
        n = len(s['y']); feats[k, :n] = s['feats']; y[k, :n] = s['y']; pt[k, 1:n] = s['y'][:-1]; msk[k, :n] = True
        ts[k, :n] = s['t']
        if hasF: Fp[k, :n] = s['F']
        if hasP: Pp[k, :n] = s['P']; xg[k, :n] = s['xg']
    out = [feats, pt, y, msk, ts]
    if hasF: out.append(Fp)
    if hasP: out += [xg, Pp]
    return tuple(out)


def _eval_attn(model, songs, batch=2):
    model.eval(); ce = tot = hit = 0.0
    with torch.no_grad():
        for s in range(0, len(songs), batch):
            f, pt, y, msk, ts = _pad_batch(songs[s:s + batch])
            f = torch.from_numpy(f).to(DEV); pt = torch.from_numpy(pt).to(DEV); y = torch.from_numpy(y).to(DEV); msk = torch.from_numpy(msk).to(DEV)
            ts = torch.from_numpy(ts).to(DEV)
            lg = model(f, pt, ts, msk)
            ce += float((F.cross_entropy(lg.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none').reshape_as(y) * msk).sum().cpu())
            hit += float(((lg.argmax(-1) == y) & msk).sum().cpu()); tot += float(msk.sum().cpu())
    model.train(); return dict(ce=ce / max(tot, 1), top1=hit / max(tot, 1), n=int(tot))


def _make_short_item(name, diff, x, b, t, tail, mu, sd, feat_ver, pen_lambda, needP, pen_sb, pen_hold, pen_tick):
    """构造一条短歌训练项; x 只进监督字段 (y/F/P/xg), 不进输入特征 (v4 特征无全曲 x 摘要)."""
    x = np.asarray(x, float); b = np.asarray(b, float); t = np.asarray(t, int)
    c = dict(x=x, b=b, t=t, tail=tail)
    it = dict(file=name, diff=diff, t=t.copy(), **song_features(c, mu, sd, use_sec=True, feat_ver=feat_ver))
    if pen_lambda > 0:
        it['F'] = overlap_forbidden(x, b, t, tail, sb_min=pen_sb, hold_clear=pen_hold, tick_tol=pen_tick)
    if needP:
        it['P'] = _token_positions(x, ac.rhythm_refs(b, t, ac.N_REF)).astype(np.float16)
        it['xg'] = x.astype(np.float32)
    return it


def _build_short_pool(charts, mu, sd, feat_ver=FEAT_VER, pen_lambda=5.0, pen_sb=3.0, pen_hold=HOLD_CLEAR, pen_tick=0.02, needP=True,
                      tick_tol=0.02):
    """从给定训练曲抽短歌演练样本 (v4 only):
       - 孤立单音: 同拍只有它, 且到前后最近其它音的拍距 >= 2.0; 四类都收, 保留原 x 当标签
       - 同拍 Tap+Drag 双音: 同拍恰好两条, 一 Tap 一 Drag; 保留两条原 x 当标签
    同拍分组与模型 same_beat_v4 / 采样一致，用 tick_tol 容差而不是精确相等 (真谱同拍偶有微差).
    x 只进 y/F/P/xg 监督; 输入特征只含因果历史和给定 type, 不计算任何全曲 x 统计.
    """
    if int(feat_ver) != FEAT_VER:
        return [], dict(single=[0, 0, 0, 0], pair=0)
    pool = []; sc = [0, 0, 0, 0]; npair = 0
    for c in charts:
        x = np.asarray(c['x'], float); b = np.asarray(c['b'], float); t = np.asarray(c['t'], int)
        tl = c.get('tail'); n = len(x)
        if n == 0: continue
        i = 0
        while i < n:
            bb = float(b[i]); j = i + 1
            while j < n and float(b[j]) - bb <= tick_tol: j += 1
            cnt = j - i
            if cnt == 1:
                prev = bb - b[:i].max() if i > 0 else 999.0
                nxt = b[j:].min() - bb if j < n else 999.0
                if prev >= 2.0 and nxt >= 2.0:
                    if t[i] == 2:
                        tail = np.array([tl[i] if tl is not None and np.isfinite(tl[i]) else np.nan], float)
                    else:
                        tail = np.array([np.nan], float)
                    pool.append(_make_short_item(c['file'] + f'#short1_{i}', c['diff'], [x[i]], [bb], [t[i]], tail,
                                                 mu, sd, feat_ver, pen_lambda, needP, pen_sb, pen_hold, pen_tick))
                    sc[int(t[i])] += 1
            elif cnt == 2 and set(t[i:j].tolist()) == {0, 1}:
                ii = [i, i + 1]
                pool.append(_make_short_item(c['file'] + f'#short2_{ii[0]}_{ii[1]}', c['diff'], x[ii], b[ii], t[ii],
                                             np.array([np.nan, np.nan]), mu, sd, feat_ver, pen_lambda, needP, pen_sb, pen_hold, pen_tick))
                npair += 1
            i = j
    return pool, dict(single=sc, pair=npair)


def train_attn(steps=30000, B=2, lr=1e-3, lr_min=1e-4, wd=1e-2, dropout=0.2, d=256, heads=4, layers=4,
               seed=0, out=None, eval_every=500, log_every=25, threads=2, max_song=None, save_last=True, resume=None, grad_ckpt=False, mirror=False,
               pen_lambda=5.0, pen_sb=3.0, pen_hold=HOLD_CLEAR, pen_tick=0.02, pos_w=1.0, col_lambda=5.0,
               type_aware=True, use_sec=True, shape_w=0.5, bnd_w=2.0, bnd=6.5, pen_warmup=0, feat_ver=FEAT_VER,
               short_w=0.1, short_B=32, type_enc='transformer'):
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    out = out or os.path.join(dc.W, 'models', 'ar_attn.pt')
    z = np.load(os.path.join(dc.W, 'tmp', 'diff_chunks.npz'), allow_pickle=True); mu, sd = z['mu'], z['sd']
    ztab = z['style_table'].tolist() if 'style_table' in z.files else None
    charts = dc.load_charts(os.path.join(dc.W, DATA_CSV))
    for c in charts:
        # 统一按 (beat, x) 排序时 tail 必须跟着一起重排，否则 Hold 尾拍会和音符错位
        o = np.lexsort((np.asarray(c['x'], float), np.asarray(c['b'], float)))
        c['x'] = np.asarray(c['x'], float)[o]; c['b'] = np.asarray(c['b'], float)[o]
        c['t'] = np.asarray(c['t'], int)[o]
        if c.get('tail') is not None: c['tail'] = np.asarray(c['tail'], float)[o]
    trc, va, te = ac.split3([c['file'] for c in charts])
    t0 = time.time()
    feat_ver = int(feat_ver)
    if feat_ver == FEAT_VER: use_sec = True; fdim = F_DIM
    elif feat_ver == FEAT_V3: fdim = F_DIM_V3 if use_sec else BASE_F_DIM
    else: raise ValueError(f'未知 feat_ver: {feat_ver}')
    tr = []; trm = []; needP = (pos_w > 0 or col_lambda > 0 or shape_w > 0 or bnd_w > 0)
    for c in charts:
        if c['file'] not in trc: continue
        tc = np.asarray(c['t'], np.int64)
        it = dict(file=c['file'], diff=c['diff'], t=tc, **song_features(c, mu, sd, use_sec=use_sec, feat_ver=feat_ver))
        if pen_lambda > 0:
            it['F'] = overlap_forbidden(c['x'], c['b'], c['t'], c.get('tail'), sb_min=pen_sb, hold_clear=pen_hold, tick_tol=pen_tick)
        if needP:
            it['P'] = _token_positions(c['x'], ac.rhythm_refs(c['b'], c['t'], ac.N_REF)).astype(np.float16)
            it['xg'] = np.asarray(c['x'], np.float32)
        tr.append(it)
        if mirror:      # 左右镜像增强: x→-x, 再按 (beat,x) 重排同拍内顺序; 特征/标签/F/P 全部按重排后的 cm 重算
            xm = -np.asarray(c['x'], float); bm = np.asarray(c['b'], float); tm = np.asarray(c['t'], int)
            mo = np.lexsort((xm, bm))
            cm = dict(x=xm[mo], b=bm[mo], t=tm[mo])
            if c.get('tail') is not None: cm['tail'] = np.asarray(c['tail'], float)[mo]
            mi = dict(file=c['file'] + '#M', diff=c['diff'], t=np.asarray(cm['t'], np.int64), **song_features(cm, mu, sd, use_sec=use_sec, feat_ver=feat_ver))
            if pen_lambda > 0:
                mi['F'] = overlap_forbidden(cm['x'], cm['b'], cm['t'], cm.get('tail'), sb_min=pen_sb, hold_clear=pen_hold, tick_tol=pen_tick)
            if needP:
                mi['P'] = _token_positions(cm['x'], ac.rhythm_refs(cm['b'], cm['t'], ac.N_REF)).astype(np.float16)
                mi['xg'] = np.asarray(cm['x'], np.float32)
            trm.append(mi)
    tr = tr + trm
    va = [dict(file=c['file'], diff=c['diff'], t=np.asarray(c['t'], np.int64), **song_features(c, mu, sd, use_sec=use_sec, feat_ver=feat_ver)) for c in charts if c['file'] in va]
    short_pool, short_cnt = _build_short_pool([c for c in charts if c['file'] in trc], mu, sd, feat_ver=feat_ver,
                                             pen_lambda=pen_lambda, pen_sb=pen_sb, pen_hold=pen_hold, pen_tick=pen_tick, needP=needP)
    if max_song: tr = sorted(tr, key=lambda s: len(s['y']))[:max_song]; va = sorted(va, key=lambda s: len(s['y']))[:2]
    print(f'设备: {DEV}; 训练曲 {len(tr)} (总音 {sum(len(s["y"]) for s in tr)}), 验证曲 {len(va)}; 特征 {fdim} 维 (feat_ver={feat_ver}); '
          f'type分头={"开" if type_aware else "关"}, 局部乐段上下文={"开" if use_sec else "关"}; '
          + (f'全曲type={"双向Transformer" if type_enc == "transformer" else "双向GRU"}({TYPE_CTX_DIM}维)+同拍关系(2维, 不封顶)+同type连串长度(不封顶, 无固定窗口, 不看拍距/相位/全曲真值曲风); ' if feat_ver == FEAT_VER else '节奏=16音×8旧窗; ')
          + f'短歌演练: 孤立单音{[int(v) for v in short_cnt["single"]]} (Tap/Drag/Hold/Flick) + 同拍Tap+Drag双音{short_cnt["pair"]} 条, short_w={short_w}, short_B={short_B}; '
          + f'重合罚 λ={pen_lambda} (同拍<{pen_sb}格, Hold±{pen_hold}格按渲染宽度含全部类型禁穿); 位置重心罚 w={pos_w} (E[x] 对真 x 均方/64); '
          f'竖条罚 λ={col_lambda} (同列照抄上一列就罚, 真谱纵连也照罚); 块形罚 w={shape_w} (4音块相对走位); '
          f'边界罚 w={bnd_w} (安全线 ±{bnd:g} 格, 超出按超量平方+界外概率罚); 建特征 {time.time()-t0:.0f}s', flush=True)
    model = AttnChartModel(fdim, d, heads, layers, dropout, type_aware=type_aware, feat_ver=feat_ver, type_enc=type_enc).to(DEV)
    ema = AttnChartModel(fdim, d, heads, layers, dropout, type_aware=type_aware, feat_ver=feat_ver, type_enc=type_enc).to(DEV); ema.load_state_dict(model.state_dict())
    if grad_ckpt: model.grad_ckpt = True; print('梯度检查点: 开', flush=True)
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    best = (float('inf'), 0); run = acc = runp = runx = runc = runs = runb = runs_short = 0.0; tt = time.time()
    print(f'参数 {sum(p.numel() for p in model.parameters()):,}', flush=True)
    start_step = 0
    if resume and os.path.exists(resume):
        ck0 = torch.load(resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck0['state']); ema.load_state_dict(ck0['ema']); start_step = int(ck0.get('step', 0)); best = (float('inf'), start_step)
        for _ in range(start_step): sched.step()
        print(f'续跑: 从 {resume} 载入 step {start_step} 继续到 {steps}', flush=True)
    ev = None
    for step in range(start_step + 1, steps + 1):
        ss = [tr[int(np.random.randint(len(tr)))] for _ in range(B)]
        ob = _pad_batch(ss); f, pt, y, msk, ts = ob[:5]; j = 5
        Fp = xg = Pp = None
        if pen_lambda > 0: Fp = ob[j]; j += 1
        if needP: xg = ob[j]; Pp = ob[j + 1]; j += 2
        f = torch.from_numpy(f).to(DEV); pt = torch.from_numpy(pt).to(DEV); y = torch.from_numpy(y).to(DEV); msk = torch.from_numpy(msk).to(DEV)
        ts = torch.from_numpy(ts).to(DEV)
        lg = model(f, pt, ts, msk)
        ce = (F.cross_entropy(lg.reshape(-1, V), y.clamp(min=0).reshape(-1), reduction='none').reshape_as(y) * msk).sum() / msk.sum()
        pen = torch.zeros((), device=DEV); pos = torch.zeros((), device=DEV); pen_sc = torch.zeros((), device=DEV); shape = torch.zeros((), device=DEV)
        bnd_pen = torch.zeros((), device=DEV)
        p = torch.softmax(lg, -1) if (Fp is not None or Pp is not None) else None
        if Fp is not None:
            Ff = torch.from_numpy(Fp).to(DEV).clone()
            # 真谱本身犯规的步 (官谱里少量 Drag 穿 Hold) 只把真谱那个 token 从禁带里拿掉,
            # 其余重叠位置照样罚, 不再整步跳过; 采样侧再硬掩码, 生成绝不许穿
            Ff.scatter_(2, y.clamp(min=0)[..., None], False)
            m = (p * Ff.float()).sum(-1)
            use = Ff.any(-1) & msk
            if use.any(): pen = -torch.log1p(-m[use].clamp(max=1 - 1e-6)).mean()
        Pt = None
        if Pp is not None:
            Pt = torch.from_numpy(Pp).float().to(DEV)
            tg = torch.from_numpy(xg).to(DEV)
            vm = (~torch.isnan(Pt)).float(); Pz = torch.nan_to_num(Pt, nan=0.0)
            ex = None
            if pos_w > 0 or shape_w > 0 or bnd_w > 0:
                mass = (p * vm).sum(-1).clamp(min=1e-6)
                ex = (p * vm * Pz).sum(-1) / mass                   # 解码出来的位置重心 (格)
                if pos_w > 0: pos = ((((ex - tg) / 8.0) ** 2) * msk).sum() / msk.sum()
            if bnd_w > 0 and ex is not None:
                # 出界罚 (用户口径 2026-12-27): 官谱 99.8% 都在 ±6.5 格以内; 超出安全线按超量平方罚,
                # 同时把落在界外的 token 概率质量按 unlikelihood 压下去; 真谱本身出界的极少数步不罚, 免得和 CE 对打.
                in_gold = msk & (torch.abs(tg) <= bnd)
                over = torch.relu(torch.abs(ex) - bnd)
                bnd_ex = ((over ** 2) * in_gold).sum() / in_gold.sum().clamp(min=1)
                bad = ((Pz.abs() > bnd) & (vm > 0)).float()
                pbad = (p * bad).sum(-1)
                use_b = in_gold & bad.any(-1)
                bnd_tail = -torch.log1p(-pbad[use_b].clamp(max=1 - 1e-6)).mean() if use_b.any() else torch.zeros((), device=DEV)
                bnd_pen = bnd_ex + bnd_tail
            if shape_w > 0 and ex is not None and tg.shape[1] > 3:
                # 4 音块形状: 以块首为原点, 后 3 个音的相对走位 [B,T-3,3], 只惩罚形状误差, 不限制绝对位置
                exn = ex / 8.0; gn = tg / 8.0
                rp = torch.stack([exn[:, 1:-2] - exn[:, :-3], exn[:, 2:-1] - exn[:, :-3], exn[:, 3:] - exn[:, :-3]], -1)
                rg = torch.stack([gn[:, 1:-2] - gn[:, :-3], gn[:, 2:-1] - gn[:, :-3], gn[:, 3:] - gn[:, :-3]], -1)
                m4 = msk[:, 3:]
                shape = (((rp - rg) ** 2).mean(-1) * m4).sum() / m4.sum().clamp(min=1)
            if col_lambda > 0:
                prev = torch.cat([torch.zeros_like(tg[:, :1]), tg[:, :-1]], 1)
                vp = msk & torch.cat([torch.zeros_like(msk[:, :1]), msk[:, :-1]], 1)
                # 用户口径 (2026-12-27): 纵连丑, 该罚 — 真谱同列也照罚, 不再给 gold_same 开豁免
                S = (torch.abs(Pz - prev[..., None]) < 0.02) & (vm > 0) & vp[..., None] & msk[..., None]
                use_sc = S.any(-1)
                if use_sc.any():
                    msc = (p * S.float()).sum(-1)
                    pen_sc = -torch.log1p(-msc[use_sc].clamp(max=1 - 1e-6)).mean()
        pscale = 1.0 if pen_warmup <= 0 else min(1.0, step / float(pen_warmup))   # 先让 CE 把字词学好, 惩罚再慢慢加满, 免得一上来梯度打架
        loss = ce + pscale * (pen_lambda * pen + pos_w * pos + col_lambda * pen_sc + shape_w * shape + bnd_w * bnd_pen)
        ce_short = torch.zeros((), device=DEV)
        if short_pool and short_w > 0:
            ss2 = [short_pool[int(np.random.randint(len(short_pool)))] for _ in range(max(1, int(short_B)))]
            ob2 = _pad_batch(ss2); fs, pts, ys, msks, tss = ob2[:5]
            fs = torch.from_numpy(fs).to(DEV); pts = torch.from_numpy(pts).to(DEV); ys = torch.from_numpy(ys).to(DEV)
            msks = torch.from_numpy(msks).to(DEV); tss = torch.from_numpy(tss).to(DEV)
            lgs = model(fs, pts, tss, msks)
            ce_short = (F.cross_entropy(lgs.reshape(-1, V), ys.clamp(min=0).reshape(-1), reduction='none').reshape_as(ys) * msks).sum() / msks.sum()
            loss = loss + short_w * ce_short
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(0.999).add_(pm, alpha=0.001)
        run += float(ce.detach()); runp += float(pen.detach()); runx += float(pos.detach()); runc += float(pen_sc.detach()); runs += float(shape.detach()); runb += float(bnd_pen.detach()); runs_short += float(ce_short.detach())
        acc += float(((lg.argmax(-1) == y) & msk).sum().cpu()) / max(float(msk.sum().cpu()), 1)
        if step % log_every == 0:
            print(f'step {step} 训练 CE {run/log_every:.3f} top1 {acc/log_every:.3f} 短歌CE {runs_short/log_every:.3f} 重合罚 {runp/log_every:.4f} 位置罚 {runx/log_every:.4f} 竖条罚 {runc/log_every:.4f} 块形罚 {runs/log_every:.4f} 边界罚 {runb/log_every:.4f} {(time.time()-tt)/step*1000:.0f} ms/step', flush=True); run = acc = runp = runx = runc = runs = runb = runs_short = 0.0
        if step % eval_every == 0 or step == steps:
            ev = _eval_attn(ema, va)
            print(f'  >> step {step} 验证 (EMA): CE {ev["ce"]:.3f} top1 {ev["top1"]:.3f}', flush=True)
            if ev['ce'] < best[0]:
                best = (ev['ce'], step); save_attn(out, model, ema, step, ev, mu, sd, style_table=ztab)
                print(f'     saved {out} (best CE {best[0]:.3f})', flush=True)
    if save_last:
        if ev is None: ev = _eval_attn(ema, va)   # resume 的 step 已经等于 steps 时循环不跑，补一次验证
        save_attn(out + '.last.pt', model, ema, steps, ev, mu, sd, style_table=ztab)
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


def sample_chart_attn(model, ck, b, t, style, seed, calib=None, temp=1.0, sb_min=3.0, same_beat_mask=True,
                      tail=None, hold_clear=HOLD_CLEAR, tick_tol=0.02):
    """全曲逐音采样。b/t: 节奏骨架(type/拍点); style: 仅旧 v3 特征和 calib 风格桶使用, v4 不再喂全曲曲风统计; calib: acc.Calib 或 None。返回位置 x [n]。

    tail: 每条 Hold 的尾拍(非 Hold 给 nan)。给了就多两道硬掩码:
      - 同拍判定用 tick_tol 容差 (真谱多押常有 1/192 拍的微差, 卡 1e-9 会漏掉)
      - 还在立着的 Hold: 身体期间 ±hold_clear 格内禁落音(按渲染宽度取 HOLD_CLEAR=2.5), Drag 同样禁止穿 Hold
    """
    b = np.asarray(b, float); t = np.asarray(t, int); n = len(b)
    tail = None if tail is None else np.asarray(tail, float)
    active_holds = []   # [(tail_beat, x), ...]
    mu = np.asarray(ck['mu'], float); sd = np.asarray(ck['sd'], float)
    z = ((np.asarray(style, float) - mu) / sd).astype(np.float32)
    L = ac.L; C = ac.C; NB = ac.NB; N_REF = ac.N_REF
    feat_ver = int(getattr(model, 'feat_ver', FEAT_V3))
    refs = ac.rhythm_refs(b, t, N_REF)
    type_ctx_all = None
    if feat_ver == FEAT_VER:
        SB = same_beat_v4(b)
        RA = type_run_ahead_v4(t)
        with torch.no_grad():
            nt_all = torch.tensor(t, dtype=torch.long, device=DEV)[None]
            type_ctx_all = model.encode_types(nt_all, torch.ones_like(nt_all, dtype=torch.bool))[0]
    else:
        RF = dc.rhythm_feats(b, t).astype(np.float32)
        RW = np.zeros((n, L, 8), np.float32)
        for i in range(n):
            e = min(n, i + L); RW[i, :e - i] = RF[i:e]
        RW = RW.reshape(n, L * 8)
    stepoh = np.eye(L, dtype=np.float32)
    use_sec = True if feat_ver == FEAT_VER else bool(model.feat_dim > BASE_F_DIM)
    need_ntype = bool(getattr(model, 'type_aware', False))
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
        if feat_ver == FEAT_VER:
            # 与 _song_features_v4 同顺序 (85): 同拍关系2+连串1+乐段24+直方图32+先例8+上一条2+块进度16; 全曲 type 由模型内双向编码器另给
            f = np.concatenate([SB[i], RA[i], sec_vec_at(out, t, i), hist,
                                ref_x / 8.0, ref_ok.astype(np.float32), [px, pv], stepoh[ii]]).astype(np.float32)
        else:
            parts = [RW[i], z, hist, ref_x / 8.0, ref_ok.astype(np.float32), [px, pv], stepoh[ii]]
            if use_sec: parts.append(sec_vec_at(out, t, i))
            f = np.concatenate(parts).astype(np.float32)
        feat_t = torch.from_numpy(f)[None, None].to(DEV)
        pt = int(toks[i - 1]) if i > 0 else -1
        nt = torch.tensor([[int(t[i])]], dtype=torch.long, device=DEV) if need_ntype else None
        tctx_t = type_ctx_all[i][None, None] if type_ctx_all is not None else None
        with torch.no_grad():
            logits_t, past = model.forward_step(feat_t, torch.tensor([[pt]], dtype=torch.long, device=DEV), past, ntype=nt, type_ctx=tctx_t)
        logits = logits_t[0, 0].detach().cpu().numpy() / temp
        # CTX 与训练一致: 按 16 音块起点取之前 C 条, 不能用滚动最近 C 条
        ctx_x = np.zeros(C); ctx_ok = np.zeros(C, bool)
        s0 = i - ii
        for j in range(C):
            k = s0 - C + j
            if k >= 0: ctx_x[j] = out[k]; ctx_ok[j] = True
        allowed = np.ones(len(logits), bool)
        allowed[ac.CTX0:ac.CTX0 + C] = ctx_ok
        if ii < ac.N_LAG: allowed[ac.LAG0 + ii: ac.LAG0 + ac.N_LAG] = False
        if ii == 0: allowed[ac.REL0:ac.NEW0] = False        # 训练块首从不给 REL 标签
        allowed[ac.REF0: ac.REF0 + N_REF * ac.N_OFF] = np.repeat(ref_ok, ac.N_OFF)
        logits[~allowed] = -1e9
        p = np.exp(logits - logits.max())
        lag_pos = np.array([out[i - k] if i - k >= 0 else 0.0 for k in range(1, ac.N_LAG + 1)])
        refpos = np.concatenate([ref_x[j] + (np.arange(ac.N_OFF) - 8) * ac.NEW_W for j in range(N_REF)])
        relpos = (out[i - 1] if i > 0 else 0.0) + np.array([ac.rel_decode(k) for k in range(ac.N_REL)]) * ac.NEW_W
        xt = np.concatenate([ctx_x, lag_pos, refpos, relpos, ac.new_x(np.arange(ac.N_NEW))])
        base_allowed = allowed & (np.abs(xt) <= 7.9)
        p[~base_allowed] = 0.0
        if i >= 1 or ctx_ok[-1]:
            if calib is not None:
                prev = out[i - 1] if i >= 1 else ctx_x[-1]
                p = p * calib.mult(ls.index(), bk, acc.DRAG1 if (i >= 1 and t[i] == 1 and t[i - 1] == 1) else acc.DRAG0, acc.bin_of(np.abs(xt - prev)))
            if same_beat_mask and i >= 1 and abs(b[i] - b[i - 1]) <= tick_tol:
                j = i - 1; same = []
                while j >= 0 and abs(b[j] - b[i]) <= tick_tol: same.append(out[j]); j -= 1
                if same:
                    dmin = np.abs(xt[None, :] - np.asarray(same)[:, None]).min(0)
                    if _is_tap_drag_pair(t, b, i, tick_tol):
                        # 同拍 Tap+Drag 叠放对: 允许叠在同列/贴 0.5 格内, 也允许正常远隔双押; 禁中间距离
                        p[(dmin > PAIR_STACK) & (dmin < sb_min)] = 0.0
                    else:
                        p[dmin < sb_min] = 0.0
            if active_holds:
                active_holds[:] = [h for h in active_holds if b[i] < h[0] - 1e-9]
            if active_holds:   # 所有类型 (含 Drag) 都不许穿 Hold 身体; 只有真的无空位时才退到离长条最远的位置
                hx = np.asarray([h[1] for h in active_holds])
                dist = np.abs(xt[:, None] - hx[None, :]).min(1)
                q = p.copy(); q[dist < hold_clear] = 0.0
                if q.sum() > 0:
                    p = q
                else:
                    q = base_allowed.astype(float); q[dist < hold_clear] = 0.0
                    if q.sum() > 0: p = q
                    else:
                        md = float(dist[base_allowed].max()) if base_allowed.any() else 0.0
                        p = (base_allowed & (dist >= md - 1e-9)).astype(float)
        ps = p.sum()
        if ps <= 0:
            # 保底只在界内且结构合法的 token 里均匀抽, 不把越界/被掩码的 token 放回来
            p = base_allowed.astype(float)
            ps = p.sum()
            if ps <= 0:
                p = (np.abs(xt) <= 7.9).astype(float); ps = p.sum()
        p = p / ps
        # 按解析出的 x 合并概率再抽样: 同一个 x 常被 LAG1/CTX/REF偏移0/NEW格/REL 多个 token 同时指到,
        # 直接按 token 抽会把同列重复计数 (96% 的步至少两个 token 指向 x[i-1]) → 竖条
        live = p > 1e-12
        order = np.argsort(xt[live], kind='mergesort')
        vals = xt[live][order]; probs = p[live][order]
        xs_u = []; ps_u = []
        for v, q in zip(vals, probs):
            v = float(v)
            if xs_u and abs(v - xs_u[-1]) < 0.02: ps_u[-1] += float(q)
            else: xs_u.append(v); ps_u.append(float(q))
        ps_u = np.asarray(ps_u, float); ps_u /= ps_u.sum()
        xi = xs_u[int(rng.choice(len(xs_u), p=ps_u))]
        out[i] = xi
        toks[i] = _encode_tok_block(i, xi, out, refs)      # 回填与训练一致的标准 token, 下步 pt 不走样
        if tail is not None and t[i] == 2 and np.isfinite(tail[i]) and tail[i] > b[i]:
            active_holds.append((float(tail[i]), float(out[i])))
        if ls is not None and i >= 1: ls.push(out[i - 1], out[i], bool(abs(b[i] - b[i - 1]) <= tick_tol))
        hcount[int(np.clip((out[i] + 8.0) // 0.5, 0, NB - 1))] += 1.0
    return out


# ------------------------------------------------------------------ CLI
def _cmd_smoke(args):
    """小尺寸冒烟: 3 首最短的歌, d=64, 1 层, 5 步 → 采样一遍"""
    out = os.path.join(dc.W, 'tmp', 'attn_smoke.pt')
    train_attn(steps=5, B=2, d=64, heads=2, layers=1, dropout=0.1, eval_every=5, log_every=1, max_song=6, out=out, threads=2)
    m, ck = load_attn(out)
    charts = dc.load_charts(os.path.join(dc.W, DATA_CSV))
    c = [c for c in charts if c['file'].startswith('DerSchneid') and c['diff'] == 'IN'][0]
    st = song_traits(c['x'], c['b'], c['t']).tolist()
    x = sample_chart_attn(m, ck, c['b'], c['t'], st, 1, calib=None, tail=c.get('tail'))
    assert len(x) == len(c['b']) and np.isfinite(x).all() and np.abs(x).max() <= 8.01
    # 断言: 采样结果里任何音符都不能落进还立着的 Hold 身体 ±HOLD_CLEAR 格内 (Drag 也一样)
    act = []; body_bad = 0
    for i in range(len(x)):
        act = [h for h in act if c['b'][i] < h[0] - 1e-9]
        if act and min(abs(x[i] - hx) for _, hx in act) < HOLD_CLEAR - 1e-6:
            body_bad += 1
        if c['t'][i] == 2 and np.isfinite(c['tail'][i]) and c['tail'][i] > c['b'][i]:
            act.append((float(c['tail'][i]), float(x[i])))
    assert body_bad == 0, f'sampled notes overlap active Hold body: {body_bad}'
    print('smoke sample ok:', len(x), np.round(x[:6], 2), flush=True)
    for nm, bb, tt in [('single-Drag', [0.0], [1]), ('single-Tap', [0.0], [0]), ('single-Flick', [0.0], [3]),
                       ('pair-Tap-Drag', [0.0, 0.0], [0, 1]), ('pair-Drag-Tap', [0.0, 0.0], [1, 0])]:
        xs = sample_chart_attn(m, ck, bb, tt, st, 7, calib=None)
        print('smoke short ok:', nm, np.round(xs, 2), flush=True)
        assert len(xs) == len(bb) and np.isfinite(xs).all() and np.abs(xs).max() <= 8.01


def _cmd_train(args):
    train_attn(steps=args.steps, B=args.batch, lr=args.lr, lr_min=args.lr_min, wd=args.wd, dropout=args.dropout,
               d=args.d, heads=args.heads, layers=args.layers, seed=args.seed, out=args.out,
               eval_every=args.eval_every, log_every=args.log_every, threads=args.threads, resume=args.resume, grad_ckpt=args.grad_ckpt, mirror=args.mirror,
               pen_lambda=args.pen_lambda, pen_sb=args.pen_sb, pen_hold=args.pen_hold, pen_tick=args.pen_tick, pos_w=args.pos_w,
               col_lambda=args.col_lambda, type_aware=args.type_aware, use_sec=args.use_sec, shape_w=args.shape_w,
               bnd_w=args.bnd_w, bnd=args.bnd, pen_warmup=args.pen_warmup, feat_ver=args.feat_ver,
               short_w=args.short_w, short_B=args.short_B, type_enc=args.type_enc)


def _cmd_sample(args):
    m, ck = load_attn(args.ckpt)
    charts = dc.load_charts(os.path.join(dc.W, DATA_CSV))
    c = [c for c in charts if c['file'].startswith(args.song) and c['diff'] == (args.diff or 'IN')][0]
    charts_all = charts
    feat_ver = int(getattr(m, 'feat_ver', FEAT_V3))
    if feat_ver == FEAT_V3:
        if args.style_from_song:
            st = song_traits(c['x'], c['b'], c['t']).tolist()
        else:
            st = ck['style_table'][0][2] if len(ck.get('style_table', [])) else np.zeros(6)
    else:
        if args.style_from_song:
            print('v4 特征不含曲风统计, 忽略 --style_from_song (防止目标谱泄漏)', flush=True)
        # v4 模型本身不读 style；style 只用于旧 calib 的风格桶，用目标谱风格而不是训练表第一首
        st = song_traits(c['x'], c['b'], c['t']).tolist()
    calib = acc.load_calib(args.calib) if args.calib else None
    x = sample_chart_attn(m, ck, c['b'], c['t'], st, args.seed, calib=calib, sb_min=args.sb_min, tail=c.get('tail'))
    import pandas as pd
    d = pd.DataFrame(dict(beat=c['b'], type=[['Tap', 'Drag', 'Hold', 'Flick'][int(k)] for k in c['t']], x=x))
    tl = c.get('tail')
    d['tail_beat'] = np.where(c['t'] == 2, tl if tl is not None else c['b'] + 0.35, np.nan)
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
    s2.add_argument('--pen_lambda', type=float, default=5.0); s2.add_argument('--pen_sb', type=float, default=3.0)
    s2.add_argument('--pen_hold', type=float, default=HOLD_CLEAR); s2.add_argument('--pen_tick', type=float, default=0.02)
    s2.add_argument('--pos_w', type=float, default=1.0); s2.add_argument('--col_lambda', type=float, default=5.0)
    s2.add_argument('--shape_w', type=float, default=0.5); s2.add_argument('--pen_warmup', type=int, default=0)
    s2.add_argument('--bnd_w', type=float, default=2.0); s2.add_argument('--bnd', type=float, default=6.5)
    s2.add_argument('--short_w', type=float, default=0.1); s2.add_argument('--short_B', type=int, default=32)
    s2.add_argument('--feat_ver', type=int, default=FEAT_VER)
    s2.add_argument('--type_enc', choices=['transformer', 'gru'], default='transformer')
    s2.add_argument('--no_type_aware', action='store_false', dest='type_aware', default=True)
    s2.add_argument('--no_sec', action='store_false', dest='use_sec', default=True)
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