#!/usr/bin/env python3
"""ar_attn: 全曲因果注意力 (causal Transformer) 版 x 位置模型 (2026-12-23)。

和 v5 系 (ar_core.ARModel: 16 音一块, MLP + 前缀拼接) 的区别:
  - 输入是整首歌: 位置 i 的表示经因果自注意力看 0..i 的全部历史 (不是只看前 12 条 + 直方图);
  - 仍是同一个 176 词的位置写法 (token) 词表: 按 16 音一块编码并修复越界和禁带标签;
  - 训练与采样共用候选位置及边界；可选共享打分器学习 Hold 净距与复制风险。

每个位置 i 的 v5 输入特征 (F_DIM=149, 另加 16 维“上一条 token 嵌入” + 64 维全曲 type 上下文; v4/v3 旧权重仍兼容):
  全曲type : 模型内双向 Transformer 编码完整 type 骨架 (每个音看全曲前后 type) = 64
  同拍关系: log1p(同拍总数-1), log1p(同拍内前面几个音), 不封顶            = 2
  连串长度: log1p(当前音起同 type 连续音数), 不封顶                        = 1
  乐段sec  : 过去 8/32 音统计 + type 占比/同类型同列率                   = 24
  hist     : 32 桶 (0.5 格一桶) 前 i 条位置直方图                       = 32
  refs     : 同节奏先例 4 条 位置/8 + 有效位                            = 8
  prev_x/8, prev_valid                                                   = 2
  step_in_chunk: (i % 16) one-hot                                        = 16
  hold_grid: 64 格 (0.25 格一格) 的当前活跃 Hold 禁落带地图; 只由已生成/已出现的 Hold 算, 当前/未来不入输入 = 64
→ 再拼接 16 维上一条 token 嵌入, 加当前 type 嵌入; Linear(229→d) → N 层因果 Transformer → 分 type 输出头 (176 词)
v4 已不喂拍距、小节相位、固定 8 音未来窗和全曲真值曲风统计; 未来 type 由双向 type 编码器看全曲 (无定长截断),
位置注意力仍严格因果, 只看已生成前文, 当前/未来位置绝不进输入.
短歌演练样本 (`_short_charts`) 只从训练曲抽: 前后空 >=2 拍的孤立单音, 以及同拍 Tap+Drag 双音; 特征仍只用因果历史和给定 type,
目标 x 只作标签, 不参与输入统计.

用法:
  python3 scripts/ar_attn.py smoke                       # CPU 小尺寸冒烟 (训练 + 采样)
  python3 scripts/ar_attn.py train --steps 30000 --out models/ar_attn_v4.pt   # 默认 d256/4头/4层 + 64维双向 Transformer type 编码器 (按数据量配容量)
  python3 scripts/ar_attn.py sample --ckpt models/ar_attn_v4.pt --song DerSchneid --out tmp/attn_ds.csv
"""
import os, sys, time, math, argparse
import copy
from dataclasses import asdict
from functools import lru_cache
import hashlib
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac, ar_core_cal as acc, diff_core as dc
from feel_metrics import frozen_split
import training_state as training
from clearance import (DEFAULT_RULES, HOLD_CLEAR, Rules, active_indices, actual_distances, beat_groups,
                       hold_distance, in_bounds, in_hold)
from attn_candidates import (GRID, CandidateScorer, Skeleton, distribution,
                             resolve, sampler_logits, targets)

DEV = ac.DEV
DATA_CSV = os.environ.get('AR_CHART_CSV', 'official_notes.csv')
V = ac.V
EMB = ac.EMB
BASE_F_DIM = ac.L * 8 + 6 + ac.NB + 2 * ac.N_REF + 2 + ac.L  # 192 (旧模型)
SEC_DIM = 24                                                    # 局部乐段上下文 (只看已生成/真谱过去)
FEAT_VER = 5                                                    # v5: v4 + 当前活跃 Hold 禁落带地图, 让模型直接看见长条在哪儿
FEAT_V4 = 4                                                     # v4 旧权重兼容
FEAT_V3 = 3
F_DIM_V3 = BASE_F_DIM + SEC_DIM                                 # 216 (v3 权重兼容)
# v4 特征块: 不喂拍距/小节相位/全曲真值曲风; 完整 type 骨架交给模型内双向 Transformer,
# 不再放“最近 8 步走位/过去 8 音 type”这种定长局部补丁; 完整过去位置由因果注意力和全曲直方图承载.
TYPE_CTX_DIM = 64                                               # 全曲 type 编码器输出维度 (双向 Transformer / GRU)
SAME_DIM = 2                                                    # 同拍关系: log1p(同拍总数-1), log1p(同拍内前面几个音)
RUN_DIM = 1                                                     # log1p(当前音起同 type 连续音数), 不封顶
F_DIM_V4 = SAME_DIM + RUN_DIM + SEC_DIM + ac.NB + 2 * ac.N_REF + 2 + ac.L  # 85 (v4)
HOLD_GRID_DIM = ac.N_NEW                                        # 64: 0.25 格一格, 和 NEW token 的绝对位置格点对齐
F_DIM = F_DIM_V4 + HOLD_GRID_DIM                                # 149 (v5; 另由模型内 type 编码器加 TYPE_CTX_DIM 维全曲 type 上下文)
HOLD_GRID_X = GRID
STEP_ONE_HOT = np.eye(ac.L, dtype=np.float32)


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
    for i, j in beat_groups(b, tick_tol):
        c = j - i
        lc = math.log1p(c - 1)
        for k in range(i, j):
            S[k, 0] = lc; S[k, 1] = math.log1p(k - i)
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


def _hold_grid_vec(active_holds, hold_clear=HOLD_CLEAR):
    heads = [h[1] for h in active_holds]
    hits = in_hold(hold_distance(HOLD_GRID_X, heads), hold_clear)
    return (hits & in_bounds(HOLD_GRID_X)).astype(np.float32)


def hold_grid_features(x, b, t, tail, hold_clear=HOLD_CLEAR, tick_tol=0.02):
    grid = np.zeros((len(b), HOLD_GRID_DIM), np.float32)
    for i, active in enumerate(active_indices(b, t, tail)):
        if active:
            grid[i] = _hold_grid_vec([(tail[j], x[j]) for j in active], hold_clear)
    return grid


def _rhythm(sk, feat_ver):
    if feat_ver == FEAT_V3:
        rf = dc.rhythm_feats(sk.b, sk.t)
        n = len(sk.b)
        rhythm = np.zeros((n, ac.L, 8), np.float32)
        for i in range(n):
            rhythm[i, :min(ac.L, n-i)] = rf[i:i+ac.L]
        return rhythm.reshape(n, -1)
    return np.concatenate((same_beat_v4(sk.b, sk.rules.tick_tol), type_run_ahead_v4(sk.t)), axis=1)


def _history_features(x, sk, candidates, feat_ver, use_sec):
    """Batch counterpart of the streaming sampler. Every x-dependent field is shifted."""
    n = len(x)
    parts = [_rhythm(sk, feat_ver)]
    if feat_ver == FEAT_V3:
        parts.append(np.zeros((n, 6), np.float32))  # neutral style, never target traits
    else:
        parts.append(sec_features(x, sk.b, sk.t))
    bins = np.clip(((x + 8) // .5).astype(int), 0, ac.NB - 1)
    hist = np.zeros((n, ac.NB), np.float32)
    hist[1:] = np.eye(ac.NB)[bins[:-1]].cumsum(0) / np.arange(1, n)[:, None]
    valid = sk.refs >= 0
    refs = np.zeros(sk.refs.shape, np.float32)
    refs[valid] = x[sk.refs[valid]] / 8
    previous = np.zeros((n, 2), np.float32)
    previous[1:, 0] = x[:-1] / 8
    previous[1:, 1] = 1
    parts.extend((hist, refs, valid, previous, STEP_ONE_HOT[np.arange(n) % ac.L]))
    if feat_ver == FEAT_VER:
        parts.append(candidates.grid())
    elif feat_ver == FEAT_V3 and use_sec:
        parts.append(sec_features(x, sk.b, sk.t))
    return np.concatenate(parts, axis=1).astype(np.float32)


def song_features(c, mu=None, sd=None, use_sec=True, feat_ver=FEAT_VER,
                  rules=DEFAULT_RULES, history=None, feedback=None):
    """Rebuild all prefix-dependent fields. Only the supervision sees gold x."""
    gold = np.asarray(c['x'], float)
    x = gold if history is None else np.asarray(history, float)
    if len(x) != len(gold) or not np.isfinite(x).all() or not np.isfinite(gold).all():
        raise ValueError('invalid history or targets')
    sk = Skeleton(c['b'], c['t'], c.get('tail'), rules)
    if feat_ver not in (FEAT_V3, FEAT_V4, FEAT_VER):
        raise ValueError(f'unknown feat_ver: {feat_ver}')
    if len(x) != len(sk.b):
        raise ValueError('position and skeleton lengths differ')
    preferred = np.array([_encode_tok_block(i, xi, x, sk.refs) for i, xi in enumerate(gold)])
    candidates = sk.candidates(x)
    feats = _history_features(x, sk, candidates, feat_ver, use_sec)
    y = targets(candidates, gold, preferred)
    # Continuous gold can be inside a band even when quantization moved its
    # token outside. Keep that coordinate out of the regression objectives.
    distance = actual_distances(gold, sk.b, sk.t, c.get('tail'), history=x)
    repair = (preferred != y) | in_hold(distance, rules.hold_clear) | ~in_bounds(gold)
    position_target = np.where(repair & (y >= 0), candidates.pos[np.arange(len(x)), y], gold)
    # Feedback describes the *observed* previous position. Repairing its
    # supervision must not retroactively change the teacher's history.
    tokens = preferred.copy()
    if history is not None:
        if feedback is None or len(feedback) != len(x):
            raise ValueError('mixed history requires its own causal feedback tokens')
        tokens = np.asarray(feedback, dtype=np.int64).copy()
    return dict(chart=c, t=sk.t, feats=feats, y=y, preferred=preferred, tokens=tokens,
                sk=sk, history=x, xg=gold, position_target=position_target, file=c.get('file'), diff=c.get('diff'))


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
    def __init__(self, feat_dim=F_DIM, d=256, heads=4, layers=4, dropout=0.2, max_len=8192, type_aware=True, feat_ver=FEAT_VER, type_enc='transformer', type_ctx_dim=None, candidate_scorer=False):
        super().__init__()
        self.feat_dim = feat_dim; self.d = d; self.heads = heads; self.layers = layers; self.dropout = dropout
        self.feat_ver = int(feat_ver)
        self.type_aware = bool(type_aware)
        self.type_enc_kind = str(type_enc)
        assert self.type_enc_kind in ('transformer', 'gru'), self.type_enc_kind
        self.type_ctx_dim = (TYPE_CTX_DIM if type_ctx_dim is None else int(type_ctx_dim)) if self.feat_ver in (FEAT_V4, FEAT_VER) else 0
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
        self.scorer = CandidateScorer() if candidate_scorer else None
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

    def adjust(self, logits, candidates):
        if self.scorer is None:
            return logits
        if candidates is None:
            raise ValueError('candidate features are required for this checkpoint')
        return logits + self.scorer(candidates)

    def forward(self, feats, ptok, ntype=None, mask=None, candidates=None, return_cache=False, type_ctx=None):
        B, T, _ = feats.shape
        if type_ctx is None and ntype is not None:
            type_ctx = self.encode_types(ntype, mask)
        x = self._inp(feats, ptok, ntype, type_ctx) + self.pe[:T][None]
        amask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        cache = []
        for blk in self.blocks:
            if return_cache:
                x, kv = blk(x, amask, use_cache=True)
                cache.append(kv)
            elif self.grad_ckpt and self.training:
                x = checkpoint(lambda xx, b=blk: b(xx, amask)[0], x, use_reentrant=False)
            else:
                x, _ = blk(x, amask)
        if return_cache:
            return tuple(cache)
        return self.adjust(self._logits(x, ntype), candidates)

    def forward_step(self, feats, ptok, past=None, ntype=None, type_ctx=None, candidates=None):
        """feats [B,1,F], ptok [B,1] → logits [B,1,V], 新 past; v4 的 type_ctx 由全曲 type 骨架预先编码好后逐音传入"""
        pos = past[0][0].shape[2] if past is not None else 0
        x = self._inp(feats, ptok, ntype, type_ctx) + self.pe[pos : pos + 1][None]
        new = []
        for k, blk in enumerate(self.blocks):
            x, nk = blk(x, None, past=past[k] if past is not None else None, use_cache=True)
            new.append(nk)
        return self.adjust(self._logits(x, ntype), candidates), tuple(new)


def save_attn(path, model, ema, step, val, mu, sd, style_table=None, *, rules=DEFAULT_RULES, state=None):
    payload = dict(
        rules=asdict(rules),
        candidate_scorer=model.scorer is not None,
        kind='attn',
        state=model.state_dict(),
        ema=ema.state_dict(),
        d=model.d,
        heads=model.heads,
        layers=model.layers,
        dropout=model.dropout,
        feat_dim=model.feat_dim,
        feat_ver=int(getattr(model, 'feat_ver', FEAT_V3)),
        step=step,
        val=val,
        type_aware=bool(getattr(model, 'type_aware', False)),
        type_enc=str(getattr(model, 'type_enc_kind', 'gru')),
        type_ctx_dim=int(getattr(model, 'type_ctx_dim', 0)),
        use_sec=bool(model.feat_dim in (F_DIM_V3, F_DIM_V4, F_DIM)),
        mu=np.asarray(mu),
        sd=np.asarray(sd),
        style_table=style_table if style_table is not None else [],
    )
    if state is not None:
        payload['training'] = state
    training.atomic_save(payload, path)


def load_attn(path, dev=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    feat_ver = int(ck.get('feat_ver', FEAT_V3))
    weights = ck['ema'] if 'ema' in ck else ck['state']
    m = AttnChartModel(
        ck['feat_dim'],
        ck['d'],
        ck['heads'],
        ck['layers'],
        ck.get('dropout', 0.0),
        max_len=weights['pe'].shape[0],
        candidate_scorer=ck.get('candidate_scorer', False),
        type_aware=ck.get('type_aware', False),
        feat_ver=feat_ver,
        type_enc=ck.get('type_enc', 'gru'),
        type_ctx_dim=ck.get('type_ctx_dim', 32),
    )
    m.load_state_dict(weights)
    m.eval()
    m.to(dev or DEV)
    return m, ck


# ------------------------------------------------------------------ 重合禁带 (写进训练目标)
def _token_positions(x, refs):
    return resolve(x, refs)[0]


def _encode_tok_block(i, xi, x, refs):
    """采样得到 x_i 后, 按训练 encode_chunk 的同一优先级回填标准 token (块内 LAG > 块固定 CTX > REF > REL > NEW)."""
    L = ac.L
    C = ac.C
    ii = i % L
    s0 = i - ii
    for k in range(1, min(ac.N_LAG, ii) + 1):
        if abs(xi - x[i - k]) < 0.15:
            return ac.LAG0 + k - 1
    for j in range(C - 1, -1, -1):
        k = s0 - C + j
        if k >= 0 and abs(xi - x[k]) < 0.15:
            return ac.CTX0 + j
    for j in range(ac.N_REF):
        b0 = refs[i, j]
        if b0 >= 0:
            kk = int(round((xi - x[b0]) / ac.NEW_W))
            if abs(kk) <= 8 and abs(xi - x[b0] - kk * ac.NEW_W) < 0.15:
                return ac.REF0 + j * ac.N_OFF + (kk + 8)
    if ii >= 1:
        kk = int(round((xi - x[i - 1]) / ac.NEW_W))
        if 1 <= abs(kk) <= 12 and abs(xi - x[i - 1] - kk * ac.NEW_W) < 0.15:
            return ac.REL0 + ac.rel_encode(kk)
    return ac.NEW0 + ac.new_cell(xi)


def overlap_forbidden(
    x, b, t, tail=None, sb_min=3.0, hold_clear=HOLD_CLEAR, tick_tol=0.02, return_hold=False
):
    sk = Skeleton(b, t, tail, Rules(hold_clear, sb_min, tick_tol))
    c = sk.candidates(np.asarray(x, float))
    overlap = c.same | c.hold
    return (overlap, c.hold) if return_hold else overlap


def checkpoint_rules(ck, hold_clear=None, sb_min=None, tick_tol=None):
    defaults = ck.get('rules', {})
    return Rules(
        **{
            key: value if value is not None else defaults.get(key, default)
            for key, value, default in [
                ('hold_clear', hold_clear, HOLD_CLEAR),
                ('sb_min', sb_min, 3.0),
                ('tick_tol', tick_tol, 0.02),
            ]
        }
    )


def calibration_weights(calib, local, bucket, positions, x, sk, i):
    if i == 0:
        return np.ones(V)
    drag = acc.DRAG1 if sk.t[i] == sk.t[i - 1] == 1 and sk.same_start[i] == i else acc.DRAG0
    bins = acc.bin_of(np.abs(positions - x[i - 1]))
    return calib.mult(local.index(), bucket, drag, bins)


def _sample_features(model, sk, out, i, counts, rhythm, z, cand):
    """Streaming equivalent of the batch features, without reading out[i:]."""
    refs = sk.refs[i]
    valid = refs >= 0
    ref_x = np.zeros(ac.N_REF)
    ref_x[valid] = out[refs[valid]]
    parts = [rhythm[i]]
    if model.feat_ver == FEAT_V3:
        parts.append(z)
    else:
        parts.append(sec_vec_at(out, sk.t, i))
    parts.extend(
        (
            counts / max(1, i),
            ref_x / 8,
            valid,
            [out[i - 1] / 8 if i else 0, float(i > 0)],
            STEP_ONE_HOT[i % ac.L],
        )
    )
    if model.feat_ver == FEAT_VER:
        parts.append(cand.grid()[0])
    elif model.feat_ver == FEAT_V3 and model.feat_dim > BASE_F_DIM:
        parts.append(sec_vec_at(out, sk.t, i))
    return np.concatenate(parts).astype(np.float32)


@torch.no_grad()
def sample_chart_attn(
    model,
    ck,
    b,
    t,
    style=None,
    seed=0,
    calib=None,
    temp=1.0,
    sb_min=None,
    same_beat_mask=True,
    tail=None,
    hold_clear=None,
    tick_tol=None,
    *,
    hard_hold=True,
    return_trace=False,
    teacher=None,
    start=0,
    stop=None,
):
    """Draw tokens on deployment support and return their resolved x.

    hard_hold=False still feeds Hold geometry to the model. Optional teacher
    context primes the KV cache for a generated training window [start,stop).
    """
    if hold_clear == 0:  # legacy no-mask API, preserve the checkpoint's input grid
        hard_hold, hold_clear = False, None
    rules = checkpoint_rules(ck, hold_clear, sb_min, tick_tol)
    sk = Skeleton(b, t, tail, rules)
    b, t = sk.b, sk.t
    n = len(b)
    stop = n if stop is None else stop
    if not 0 <= start < stop <= n or (teacher is None and (start or stop != n)):
        raise ValueError('invalid generation window')
    if model.training:
        raise ValueError('sampling requires model.eval()')
    device = model.pe.device
    nt = torch.as_tensor(t, dtype=torch.long, device=device)[None]
    type_ctx = model.encode_types(nt)
    # Only v3 uses an external style. v4/v5 always calibrate in the same
    # neutral bucket as evaluation, even for callers passing legacy traits.
    z = np.zeros(6)
    if model.feat_ver == FEAT_V3 and style is not None:
        z = acc.standardize(style, ck)
    rhythm = _rhythm(sk, model.feat_ver)
    if calib is not None:
        bucket = acc.style_bucket(z, calib.drag_bit)
        local = acc.LocalState(calib.cw)
    rng = np.random.RandomState(seed)
    out = np.zeros(n)
    tokens = np.full(n, -1, int)
    past = None
    if start:
        # The known type skeleton is bidirectional. No future positions or
        # tokens are supplied when priming the causal position cache.
        out[:start] = teacher['history'][:start]
        tokens[:start] = teacher['tokens'][:start]
        feats = torch.as_tensor(teacher['feats'][:start], device=device)[None]
        pt = torch.as_tensor(np.r_[-1, tokens[:start - 1]], device=device)[None]
        past = model(feats, pt, nt[:, :start], return_cache=True,
                     type_ctx=type_ctx[:, :start] if type_ctx is not None else None)
        if calib is not None:
            for i in range(1, start):
                local.push(out[i - 1], out[i], sk.same_start[i] < i)
    counts = np.bincount(
        np.clip(((out[:start] + 8) // 0.5).astype(int), 0, ac.NB - 1), minlength=ac.NB
    ).astype(np.float32)
    if return_trace:
        trace = dict(
            raw=np.zeros((n, V), np.float32),
            sampler=np.zeros((n, V), np.float32),
            chosen=np.full(n, -1, int),
            feedback=tokens,
            spacing_fallbacks=0,
        )
    for i in range(start, stop):
        cand = sk.candidates(out, i)
        f = _sample_features(model, sk, out, i, counts, rhythm, z, cand)
        cf = None
        if model.scorer is not None:
            cf = torch.as_tensor(cand.features(rules.hold_clear), device=device)[None]
        logits, past = model.forward_step(
            torch.as_tensor(f, device=device)[None, None],
            torch.tensor([[tokens[i - 1] if i else -1]], device=device),
            past,
            nt[:, i : i + 1],
            type_ctx[:, i : i + 1] if type_ctx is not None else None,
            cf,
        )
        logits = logits[0].cpu()
        weights = None
        if calib is not None:
            w = calibration_weights(calib, local, bucket, cand.pos[0], out, sk, i)
            weights = torch.as_tensor(w, dtype=logits.dtype)[None]
        allowed, fallback = cand.support(hard_hold=hard_hold, same_beat=same_beat_mask)
        p = distribution(logits, torch.from_numpy(allowed), temp, weights)
        # Drawing one token sums the probabilities of aliases exactly and
        # preserves attribution. Never merge near neighbors across a boundary.
        probs = p[0].numpy().astype(float)
        tok = rng.choice(V, p=probs / probs.sum())
        out[i] = cand.pos[0, tok]
        canonical = _encode_tok_block(i, out[i], out, sk.refs)
        tokens[i] = canonical if cand.pos[0, canonical] == out[i] else tok
        if return_trace:
            trace['raw'][i] = logits.softmax(-1)[0].numpy()
            if hard_hold:
                support, _ = cand.support(same_beat=same_beat_mask)
                p = distribution(logits, torch.from_numpy(support), temp, weights)
            trace['sampler'][i] = p[0].numpy()
            trace['chosen'][i] = tok
            trace['spacing_fallbacks'] += int(fallback[0])
        if calib is not None and i:
            local.push(out[i - 1], out[i], sk.same_start[i] < i)
        counts[int(np.clip((out[i] + 8) // 0.5, 0, ac.NB - 1))] += 1
    if stop < n:
        out[stop:] = teacher['history'][stop:]
    return (out, trace) if return_trace else out


def generated_prefix(model, teacher, seed, window=64, start=None):
    """On-policy, unmasked history with original x retained only as supervision."""
    sk = teacher['sk']
    n = len(sk.b)
    rng = np.random.RandomState(seed)
    width = min(window or n, n)
    if start is None:
        # Bias windows toward Hold exposure, retaining ordinary contexts too.
        active = [i for i, heads in enumerate(sk.active) if heads]
        if active and rng.rand() < 0.5:
            start = int(np.clip(rng.choice(active) - width // 2, 0, n - width))
        else:
            start = rng.randint(n - width + 1)
    stop = min(n, start + width)
    c = teacher['chart']
    was_training = model.training
    try:
        model.eval()
        x, trace = sample_chart_attn(
            model,
            {'rules': asdict(sk.rules)},
            sk.b,
            sk.t,
            seed=int(rng.randint(2**31)),
            tail=c.get('tail'),
            hard_hold=False,
            return_trace=True,
            teacher=teacher,
            start=start,
            stop=stop,
        )
    finally:
        model.train(was_training)
    item = song_features(
        c,
        feat_ver=model.feat_ver,
        use_sec=model.feat_dim > BASE_F_DIM,
        rules=sk.rules,
        history=x,
        feedback=trace['feedback'],
    )
    # Once teacher forcing resumes, labels must use the mixed history too.
    item['tokens'][stop:] = item['preferred'][stop:]
    item['generated'] = (start, stop)
    return item


def _pad_batch(songs, model):
    """Resolve geometry at batch time to bound memory even with mirrored songs."""
    batch = len(songs)
    length = max(len(s['y']) for s in songs)
    shape = (batch, length)
    data = dict(
        feats=np.zeros((*shape, model.feat_dim), np.float32),
        pt=np.full(shape, -1, np.int64),
        y=np.full(shape, -1, np.int64),
        t=np.zeros(shape, np.int64),
        mask=np.zeros(shape, bool),
        gold=np.zeros(shape, np.float32),
        history=np.zeros(shape, np.float32),
        pos=np.zeros((*shape, V), np.float32),
        base=np.zeros((*shape, V), bool),
        allowed=np.zeros((*shape, V), bool),
        hold=np.zeros((*shape, V), bool),
        same=np.zeros((*shape, V), bool),
        active=np.zeros(shape, bool),
    )
    # Padding still needs finite softmax denominators.
    data['allowed'][..., -1] = data['base'][..., -1] = True
    for k, s in enumerate(songs):
        n = len(s['y'])
        cand = s['sk'].candidates(s['history'])
        data['feats'][k, :n] = s['feats']
        data['t'][k, :n] = s['t']
        data['mask'][k, :n] = True
        data['y'][k, :n] = s['y']
        data['pt'][k, 1:n] = s['tokens'][:-1]
        data['base'][k, :n] = in_bounds(cand.pos)
        data['allowed'][k, :n] = cand.support()[0]
        data['hold'][k, :n] = cand.hold
        data['same'][k, :n] = cand.same
        data['pos'][k, :n] = np.nan_to_num(cand.pos)
        data['active'][k, :n] = cand.count > 0
        data['gold'][k, :n] = s['position_target']
        data['history'][k, :n] = s['history']
        if model.scorer is not None:
            features = cand.features(s['sk'].rules.hold_clear)
            if k == 0:
                data['candidates'] = np.zeros((*shape, V, features.shape[-1]), np.float32)
            data['candidates'][k, :n] = features
    return {key: torch.as_tensor(value, device=model.pe.device) for key, value in data.items()}


def batch_logits(model, batch):
    return model(batch['feats'], batch['pt'], batch['t'], batch['mask'], batch.get('candidates'))


def _mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def unlikelihood(p, forbidden, rows):
    mass = (p * forbidden).sum(-1)
    return _mean(-torch.log1p(-mass.clamp(max=1 - 1e-6)), rows)


def clearance_loss(logits, support, forbidden, rows):
    """-log P(safe) with gradients even when unsafe softmax mass rounds to 1."""
    safe = support & ~forbidden
    feasible = safe.any(-1)
    # Avoid taking logsumexp of an all -inf vector (NaN backward).
    safe = torch.where(feasible[..., None], safe, support)
    total = logits.masked_fill(~support, -torch.inf).logsumexp(-1)
    remaining = logits.masked_fill(~safe, -torch.inf).logsumexp(-1)
    return _mean(torch.where(feasible, total - remaining, -math.log(1e-6)), rows)


def training_losses(model, songs, hold_ce_w=1.0, bnd=6.5):
    batch = _pad_batch(songs, model)
    logits = batch_logits(model, batch)
    y = batch['y']
    valid = y >= 0
    active = batch['active']
    allowed = batch['allowed']
    masked = sampler_logits(logits, allowed)
    ce = F.cross_entropy(masked.transpose(1, 2), y, ignore_index=-1, reduction='none')
    weights = valid * torch.where(active, hold_ce_w, 1.0)
    p = masked.softmax(-1)
    # Spacing supervision is measured before the spacing filter. Hold risk,
    # CE and all position objectives use exactly the no-Hold-mask sampler.
    forbidden = batch['same'] | batch['hold']
    losses = dict(
        ce=_mean(ce, weights),
        top1=_mean((masked.argmax(-1) == y).float(), valid),
        overlap=clearance_loss(logits, batch['base'], forbidden, forbidden.any(-1) & batch['mask']),
        hold=clearance_loss(logits, allowed, batch['hold'], active),
    )
    positions = batch['pos']
    tg = batch['gold']
    ex = (p * positions).sum(-1)
    err = (ex - tg) / 8
    losses['position'] = _mean(err.square(), valid)
    losses['shape'] = (
        _mean(
            (err.unfold(1, 4, 1)[..., 1:] - err[:, :-3, None]).square().mean(-1),
            valid.unfold(1, 4, 1).all(-1),
        )
        if y.shape[1] >= 4
        else ex.new_zeros(())
    )
    inside = valid & (tg.abs() <= bnd)
    losses['boundary'] = _mean(torch.relu(ex.abs() - bnd).square(), inside) + unlikelihood(
        p, positions.abs() > bnd, inside
    )
    same = (positions[:, 1:] - batch['history'][:, :-1, None]).abs() < 0.02
    same &= allowed[:, 1:]
    losses['column'] = unlikelihood(p[:, 1:], same, same.any(-1) & batch['mask'][:, 1:])
    return losses


def load_calibration(path):
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    calib = acc.load_calib(str(path))
    if calib is None or calib.drag_bit:
        raise ValueError(
            'attention checkpoints use six style dimensions, expected a non-drag-bit calibration'
        )
    return calib


def _split_charts(csv=None, manifest=None, partial=False):
    charts = dc.load_charts(csv or os.path.join(dc.W, DATA_CSV))
    files = {c['file'] for c in charts}
    _, val, test = frozen_split(manifest)
    if not partial and val - files:
        raise ValueError(f'missing {len(val - files)} frozen validation songs')
    heldout = val | test
    train = [c for c in charts if c['file'] not in heldout]
    validation = [c for c in charts if c['file'] in val]
    if not validation:
        raise ValueError('no frozen validation charts found')
    return train, sorted(validation, key=lambda c: (len(c['b']), c['file'], c['diff']))


def validation_charts(csv=None, manifest=None, limit=None):
    if limit is not None and int(limit) < 1:
        raise ValueError('limit must be positive')
    _, charts = _split_charts(csv, manifest, partial=limit is not None)
    return charts[: int(limit)] if limit else charts


def _short_charts(charts, tick_tol):
    """Isolated events and Tap+Drag pairs from training files only."""
    for chart in charts:
        b, t = chart['b'], chart['t']
        for i, j in beat_groups(b, tick_tol):
            isolated = (
                j == i + 1 and (not i or b[i] - b[i - 1] >= 2.0) and (j == len(b) or b[j] - b[i] >= 2.0)
            )
            if isolated or (j == i + 2 and set(t[i:j]) == {0, 1}):
                yield dict(
                    file=f'{chart["file"]}#short{i}',
                    diff=chart['diff'],
                    **{key: chart[key][i:j] for key in ('x', 'b', 't', 'tail')},
                )


def _load_weights(model, state):
    """Allow only the known, zero-output scorer migration."""
    if model.scorer is not None and not any(k.startswith('scorer.') for k in state):
        state = {**state, **{f'scorer.{k}': v for k, v in model.scorer.state_dict().items()}}
    model.load_state_dict(state)


def update_bests(best, ev, step, ce_budget=None):
    """Select rollout risk under a fixed absolute validation CE ceiling."""
    improved = []
    for name, metric in [('ce', ev['ce']), ('hold', ev['hold_mass'])]:
        if metric is not None and math.isfinite(metric) and metric < best.get(name, (math.inf,))[0]:
            best[name] = (metric, step)
            improved.append(name)
    rollout = ev.get('rollout')
    if (
        ce_budget is not None
        and ev['ce'] is not None
        and ev['ce'] <= ce_budget
        and rollout
        and not rollout['hard_hold']
        and rollout['hold_rows']
    ):
        key = (rollout['collision_rate'], rollout['sampler_hold_mass'], ev['ce'], step)
        if all(math.isfinite(v) for v in key) and key < best.get('rollout', (math.inf,)):
            best['rollout'] = key
            improved.append('rollout')
    return improved


def _checkpoint_paths(out):
    path = Path(out)
    return dict(
        ce=path,
        hold=path.with_name(path.stem + '_holdbest.pt'),
        rollout=path.with_name(path.stem + '_rolloutbest.pt'),
        last=Path(str(path) + '.last.pt'),
    )


def train_attn(
    steps=30000,
    B=2,
    lr=1e-3,
    lr_min=1e-4,
    wd=1e-2,
    dropout=0.2,
    d=256,
    heads=4,
    layers=4,
    seed=0,
    out=None,
    eval_every=500,
    log_every=25,
    threads=2,
    max_song=None,
    save_last=True,
    resume=None,
    grad_ckpt=False,
    mirror=False,
    pen_lambda=5.0,
    pen_sb=3.0,
    pen_hold=HOLD_CLEAR,
    pen_tick=0.02,
    pos_w=1.0,
    col_lambda=5.0,
    type_aware=True,
    use_sec=True,
    shape_w=0.5,
    bnd_w=2.0,
    bnd=6.5,
    pen_warmup=0,
    feat_ver=FEAT_VER,
    short_w=0.1,
    short_B=32,
    type_enc='transformer',
    hold_pen_lambda=1.0,
    hold_ce_w=1.0,
    ft_resched=None,
    candidate_scorer=True,
    generated_prob=0.0,
    prefix_steps=64,
    rollout_ce_budget=None,
    rollout_seeds=(3000, 4000, 5000),
    finetune=False,
    csv=None,
    manifest=None,
):
    config = locals().copy()
    from eval_attn_v3 import evaluate_model

    ck = training.read_resume(resume, steps, finetune)
    start = int(ck['step']) if ck else 0
    continuing = ck is not None and 'training' in ck and not finetune
    if not 0 <= generated_prob <= 1 or prefix_steps < 0:
        raise ValueError('generated_prob must be in [0,1], prefix_steps must be nonnegative')
    if min(B, eval_every, log_every, threads) <= 0 or hold_ce_w <= 0:
        raise ValueError('batch size, intervals, threads and hold_ce_w must be positive')
    if any(s < 0 for s in rollout_seeds):
        raise ValueError('rollout seeds must be nonnegative')
    if rollout_ce_budget is not None and (
        not math.isfinite(rollout_ce_budget)
        or rollout_ce_budget <= 0
        or not rollout_seeds
        or len(set(rollout_seeds)) != len(rollout_seeds)
    ):
        raise ValueError('rollout selection requires a positive CE budget and distinct seeds')
    if feat_ver not in (FEAT_V3, FEAT_V4, FEAT_VER):
        raise ValueError(f'unknown feat_ver {feat_ver}')
    if ft_resched is not None and continuing:
        raise ValueError('use finetune=True to reset optimizer and scheduler explicitly')
    rules = Rules(pen_hold, pen_sb, pen_tick)
    paths = _checkpoint_paths(out or os.path.join(dc.W, 'models', 'ar_attn.pt'))
    if ck and not continuing and any(p.resolve() == Path(resume).resolve() for p in paths.values()):
        raise ValueError('warm start requires an independent output path')
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    fdim = {FEAT_V3: F_DIM_V3 if use_sec else BASE_F_DIM, FEAT_V4: F_DIM_V4, FEAT_VER: F_DIM}[feat_ver]
    model = AttnChartModel(
        fdim,
        d,
        heads,
        layers,
        dropout,
        type_aware=type_aware,
        feat_ver=feat_ver,
        type_enc=type_enc,
        candidate_scorer=candidate_scorer,
    ).to(DEV)
    model.grad_ckpt = grad_ckpt
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    if ck:
        _load_weights(model, ck['state'])
        _load_weights(ema, ck['ema'])
    # Only the style-independent neutral bucket is used. Never load tmp caches.
    mu, sd = np.zeros(6), np.ones(6)
    csv = csv or os.path.join(dc.W, DATA_CSV)
    for key in (
        'out',
        'resume',
        'steps',
        'log_every',
        'save_last',
        'finetune',
        'ft_resched',
        'manifest',
        'csv',
    ):
        config.pop(key)
    config['csv_sha256'] = hashlib.sha256(Path(csv).read_bytes()).hexdigest()
    config['split'] = tuple(sorted(group) for group in frozen_split(manifest))
    config['token_layout'] = (ac.L, ac.C, ac.N_REF)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps - start, eta_min=lr_min)
    best = {}
    if continuing:
        sched, best = training.restore_training(ck['training'], opt, sched, steps, start, config)
    elif ck and ft_resched is False:
        # Explicit legacy schedule reconstruction without stepping an empty optimizer.
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr_min, last_epoch=start - 1)
    del ck
    selecting = rollout_ce_budget is not None
    tr, va = _split_charts(csv, manifest, partial=max_song is not None and not selecting)
    if not tr:
        raise ValueError('empty training set')
    if max_song is not None:
        if max_song < 1:
            raise ValueError('max_song must be positive')
        tr = sorted(tr, key=lambda c: len(c['b']))[:max_song]
        if not selecting:
            va = va[:2]

    def prepare(c):
        return song_features(c, mu, sd, use_sec=use_sec, feat_ver=feat_ver, rules=rules)

    short_pool = (
        [prepare(c) for c in _short_charts(tr, pen_tick)] if short_w > 0 and feat_ver != FEAT_V3 else []
    )
    if mirror:
        # Mirroring changes x alone. Re-sorting the chord would leak the target.
        tr += [dict(c, x=-c['x'], file=c['file'] + '#M') for c in tr]
    validation = [prepare(c) for c in va]
    if selecting and not any(any(s['sk'].active) for s in validation):
        raise ValueError('rollout selection requires validation notes with active Holds')

    @lru_cache(maxsize=len(tr))
    def item(index):
        return prepare(tr[index])

    print(
        f'{DEV} train={len(tr)} validation={len(va)} short={len(short_pool)} '
        f'features=v{feat_ver} scorer={candidate_scorer} start={start} steps={steps}',
        flush=True,
    )
    metadata = dict(rules=asdict(rules), mu=mu, sd=sd)
    seeds = tuple(rollout_seeds) if selecting else ()

    def validate(step):
        ev = evaluate_model(ema, metadata, validation, seeds=seeds)
        if ev['ce'] is None or not math.isfinite(ev['ce']):
            raise ValueError('validation has no finite CE')
        improved = update_bests(best, ev, step, rollout_ce_budget)
        print(
            f'step {step} EMA CE={ev["ce"]:.4f} raw_hold={ev["raw_hold_mass"]} '
            f'sampler_hold={ev["hold_mass"]} hold_rows={ev["hold_rows"]} '
            f'illegal_gold_positions={ev["illegal_gold_positions"]} '
            f'repaired_hold_targets={ev["repaired_hold_targets"]} '
            f'unsatisfiable={ev["unsatisfiable_targets"]} '
            f'rollout={ev.get("rollout", {}).get("collision_rate")} '
            f'best={best}',
            flush=True,
        )
        state = training.optimizer_state(opt, sched, best, config)
        for name in improved + (['last'] if save_last else []):
            save_attn(paths[name], model, ema, step, ev, mu, sd, rules=rules, state=state)

    # Legacy metrics used different targets and denominators. Remeasure the
    # starting EMA before comparing, rather than losing it at first validation.
    if resume and not continuing:
        validate(start)
    running = {}
    count = 0
    t0 = time.monotonic()
    for step in range(start + 1, steps + 1):
        songs = []
        for index in np.random.randint(len(tr), size=B):
            s = item(int(index))
            if generated_prob and np.random.rand() < generated_prob:
                s = generated_prefix(model, s, int(np.random.randint(2**31)), prefix_steps)
            songs.append(s)
        opt.zero_grad(set_to_none=True)
        losses = training_losses(model, songs, hold_ce_w, bnd)
        scale = min(1.0, step / pen_warmup) if pen_warmup > 0 else 1.0
        loss = losses['ce'] + scale * (
            pen_lambda * losses['overlap']
            + hold_pen_lambda * losses['hold']
            + pos_w * losses['position']
            + col_lambda * losses['column']
            + shape_w * losses['shape']
            + bnd_w * losses['boundary']
        )
        if short_pool:
            short = [short_pool[i] for i in np.random.randint(len(short_pool), size=max(1, short_B))]
            losses['short'] = training_losses(model, short)['ce']
            loss = loss + short_w * losses['short']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
                pe.lerp_(pm, 0.001)
        for key, val in losses.items():
            running[key] = running.get(key, 0.0) + val.detach()
        count += 1
        if step % log_every == 0:
            stats = ' '.join(f'{key}={float(val / count):.4f}' for key, val in running.items())
            print(f'step {step} {stats} {(time.monotonic() - t0) * 1000 / count:.0f} ms/step', flush=True)
            running.clear()
            count = 0
            t0 = time.monotonic()
        if step % eval_every == 0 or step == steps:
            validate(step)
    if paths['ce'].is_file():
        return str(paths['ce'])
    # A different output directory may have no new CE record on continuation.
    return str(paths['last'] if save_last else resume)


def _cmd_smoke(args):
    """Small local train, reload and deployment decode, without changing user checkpoints."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = train_attn(
            steps=2,
            B=2,
            d=64,
            heads=2,
            layers=1,
            dropout=0.1,
            eval_every=2,
            log_every=1,
            max_song=6,
            out=os.path.join(tmp, 'smoke.pt'),
            threads=args.threads,
            generated_prob=0.5,
            hold_pen_lambda=1.0,
        )
        model, ck = load_attn(path)
        t = [2, 0, 1, 3]
        b = [0.0, 1.0, 1.0, 2.0]
        tail = [2.0, np.nan, np.nan, np.nan]
        x = sample_chart_attn(model, ck, b, t, seed=1, tail=tail)
        assert in_bounds(x).all() and not in_hold(actual_distances(x, b, t, tail)).any()
        print('smoke sample ok', x)


def _cmd_train(args):
    kwargs = vars(args).copy()
    for key in ('fn', 'cmd'):
        kwargs.pop(key)
    kwargs['B'] = kwargs.pop('batch')
    kwargs['rollout_seeds'] = tuple(kwargs['rollout_seeds'])
    train_attn(**kwargs)


def _cmd_sample(args):
    import pandas as pd

    torch.set_num_threads(args.threads)
    model, ck = load_attn(args.ckpt)
    if args.style_from_song:
        print('Ignoring --style_from_song to avoid target leakage', file=sys.stderr)
    charts = dc.load_charts(os.path.join(dc.W, DATA_CSV))
    c = next(c for c in charts if c['file'].startswith(args.song) and c['diff'] == (args.diff or 'IN'))
    x = sample_chart_attn(
        model,
        ck,
        c['b'],
        c['t'],
        seed=args.seed,
        calib=load_calibration(args.calib),
        sb_min=args.sb_min,
        tail=c['tail'],
        hard_hold=not args.no_hold_mask,
        hold_clear=args.hold_clear,
    )
    df = pd.DataFrame(
        dict(
            beat=c['b'], type=[['Tap', 'Drag', 'Hold', 'Flick'][k] for k in c['t']], x=x, tail_beat=c['tail']
        )
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print('wrote', args.out, len(x), 'notes')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    ap.add_argument('--threads', type=int, default=2)
    s1 = sub.add_parser('smoke')
    s1.set_defaults(fn=_cmd_smoke)
    s2 = sub.add_parser('train')
    s2.add_argument('--steps', type=int, default=30000)
    s2.add_argument('--batch', type=int, default=2)
    s2.add_argument('--lr', type=float, default=1e-3)
    s2.add_argument('--lr_min', type=float, default=1e-4)
    s2.add_argument('--wd', type=float, default=1e-2)
    s2.add_argument('--dropout', type=float, default=0.2)
    s2.add_argument('--d', type=int, default=256)
    s2.add_argument('--heads', type=int, default=4)
    s2.add_argument('--layers', type=int, default=4)
    s2.add_argument('--seed', type=int, default=0)
    s2.add_argument('--out', default=os.path.join(dc.W, 'models', 'ar_attn.pt'))
    s2.add_argument('--eval_every', type=int, default=500)
    s2.add_argument('--log_every', type=int, default=25)
    s2.add_argument('--threads', type=int, default=2)
    s2.add_argument('--resume', default=None)
    s2.add_argument('--grad_ckpt', action='store_true')
    s2.add_argument('--mirror', action='store_true')
    s2.add_argument('--pen_lambda', type=float, default=5.0)
    s2.add_argument('--pen_sb', type=float, default=3.0)
    s2.add_argument('--hold_pen_lambda', type=float, default=1.0)
    s2.add_argument('--hold_ce_w', type=float, default=1.0)
    s2.add_argument('--no_ft_resched', dest='ft_resched', action='store_false', default=None)
    s2.add_argument('--finetune', action='store_true', help='reset optimizer/schedule and rebaseline EMA')
    s2.add_argument('--no-candidate-scorer', dest='candidate_scorer', action='store_false')
    s2.add_argument('--generated-prob', type=float, default=0.0)
    s2.add_argument('--prefix-steps', type=int, default=64, help='generated window length, 0 for full charts')
    s2.add_argument('--rollout-ce-budget', type=float, help='absolute validation CE ceiling in nats')
    s2.add_argument('--rollout-seeds', type=int, nargs='+', default=(3000, 4000, 5000))
    s2.add_argument('--csv')
    s2.add_argument('--manifest')
    s2.add_argument('--pen_hold', type=float, default=HOLD_CLEAR)
    s2.add_argument('--pen_tick', type=float, default=0.02)
    s2.add_argument('--pos_w', type=float, default=1.0)
    s2.add_argument('--col_lambda', type=float, default=5.0)
    s2.add_argument('--shape_w', type=float, default=0.5)
    s2.add_argument('--pen_warmup', type=int, default=0)
    s2.add_argument('--bnd_w', type=float, default=2.0)
    s2.add_argument('--bnd', type=float, default=6.5)
    s2.add_argument('--short_w', type=float, default=0.1)
    s2.add_argument('--short_B', type=int, default=32)
    s2.add_argument('--feat_ver', type=int, default=FEAT_VER)
    s2.add_argument('--type_enc', choices=['transformer', 'gru'], default='transformer')
    s2.add_argument('--no_type_aware', action='store_false', dest='type_aware', default=True)
    s2.add_argument('--no_sec', action='store_false', dest='use_sec', default=True)
    s2.set_defaults(fn=_cmd_train)
    s3 = sub.add_parser('sample')
    s3.add_argument('--ckpt', default=os.path.join(dc.W, 'models', 'ar_attn.pt'))
    s3.add_argument('--song', default='DerSchneid')
    s3.add_argument('--diff', default=None)
    s3.add_argument('--seed', type=int, default=9100)
    s3.add_argument('--calib', default=None)
    s3.add_argument('--sb_min', type=float)
    s3.add_argument('--style_from_song', action='store_true', help=argparse.SUPPRESS)
    s3.add_argument('--no-hold-mask', action='store_true')
    s3.add_argument('--hold-clear', type=float)
    s3.add_argument('--out', default=os.path.join(dc.W, 'tmp', 'attn_ds.csv'))
    s3.set_defaults(fn=_cmd_sample)
    a = ap.parse_args()
    if not getattr(a, 'fn', None):
        ap.print_help()
        sys.exit(0)
    a.fn(a)
