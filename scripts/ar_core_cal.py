"""ar_core_cal: v3 自回归 token 生成器 + 生成端分布校准。

校准表 (Calib) 统一是 [曲风桶 4, 局部状态 12, 家族 5, 是否连续drag 2, |dx| 桶 10]:
  - 旧的全局表 models/v3c_ratio.npy [5,2,10] 会被广播, 状态维 / 曲风维不起作用 (即原 v3c)
  - models/v3s_bundle.npz 由 scripts/seg_style.py 估计: 按 局部状态 × 曲风桶 分表
局部状态是因果的: 近 8 次转移里精确重复的次数 (0 / 1 / 2–3 / >=4) × 近 8 次带拍距跳变的中位距离 (3 档, 切点 cw)。
style 入参是原始 6 维曲风值 (dxmed, meanabs, reuse8, lag1, tight, center), 函数内按 ck['mu']/ck['sd'] 标准化。
用法:
    import ar_core_cal as acc
    m, ck = acc.load()
    x = acc.sample_chart_cal(m, ck, b, t, style_raw, seed, acc.load_calib())
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac
import diff_core as dc

EDGES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 16.001])
NB = len(EDGES) - 1
CELL = ac.new_x(np.arange(ac.N_NEW))
N_BUCKET, N_STATE = 4, 12
# 生产默认 (2026-12-04): v5b (镜像增强 + dropout 0.4, 验证集选型) + 按状态×曲风桶分表的校准表; 45 首新门 0.978。
# 旧版: models/ar_v3.pt + models/v3s_bundle.npz (v3 过拟合, 测试块 CE 4.85); 首版: v3 + models/v3c_ratio.npy (全局表)
RATIO_PATH = os.path.join(dc.W, 'models', 'v5bs_bundle.npz')
CKPT_PATH = os.path.join(dc.W, 'models', 'ar_v5b.pt')


def fam_of_tokens():
    f = np.zeros(ac.V, int)
    f[ac.REF0:ac.REL0] = 2
    f[ac.REL0:ac.NEW0] = 3
    f[ac.NEW0:] = 4
    f[ac.CTX0 + ac.C:ac.REF0] = 1
    return f


FTOK = fam_of_tokens()
DRAG0 = np.zeros(ac.V, int); DRAG1 = np.ones(ac.V, int)


def load(ckpt=None):
    """默认 models/ar_v3.pt; 环境变量 AR_MODEL 或 ckpt 可指定别的检查点 (如 models/ar_v5.pt)。"""
    p = ckpt or os.environ.get('AR_MODEL') or CKPT_PATH
    if not os.path.exists(p): p = os.path.join(dc.W, 'tmp', 'ar_v3.pt')
    return ac.load_ar(p)


def standardize(style, ck):
    """原始曲风 → z 分数 (模型训练时用的就是 z 分数)"""
    return (np.asarray(style, float) - np.asarray(ck['mu'])) / np.asarray(ck['sd'])


def style_bucket(z):
    """z: 已标准化曲风 → 0..3: (dxmed 高于训练均值?)*2 + (reuse8 高于训练均值?)"""
    z = np.asarray(z, float); return int(z[0] > 0) * 2 + int(z[2] > 0)


def bin_of(d): return np.clip(np.searchsorted(EDGES, np.asarray(d, float), side='right') - 1, 0, NB - 1)


class LocalState:
    """因果局部状态 (12): 近 8 次转移里精确重复的次数 (0 / 1 / 2–3 / >=4, 4 档) × 近 8 次带拍距跳变的中位距离 (3 档, 切点 cw)。只用本条之前的位置。"""
    def __init__(self, cw):
        self.cw = (float(cw[0]), float(cw[1])); self.ex = []; self.ad = []

    def index(self):
        c = int(sum(self.ex)); stick = 0 if c == 0 else 1 if c == 1 else 2 if c <= 3 else 3
        w = float(np.median(self.ad)) if self.ad else 0.5 * (self.cw[0] + self.cw[1])
        return stick * 3 + (0 if w < self.cw[0] else 1 if w < self.cw[1] else 2)

    def push(self, x_prev, x_cur, same_beat):
        d = abs(float(x_cur) - float(x_prev))
        self.ex = (self.ex + [int(d < 0.15)])[-8:]
        if not same_beat: self.ad = (self.ad + [d])[-8:]


def state_series(x, b, cw):
    """整谱逐 note 的局部状态 (与采样器里的 LocalState 同一逻辑), 用真谱或生成谱都行"""
    x = np.asarray(x, float); b = np.asarray(b, float); st = np.zeros(len(x), int); ls = LocalState(cw)
    for g in range(len(x)):
        st[g] = ls.index()
        if g >= 1: ls.push(x[g - 1], x[g], bool(abs(b[g] - b[g - 1]) <= 1e-9))
    return st


class Calib:
    def __init__(self, table, cw=(2.5, 4.0), name=''):
        self.table = np.asarray(table, float); self.cw = tuple(float(v) for v in cw); self.name = name

    @classmethod
    def global_(cls, arr, name=''):
        a = np.asarray(arr, float)
        if a.ndim == 3: a = np.broadcast_to(a[None, None], (N_BUCKET, N_STATE, 5, 2, NB))
        return cls(a, name=name)

    def mult(self, st, bk, drag, bins):
        """标量状态 st、曲风桶 bk; drag/bins 为逐 token 数组 [V] → 乘子 [V]"""
        return self.table[bk, st, FTOK, drag, bins]


def load_calib(path=None):
    """默认读 RATIO_PATH (生产表); 环境变量 AR_CALIB 或 path 可指定别的表 (.npy = 旧全局表, .npz = 分表 bundle)"""
    p = path or os.environ.get('AR_CALIB') or RATIO_PATH
    if not os.path.exists(p): p = os.path.join(dc.W, 'tmp', 'eval', 'v3c_ratio.npy')
    if not os.path.exists(p): return None
    if p.endswith('.npz'):
        z = np.load(p, allow_pickle=True); return Calib(z['table'], tuple(z['cw']), name=p)
    return Calib.global_(np.load(p), name=p)


def refs_block(out, refs, s, m_):
    ref_x = np.zeros((ac.L, ac.N_REF)); ref_ok = np.zeros((ac.L, ac.N_REF), bool)
    for i in range(m_):
        for j in range(ac.N_REF):
            k = refs[s + i, j]
            if k >= 0:
                ref_x[i, j] = out[k]; ref_ok[i, j] = True
    return ref_x, ref_ok


def token_positions(i, xs, ctx_x, ref_x):
    """第 i 步所有 token 解析出的位置 [V] (无效 token 的值无所谓, 会先被 mask)"""
    return np.concatenate([
        ctx_x,
        [xs[i - k] if i - k >= 0 else 0.0 for k in range(1, ac.N_LAG + 1)],
        [(ref_x[i, j] + (kk - 8) * ac.NEW_W) for j in range(ac.N_REF) for kk in range(ac.N_OFF)],
        [xs[i - 1] + ac.rel_decode(kk) * ac.NEW_W for kk in range(ac.N_REL)], CELL])


def sample_chart_cal(model, ck, b, t, style, seed, calib=None, temp=1.0, z_seq=None, return_fam=False):
    """b: beats, t: 类型码 (Tap0/Drag1/Hold2/Flick3)。style: 原始 6 维曲风; z_seq: 可选的逐 note 标准化曲风 (覆盖 style)。
    返回位置 x (格); return_fam=True 时再返回逐 note 的 token 家族。calib=None 时退化为未校准的 v3。"""
    z_song = standardize(style, ck); b = np.asarray(b, float); t = np.asarray(t, int)
    n = len(b); RF = ac.rhythm_feats(b, t); refs = ac.rhythm_refs(b, t)
    out = np.zeros(n); fam = np.full(n, -1, int)
    ls = LocalState(calib.cw) if calib is not None else None
    rng = np.random.RandomState(seed); torch.manual_seed(int(rng.randint(1 << 30)))
    for s in range(0, n, ac.L):
        m_ = min(ac.L, n - s); z = z_song if z_seq is None else np.asarray(z_seq[s], float); bk = style_bucket(z)
        CF = dc.ctx_feats(out, b, t); cond = dc.chunk_cond(out, b, t, RF, CF, s, z)
        ctx_x, ctx_ok = ac.ctx_from_cond(cond); ref_x, ref_ok = refs_block(out, refs, s, m_)
        cond_t = torch.from_numpy(cond)[None]; toks = np.full(ac.L, -1, int); xs = np.zeros(ac.L)
        with torch.no_grad():
            for i in range(m_):
                g = s + i
                y = torch.from_numpy(toks)[None]; valid = torch.from_numpy((toks >= 0).astype(np.float32))[None]
                rx = torch.from_numpy(ref_x / 8.0)[None].float(); rk = torch.from_numpy(ref_ok.astype(np.float32))[None]
                logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float(), valid, rx, rk)[0, i].numpy() / temp
                logits[ac.CTX0: ac.CTX0 + ac.C][~ctx_ok] = -1e9
                if i < ac.N_LAG: logits[ac.LAG0 + i: ac.LAG0 + ac.N_LAG] = -1e9
                logits[ac.REF0: ac.REF0 + ac.N_REF * ac.N_OFF][np.repeat(~ref_ok[i], ac.N_OFF)] = -1e9
                p = np.exp(logits - logits.max())
                if calib is not None and (i >= 1 or ctx_ok[-1]):
                    prev = xs[i - 1] if i >= 1 else ctx_x[-1]
                    p = p * calib.mult(ls.index(), bk, DRAG1 if (g >= 1 and t[g] == 1 and t[g - 1] == 1) else DRAG0,
                                       bin_of(np.abs(token_positions(i, xs, ctx_x, ref_x) - prev)))
                p /= p.sum(); tok = int(rng.choice(ac.V, p=p))
                toks[i] = tok; xs[i] = ac.resolve(i, tok, xs, ctx_x, ref_x); fam[g] = ac.token_family(tok)
                if ls is not None and g >= 1: ls.push(out[g - 1], xs[i], bool(abs(b[g] - b[g - 1]) <= 1e-9))
        out[s:s + m_] = xs[:m_]
    return (out, fam) if return_fam else out
