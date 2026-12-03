"""ar_core_cal: v3 自回归 token 生成器 + 生成端分布校准（按家族 × 是否连续 drag 分表）。

校准表 shape [5 家族, 2 是否连续drag, 10 个 |dx| 桶]，比值来自真谱直方图 / 模型直方图。
用法:
    import ar_core_cal as acc
    m, ck = acc.load()
    x = acc.sample_chart_cal(m, ck, b, t, style, seed, acc.load_calib())
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ar_core as ac
import diff_core as dc

EDGES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 16.001])
NB = len(EDGES) - 1
CELL = ac.new_x(np.arange(ac.N_NEW))
RATIO_PATH = os.path.join(dc.W, 'models', 'v3c_ratio.npy')
CKPT_PATH = os.path.join(dc.W, 'models', 'ar_v3.pt')


def fam_of_tokens():
    f = np.zeros(ac.V, int)
    f[ac.REF0:ac.REL0] = 2
    f[ac.REL0:ac.NEW0] = 3
    f[ac.NEW0:] = 4
    f[ac.CTX0 + ac.C:ac.REF0] = 1
    return f


FTOK = fam_of_tokens()


def load(ckpt=None):
    p = ckpt or CKPT_PATH
    if not os.path.exists(p): p = os.path.join(dc.W, 'tmp', 'ar_v3.pt')
    return ac.load_ar(p)


def load_calib(path=None):
    p = path or os.environ.get('AR_CALIB') or RATIO_PATH
    if not os.path.exists(p):
        p = os.path.join(dc.W, 'tmp', 'eval', 'v3c_ratio.npy')
    return np.load(p) if os.path.exists(p) else None


def refs_block(out, refs, s, m_):
    ref_x = np.zeros((ac.L, ac.N_REF)); ref_ok = np.zeros((ac.L, ac.N_REF), bool)
    for i in range(m_):
        for j in range(ac.N_REF):
            k = refs[s + i, j]
            if k >= 0:
                ref_x[i, j] = out[k]; ref_ok[i, j] = True
    return ref_x, ref_ok


def sample_chart_cal(model, ck, b, t, style, seed, calib=None, temp=1.0):
    """b: beats, t: 类型码 (Tap0/Drag1/Hold2/Flick3), style: 已归一化 6 维（同 ar_core.sample_chart_ar）。
    返回位置 x（格）。calib=None 时退化为未校准的 v3。"""
    st = np.asarray(style, float)
    n = len(b); RF = ac.rhythm_feats(b, t); refs = ac.rhythm_refs(b, t)
    out = np.zeros(n)
    rng = np.random.RandomState(seed); torch.manual_seed(int(rng.randint(1 << 30)))
    for s in range(0, n, ac.L):
        m_ = min(ac.L, n - s); CF = dc.ctx_feats(out, b, t); cond = dc.chunk_cond(out, b, t, RF, CF, s, st)
        ctx_x, ctx_ok = ac.ctx_from_cond(cond); ref_x, ref_ok = refs_block(out, refs, s, m_)
        cond_t = torch.from_numpy(cond)[None]; toks = np.full(ac.L, -1, int); xs = np.zeros(ac.L)
        with torch.no_grad():
            for i in range(m_):
                y = torch.from_numpy(toks)[None]; valid = torch.from_numpy((toks >= 0).astype(np.float32))[None]
                rx = torch.from_numpy(ref_x / 8.0)[None].float(); rk = torch.from_numpy(ref_ok.astype(np.float32))[None]
                logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float(), valid, rx, rk)[0, i].numpy() / temp
                logits[ac.CTX0: ac.CTX0 + ac.C][~ctx_ok] = -1e9
                if i < ac.N_LAG:
                    logits[ac.LAG0 + i: ac.LAG0 + ac.N_LAG] = -1e9
                logits[ac.REF0: ac.REF0 + ac.N_REF * ac.N_OFF][np.repeat(~ref_ok[i], ac.N_OFF)] = -1e9
                p = np.exp(logits - logits.max())
                if calib is not None and (i >= 1 or ctx_ok[-1]):
                    prev = xs[i - 1] if i >= 1 else ctx_x[-1]
                    xt = np.concatenate([
                        ctx_x,
                        [xs[i - k] if i - k >= 0 else 0.0 for k in range(1, ac.N_LAG + 1)],
                        [(ref_x[i, j] + (kk - 8) * ac.NEW_W) for j in range(ac.N_REF) for kk in range(ac.N_OFF)],
                        [xs[i - 1] + ac.rel_decode(kk) * ac.NEW_W for kk in range(ac.N_REL)],
                        CELL])
                    b_ = np.clip(np.searchsorted(EDGES, np.abs(xt - prev), side='right') - 1, 0, NB - 1)
                    d_ = int(t[s + i] == 1 and s + i >= 1 and t[s + i - 1] == 1)
                    p = p * calib[FTOK, d_, b_]
                p /= p.sum(); tok = int(rng.choice(ac.V, p=p))
                toks[i] = tok; xs[i] = ac.resolve(i, tok, xs, ctx_x, ref_x)
        out[s:s + m_] = xs[:m_]
    return out
