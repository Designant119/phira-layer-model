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
import feel_metrics as M

EDGES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 16.001])
NB = len(EDGES) - 1
CELL = ac.new_x(np.arange(ac.N_NEW))
N_BUCKET, N_STATE = 4, 12
# 生产默认 (2026-12-19): v5d —— 修完 Flick 双瓣后: 新 feel_real + 重建 diff_chunks(新 mu/sd) + 重训 + sweep 校准表 v5ds_bundle.npz; own 曲风表 45 首新门 1.000。
# (v5c = 老 mu/sd 版, 同口径 own 表 45 首新门 0.977; v5b 更旧, 数据带 Flick 假音)
# 旧版: v5b + v5bs_bundle.npz (数据带 Flick 假音); 更旧: ar_v3.pt + v3s_bundle.npz (v3 过拟合, 测试块 CE 4.85)
RATIO_PATH = os.path.join(dc.W, 'models', 'v5ds_bundle.npz')
CKPT_PATH = os.path.join(dc.W, 'models', 'ar_v5d.pt')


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
    """默认 CKPT_PATH (生产: models/ar_v5d.pt); 环境变量 AR_MODEL 或 ckpt 可指定别的检查点。"""
    p = ckpt or os.environ.get('AR_MODEL') or CKPT_PATH
    if not os.path.exists(p): p = os.path.join(dc.W, 'tmp', 'ar_v3.pt')
    return ac.load_ar(p)


def standardize(style, ck):
    """原始曲风 → z 分数 (模型训练时用的就是 z 分数)。维数必须与检查点一致 (旧 6 维, v6 起 8 维)"""
    style = np.asarray(style, float)
    if len(style) != len(np.asarray(ck['mu'])): raise ValueError(f'曲风是 {len(style)} 维, 模型要 {len(np.asarray(ck["mu"]))} 维')
    return (style - np.asarray(ck['mu'])) / np.asarray(ck['sd'])


def own_style(x, b, t, ck):
    """一张谱自己的曲风向量 (原始值), 维数跟着检查点走: 6 维模型给 6 维, v6 (n_style=8) 给 8 维 (drag 两维缺失时用检查点里的填充值)"""
    if ck.get('n_style', ac.SB) == 8: return M.song_traits8(x, b, t, ck.get('fill', (1.28, 0.14)))
    return M.song_traits(x, b, t)


def style_bucket(z, drag_bit=False):
    """z: 已标准化曲风 → 曲风桶 0..3: (dxmed 高于训练均值?)*2 + (reuse8 高于训练均值?);
    drag_bit=True (v6 起) 再加一位 drag 同列率是否高于训练均值 → 0..7"""
    z = np.asarray(z, float); bk = int(z[0] > 0) * 2 + int(z[2] > 0)
    if drag_bit: bk += 4 * int(z[7] > 0)
    return bk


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
    def __init__(self, table, cw=(2.5, 4.0), name='', drag_bit=False):
        """table [曲风桶, 局部状态, 家族, 连续drag, 距离桶]; drag_bit=True 表示曲风桶含 drag 黏度位 (8 桶, 需 8 维曲风模型)"""
        self.table = np.asarray(table, float); self.cw = tuple(float(v) for v in cw); self.name = name; self.drag_bit = bool(drag_bit)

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
        z = np.load(p, allow_pickle=True)
        return Calib(z['table'], tuple(z['cw']), name=p, drag_bit=bool(z['drag_bit']) if 'drag_bit' in z.files else False)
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


def sample_chart_cal(model, ck, b, t, style, seed, calib=None, temp=1.0, z_seq=None, return_fam=False, min_repeat_ms=0.0, ms_per_beat=None,
                     min_tapgap_ms=0.0, tap_sep_ms=230.0, tap_sep_grid=1.0, same_beat_mask=True, sb_min=3.0):
    """b: beats, t: 类型码 (Tap0/Drag1/Hold2/Flick3)。style: 原始 6 维曲风; z_seq: 可选的逐 note 标准化曲风 (覆盖 style)。
    返回位置 x (格); return_fam=True 时再返回逐 note 的 token 家族。calib=None 时退化为未校准的 v3。"""
    z_song = standardize(style, ck); b = np.asarray(b, float); t = np.asarray(t, int)
    drag_bit = bool(calib is not None and calib.drag_bit)
    if drag_bit and len(z_song) < 8: raise ValueError('校准表按 drag 黏度分桶 (8 桶), 需要 8 维曲风的模型 (v6 起); 换模型或换表')
    if calib is not None and calib.table.shape[0] != (8 if drag_bit else 4): raise ValueError(f'校准表形状 {calib.table.shape} 与 drag_bit={drag_bit} 不符')
    n = len(b); RF = ac.rhythm_feats(b, t); refs = ac.rhythm_refs(b, t)
    out = np.zeros(n); fam = np.full(n, -1, int)
    ls = LocalState(calib.cw) if calib is not None else None
    rng = np.random.RandomState(seed); torch.manual_seed(int(rng.randint(1 << 30)))
    for s in range(0, n, ac.L):
        m_ = min(ac.L, n - s); z = z_song if z_seq is None else np.asarray(z_seq[s], float); bk = style_bucket(z, drag_bit)
        CF = dc.ctx_feats(out, b, t); cond = dc.chunk_cond(out, b, t, RF, CF, s, z)
        ctx_x, ctx_ok = ac.ctx_from_cond(cond); ref_x, ref_ok = refs_block(out, refs, s, m_)
        cond_t = torch.from_numpy(cond)[None].to(ac.DEV); toks = np.full(ac.L, -1, int); xs = np.zeros(ac.L)
        with torch.no_grad():
            for i in range(m_):
                g = s + i
                y = torch.from_numpy(toks)[None].to(ac.DEV); valid = torch.from_numpy((toks >= 0).astype(np.float32))[None].to(ac.DEV)
                rx = torch.from_numpy(ref_x / 8.0)[None].float().to(ac.DEV); rk = torch.from_numpy(ref_ok.astype(np.float32))[None].to(ac.DEV)
                logits = model(cond_t, y, torch.from_numpy(xs / 8.0)[None].float().to(ac.DEV), valid, rx, rk)[0, i].cpu().numpy() / temp
                logits[ac.CTX0: ac.CTX0 + ac.C][~ctx_ok] = -1e9
                if i < ac.N_LAG: logits[ac.LAG0 + i: ac.LAG0 + ac.N_LAG] = -1e9
                logits[ac.REF0: ac.REF0 + ac.N_REF * ac.N_OFF][np.repeat(~ref_ok[i], ac.N_OFF)] = -1e9
                p = np.exp(logits - logits.max())
                p_sb_save = None
                if i >= 1 or ctx_ok[-1]:
                    prev = xs[i - 1] if i >= 1 else ctx_x[-1]
                    xt = token_positions(i, xs, ctx_x, ref_x)
                    p[np.abs(xt) > 7.9] = 0.0      # 场地边界: 真谱 |x| <= 7.79; 「先例+偏移」「相对移动」会把位置推出 ±8, 这里屏蔽
                    if calib is not None:
                        p = p * calib.mult(ls.index(), bk, DRAG1 if (g >= 1 and t[g] == 1 and t[g - 1] == 1) else DRAG0, bin_of(np.abs(xt - prev)))
                    # 同拍最小间距 (2026-12-19 修完 Flick 双瓣后重算): 全库 50199 对同拍相邻里 <1.5 格只有 57 对 (0.11%), <2 格 351 对 (0.7%),
                    # 最近 1.74 格; 原 sb_min=0.75 是照污染数据 (把 Flick 一分为二) 定的。sb_min=2.0 时同拍对还会挤在 2–3 格 (bench 392 对, 真谱 23 对);
                    # 提到 3.0 后 bench 0 对落在 2–3 格, 3-4 格/≥4 格 与真谱同形; 45 首新门 1.000 (dxmed 3.75 vs 真谱 3.70)。
                    p_sb_save = None
                    if same_beat_mask and g >= 1 and abs(b[g] - b[g - 1]) <= 1e-9:      # same_beat_mask=False 用于检验「模型自己学会了没有」
                        same = [xs[q] for q in range(i) if abs(b[s + q] - b[g]) <= 1e-9] + [out[j] for j in range(max(0, s - 4), s) if abs(b[j] - b[g]) <= 1e-9]
                        if same:
                            p_sb_save = p.copy()        # 兜底: sb_min 太宽把候选全屏蔽时 (高密同拍多押) 退回屏蔽前
                            p[np.abs(xt[None, :] - np.asarray(same)[:, None]).min(0) < sb_min] = 0.0
                    # 可选 (min_repeat_ms > 0): 最近 G 毫秒内用过的位置, ±0.75 格内不再落 note —— 「同位置至少隔 G 毫秒」。
                    # 真谱自己有 22% 的同位置重复不足 230ms, 所以只作可选项。时间单调, 往回扫到超出 G 为止。
                    if min_repeat_ms > 0 and ms_per_beat is not None and g >= 1:
                        Tms = b[g] * ms_per_beat; q = g - 1; recent = []
                        while q >= 0 and Tms - b[q] * ms_per_beat < min_repeat_ms:
                            recent.append(xs[q - s] if q >= s else out[q]); q -= 1
                        if recent: p[np.abs(xt[None, :] - np.asarray(recent)[:, None]).min(0) < 0.75] = 0.0
                    # 可选 (min_tapgap_ms > 0): 「同列的 Tap→Tap/Hold 至少隔 G ms」—— 本条是 Tap/Hold, 上一条 (不同拍) 是 Tap 且不足 G ms,
                    # 就不许落在上一条那一列 (±0.75 格)。不丢 note, 只挪位置。同拍多押不受影响。
                    if min_tapgap_ms > 0 and ms_per_beat is not None and g >= 1 and t[g] in (0, 2) and t[g - 1] == 0 \
                            and 1e-6 < (b[g] - b[g - 1]) * ms_per_beat < min_tapgap_ms:
                        p[np.abs(xt - prev) < 0.75] = 0.0
                    # 默认开 (tap_sep_ms > 0, 需要 BPM): 时间上贴得很近的 Tap/Hold, 要么完全对齐 (成柱), 要么隔开 >= tap_sep_grid 格 ——
                    # 「错开 0.15–1 格」这一带不落 note。依据 (20 首同节奏): 相邻 Tap/Hold 不足 0.15s 时落在这一带的真谱 1%, 生成谱 7%;
                    # 两条 note 差半格又只差零点几秒, 落下来就像粘在一起又没对齐。只管 Tap/Hold (drag/flick 小步连续移动是正常的),
                    # 同拍多押不算 (真谱紧双押常为 0.889 格)。
                    if tap_sep_ms > 0 and ms_per_beat is not None and g >= 1 and t[g] in (0, 2):
                        Tms = b[g] * ms_per_beat; q = g - 1; near = []
                        while q >= 0 and Tms - b[q] * ms_per_beat < tap_sep_ms:
                            if t[q] in (0, 2) and Tms - b[q] * ms_per_beat > 1e-6: near.append(xs[q - s] if q >= s else out[q])
                            q -= 1
                        if near:
                            dmin = np.abs(xt[None, :] - np.asarray(near)[:, None]).min(0)
                            p[(dmin >= 0.15) & (dmin < tap_sep_grid)] = 0.0
                if p_sb_save is not None and not (p.sum() > 0): p = p_sb_save
                p /= p.sum(); tok = int(rng.choice(ac.V, p=p))
                toks[i] = tok; xs[i] = ac.resolve(i, tok, xs, ctx_x, ref_x); fam[g] = ac.token_family(tok)
                if ls is not None and g >= 1: ls.push(out[g - 1], xs[i], bool(abs(b[g] - b[g - 1]) <= 1e-9))
        out[s:s + m_] = xs[:m_]
    return (out, fam) if return_fam else out
