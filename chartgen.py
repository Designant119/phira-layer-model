#!/usr/bin/env python3
"""chartgen —— Phi 谱面草稿生成器（命令行工具）

用法：
    python3 chartgen.py --rhythm 节奏.csv --out 谱面.csv [--preview 预览.png] [--tries 4] [--seed 0]

节奏.csv 至少需要两列：
    beat   note 的时间（拍）
    type   类型，取值 Tap / Drag / Hold / Flick
可选列：
    multi  是否多押（0/1，缺省 0）

输出：
    谱面.csv    beat,type,match_x  （只给节奏，位置由模型采样生成 + 分位校准）
    --preview   给定则输出一张谱面预览图

注意：本工具只用 chartimg 提取的数据训练出的模型，不依赖任何官谱 json。
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("s4n", os.path.join(HERE, "scripts", "step4n_softar.py"))
s4n = importlib.util.module_from_spec(spec); spec.loader.exec_module(s4n)

TYPES = s4n.TYPES
CEN = s4n.centers()


def load_prior():
    df = pd.read_csv(os.path.join(HERE, "step3_notes_dedup.csv"), usecols=["x"])
    return np.sort(df["x"].values.astype(np.float32))


def feats_for_global(seq):
    """103 维版：严格按 step4p_global.build 的顺序（上一组在同组之前），末尾 4 维全局幅度。
    99 维版（s4n.feats_for）的同组/上一组顺序是反的，所以两套特征不能混用。"""
    n = len(seq); i = n - 1
    f = []
    for j in range(1, K_ + 1):
        if i - j >= 0:
            k = i - j
            f += [seq[k]['x'] / 8, seq[k]['t'] == 0, seq[k]['t'] == 1, seq[k]['t'] == 2, seq[k]['t'] == 3,
                  seq[k]['m'], min(seq[i]['b'] - seq[k]['b'], 8.0) / 8.0, float(seq[i]['b'] == seq[k]['b'])]
        else:
            f += [0, 0, 0, 0, 0, 0, 1.0, 0]
    hist = [s['x'] for s in seq[max(0, i - 4):i]]
    cur = seq[i]
    f += [cur['t'] == 0, cur['t'] == 1, cur['t'] == 2, cur['t'] == 3,
          min(cur['b'] - seq[i - 1]['b'], 8.0) / 8.0 if i >= 1 else 1.0,
          float(cur['b'] == seq[i - 1]['b']) if i >= 1 else 0.0, cur['is_at'],
          (sum(hist) / len(hist)) / 8 if hist else 0.0,
          (float(np.std(hist)) if hist else 0.0) / 8]
    pv = None
    for k in range(i - 1, -1, -1):
        if seq[k]['t'] == cur['t']:
            pv = seq[k]; break
    if pv:
        f += [pv['x'] / 8, min(cur['b'] - pv['b'], 8.0) / 8.0]
    else:
        f += [0.0, 1.0]
    f += [(seq[i - 1]['x'] - seq[i - 2]['x']) / 8 if i >= 2 else 0.0,
          (seq[i - 2]['x'] - seq[i - 3]['x']) / 8 if i >= 3 else 0.0]
    f += [(cur['b'] % 4.0) / 4.0, (cur['b'] * 4.0) % 1.0]
    gs = i
    while gs > 0 and seq[gs - 1]['b'] == seq[i]['b']:
        gs -= 1
    if gs > 0:
        ps = gs
        while ps > 0 and seq[ps - 1]['b'] == seq[gs - 1]['b']:
            ps -= 1
        px = [s['x'] for s in seq[ps:gs]]
        f += [sum(px) / len(px) / 8, min(px) / 8, max(px) / 8, (max(px) - min(px)) / 8,
              min(len(px), 4) / 4.0, min(cur['b'] - seq[gs - 1]['b'], 8.0) / 8.0]
    else:
        f += [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    prevs = [s['x'] for s in seq[gs:i]]
    if prevs:
        f += [prevs[-1] / 8, prevs[0] / 8, min(prevs) / 8, max(prevs) / 8, (max(prevs) - min(prevs)) / 8]
    else:
        f += [0.0] * 5
    f += [min(i - gs, 4) / 4.0]
    pad = [0.0] * 4; pads = [0.0] * 4
    for kk in range(min(4, len(prevs))):
        pad[kk] = prevs[-1 - kk] / 8; pads[kk] = 1.0
    f += pad + pads
    allx = [s['x'] for s in seq[:i]]
    if allx:
        hx = np.abs(np.array(allx, dtype=np.float64))
        f += [min(len(seq), 1200) / 1200.0, float(hx.mean()) / 8.0,
              float(np.percentile(hx, 90)) / 8.0, float(hx.max()) / 8.0]
    else:
        f += [0.0, 0.0, 0.0, 0.0]
    return np.array(f, dtype=np.float32)


K_ = 8


def load_model_any(path):
    """按权重文件第一层宽度自动选 99 或 103 维，返回 (model, 特征函数)。"""
    sd = torch.load(path, map_location='cpu')
    wk = [k for k in sd if k.endswith('.weight')]
    inw = int(sd[wk[0]].shape[1]); outc = int(sd[wk[-1]].shape[0])
    model = torch.nn.Sequential(torch.nn.Linear(inw, 384), torch.nn.ReLU(), torch.nn.Dropout(0.15),
                                torch.nn.Linear(384, 384), torch.nn.ReLU(), torch.nn.Dropout(0.15),
                                torch.nn.Linear(384, outc))
    model.load_state_dict(sd); model.eval()
    fn = feats_for_global if inw == 103 else s4n.feats_for
    print(f"模型 {os.path.basename(path)}: 输入 {inw} 维 / 输出 {outc} 类 → 用 {'103' if inw == 103 else '99'} 维特征", flush=True)
    return model, fn


def hist_of(x, lo=-8.0, hi=8.0, w=0.5):
    n = int((hi - lo) / w)
    idx = np.clip(((np.asarray(x) - lo) // w).astype(int), 0, n - 1)
    h = np.bincount(idx, minlength=n).astype(float)
    return h / h.sum()


def quantile_match(gen, prior):
    r = np.argsort(np.argsort(gen)).astype(float) / max(len(gen) - 1, 1)
    idx = np.clip((r * (len(prior) - 1)).astype(int), 0, len(prior) - 1)
    return prior[idx]


def gen_once(rows, model, prior, seed, reuse=0.8, mem=12, repel=1.0, pcopy=0.4, feat_fn=None):
    """reuse: 位置复用强度。真谱 0.5 格桶唯一率只有 0.05，谱师大量反复用同一批位置；
    reuse>0 时对"最近 mem 个 note 用过的位置"加概率加成，让草稿也长出竖条。"""
    rng = np.random.RandomState(seed)
    preds, seq, used, ut, gx, last_b = [], [], [], [], [], None
    for i, r in enumerate(rows):
        if r["b"] != last_b:
            gx = []; last_b = r["b"]
        if i == 0:
            x0 = float(rng.choice(np.arange(-8, 8, 0.5), p=hist_of(prior)))
            seq.append(dict(x=x0, t=r["t"], m=float(r["m"]), b=float(r["b"]), is_at=r["at"]))
            preds.append(x0); used.append(x0); ut.append(r["t"]); gx.append(x0); continue
        # copy 头：按概率直接复制最近窗口里同类型的一条真实用过的位置
        if pcopy > 0 and used and rng.rand() < pcopy:
            cand = [j for j in range(max(0, len(used) - mem), len(used)) if ut[j] == r["t"]]
            if not cand:
                cand = list(range(max(0, len(used) - mem), len(used)))
            seq.append(dict(x=preds[-1], t=r["t"], m=float(r["m"]), b=float(r["b"]), is_at=r["at"]))
            f0 = (feat_fn or s4n.feats_for)(seq)
            with torch.no_grad():
                l0 = model(torch.from_numpy(f0[None, :]))[0]
            p0 = torch.softmax(l0, 0).numpy()
            seq.pop()
            # 用模型自己的概率挑最像的那一条（zcode 实测：±1 0.177→0.462，远超随机挑）
            sc = [float(p0[int(np.argmin(np.abs(CEN - used[j])))]) for j in cand]
            xc = float(used[cand[int(np.argmax(sc))]])
            seq.append(dict(x=xc, t=r["t"], m=float(r["m"]), b=float(r["b"]), is_at=r["at"]))
            preds.append(xc); used.append(xc); ut.append(r["t"]); gx.append(xc); continue
        seq.append(dict(x=preds[-1], t=r["t"], m=float(r["m"]), b=float(r["b"]), is_at=r["at"]))
        f = (feat_fn or s4n.feats_for)(seq)
        with torch.no_grad():
            lg = model(torch.from_numpy(f[None, :]))[0]
        p = torch.softmax(lg, 0).numpy()
        if reuse > 0 and used:
            recent = np.array(used[-mem:])
            bonus = np.exp(-np.abs(CEN[:, None] - recent[None, :]) / 0.45).max(1)
            p = p * (1.0 + reuse * bonus)
        if repel > 0 and gx:
            # 组内排斥：同押的 note 被推离同组已选位置，真谱组内跨度约 5.2 格
            p = p * np.exp(np.abs(CEN[:, None] - np.array(gx)[None, :]).min(1) / repel)
        p = p / p.sum()
        k = rng.choice(len(CEN), p=p)
        preds.append(float(CEN[k]) + rng.uniform(-0.5, 0.5))
        seq[-1]["x"] = preds[-1]          # 关键：把本条预测写回历史，否则下一步读到的是上上条
        used.append(preds[-1]); ut.append(r["t"]); gx.append(preds[-1])
    return np.array(preds)


def target_dx(n_note, all_df):
    """按 note 数找训练集里相近密度的曲子，取它们 |dx| 中位的中位数当目标。"""
    all_df = all_df.sort_values(["file", "beat", "x"])
    vals = []
    for f, g in all_df.groupby("file"):
        n = len(g)
        if 0.7 * n_note <= n <= 1.4 * n_note:
            vals.append(np.median(np.abs(np.diff(g["x"].values)))
                        if n > 2 else np.nan)
    return float(np.nanmedian(vals)) if vals else None


def linear_scale(gen, prior):
    """线性缩放幅度：保持相对位置（复用结构不破坏），只把 |x| 均值拉到先验水平。"""
    cur = np.abs(gen).mean()
    tgt = np.abs(prior).mean()
    if cur < 1e-6:
        return gen
    return gen * (tgt / cur)


def parse_rhythm(path):
    df = pd.read_csv(path)
    miss = {"beat", "type"} - set(df.columns)
    if miss:
        raise SystemExit(f"节奏文件缺少列: {', '.join(sorted(miss))}")
    bad = set(df["type"]) - set(TYPES)
    if bad:
        raise SystemExit(f"未知类型: {bad}（只接受 Tap/Drag/Hold/Flick）")
    at = 1.0 if str(df.get("diff", pd.Series([""])).iloc[0]).upper() == "AT" else 0.0
    df = df.sort_values(["beat", "type"]).reset_index(drop=True)
    df["t"] = df["type"].map(TYPES)
    df["m"] = df["multi"].astype(float) if "multi" in df.columns else 0.0
    df["b"] = df["beat"].astype(float)
    df["at"] = at
    return df


def draw_preview(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    COL = {"Tap": "#26C6F0", "Drag": "#F5C242", "Hold": "#7FE0C8", "Flick": "#FD2871"}
    fig, ax = plt.subplots(figsize=(6.5, 9))
    for t in COL:
        m = (out["type"] == t).values
        ax.scatter(out["match_x"][m], out["beat"][m], s=6, c=COL[t], label=t, linewidths=0)
    ax.set_xlim(-8.2, 8.2); ax.set_ylim(out["beat"].max() + 2, -2)
    ax.axvline(0, color="#888", lw=0.7, ls=":")
    ax.set_xlabel("x 位置（格）"); ax.set_ylabel("beat（时间）")
    ax.set_title("生成谱面草稿", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    plt.tight_layout(); plt.savefig(path, dpi=150)
    print(f"预览图已写出 {path}")


def rhythm_gap_filter(df, gap_ms, bpm):
    """节奏过滤: 与上一个保留拍相隔 >= gap_ms 的拍才保留; 同一拍的 note (多押) 整组保留或整组去掉。
    真谱本身大量违反这类间隔 (相邻 note 时刻差中位 121ms, 82% 不足 230ms), 所以只作为可选项。"""
    msb = 60000.0 / bpm; beats = df["beat"].values; keep = []; last = None
    for v in np.unique(beats):
        if last is None or (v - last) * msb >= gap_ms - 1e-9: keep.append(v); last = v
    kp = np.isin(beats, keep)
    return df[kp].reset_index(drop=True), int((~kp).sum())


def tapgap_filter(df, gap_ms, bpm):
    """「Tap 后面紧跟 Tap 或 Hold, 至少隔 gap_ms」—— 只管 Tap→Tap 和 Tap→Hold, 不管 drag / flick。
    规则 (按时间顺序逐条扫描):
      - 多押拍 (同一拍多于一条 note) 整组保留, 从不过滤;
      - 单 note 拍上的 Tap 或 Hold, 若它前面最近一条【保留下来】的 note (不同拍) 是 Tap, 且间隔 < gap_ms, 丢掉这一条;
      - Drag / Flick 永远不丢, 也不算作「前面那条 Tap」;
      - 丢掉一条后, 后面的 note 接着和更早那条保留的 Tap 比 (连锁)。
    真谱 85% 的相邻 Tap→Tap/Hold 不足 230ms (387 张谱只有 1 张满足), 所以只作可选项。"""
    msb = 60000.0 / bpm; beats = df["beat"].values; tc = df["t"].values
    cnt = pd.Series(beats).value_counts(); keep = np.ones(len(df), bool)
    prev_t = None; prev_is_tap = False
    for i in range(len(df)):
        tim = beats[i] * msb; single = cnt[beats[i]] == 1
        if single and tc[i] in (0, 2) and prev_is_tap and tim > prev_t and tim - prev_t < gap_ms - 1e-9:
            keep[i] = False; continue                      # 丢掉: 不更新「前一条」
        prev_t = tim; prev_is_tap = (tc[i] == 0)
    return df[keep].reset_index(drop=True), int((~keep).sum())


def run_token(a, df):
    """token 自回归引擎 (默认 v5b, 见 ar_core_cal.CKPT_PATH) + 分表校准, 按新门选候选。"""
    import importlib
    acc = importlib.import_module("ar_core_cal")
    import feel_eval_lib as E
    m, ck = acc.load(); calib = acc.load_calib(); styles = ck["style_table"]
    R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts)
    b = df["beat"].values.astype(float); t = df["t"].values.astype(int)
    msb = (60000.0 / a.bpm) if a.bpm > 0 else None            # 每拍毫秒数, 只有开了时间类约束才需要
    tap_sep = 0.0 if a.no_tap_separation else 230.0     # 近距 Tap/Hold 要么对齐要么隔开 (默认开, 需要 BPM)
    kw = dict(min_repeat_ms=a.min_repeat_ms, min_tapgap_ms=a.min_tapgap_samecol_ms, ms_per_beat=msb, tap_sep_ms=tap_sep)
    rng = np.random.RandomState(a.seed); cands = []
    print(f"节奏: {len(df)} note, 共 {df['beat'].nunique()} 个时刻（引擎 token: {os.path.basename(acc.CKPT_PATH)} + {os.path.basename(acc.RATIO_PATH) if calib is not None else '无校准'}）"
          + (f"；相邻拍 >= {a.min_gap_ms:.0f} ms" if a.min_gap_ms > 0 else "") + (f"；同位置重复 >= {a.min_repeat_ms:.0f} ms" if a.min_repeat_ms > 0 else "")
          + (f"；同列 Tap→Tap/Hold >= {a.min_tapgap_samecol_ms:.0f} ms" if a.min_tapgap_samecol_ms > 0 else "")
          + ("" if (tap_sep > 0 and msb) else "；未提供 BPM, 「近距 Tap 要么对齐要么隔开」不生效" if tap_sep > 0 else ""), flush=True)
    for s in range(a.tries):
        st = styles[rng.randint(len(styles))][2]
        x = acc.sample_chart_cal(m, ck, b, t, st, a.seed * 100 + s, calib, **kw)
        mm = E.metrics_of(x, b, t, pooled); j = E.judge(mm, bands)
        ok = bool(j["gates"].get("new_pass", False))
        cands.append((ok, x, mm))
        print(f"  候选 {s}: 新门 {'过' if ok else '没过'} | |dx| {mm['dxmed']:.2f} 同列率 {mm['dsame']:.2f} 近列率 {mm['dtight']:.2f}", flush=True)
    oks = [c for c in cands if c[0]]
    if a.min_repeat_ms > 0 or a.min_tapgap_samecol_ms > 0:
        # 解码期的时间约束是用户取向, 与真谱统计相悖: 新门不适用, 直接取第一个候选
        pick = cands[0]
        print("注意: 解码期时间约束已开 (--min-repeat-ms / --min-tapgap-samecol-ms), 新门按真谱统计设定、在此不适用, 取第一个候选")
    else:
        pick = oks[0] if oks else max(cands, key=lambda c: c[2]["dxmed"])
    x, mm = pick[1], pick[2]
    out = pd.DataFrame(dict(beat=df["beat"].values, type=df["type"].values, match_x=x))
    out.to_csv(a.out, index=False)
    print(f"\n已写出 {a.out}（{len(out)} 行）候选 {len(cands)} 个，过新门 {len(oks)} 个")
    print(f"生成结果: mean|x| {np.abs(x).mean():.2f} |dx| 中位 {np.median(np.abs(np.diff(x))):.2f} drag步长 {mm['dstep']:.2f} 同列 {mm['dsame']:.2f}")
    if a.preview:
        draw_preview(out, a.preview)


def main():
    ap = argparse.ArgumentParser(description="Phi 谱面草稿生成器")
    ap.add_argument("--rhythm", required=True, help="节奏 csv（beat,type[,multi][,bpm]）")
    ap.add_argument("--out", default="chart_out.csv", help="输出谱面 csv")
    ap.add_argument("--preview", default=None, help="可选：输出预览图 png")
    ap.add_argument("--tries", type=int, default=4, help="采样次数，取过新门的第一版")
    ap.add_argument("--min-gap-ms", type=float, default=0.0,
                    help="可选：相邻两拍的击打时刻至少隔这么多毫秒（不足的拍整组去掉，同拍多押保留）。需要 --bpm 或节奏 csv 的 bpm 列。"
                         "注意真谱 82%% 的相邻转移不足 230ms，开了会少一半 note；默认关")
    ap.add_argument("--min-repeat-ms", type=float, default=0.0,
                    help="可选：同一位置（±0.75 格）上两条 note 的击打时刻至少隔这么多毫秒（解码时屏蔽落进这个范围的 token）。需要 BPM；默认关")
    ap.add_argument("--bpm", type=float, default=0.0, help="曲子 BPM（时间类规则要用；不填则读节奏 csv 的 bpm 列）")
    ap.add_argument("--no-tap-separation", action="store_true",
                    help="关闭默认规则「230ms 内的 Tap/Hold 要么对齐、要么隔开至少 1 格」")
    ap.add_argument("--min-tapgap-ms", type=float, default=0.0,
                    help="可选：Tap 后面紧跟的 Tap / Hold 至少隔这么多毫秒（只管 Tap→Tap、Tap→Hold，不管 drag / flick）。"
                         "节奏过滤: 单 note 拍上太近的那条 Tap/Hold 丢掉，多押拍整组保留。真谱 85%% 的这类对不足 230ms，开了会丢很多 tap；默认关")
    ap.add_argument("--min-tapgap-samecol-ms", type=float, default=0.0,
                    help="可选：同列的 Tap→Tap/Hold 至少隔这么多毫秒。不丢 note，解码时把太近的那条 Tap/Hold 挪出这一列（±0.75 格）。"
                         "真谱同列的这类对 76%% 不足 230ms；默认关")
    ap.add_argument("--reuse", type=float, default=0.8, help="位置复用强度（0 关闭；真谱桶唯一率约 0.05）")
    ap.add_argument("--repel", type=float, default=1.0, help="组内排斥强度（0 关闭；真谱多押跨度约 5.2 格）")
    ap.add_argument("--pcopy", type=float, default=0.4, help="复制历史位置的概率（真谱 8 条内精确复用 0.63）")
    ap.add_argument("--match", choices=["scale", "quantile", "none"], default="scale",
                    help="幅度校准方式：scale=线性缩放（默认，保复用）、quantile=分位匹配（旧版，吃复用）、none=不校准")
    ap.add_argument("--autotune", action="store_true", help="自动挑 reuse，让 |dx| 贴近同密度真谱")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=os.path.join(HERE, "tmp", "mlp_prevgroup_best.pt"),
                    help="权重路径（99/103 维自动适配）")
    ap.add_argument("--engine", choices=["token", "mlp"], default="token",
                    help="token=自回归 token 模型 + 分表校准 (生产版, 默认); mlp=旧 103 维模型 + 三条手写规则 (会黏, 只留作对照)")
    a = ap.parse_args()

    df = parse_rhythm(a.rhythm)
    if a.bpm <= 0 and "bpm" in df.columns and df["bpm"].notna().any(): a.bpm = float(df["bpm"].dropna().iloc[0])
    if (a.min_gap_ms > 0 or a.min_repeat_ms > 0 or a.min_tapgap_ms > 0 or a.min_tapgap_samecol_ms > 0) and a.bpm <= 0:
        raise SystemExit("时间类约束 (--min-gap-ms / --min-repeat-ms / --min-tapgap-ms / --min-tapgap-samecol-ms) 需要 BPM：加 --bpm，或在节奏 csv 里放一列 bpm")
    if a.min_gap_ms > 0:
        df, dropped = rhythm_gap_filter(df, a.min_gap_ms, a.bpm)
        print(f"节奏过滤（相邻拍 >= {a.min_gap_ms:.0f} ms，BPM {a.bpm:.0f}）: 去掉 {dropped} 条 note，剩 {len(df)} 条", flush=True)
    if a.min_tapgap_ms > 0:
        df, dropped = tapgap_filter(df, a.min_tapgap_ms, a.bpm)
        print(f"节奏过滤（Tap→Tap/Hold >= {a.min_tapgap_ms:.0f} ms，BPM {a.bpm:.0f}；多押拍整组保留，只丢单 note 拍上离前一条 Tap 太近的 Tap/Hold）: 去掉 {dropped} 条 note，剩 {len(df)} 条", flush=True)
    if a.engine == "token":
        run_token(a, df); return
    rows = df.to_dict("records")
    prior = load_prior()
    model, feat_fn = load_model_any(a.model)

    print(f"节奏: {len(df)} note, 共 {df['beat'].nunique()} 个时刻", flush=True)
    best = None
    for s in range(a.tries):
        pr = gen_once(rows, model, prior, seed=a.seed + s, reuse=a.reuse, repel=a.repel, pcopy=a.pcopy, feat_fn=feat_fn)
        tv = 0.5 * np.abs(hist_of(pr) - hist_of(prior)).sum()
        print(f"  候选 {s}: 与先验 TV {tv:.3f}", flush=True)
        if best is None or tv < best[0]:
            best = (tv, pr)

    if a.autotune:
        ref = target_dx(len(df), pd.read_csv(os.path.join(HERE, "step3_notes_dedup.csv")))
        if ref:
            cands = {}
            for lam in (0.0, 0.5, 1.0, 2.0, 3.0):
                b2 = None
                for s2 in range(2):
                    p2 = gen_once(rows, model, prior, seed=a.seed + 100 + s2, reuse=lam, repel=a.repel, pcopy=a.pcopy, feat_fn=feat_fn)
                    tv2 = 0.5 * np.abs(hist_of(p2) - hist_of(prior)).sum()
                    if b2 is None or tv2 < b2[0]:
                        b2 = (tv2, p2)
                q2 = quantile_match(b2[1], prior)
                cands[lam] = (float(np.median(np.abs(np.diff(q2)))), tv2, q2)
                print(f"  ref|dx|={ref:.2f}  reuse={lam}: |dx|={cands[lam][0]:.2f} TV={tv2:.3f}", flush=True)
            pick = min(cands.items(), key=lambda kv: abs(kv[1][0] - ref))
            print(f"  → 选 reuse={pick[0]}")
            pr = pick[1][2]
        else:
            pr = quantile_match(best[1], prior)
    else:
        if a.match == "scale":
            pr = linear_scale(best[1], prior)
        elif a.match == "quantile":
            pr = quantile_match(best[1], prior)
        else:
            pr = best[1]
    out = pd.DataFrame(dict(beat=df["beat"].values, type=df["type"].values, match_x=pr))
    out.to_csv(a.out, index=False)
    print(f"\n已写出 {a.out}（{len(out)} 行）")
    def _r8(x):
        o = []
        for i in range(len(x)):
            w = np.concatenate([x[max(0, i - 4):i], x[i + 1:i + 5]])
            o.append(float(np.min(np.abs(w - x[i])) < 0.15) if len(w) else 0)
        return float(np.mean(o))
    print(f"生成结果: mean|x| {np.abs(pr).mean():.2f}  |x|<=2 占比 {(np.abs(pr)<=2).mean():.3f}  "
          f"|dx| 中位 {np.median(np.abs(np.diff(pr))):.2f}  8条内复用 {_r8(pr):.3f}")
    print("参考：真谱 8 条内复用平均 0.53、范围 0.28~0.83；复用偏低就调大 --pcopy，偏高就调小")

    if a.preview:
        draw_preview(out, a.preview)


if __name__ == "__main__":
    main()
