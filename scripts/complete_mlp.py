#!/usr/bin/env python3
"""complete_mlp: 补全模式产品脚本 —— 人排一部分 note (通常每拍最左一条), 旧 MLP 补其余, 每条待补 note 给 top-3 候选。

口径与 tmp/zc5_probe.py 的 A4 相同 (每拍最左一条给定, 其余补全; IN 谱 10 首: 同押 ±1 0.744 / top-3 0.935)。
为什么补全用旧 MLP 而 token 模型只管全自动生成: token 模型的宽双押 ±1 只有 0.16 (v5b), 紧双押 0.68;
  词表里「相对移动」最大 ±3 格, 宽双押只能靠照抄或绝对格子, 模型在新曲上分不清该抄哪个位置 (2026-12-04 实测)。

用法:
  python3 scripts/complete_mlp.py --in 谱面.csv --out 补全.csv [--preview 预览.png] [--look 4]
      输入 csv: beat,type[,multi],x   —— x 有值的是人排的, 留空的由模型补; 同拍内请按从左到右给
      输出 csv: beat,type,x,x_top1,x_top2,x_top3
  python3 scripts/complete_mlp.py --eval [--look 0|4]      # 回归测试: 旧口径 10 首, 组首给定
"""
import argparse, importlib.util, os, sys, numpy as np, pandas as pd, torch

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('s4n', os.path.join(W, 'scripts', 'step4n_softar.py'))
s4n = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s4n)
CEN = s4n.centers(); TYPES = s4n.TYPES
torch.set_num_threads(2)


def ent(t, m, b, at, x): return dict(x=float(x), t=int(t), m=float(m), b=float(b), is_at=float(at))


def _fwd(model, F):
    with torch.no_grad(): return model(torch.from_numpy(np.stack(F))).numpy()


def complete(model, t, m, b, at, known, x_known, look=0, passes=1):
    """逐条因果补全 (已知 note 用人给的位置)。look>0 时再做前视重打分:
    候选 c 的得分 = logP(c|过去) + Σ 后面 look 条里已知 note 的 logP(其所在桶 | 过去含 c)。返回位置与逐条 top-3 桶中心。"""
    n = len(b); xs = np.zeros(n); top = [None] * n; seq = []
    for i in range(n):
        if known[i]: xv = float(x_known[i])
        else:
            seq.append(ent(t[i], m[i], b[i], at, 0.0)); lg = _fwd(model, [s4n.feats_for(seq)])[0]; seq.pop()
            idx = np.argsort(-lg)[:3]; top[i] = [float(CEN[k]) for k in idx]; xv = float(CEN[idx[0]])
        xs[i] = xv; seq.append(ent(t[i], m[i], b[i], at, xv))
    for _ in range(passes if look > 0 else 0):
        for i in range(n):
            if known[i]: continue
            seq = [ent(t[k], m[k], b[k], at, xs[k]) for k in range(n)]
            seq.append(ent(t[i], m[i], b[i], at, 0.0)); lg0 = _fwd(model, [s4n.feats_for(seq[:i + 1])])[0]
            score = torch.log_softmax(torch.from_numpy(lg0), 0).numpy().copy(); F = []; meta = []
            for c in range(len(CEN)):
                seq[i]['x'] = float(CEN[c])
                for j in range(i + 1, min(i + 1 + look, n)):
                    if known[j]: F.append(s4n.feats_for(seq[:j + 1])); meta.append((c, s4n.to_bin(x_known[j])))
            if F:
                LP = torch.log_softmax(torch.from_numpy(_fwd(model, F)), 1).numpy()
                for (c, bj), row in zip(meta, LP): score[c] += row[bj]
            idx = np.argsort(-score)[:3]; top[i] = [float(CEN[k]) for k in idx]; xs[i] = float(CEN[idx[0]])
    return xs, top


def run_eval(look):
    import feel_eval_lib as E, diff_core as dc
    R, bands, charts = E.real_ref(); tr, te = dc.split_songs([c['file'] for c in charts])
    cs = sorted([c for c in charts if c['file'] in te and c['diff'] == 'IN' and 100 <= len(c['x']) <= 700], key=lambda c: len(c['x']))[:10]
    model = s4n.load_model(); h = h15 = t3 = n = 0.0
    for c in cs:
        x, b, t = c['x'], c['b'], c['t']; K = np.r_[True, b[1:] != b[:-1]]
        xs, top = complete(model, t, c['multi'], b, 0.0, K, x, look)
        e = np.abs(xs[~K] - x[~K]); h += float((e <= 1).sum()); h15 += float((e <= 1.5).sum()); n += len(e)
        t3 += float(sum(any(abs(p - x[g]) <= 1 for p in top[g]) for g in np.where(~K)[0]))
    print(f"[回归] 旧口径 10 首, 组首给定, 前视 {look}: 同押 ±1 {h/n:.3f}  ±1.5 {h15/n:.3f}  top-3 {t3/n:.3f}  (同押 {int(n)} 条; 参照 0.744 / 0.935)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp'); ap.add_argument('--out'); ap.add_argument('--preview')
    ap.add_argument('--look', type=int, default=0); ap.add_argument('--passes', type=int, default=1); ap.add_argument('--eval', action='store_true')
    a = ap.parse_args()
    if a.eval: run_eval(a.look); return
    df = pd.read_csv(a.inp)
    if 'x' not in df.columns: df['x'] = np.nan
    df = df.sort_values('beat', kind='stable').reset_index(drop=True)           # 同拍内保持输入顺序 (人从左到右给)
    t = df['type'].map(TYPES).values.astype(int); b = df['beat'].values.astype(float)
    if 'multi' in df.columns: m = df['multi'].values.astype(float)
    else: m = (pd.Series(b).map(pd.Series(b).value_counts()).values > 1).astype(float)
    at = (1.0 if str(df['diff'].iloc[0]).upper() == 'AT' else 0.0) if 'diff' in df.columns else 0.0
    known = df['x'].notna().values
    if not known.any(): raise SystemExit('输入里至少要有一条 note 给了 x')
    xk = df['x'].fillna(0.0).values.astype(float)
    xs, top = complete(s4n.load_model(), t, m, b, at, known, xk, a.look, a.passes)
    out = pd.DataFrame(dict(beat=df['beat'].values, type=df['type'].values, x=xs))
    for k in range(3): out[f'x_top{k+1}'] = [top[i][k] if top[i] is not None else np.nan for i in range(len(out))]
    out.loc[known, ['x_top1', 'x_top2', 'x_top3']] = np.nan
    out.to_csv(a.out, index=False)
    print(f"已写出 {a.out}（{len(out)} 行; 人排 {int(known.sum())} 条, 模型补 {int((~known).sum())} 条, 每条带 top-3 候选）")
    if a.preview:
        _c = importlib.util.spec_from_file_location('cg', os.path.join(W, 'chartgen.py')); cg = importlib.util.module_from_spec(_c); _c.loader.exec_module(cg)
        cg.draw_preview(out.rename(columns={'x': 'match_x'}), a.preview); print(f"预览图已写出 {a.preview}")


if __name__ == '__main__':
    main()
