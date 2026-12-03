#!/usr/bin/env python
"""ar_eval_ckpt: 同一把尺子量任意 token 检查点 (EMA 权重)。
  (1) 块上的 teacher-forced 指标: 训练曲的块 (模型见过) vs 测试曲的块 (没见过) —— 看过拟合
  (2) 旧口径 10 首补全 (每拍最左一条给定, 未校准): 同押 ±1 / top-3   [旧 MLP 同口径: 0.744 / 0.935]
  (3) 20 首未校准自由生成: 新门通过 + 关键统计
用法: python3 scripts/ar_eval_ckpt.py models/ar_v3.pt models/ar_v5.pt      → 打印对比表, 存 tmp/eval/ckpt_eval.json
"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(2)
import ar_core as ac, ar_core_cal as acc, ar_complete as A, diff_core as dc, feel_eval_lib as E
from feel_metrics import song_traits

KEYS = ['X', 'Cd', 'Vd', 'Y', 'RX', 'RK']


def main():
    t0 = time.time()
    R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); bench = E.bench_set(charts)
    tr, te = dc.split_songs([c['file'] for c in charts])
    old10 = sorted([c for c in charts if c['file'] in te and c['diff'] == 'IN' and 100 <= len(c['x']) <= 700], key=lambda c: len(c['x']))[:10]
    print(f"旧口径补全 {len(old10)} 首; bench {len(bench)} 首", flush=True)
    res = {}; DCACHE = {}

    def chunks_for(ck):     # 块的缓存跟着曲风维数走: 6 维模型用 v3 的缓存, 8 维模型 (v6 起) 现建并缓存
        s8 = int(ck.get('n_style', 6)) == 8
        if s8 in DCACHE: return DCACHE[s8]
        if not s8:
            ztr = np.load(os.path.join(E.W, 'tmp', 'ar_chunks_v3.npz'), allow_pickle=True); sel = np.random.RandomState(0).choice(len(ztr['X']), 5000, replace=False)
            Dtr = tuple(ztr[k][sel] for k in KEYS); zte = np.load(os.path.join(E.W, 'tmp', 'ar_chunks_v3_test.npz'), allow_pickle=True); Dte = tuple(zte[k] for k in KEYS)
        else:
            Dtr = ac.build_chunks(('train',), True, cache=os.path.join(E.W, 'tmp', 'ar_chunks_v6_train1.npz'), style8=True)
            sel = np.random.RandomState(0).choice(len(Dtr[0]), 5000, replace=False); Dtr = tuple(np.asarray(d)[sel] for d in Dtr[:6])
            Dte = ac.build_chunks(('test',), False, cache=os.path.join(E.W, 'tmp', 'ar_chunks_v6_test.npz'), style8=True)[:6]
        DCACHE[s8] = (Dtr, Dte); print(f"块 (曲风 {8 if s8 else 6} 维): 训练 {len(Dtr[0])} (见过), 测试 {len(Dte[0])} (没见过)", flush=True)
        return DCACHE[s8]
    for path in sys.argv[1:]:
        m, ck = acc.load(path); styles = ck['style_table']; r = {}
        Dtr, Dte = chunks_for(ck)
        r['train_chunks'] = ac.eval_chunks(m, Dtr); r['test_chunks'] = ac.eval_chunks(m, Dte)
        for nm, (tk, lk) in {'greedy': (1, 0), 'look': (6, 3)}.items():
            h = n = t3 = 0
            for c in old10:
                K = A.group_first(c['b']); st = acc.own_style(c['x'][K], c['b'][K], c['t'][K], ck)
                out, top3 = A.complete_chart(m, ck, c['b'], c['t'], c['x'], K, st, None, tk, lk)
                a = A.metrics(out, top3, c, K); h += a['mate1']; n += a['nm']; t3 += a['t3']
            r['complete_' + nm] = dict(mate1=h / max(n, 1), t3=t3 / max(n, 1), nm=int(n))
        rng0 = np.random.RandomState(0); pick = [styles[rng0.randint(len(styles))][2] for _ in bench]; mets = []
        for k, c in enumerate(bench):
            x = acc.sample_chart_cal(m, ck, c['b'], c['t'], pick[k], 1000 * k, None)
            mm = E.metrics_of(x, c['b'], c['t'], pooled); mm['j'] = E.judge(mm, bands); mets.append(mm)
        g = lambda k: np.nanmedian(np.array([mm[k] for mm in mets], float))
        r['free_raw'] = dict(gate=float(np.mean([mm['j']['gates']['new_pass'] for mm in mets])), **{k: float(g(k)) for k in ['dxmed', 'lag1', 'reuse8', 'dsame', 'dstep', 'near', 'lag2']})
        res[path] = r
        a, b_ = r['train_chunks'], r['test_chunks']
        print(f"\n== {os.path.basename(path)} (step {ck.get('step')}) 用时 {time.time()-t0:.0f}s")
        print(f"  (1) 块 TF   训练: CE {a['ce']:.3f} top1 {a['top1']:.3f} 同押位置±1 {a['mate']:.3f} | 测试: CE {b_['ce']:.3f} top1 {b_['top1']:.3f} 同押位置±1 {b_['mate']:.3f}")
        print(f"  (2) 补全 10 首  贪心: 同押 ±1 {r['complete_greedy']['mate1']:.3f} | 前瞻: ±1 {r['complete_look']['mate1']:.3f} top-3 {r['complete_look']['t3']:.3f}   (旧 MLP 0.744 / 0.935)")
        f = r['free_raw']; print(f"  (3) 未校准生成 20 首  新门 {f['gate']:.2f} | dxmed {f['dxmed']:.2f} lag1 {f['lag1']:.3f} 复用8 {f['reuse8']:.3f} drag同列 {f['dsame']:.2f} drag步长 {f['dstep']:.2f} 近重复 {f['near']:.3f} lag2 {f['lag2']:.3f}")
    json.dump(res, open(os.path.join(E.W, 'tmp', 'eval', 'ckpt_eval.json'), 'w'), indent=1, default=float)
    print(f"\nsaved tmp/eval/ckpt_eval.json  用时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
