"""tapsep_eval: 「230ms 内的 Tap/Hold 要么对齐、要么隔开 >= 1 格」在 45 首测试曲 (非 bench) 上的效果。
比: 关 (旧 v5b) / 开 (新默认) / 真谱。指标: 错开半格到一格的近距 Tap/Hold 对 (相邻 & 任意两条)、对齐成柱占比、新门、各统计。"""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, 'scripts'); torch.set_num_threads(2)
import ar_core_cal as acc, diff_core as dc, feel_eval_lib as E
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); tr, te = dc.split_songs([c['file'] for c in charts])
bench_files = set(c['file'] for c in E.bench_set(charts)); am = pd.read_csv('tmp/audio_map_final.csv').set_index('file')
cs = [c for c in charts if c['file'] in te and c['file'] not in bench_files and c['diff'] == 'IN' and len(c['x']) >= 300 and c['file'] in am.index]
m, ck = acc.load(); calib = acc.load_calib(); styles = acc.load('models/ar_v3.pt')[1]['style_table']
TAP, HLD = 0, 2


def near_pairs(x, b, t, msb, T=0.23, adjacent=False):
    """返回 (对齐, 错开0.15-1格) 的近距 Tap/Hold 对数: 0 < 时间差 < T 秒, 两条都是 Tap/Hold"""
    tm = b * msb / 1000.0; ali = 0; off = 0
    for i in range(len(x)):
        js = [i + 1] if adjacent else range(i + 1, len(x))
        for j in js:
            if j >= len(x) or tm[j] - tm[i] >= T: break
            if tm[j] - tm[i] > 1e-6 and t[i] in (TAP, HLD) and t[j] in (TAP, HLD):
                d = abs(x[j] - x[i]); ali += d < 0.15; off += 0.15 <= d < 1.0
    return ali, off


def screen(x, b, msb, thr=0.5):
    """执行方的屏幕叠对口径 (任意两条, 时间差<0.15s, |dx|<thr), 不分类型"""
    tm = b * msb / 1000.0; k = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if tm[j] - tm[i] >= 0.15: break
            if tm[j] - tm[i] > 1e-6 and abs(x[j] - x[i]) < thr: k += 1
    return k


rows = []
for n, c in enumerate(cs):
    msb = 60000.0 / am['bpm'][c['file']]; o = np.lexsort((c['t'], c['b'])); bt = c['b'][o]; tt = c['t'][o]
    st = styles[np.random.RandomState(n).randint(len(styles))][2]
    gens = {k: (acc.sample_chart_cal(m, ck, bt, tt, st, 1000 * n, calib, ms_per_beat=msb, tap_sep_ms=v), bt, tt) for k, v in (('off', 0.0), ('on', 230.0))}
    real_o = (c['x'], c['b'], c['t'])
    for tag, (x, b, t) in (('real', real_o), *gens.items()):
        nn = len(x); a1, o1 = near_pairs(x, b, t, msb, adjacent=True); a2, o2 = near_pairs(x, b, t, msb)
        r = dict(tag=tag, n=nn, ali_adj=a1 / nn * 1000, off_adj=o1 / nn * 1000, ali_any=a2 / nn * 1000, off_any=o2 / nn * 1000,
                 screen=screen(x, b, msb) / nn * 1000, note_ratio=nn / len(bt))
        if tag != 'real':
            mm = E.metrics_of(x, b, t, pooled); j = E.judge(mm, bands)['gates']
            r.update(gate=j['new_pass'], dxmed=mm['dxmed'], lag1=mm['lag1'], reuse8=mm['reuse8'], dstep=mm['dstep'], dsame=mm['dsame'], near=mm['near'], ovl=mm['ovl_n'])
        else:
            mm = E.metrics_of(x, b, t, pooled); r.update(gate=E.judge(mm, bands)['gates']['new_pass'], dxmed=mm['dxmed'], lag1=mm['lag1'], reuse8=mm['reuse8'], dstep=mm['dstep'], dsame=mm['dsame'], near=mm['near'], ovl=mm['ovl_n'])
        rows.append(r)
D = pd.DataFrame(rows)
print(f"测试曲 {len(cs)} 首 (逐曲中位; 对数单位: 每千 note)")
print(f"{'版本':6s} | 近距(230ms内)相邻 Tap/Hold: 错开0.15-1格  对齐成柱 | 任意两条: 错开  对齐 | 屏幕叠对(<0.15s,<0.5格,全类型) | 新门 | note | dxmed lag1 复用8 drag步长 drag同列 近重复")
for tag in ('real', 'off', 'on'):
    d = D[D.tag == tag]; g = lambda c: float(np.nanmedian(d[c]))
    print(f"{tag:6s} | {g('off_adj'):8.1f}  {g('ali_adj'):8.1f} | {g('off_any'):8.1f}  {g('ali_any'):8.1f} | {g('screen'):8.1f} | {d['gate'].mean():.3f} | {g('note_ratio'):.2f} | {g('dxmed'):.2f} {g('lag1'):.3f} {g('reuse8'):.3f} {g('dstep'):.2f} {g('dsame'):.2f} {g('near'):.3f}")
