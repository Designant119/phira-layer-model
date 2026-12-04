"""zc35: 两个时间约束开关在 45 首测试曲 (非 bench) 上的后果。
--min-gap-ms 230: 节奏过滤后生成 → 新门 / 统计 (与真谱同样过滤对照)
--min-repeat-ms 230: 解码屏蔽 → 同位置 <230ms 重复率 (应=0) 与统计 (新门不适用)"""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, 'scripts'); torch.set_num_threads(2)
import ar_core_cal as acc, diff_core as dc, feel_eval_lib as E
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); tr, te = dc.split_songs([c['file'] for c in charts])
bench_files = set(c['file'] for c in E.bench_set(charts)); am = pd.read_csv('tmp/audio_map_final.csv').set_index('file')
cs = [c for c in charts if c['file'] in te and c['file'] not in bench_files and c['diff'] == 'IN' and len(c['x']) >= 300]
m, ck = acc.load(); calib = acc.load_calib(); styles = acc.load('models/ar_v3.pt')[1]['style_table']


def filt(b, gap, msb):
    ub = np.unique(b); keep = [ub[0]]; last = ub[0]
    for v in ub[1:]:
        if (v - last) * msb >= gap - 1e-9: keep.append(v); last = v
    return np.isin(b, keep)


def rep_rate(x, b, msb, th=230):
    last = {}; s = []
    for i in range(len(x)):
        hit = [k for k in last if abs(k - x[i]) < 0.75]
        if hit: s.append((b[i] - last[hit[0]]) * msb); last[hit[0]] = b[i]
        else: last[x[i]] = b[i]
    return float(np.mean(np.array(s) < th)) if s else np.nan


rows = []; keep = []
for n, c in enumerate(cs):
    f = c['file']
    if f not in am.index: continue
    msb = 60000.0 / am['bpm'][f]; b = c['b']; t = c['t']; x = c['x']
    st = styles[np.random.RandomState(n).randint(len(styles))][2]
    kp = filt(b, 230, msb); keep.append(kp.mean())
    xg = acc.sample_chart_cal(m, ck, b[kp], t[kp], st, 1000 * n, calib)
    xr = acc.sample_chart_cal(m, ck, b, t, st, 2000 * n, calib, min_repeat_ms=230, ms_per_beat=msb)
    for tag, xx, bb, tt in (('gap230_gen', xg, b[kp], t[kp]), ('gap230_real', x[kp], b[kp], t[kp]), ('rep230_gen', xr, b, t)):
        mm = E.metrics_of(xx, bb, tt, pooled); j = E.judge(mm, bands)['gates']
        rows.append(dict(tag=tag, gate=j['new_pass'], ovl=mm['ovl_n'], dxmed=mm['dxmed'], lag1=mm['lag1'], reuse8=mm['reuse8'], dsame=mm['dsame'], dstep=mm['dstep'],
                         dtight=mm['dtight'], near=mm['near'], rep=rep_rate(xx, bb, msb), n=len(xx)))
D = pd.DataFrame(rows)
print(f"测试曲 {len(keep)} 首; --min-gap-ms 230 的 note 保留率中位 {np.median(keep):.2f}")
g = lambda d, c: float(np.nanmedian(d[c]))
for tag in ('gap230_real', 'gap230_gen', 'rep230_gen'):
    d = D[D.tag == tag]
    print(f"{tag:13s} note中位 {g(d,'n'):4.0f} | 新门 {d['gate'].mean():.3f} 重叠 {g(d,'ovl'):.0f} | dxmed {g(d,'dxmed'):.2f} lag1 {g(d,'lag1'):.3f} 复用8 {g(d,'reuse8'):.3f} | drag同列 {g(d,'dsame'):.2f} 近列 {g(d,'dtight'):.2f} 步长 {g(d,'dstep'):.2f} | 近重复 {g(d,'near'):.3f} | 同位置<230ms {g(d,'rep'):.3f}")
