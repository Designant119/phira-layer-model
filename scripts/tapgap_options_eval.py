"""tapgap_options_eval: 「Tap→Tap/Hold 至少隔 G ms」两个开关在 45 首测试曲 (非 bench) 上的后果。
  baseline        : 不开
  tapgap230       : --min-tapgap-ms 230 (节奏过滤: 丢单 note 拍上太近的 Tap/Hold, 多押拍整组保留)
  samecol230      : --min-tapgap-samecol-ms 230 (解码: 同列太近的 Tap/Hold 挪出这一列, 不丢 note)
报: note / tap / drag 数保留、新门、同列 Tap→Tap/Hold 不足 230ms 的对数。"""
import sys, importlib.util, numpy as np, pandas as pd, torch
sys.path.insert(0, 'scripts'); torch.set_num_threads(2)
import ar_core_cal as acc, diff_core as dc, feel_eval_lib as E
spec = importlib.util.spec_from_file_location('cg', 'chartgen.py'); cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)
R, bands, charts = E.real_ref(); pooled = E.pooled_train(charts); tr, te = dc.split_songs([c['file'] for c in charts])
bench_files = set(c['file'] for c in E.bench_set(charts)); am = pd.read_csv('tmp/audio_map_final.csv').set_index('file')
cs = [c for c in charts if c['file'] in te and c['file'] not in bench_files and c['diff'] == 'IN' and len(c['x']) >= 300 and c['file'] in am.index]
m, ck = acc.load(); calib = acc.load_calib(); styles = acc.load('models/ar_v3.pt')[1]['style_table']


def samecol_jacks(x, b, t, msb, G=230):
    """同列的 Tap→Tap/Hold (不同拍, 相邻两条) 不足 G ms 的对数"""
    k = 0
    for i in range(len(x) - 1):
        d = (b[i + 1] - b[i]) * msb
        if d > 1e-6 and d < G and t[i] == 0 and t[i + 1] in (0, 2) and abs(x[i + 1] - x[i]) < 0.75: k += 1
    return k


rows = []
for n, c in enumerate(cs):
    msb = 60000.0 / am['bpm'][c['file']]; st = styles[np.random.RandomState(n).randint(len(styles))][2]
    df = pd.DataFrame(dict(beat=c['b'], type=[['Tap', 'Drag', 'Hold', 'Flick'][v] for v in c['t']], multi=c['multi']))
    df = df.sort_values(['beat', 'type'], kind='stable').reset_index(drop=True); df['t'] = df['type'].map(cg.TYPES)
    b, t = df['beat'].values.astype(float), df['t'].values.astype(int)
    runs = dict(baseline=(b, t, {}))
    d2, _ = cg.tapgap_filter(df, 230, am['bpm'][c['file']]); runs['tapgap230'] = (d2['beat'].values.astype(float), d2['t'].values.astype(int), {})
    runs['samecol230'] = (b, t, dict(min_tapgap_ms=230))
    for tag, (bb, tt, kw) in runs.items():
        x = acc.sample_chart_cal(m, ck, bb, tt, st, 1000 * n, calib, ms_per_beat=msb, **kw)
        mm = E.metrics_of(x, bb, tt, pooled); j = E.judge(mm, bands)['gates']
        rows.append(dict(tag=tag, song=n, n=len(x), tap=int((tt == 0).sum()), drag=int((tt == 1).sum()), gate=j['new_pass'],
                         jacks=samecol_jacks(x, bb, tt, msb), dxmed=mm['dxmed'], lag1=mm['lag1'], reuse8=mm['reuse8'], dstep=mm['dstep'], dsame=mm['dsame'], near=mm['near']))
D = pd.DataFrame(rows); base = D[D.tag == 'baseline'].set_index('song')
print(f"测试曲 {len(base)} 首 (真谱同列 Tap→Tap/Hold 不足 230ms 的对数, 中位: "
      f"{np.median([samecol_jacks(c['x'], c['b'], c['t'], 60000.0 / am['bpm'][c['file']]) for c in cs]):.0f})")
for tag in ('baseline', 'tapgap230', 'samecol230'):
    d = D[D.tag == tag].set_index('song'); g = lambda c: float(np.nanmedian(d[c]))
    print(f"{tag:11s} note {g('n'):4.0f} ({(d['n'] / base['n']).median():.2f})  tap {g('tap'):4.0f} ({(d['tap'] / base['tap']).median():.2f})  drag {g('drag'):3.0f} ({(d['drag'] / base['drag']).median():.2f}) | "
          f"新门 {d['gate'].mean():.3f} | 同列 jack 对数 {g('jacks'):4.0f} | dxmed {g('dxmed'):.2f} lag1 {g('lag1'):.3f} 复用8 {g('reuse8'):.3f} drag步长 {g('dstep'):.2f} drag同列 {g('dsame'):.2f} 近重复 {g('near'):.3f}")
