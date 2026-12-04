"""zc33_gap: 「note 间隔至少要 230」的两种读法在真谱上的事实。
读法一: 相邻 note (不同拍) 的击打时刻差 >= 230ms —— 对节奏的约束
读法二: 同一位置上的 note, 时刻差 >= 230ms —— 对位置的约束 (快节奏里不许在同一根柱上连打)
拍 -> ms 用 tmp/audio_map_final.csv 的 bpm (与音频时长、maxbeat 自洽)。
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
am = pd.read_csv('tmp/audio_map_final.csv').set_index('file')
df = pd.read_csv('step3_notes_dedup.csv')
ok = (am['bpm'] > 40) & (am['bpm'] < 600)
print(f"音频表 {len(am)} 首, bpm 可信 (40–600) {int(ok.sum())} 首, 中位 {am['bpm'][ok].median():.0f}, p10–p90 {am['bpm'][ok].quantile(0.1):.0f}–{am['bpm'][ok].quantile(0.9):.0f}")
# 自洽核对: 谱面最大拍 vs maxbeat
g = df.groupby('file')['beat'].agg(['min', 'max']); r = (g['max'] - g['min']) / am['maxbeat']
print(f"(谱面拍数)/(音频表 maxbeat): 中位 {r.median():.3f}, p10–p90 {r.quantile(0.1):.3f}–{r.quantile(0.9):.3f}")

TH = [150, 200, 230, 300, 400]
ioi_all = []; ioi_same = []; ioi_near = []; per_song = []
for f, gg in df.groupby('file'):
    if f not in am.index or not ok[f]: continue
    gg = gg.sort_values(['beat', 'x']); msb = 60000.0 / am['bpm'][f]
    for dif, g2 in gg.groupby('diff'):
        x = g2['x'].values; b = g2['beat'].values * msb
        dt = np.diff(b); dx = np.abs(np.diff(x)); diff_beat = dt > 1e-6
        ioi = dt[diff_beat]; ioi_all.append(ioi)
        # 读法二: 每条 note 与「同位置的上一次出现」的时刻差 (中间隔着别的 note 也算)
        last = {}; same = []; near = []
        for i in range(len(x)):
            hit = None
            for key in list(last.keys()):
                if abs(key - x[i]) < 0.75: hit = key; break
            if hit is not None:
                same.append(b[i] - last[hit]); last[hit] = b[i]
            else: last[x[i]] = b[i]
        same = np.array(same)
        ioi_same.append(same)
        if len(ioi): per_song.append(dict(file=f, diff=dif, frac1=float((ioi < 230).mean()), frac2=float((same < 230).mean()) if len(same) else np.nan))
ioi_all = np.concatenate(ioi_all); ioi_same = np.concatenate(ioi_same)
print(f"\n读法一 相邻 note (不同拍) 的时刻差: n={len(ioi_all)}; 中位 {np.median(ioi_all):.0f}ms; p10 {np.percentile(ioi_all,10):.0f}ms")
print("   小于阈值的比例: " + "  ".join(f"<{t}ms {float((ioi_all < t).mean()):.3f}" for t in TH))
print(f"读法二 同位置 (±0.75格) 两次出现的时刻差: n={len(ioi_same)}; 中位 {np.median(ioi_same):.0f}ms; p10 {np.percentile(ioi_same,10):.0f}ms; 最小 {ioi_same.min():.0f}ms")
print("   小于阈值的比例: " + "  ".join(f"<{t}ms {float((ioi_same < t).mean()):.3f}" for t in TH))
P = pd.DataFrame(per_song)
print(f"\n逐谱: 读法一 <230ms 的转移占比 中位 {P.frac1.median():.3f} (p90 {P.frac1.quantile(0.9):.3f}); 完全不违反的谱 {int((P.frac1 == 0).sum())}/{len(P)}")
print(f"      读法二 同位置 <230ms 占比 中位 {P.frac2.median():.3f} (p10 {P.frac2.quantile(0.1):.3f}, p90 {P.frac2.quantile(0.9):.3f}); 完全不违反的谱 {int((P.frac2 == 0).sum())}/{len(P)}")
# 读法二细分: 按 BPM 归一的拍数 (同位置重复的最小拍距)
