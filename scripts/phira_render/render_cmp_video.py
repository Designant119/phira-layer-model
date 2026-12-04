"""四栏同屏谱面视频: 真谱 / 默认 / 全图230 / 同列230"""
import pandas as pd, numpy as np, os, sys
from PIL import Image, ImageDraw, ImageFont

SONG = '000AinSophAur.Yumeji.png'
BPM = 194.0
T0 = 87.0      # 最密 20 秒起点
DUR = 20.0
FPS = 40
PW, PH = 420, 780
JL_Y = 645
TOP = 34
SCROLL = 4.5   # 秒, 屏幕上方可见时间

W = PW * 4 + 20 * 5
H = PH + 60
OUT = 'tmp/video_frames'

real = pd.read_csv('step3_notes_dedup.csv')
real = real[(real.file == SONG) & (real['diff'] == 'IN')][['beat', 'type', 'x', 'tail_beat']].copy()
real['tail_beat'] = real['tail_beat'].fillna(real['beat'] + 0.05)

def load_gen(path):
    g = pd.read_csv(path)
    g = g.rename(columns={'match_x': 'x'})
    g['tail_beat'] = g['beat'] + 0.4
    return g[['beat', 'type', 'x', 'tail_beat']]

gen0 = load_gen('tmp/tapgap_v0.csv')
gen1 = load_gen('tmp/tapgap_v1.csv')
gen2 = load_gen('tmp/tapgap_v2.csv')

COLS = [('真谱', real), ('默认', gen0), ('全图版 230', gen1), ('同列版 230', gen2)]
COL = {'Tap': (53, 214, 255), 'Drag': (255, 207, 77), 'Hold': (79, 124, 255), 'Flick': (255, 92, 168)}

font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
try:
    title_font = ImageFont.truetype(font_path, 26)
except Exception:
    title_font = ImageFont.load_default()

def x_to_px(x):
    m = 22
    return m + (x + 8) / 16.0 * (PW - 2 * m)

def t_of(beat):
    return np.asarray(beat) * 60.0 / BPM

def draw_panel(dr, ox, chart, now):
    t = t_of(chart['beat'].values)
    tt = t_of(chart['tail_beat'].values)
    kinds = chart['type'].values
    xs = chart['x'].values
    # 导轨 + 判定线
    dr.rectangle([ox, TOP, ox + PW, TOP + PH - 40], fill=(13, 14, 20))
    dr.line([ox + 12, TOP + JL_Y - 30, ox + PW - 12, TOP + JL_Y - 30], fill=(200, 200, 210), width=2)
    for i in range(len(t)):
        start_y = TOP + JL_Y - 30 - (t[i] - now) * (JL_Y - 30 - TOP) / SCROLL
        end_y = TOP + JL_Y - 30 - (tt[i] - now) * (JL_Y - 30 - TOP) / SCROLL
        if t[i] > now + SCROLL or tt[i] < now - 0.6:
            continue
        px = ox + x_to_px(xs[i])
        c = COL.get(kinds[i], (200, 200, 200))
        if kinds[i] == 'Hold':
            y0 = max(min(start_y, end_y), TOP)
            y1 = max(min(max(start_y, end_y), JL_Y + TOP - 30), TOP)
            if y1 > y0:
                dr.line([px, y0, px, y1], fill=c, width=7)
            dr.ellipse([px - 9, start_y - 9, px + 9, start_y + 9], fill=c, outline=(255, 255, 255))
        elif kinds[i] == 'Drag':
            dr.rectangle([px - 17, start_y - 5, px + 17, start_y + 5], fill=c)
        elif kinds[i] == 'Flick':
            dr.polygon([(px, start_y - 11), (px + 11, start_y), (px, start_y + 11), (px - 11, start_y)], fill=c)
        else:
            dr.ellipse([px - 9, start_y - 9, px + 9, start_y + 9], fill=c)

def main():
    os.makedirs(OUT, exist_ok=True)
    n = int(DUR * FPS)
    for f in range(n):
        now = T0 + f / FPS
        img = Image.new('RGB', (W, H), (18, 18, 24))
        dr = ImageDraw.Draw(img)
        for k, (name, chart) in enumerate(COLS):
            ox = 20 + k * (PW + 20)
            draw_panel(dr, ox, chart, now)
            dr.rectangle([ox, 6, ox + PW, 50], fill=(18, 18, 24))
            dr.text((ox + 8, 12), name, fill=(255, 220, 80), font=title_font)
            dr.text((ox + PW - 92, 14), f'{now:5.1f}s', fill=(160, 160, 175), font=title_font)
        img.save(f'{OUT}/f_{f:05d}.png')
        if f % 100 == 0:
            print(f, flush=True)
    print('frames done', n)

if __name__ == '__main__':
    main()
