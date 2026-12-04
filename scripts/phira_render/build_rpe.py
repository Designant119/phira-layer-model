"""把 beat/type/x csv 转成 RPE 谱面, 供 phira-render 使用"""
import json, os, sys, shutil
import pandas as pd, numpy as np

BPM = 171.6165734636042
SCALE = 84.0
DUR = 154.2

TYPE_MAP = {'Tap': 1, 'Drag': 2, 'Hold': 3, 'Flick': 4}

def frac_encode(b):
    bar = int(np.floor(b + 1e-9))
    frac = b - bar
    num = int(round(frac * 96))
    den = 96
    while num and num % 2 == 0 and den % 2 == 0:
        num //= 2; den //= 2
    return [bar, num, den if num else 1]


def _ev(kind, start, end):
    e = {'easingLeft': 0.0, 'easingRight': 1.0, 'easingType': 1,
         'end': end, 'endTime': [99999, 0, 1], 'linkgroup': 0,
         'start': start, 'startTime': [0, 0, 1]}
    if kind != 'spd':
        e.update({'bezier': 0, 'bezierPoints': [0.0, 0.0, 0.0, 0.0]})
    return e

def build(csv_path, out_dir, name, x_col='x', tail_col=None, music=None, bg=None):
    df = pd.read_csv(csv_path)
    if x_col not in df.columns:
        df['x'] = df['match_x']
        x_col = 'x'
    if tail_col and tail_col in df.columns:
        df['tail'] = df[tail_col].fillna(df['beat'] + 0.2)
    else:
        df['tail'] = df['beat'] + 0.35

    notes = []
    for _, r in df.iterrows():
        notes.append({
            'above': 1, 'alpha': 255, 'color': [255, 255, 255],
            'endTime': frac_encode(float(r['tail'])), 'isFake': 0,
            'judgeArea': 1.0, 'positionX': float(r[x_col]) * SCALE,
            'size': 1.0, 'speed': 1.0,
            'startTime': frac_encode(float(r['beat'])),
            'type': TYPE_MAP.get(r['type'], 1), 'visibleTime': 999999.0, 'yOffset': 0.0,
        })

    line = {
        'Group': 0, 'Name': 'Untitled', 'Texture': 'line.png',
        'alphaControl': [{'alpha': 1.0, 'easing': 1, 'x': 0.0}, {'alpha': 1.0, 'easing': 1, 'x': 9999999.0}],
        'anchor': [0.5, 0.5], 'bpmfactor': 1.0,
        'eventLayers': [{
            'alphaEvents': [_ev('alpha', 255, 255)],
            'moveXEvents': [_ev('mv', 0.0, 0.0)],
            'moveYEvents': [_ev('mv', 0.0, 0.0)],
            'rotateEvents': [_ev('mv', 0.0, 0.0)],
            'speedEvents': [_ev('spd', 11.0, 11.0)],
        }],
        'extended': {'inclineEvents': [{
            'bezier': 0, 'bezierPoints': [0.0, 0.0, 0.0, 0.0],
            'easingLeft': 0.0, 'easingRight': 1.0, 'easingType': 0,
            'end': 0.0, 'endTime': [1, 0, 1], 'linkgroup': 0,
            'start': 0.0, 'startTime': [0, 0, 1]}]},
        'father': -1, 'isCover': 1, 'isGif': False, 'notes': notes,
        'numOfNotes': len(notes),
        'posControl': [{'easing': 1, 'pos': 1.0, 'x': 0.0}, {'easing': 1, 'pos': 1.0, 'x': 9999999.0}],
        'rotateWithFather': True,
        'sizeControl': [{'easing': 1, 'size': 1.0, 'x': 0.0}, {'easing': 1, 'size': 1.0, 'x': 9999999.0}],
        'skewControl': [{'easing': 1, 'skew': 0.0, 'x': 0.0}, {'easing': 1, 'skew': 0.0, 'x': 9999999.0}],
        'yControl': [{'easing': 1, 'x': 0.0, 'y': 1.0}, {'easing': 1, 'x': 9999999.0, 'y': 1.0}],
        'zOrder': 0,
    }
    chart = {
        'BPMList': [{'bpm': BPM, 'startTime': [0, 0, 1]}],
        'META': {'RPEVersion': 170, 'background': 'bg.png', 'charter': 'zcode',
                 'composer': '', 'duration': DUR, 'id': name, 'illustration': '',
                 'level': 'IN Lv.15', 'name': name, 'offset': 0, 'song': 'music.mp3'},
        'chartTime': DUR * 1000,
        'judgeLineGroup': ['Untitled'],
        'judgeLineList': [line],
        'multiLineString': '', 'multiScale': 1.0, 'xybind': False,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'chart.json'), 'w') as f:
        json.dump(chart, f, ensure_ascii=False)
    if music:
        shutil.copy(music, os.path.join(out_dir, 'music.mp3'))
    if bg:
        shutil.copy(bg, os.path.join(out_dir, 'bg.png'))
    print('wrote', out_dir, len(notes), 'notes')

if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2], sys.argv[3])
