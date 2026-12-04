#!/usr/bin/env python3
"""step3: 从 chartimg 提取 note（Tap/Drag/Flick/Hold + 多押光晕标记），输出 CSV。
内存友好：uint8 加载，分面板处理；颜色阈值集中在 CFG，可按变体覆盖。"""
import os, sys, csv, json, pickle, time
import numpy as np
from PIL import Image
from scipy import ndimage
from collections import Counter
Image.MAX_IMAGE_PIXELS = None

SRC = "/home/user/Doubao/chats/38454306115225602/phi-plugin/resources/original_ill/chartimg"
WORK = "/home/user/Doubao/chats/38453392661469954/robot_chartimg_work"

CFG = dict(
    px_per_beat=96.0, plot_w=451, px_per_grid=28.125, x_center_off=224.5,
    # 灰线（拍线/小节线）
    line_al=40, line_rmax=235, line_rmin=100, panel_minlen=449,
    # Tap/TapHL 核心 (0,192,255) / (1,192,252)
    tap_rmax=40, tap_g=(175, 212), tap_bmin=245, tap_al=200, tap_w=(28, 42), tap_h=(2, 3),
    # Flick 深粉核 (253,40,79)
    fl_rmin=242, fl_gmax=75, fl_b=(60, 100), fl_al=200, fl_gap=18,
    # Drag 填充 (255,253,133)+边 (254,252,121);  DragHL 核 (243,240,122)
    dg_rmin=246, dg_g=(246, 258), dg_b=(112, 148), dg_al=200, dg_wmin=28, dg_hmax=5,
    dghl_c=(243, 240, 122), dghl_tol=8, dghl_w=(30, 52), dghl_hmax=6,
    # Hold body
    body_al=60, body_bmin=240, body_gmin=225, body_gr=8, body_wh_al=200, body_wh_r=245,
    body_hmin=10, body_wmin=44,
    # 光晕(多押) 判定：note 上下 ±(4..6) 行出现黄
    glow_r=243, glow_g=235, glow_bmax=205, glow_al=30,
)

def panels(a, cfg):
    H, W = a.shape[:2]
    starts = []
    for y0 in range(0, H, 256):
        blk = a[y0:y0 + 256].astype(np.int16)
        r, g, b, al = blk[..., 0], blk[..., 1], blk[..., 2], blk[..., 3]
        gray = (np.abs(r - g) <= 6) & (np.abs(g - b) <= 6) & (al >= cfg['line_al']) & (r < cfg['line_rmax']) & (r > cfg['line_rmin'])
        rows = np.where(gray.sum(1) >= cfg['panel_minlen'])[0]
        for yy in rows:
            idx = np.where(gray[yy])[0]
            cuts = np.where(np.diff(idx) > 3)[0]
            st = np.r_[idx[0], idx[cuts + 1]]; en = np.r_[idx[cuts], idx[-1]] + 1
            for s, e in zip(st, en):
                if e - s >= cfg['panel_minlen']:
                    starts.append((int(s), int(e - s)))
    cnt = Counter(s for s, L in starts)
    xs = sorted(cnt)
    groups = []
    for x in xs:
        if groups and x - groups[-1][-1] <= 2:
            groups[-1].append(x)
        else:
            groups.append([x])
    out = []
    for gi in groups:
        tot = sum(cnt[x] for x in gi)
        if tot < 2:
            continue
        x0 = max(gi, key=lambda x: cnt[x])
        L = Counter(L for s, L in starts if s in gi).most_common(1)[0][0]
        out.append(dict(x0=int(x0), L=int(L), nlines=tot))
    return out

# ---------- BPM OCR ----------
def footer_bpm(a, templates):
    H = a.shape[0]
    sub = a[max(0, H - 20):H - 1, 60:420, 3] > 0
    lab, n = ndimage.label(sub, structure=np.ones((3, 3)))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = sl
        if ys.stop - ys.start >= 8:
            comps.append((xs.start, (lab[sl] == i)))
    comps.sort(key=lambda c: c[0])
    if len(comps) < 4:
        return None, []
    digits = comps[3:]
    out = ''; unk = []
    for x, m in digits:
        best, bs = '?', -1
        for ch, t in templates:
            if t.shape != m.shape:
                continue
            inter = (t & m).sum(); union = (t | m).sum()
            s = inter / union if union else 0
            if s > bs:
                best, bs = ch, s
        if bs < 0.75:
            unk.append(m); out += '?'
        else:
            out += best
    try:
        return (int(out) if '?' not in out else None), unk
    except ValueError:
        return None, unk

# ---------- 面板内提取 ----------
def extract_panel(sub, x0, col, B, cfg):
    """sub: (H, w, 4) uint8; B=每面板拍数; 返回 notes 列表"""
    H = sub.shape[0]
    r = sub[..., 0].astype(np.int16); g = sub[..., 1].astype(np.int16); b = sub[..., 2].astype(np.int16); al = sub[..., 3]
    yellow = (r >= cfg['glow_r']) & (g >= cfg['glow_g']) & (b <= cfg['glow_bmax']) & (al >= cfg['glow_al'])
    def beat_of(y_float):
        return B * (col + 1) - y_float / cfg['px_per_beat']
    def X_of(cx):
        return (cx - cfg['x_center_off']) / cfg['px_per_grid']
    notes = []; bodies = []
    # ---- Hold body ----
    body = (al >= cfg['body_al']) & (b >= cfg['body_bmin']) & (g >= cfg['body_gmin']) & (((g - r) >= cfg['body_gr']) | ((al <= cfg['body_wh_al']) & (r >= cfg['body_wh_r'])))
    body = ndimage.binary_closing(body, structure=np.ones((7, 1), bool))
    lab, n = ndimage.label(body, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = sl
        m = lab[sl] == i
        rr = np.where(m.any(1))[0]; cc = np.where(m.any(0))[0]
        y0, y1 = ys.start + rr.min(), ys.start + rr.max() + 1
        x0b, x1b = xs.start + cc.min(), xs.start + cc.max() + 1
        if (y1 - y0) < cfg['body_hmin'] or (x1b - x0b) < cfg['body_wmin']:
            continue
        # 向上扩展白色尾帽（允许被拍线行打断）
        while y0 - 1 >= 0 and y0 - 1 > ys.start - 6:
            seg = sub[y0 - 1, x0b:x1b]
            light = (seg[:, 3] >= 60) & (seg[:, 0] >= 215) & (seg[:, 1] >= 215) & (seg[:, 2] >= 215)
            if light.mean() >= 0.6: y0 -= 1
            else: break
        cx = (x0b + x1b - 1) / 2
        xm = int(round(cx)); xl = max(0, xm - 10); xr = min(sub.shape[1], xm + 11)
        # 头：body 底部深青行 / 或 body 下方黄帽
        head_y = None; hl = False
        yb = y1 - 1
        while yb >= y0:
            seg = sub[yb, xl:xr]
            deep = (seg[:, 0] <= 165) & (seg[:, 1] >= 225) & (seg[:, 2] >= 248) & (seg[:, 3] >= 200)
            if deep.mean() >= 0.6: yb -= 1
            else: break
        if yb < y1 - 1:
            head_y = (yb + 1 + y1 - 1) / 2  # 深青行中心
        yy = y1; cap_rows = []
        while yy < H and yy < y1 + 12:
            seg = sub[yy, xl:xr]
            ycap = (seg[:, 0] >= 235) & (seg[:, 1] >= 225) & (seg[:, 2] <= 150) & (seg[:, 3] >= 150)
            if ycap.mean() >= 0.5: cap_rows.append(yy); yy += 1
            else: break
        if cap_rows:
            head_y = (cap_rows[0] + cap_rows[-1]) / 2; hl = True
        if head_y is None:
            head_y = y1 - 2
        # 尾：body 上方黄帽
        tail_y = y0 + 1.5
        yy = y0 - 1; cap_rows = []
        while yy >= 0 and yy > y0 - 12:
            seg = sub[yy, xl:xr]
            ycap = (seg[:, 0] >= 235) & (seg[:, 1] >= 225) & (seg[:, 2] <= 150) & (seg[:, 3] >= 150)
            if ycap.mean() >= 0.5: cap_rows.append(yy); yy -= 1
            else: break
        if cap_rows:
            tail_y = (cap_rows[0] + cap_rows[-1]) / 2; hl = True
        bodies.append(dict(cx=cx, x0=x0b, x1=x1b, y0=y0, y1=y1, head=head_y, tail=tail_y, hl=hl,
                           top=(y0 <= 0), bottom=(y1 >= H)))
    def in_body(x, y, margin=3):
        for bd in bodies:
            if bd['x0'] - margin <= x <= bd['x1'] + margin and bd['y0'] - 10 <= y <= bd['y1'] + 10:
                return True
        return False
    for bd in bodies:
        notes.append(dict(type='Hold', x_px=bd['cx'], y_px=bd['head'], x=X_of(bd['cx']), beat=beat_of(bd['head'] + 0.5),
                          tail_beat=beat_of(bd['tail'] + 0.5), multi=int(bd['hl']), w=bd['x1'] - bd['x0'],
                          top=int(bd['top']), bottom=int(bd['bottom']), body_y0=bd['y0'], body_y1=bd['y1']))
    # ---- Tap ----
    tap = (r <= cfg['tap_rmax']) & (g >= cfg['tap_g'][0]) & (g <= cfg['tap_g'][1]) & (b >= cfg['tap_bmin']) & (al >= cfg['tap_al'])
    lab, n = ndimage.label(tap, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = sl; h = ys.stop - ys.start; w = xs.stop - xs.start
        m = lab[sl] == i; cc = np.where(m.any(0))[0]
        w = cc.max() - cc.min() + 1; xs0 = xs.start + cc.min(); xs1 = xs.start + cc.max() + 1
        okh = (cfg['tap_h'][0] <= h <= cfg['tap_h'][1]) or (h == 1 and (ys.start == 0 or ys.stop == H))
        if not okh or not (cfg['tap_w'][0] <= w <= cfg['tap_w'][1]):
            continue
        cx = (xs0 + xs1 - 1) / 2; cy = (ys.start + ys.stop - 1) / 2
        ya, yb2 = int(cy - 6), int(cy + 7)
        glow = yellow[max(0, ya):min(H, yb2), max(0, int(cx) - 28):int(cx) + 29].any() if 0 <= cy < H else False
        notes.append(dict(type='Tap', x_px=cx, y_px=cy, x=X_of(cx), beat=beat_of(cy + 0.5), multi=int(bool(glow)),
                          top=int(ys.start == 0), bottom=int(ys.stop == H), w=w))
    # ---- Flick ----
    fl = (r >= cfg['fl_rmin']) & (g <= cfg['fl_gmax']) & (b >= cfg['fl_b'][0]) & (b <= cfg['fl_b'][1]) & (al >= cfg['fl_al'])
    lab, n = ndimage.label(fl, structure=np.ones((3, 3)))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = sl; m = lab[sl] == i; cc = np.where(m.any(0))[0]; rr = np.where(m.any(1))[0]
        if 6 <= (cc.max() - cc.min() + 1) <= 40 and 1 <= (rr.max() - rr.min() + 1) <= 3:
            comps.append([xs.start + cc.min(), xs.start + cc.max() + 1, ys.start + rr.min(), ys.start + rr.max() + 1])
    comps.sort()
    merged = []
    for c in comps:
        if merged and abs(c[2] - merged[-1][2]) <= 1 and 0 <= c[0] - merged[-1][1] <= cfg['fl_gap']:
            merged[-1][1] = c[1]; merged[-1][3] = max(merged[-1][3], c[3])
        else:
            merged.append(list(c))
    for x0f, x1f, y0f, y1f in merged:
        cx = (x0f + x1f - 1) / 2; cy = (y0f + y1f - 1) / 2
        glow = yellow[max(0, int(cy) - 7):int(cy) + 8, max(0, int(cx) - 30):int(cx) + 31].any()
        notes.append(dict(type='Flick', x_px=cx, y_px=cy, x=X_of(cx), beat=beat_of(cy + 0.5), multi=int(bool(glow)),
                          top=int(y0f == 0), bottom=int(y1f == H), w=x1f - x0f))
    # ---- Drag ----
    dg = (r >= cfg['dg_rmin']) & (g >= cfg['dg_g'][0]) & (g <= cfg['dg_g'][1]) & (b >= cfg['dg_b'][0]) & (b <= cfg['dg_b'][1]) & (al >= cfg['dg_al'])
    dg |= (np.abs(r - cfg['dghl_c'][0]) <= cfg['dghl_tol']) & (np.abs(g - cfg['dghl_c'][1]) <= cfg['dghl_tol']) & (np.abs(b - cfg['dghl_c'][2]) <= cfg['dghl_tol']) & (al >= cfg['dg_al'])
    lab, n = ndimage.label(dg, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = sl; m = lab[sl] == i; cc = np.where(m.any(0))[0]; rr = np.where(m.any(1))[0]
        w = cc.max() - cc.min() + 1; h = rr.max() - rr.min() + 1
        if h > cfg['dg_hmax'] or w < cfg['dg_wmin']:
            continue
        x0d, x1d = xs.start + cc.min(), xs.start + cc.max() + 1
        cx = (x0d + x1d - 1) / 2; cy = (ys.start + rr.min() + ys.start + rr.max()) / 2
        if in_body(cx, cy):
            continue  # HoldHL 肋线/帽
        # Drag 自身是黄的，光晕只看 |dy| in 2..5 的行
        yl = int(np.floor(cy)); yh = int(np.ceil(cy))
        xa, xb = max(0, int(cx) - 30), int(cx) + 31
        glow = yellow[max(0, yl - 5):max(0, yl - 1), xa:xb].any() or yellow[yh + 2:yh + 6, xa:xb].any()
        notes.append(dict(type='Drag', x_px=cx, y_px=cy, x=X_of(cx), beat=beat_of(cy + 0.5), multi=int(bool(glow)),
                          top=int(ys.start == 0), bottom=int(ys.stop == H), w=w))
    return notes

def _jdefault(o):
    if hasattr(o, 'item'): return o.item()
    if isinstance(o, (set, tuple)): return list(o)
    return str(o)

def process_image(diff, fn, cfg, templates):
    a = np.asarray(Image.open(os.path.join(SRC, diff, fn)).convert('RGBA'))
    H, W = a.shape[:2]
    bpm, unk = footer_bpm(a, templates)
    P = panels(a, cfg)
    B = H / cfg['px_per_beat']
    rows = []
    for col, p in enumerate(P):
        x0 = p['x0']; w = p['L']
        sub = a[:, x0:x0 + w]
        for nt in extract_panel(sub, x0, col, B, cfg):
            nt['col'] = col; nt['x0'] = x0; nt['x_px'] += x0; nt['diff'] = diff; nt['file'] = fn
            rows.append(nt)
    # 边界去重：顶边半 note 丢弃（底边那份保留）
    rows = [r_ for r_ in rows if not (r_['top'] and r_['y_px'] <= 1.5 and r_['type'] != 'Hold')]
    # Hold 跨面板合并：本面板底部贴边的 body 是尾段，上一面板顶部贴边的是头段
    holds = [r_ for r_ in rows if r_['type'] == 'Hold']
    heads = [h for h in holds if h['top'] and not h['bottom']]
    tails = [h for h in holds if h['bottom'] and not h['top']]
    for t in tails:
        match = None
        for h in heads:
            if h['col'] == t['col'] - 1 and abs(h['x_px'] - t['x_px']) <= 3:
                match = h; break
        if match is not None:
            match['tail_beat'] = t['tail_beat']; match['cross'] = 1
            t['merged_into'] = 1
        else:
            t['cross'] = -1
    rows = [r_ for r_ in rows if not r_.get('merged_into')]
    for r_ in rows:
        r_.pop('merged_into', None)
        r_['cross'] = r_.get('cross', 0)
    info = dict(diff=diff, file=fn, W=W, H=H, bpm=bpm, n_panels=len(P), panels_x0=[p['x0'] for p in P],
                panel_L=sorted({p['L'] for p in P}), unknown_glyphs=len(unk), n_rows=len(rows),
                counts=dict(Counter(r_['type'] for r_ in rows)))
    return rows, info, unk

if __name__ == "__main__":
    import pickle as pk
    seed = pk.load(open(os.path.join(WORK, 'tmp', 'glyphs_seed.pkl'), 'rb'))
    labels = "140213175150194223"
    templates = list(zip(labels, seed))
    # 追加模板（6/8 等人工标注后放在 tmp/glyphs_extra.pkl）
    extra_p = os.path.join(WORK, 'tmp', 'glyphs_extra.pkl')
    if os.path.exists(extra_p):
        templates += pk.load(open(extra_p, 'rb'))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    files = []
    for d in ['IN', 'AT']:
        for fn in sorted(os.listdir(os.path.join(SRC, d))):
            if fn.endswith('.png'): files.append((d, fn))
    if limit: files = files[:limit]
    # 断点续跑：每张图一行 JSONL，已完成的跳过
    jsonl = os.path.join(WORK, 'tmp', 'step3_rows.jsonl'); infol = os.path.join(WORK, 'tmp', 'step3_info.jsonl')
    done = set()
    if os.path.exists(infol):
        for line in open(infol):
            try:
                j = json.loads(line); done.add((j['diff'], j['file']))
            except Exception: pass
    if len(sys.argv) > 2 and sys.argv[2] == 'fresh':
        done = set(); open(jsonl, 'w').close(); open(infol, 'w').close()
    todo = [(d, fn) for d, fn in files if (d, fn) not in done]
    print(f"resume: {len(done)} done, {len(todo)} todo", file=sys.stderr, flush=True)
    t0 = time.time(); all_unk = []
    for i, (d, fn) in enumerate(todo):
        try:
            rows, info, unk = process_image(d, fn, CFG, templates)
            with open(jsonl, 'a') as fh:
                for r_ in rows: fh.write(json.dumps(r_, ensure_ascii=False, default=_jdefault) + '\n')
            with open(infol, 'a') as fh:
                fh.write(json.dumps(info, ensure_ascii=False, default=_jdefault) + '\n')
            all_unk += unk
            if unk: pk.dump(all_unk, open(os.path.join(WORK, 'tmp', 'unknown_glyphs.pkl'), 'wb'))
        except Exception as e:
            import traceback
            with open(infol, 'a') as fh:
                fh.write(json.dumps(dict(diff=d, file=fn, error=repr(e), tb=traceback.format_exc()[-800:]), ensure_ascii=False) + '\n')
        if i % 10 == 0:
            print(f"{i}/{len(todo)} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    # 汇总 CSV
    cols = ['diff', 'file', 'type', 'multi', 'col', 'x_px', 'y_px', 'x', 'beat', 'tail_beat', 'cross', 'w']
    n = 0
    with open(os.path.join(WORK, 'step3_notes.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore'); wr.writeheader()
        for line in open(jsonl):
            r_ = json.loads(line); wr.writerow(r_); n += 1
    infos = [json.loads(l) for l in open(infol)]
    json.dump(infos, open(os.path.join(WORK, 'step3_info.json'), 'w'), ensure_ascii=False, indent=0)
    print('done', n, 'rows', len(infos), 'images', f'{time.time()-t0:.0f}s')
