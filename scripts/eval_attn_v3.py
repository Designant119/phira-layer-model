"""新版排键模型验证集体检：CE/type 分项、期望位置偏差、同列质量、重合禁带质量、4音块形误差。
用法: python3 scripts/eval_attn_v3.py <ckpt> [<ckpt2> ...]
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import torch.nn.functional as F
import diff_core as dc, ar_core as ac, ar_attn as A

TN = ['Tap', 'Drag', 'Hold', 'Flick']

def evaluate(ckpt, batch=2, limit=None):
    m, ck = A.load_attn(ckpt)
    z = np.load(os.path.join(A.dc.W, 'tmp', 'diff_chunks.npz'), allow_pickle=True); mu, sd = z['mu'], z['sd']
    charts = dc.load_charts(os.path.join(A.dc.W, A.DATA_CSV))
    for c in charts:
        # 与训练同一套 (beat, x) 重排，tail 必须一起搬，否则 Hold 尾拍会错位
        o = np.lexsort((np.asarray(c['x'], float), np.asarray(c['b'], float)))
        c['x'] = np.asarray(c['x'], float)[o]; c['b'] = np.asarray(c['b'], float)[o]; c['t'] = np.asarray(c['t'], int)[o]
        if c.get('tail') is not None: c['tail'] = np.asarray(c['tail'], float)[o]
    trc, va, te = ac.split3([c['file'] for c in charts])
    use_sec = (getattr(m, 'feat_ver', A.FEAT_V3) == A.FEAT_VER) or (m.feat_dim > A.BASE_F_DIM)
    feat_ver = getattr(m, 'feat_ver', A.FEAT_V3)
    songs = []
    for c in charts:
        if c['file'] not in va: continue
        s = dict(file=c['file'], diff=c['diff'], t=np.asarray(c['t'], np.int64),
                 **A.song_features(c, mu, sd, use_sec=use_sec, feat_ver=feat_ver))
        s['P'] = A._token_positions(c['x'], ac.rhythm_refs(c['b'], c['t'], ac.N_REF)).astype(np.float16)
        s['xg'] = np.asarray(c['x'], np.float32)
        s['F'] = A.overlap_forbidden(c['x'], c['b'], c['t'], c.get('tail'), sb_min=3.0, hold_clear=A.HOLD_CLEAR, tick_tol=0.02)
        songs.append(s)
    stats = {}
    tot_n = 0; ce_sum = 0.0; top1 = 0.0
    type_n = np.zeros(4); type_ce = np.zeros(4); type_top = np.zeros(4)
    abs_pred = []; abs_gold = []; ex_gold_pairs = []
    same_p = []; same_g = []; over_p = []; shape_s = 0.0; shape_n = 0
    songs = sorted(songs, key=lambda s: len(s['y']))
    if limit: songs = songs[:int(limit)]
    with torch.no_grad():
        for st in range(0, len(songs), batch):
            ss = songs[st:st + batch]
            ob = A._pad_batch(ss)
            f, pt, y, msk, ts = ob[:5]; j = 5
            Fp = ob[j] if 'F' in ss[0] else None
            if Fp is not None: j += 1
            if 'P' in ss[0]: xg, Pp = ob[j], ob[j + 1]
            else: xg = Pp = None
            f = torch.from_numpy(f).to(A.DEV); pt = torch.from_numpy(pt).to(A.DEV); y = torch.from_numpy(y).to(A.DEV); msk = torch.from_numpy(msk).to(A.DEV); ts = torch.from_numpy(ts).to(A.DEV)
            lg = m(f, pt, ts, msk)
            ce_each = F.cross_entropy(lg.reshape(-1, A.V), y.clamp(min=0).reshape(-1), reduction='none').reshape_as(y)
            ce_sum += float((ce_each * msk).sum().cpu()); top1 += float(((lg.argmax(-1) == y) & msk).sum().cpu()); tot_n += int(msk.sum().cpu())
            for k in range(4):
                mk = msk & (ts == k); nk = int(mk.sum().cpu())
                if nk:
                    type_n[k] += nk; type_ce[k] += float((ce_each * mk).sum().cpu()); type_top[k] += float(((lg.argmax(-1) == y) & mk).sum().cpu())
            if Pp is not None:
                Pt = torch.from_numpy(Pp).float().to(A.DEV); tg = torch.from_numpy(xg).to(A.DEV)
                p = torch.softmax(lg, -1)
                vm = (~torch.isnan(Pt)).float(); Pz = torch.nan_to_num(Pt, nan=0.0)
                mass = (p * vm).sum(-1).clamp(min=1e-6)
                ex = (p * vm * Pz).sum(-1) / mass
                mm = msk.cpu().numpy(); exn = ex.cpu().numpy(); tgn = tg.cpu().numpy()
                for b in range(len(ss)):
                    n = len(ss[b]['y']); mmb = mm[b, :n]; e = exn[b, :n][mmb]; g = tgn[b, :n][mmb]
                    abs_pred.append(np.abs(e)); abs_gold.append(np.abs(g)); ex_gold_pairs.append(np.stack([e, g], 1))
                    prev = np.r_[0.0, g[:-1]]; valid = np.r_[False, np.ones(n - 1, bool)] & mmb
                    # 同列概率：当前位置 token 距上一步真 x <0.02 的概率质量
                    sameprob = (p[b, :n] * ((torch.abs(Pz[b, :n] - torch.from_numpy(prev).float().to(A.DEV)[:, None]) < 0.02) & (vm[b, :n] > 0)).float()).sum(-1)
                    sp = sameprob.cpu().numpy()
                    same_p.append(sp[valid]); same_g.append((np.abs(g[1:] - g[:-1]) < 0.02)[mmb[1:]] if n > 1 else np.zeros(0, bool))
                    if Fp is not None:
                        Ff = torch.from_numpy(Fp[b, :n]).to(A.DEV)
                        mmass = (p[b, :n] * Ff.float()).sum(-1)
                        use = Ff.any(-1) & torch.from_numpy(mmb).to(A.DEV) & ~Ff.gather(1, y[b, :n].clamp(min=0)[:, None])[:, 0]
                        if use.any(): over_p.append(mmass[use].cpu().numpy())
                # 4音块形状误差
                exn = ex / 8.0; gn = tg / 8.0
                rp = torch.stack([exn[:, 1:-2] - exn[:, :-3], exn[:, 2:-1] - exn[:, :-3], exn[:, 3:] - exn[:, :-3]], -1)
                rg = torch.stack([gn[:, 1:-2] - gn[:, :-3], gn[:, 2:-1] - gn[:, :-3], gn[:, 3:] - gn[:, :-3]], -1)
                m4 = msk[:, 3:] if tg.shape[1] > 3 else msk[:, :0]
                if m4.numel():
                    shape_s += float((((rp - rg) ** 2).mean(-1) * m4).sum().cpu()); shape_n += int(m4.sum().cpu())
    ap = np.concatenate(abs_pred); ag = np.concatenate(abs_gold); pairs = np.concatenate(ex_gold_pairs)
    res = dict(ckpt=ckpt, step=int(ck.get('step', 0)), feat_dim=int(m.feat_dim), feat_ver=int(feat_ver), type_aware=bool(m.type_aware),
               val_ce=ce_sum / max(tot_n, 1), val_top1=top1 / max(tot_n, 1), n=int(tot_n),
               per_type={TN[k]: dict(n=int(type_n[k]), ce=float(type_ce[k] / max(type_n[k], 1)), top1=float(type_top[k] / max(type_n[k], 1))) for k in range(4)},
               pred_mean_abs=float(ap.mean()), gold_mean_abs=float(ag.mean()),
               frac_pred_center=float((ap < 1.0).mean()), frac_gold_center=float((ag < 1.0).mean()),
               ex_mae=float(np.abs(pairs[:, 0] - pairs[:, 1]).mean()),
               ex_mse=float(((pairs[:, 0] - pairs[:, 1]) ** 2).mean()),
               ex_corr=float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]),
               same_col_prob=float(np.concatenate(same_p).mean()), same_col_gold=float(np.concatenate(same_g).mean()),
               overlap_mass=float(np.concatenate(over_p).mean()) if over_p else None,
               block_shape_mse=float(shape_s / max(shape_n, 1)))
    return res

if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = evaluate(p, limit=os.environ.get('EVAL_LIMIT'))
        print(json.dumps(r, ensure_ascii=False, indent=2))
