#!/usr/bin/env python3
"""A released tree-cover specialist against SAM 3 (prereg/predict_specialist_tree.md; direction A, step A1).

Three stages, two environments (nothing is installed anywhere):
  prep     (segov3, CPU)   the recorded draw-0 evaluation tiles of each dataset -> manifest.json
  predict  (procsam3, GPU) restor/tcd-segformer-mit-b5 on those tiles, policies N (native pixels) and R (resampled
                           to 10 cm/px) -> tree probability on the cache grid, tree_<ds>.npz
  score    (segov3, CPU)   composition with SegEarth-OV3 by step A0's rule, gates, scorecard

  python scripts/specialist_tree.py selftest            # segov3: composition and scoring (synthetic)
  python scripts/specialist_tree.py selftest-predict    # procsam3: windowing and resampling with a fake model
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent

MODEL = 'restor/tcd-segformer-mit-b5'
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
TREE = dict(loveda='forest', potsdam='tree', vaihingen='tree', uavid='tree', dlrsd='trees')
IMG = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
SCALE_R = dict(loveda=3.0, potsdam=0.5, vaihingen=0.9, uavid=1.0, dlrsd=3.0)     # to 10 cm/px (prereg section 4)
POLICIES = ['N', 'R']
WIN = 1024
THRS = np.round(np.arange(0.05, 0.96, 0.05), 2)
T_Z = int(np.flatnonzero(np.isclose(THRS, 0.5))[0])
NB = 200
TOL_LAND = 0.005
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# bars (prereg section 6)
GAIN_BAR, T1_NEED, T2_NEED, T3_NEED = 2.0, 2, 2, 3
T4_BAR, T4_SETS, T4_NEED = 5.0, ('potsdam', 'loveda', 'dlrsd'), 2
T5_TOL, T5_NEED = 1.0, 4
T6_FLOOR = -1.0
_G = {}


# ============================================================================ prep (segov3)
def cmd_prep(a):
    import prompt_ceiling as pc
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    man = {}
    for ds in a.datasets:
        S = pc.selection(ds, a.fair_dir, a.alt_root, draw=0)
        d = Path(a.data_root).expanduser() / IMG[ds] / 'img_dir' / 'val'
        imgs = {p.stem: str(p) for p in d.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif')}
        ev = sorted(S['ev'])
        miss = [s for s in ev if s not in imgs]
        if miss:
            raise SystemExit('⛔ %s: %d evaluation tiles have no image in %s (e.g. %s)' % (ds, len(miss), d, miss[:3]))
        man[ds] = dict(k=int(S['k']), tiles=[[s, imgs[s], str(S['files_ev'][s])] for s in ev])
        print('  %s: %d evaluation tiles, images in %s' % (ds, len(ev), d))
    (out / 'manifest.json').write_text(json.dumps(man))


# ============================================================================ predict (procsam3)
def starts(n, win):
    if n <= win:
        return [0]
    s = list(range(0, n - win, win)) + [n - win]
    return sorted(set(s))


def tree_prob(model, x, torch, win=WIN):
    """x (1, 3, H, W) normalised. Tree probability (H, W), windows of `win` px (the last one aligned to the edge,
    overlaps averaged). Returns (prob, number of forward passes)."""
    F = torch.nn.functional
    H, W = x.shape[-2:]
    acc = torch.zeros((H, W), dtype=torch.float32, device=x.device)
    cnt = torch.zeros((H, W), dtype=torch.float32, device=x.device)
    n = 0
    for y0 in starts(H, win):
        for x0 in starts(W, win):
            crop = x[:, :, y0:y0 + win, x0:x0 + win]
            lg = model(crop)
            lg = F.interpolate(lg, size=crop.shape[-2:], mode='bilinear', align_corners=False)
            p = lg.softmax(1)[0, _G.get('tree_index', 1)]
            acc[y0:y0 + win, x0:x0 + win] += p
            cnt[y0:y0 + win, x0:x0 + win] += 1
            n += 1
    return acc / cnt, n


def predict_tile(model, rgb, scale, raw_shape, k, torch):
    """rgb uint8 (H, W, 3) -> uint8 tree probability on the cache grid (raw_shape[::k])."""
    F = torch.nn.functional
    dev = _G.get('dev', 'cpu')
    x = torch.from_numpy(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].copy()).to(dev)
    if scale != 1.0:
        hw = (max(32, int(round(x.shape[-2] * scale))), max(32, int(round(x.shape[-1] * scale))))
        x = F.interpolate(x, size=hw, mode='bilinear', align_corners=False, antialias=scale < 1)
    p, n = tree_prob(model, x, torch)
    if tuple(p.shape) != tuple(raw_shape):
        p = F.interpolate(p[None, None], size=tuple(raw_shape), mode='bilinear', align_corners=False,
                          antialias=p.shape[0] > raw_shape[0])[0, 0]
    p = p[::k, ::k]
    return (p.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(), n


def cmd_predict(a):
    import torch
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation
    out = Path(a.out).expanduser()
    man = json.loads((out / 'manifest.json').read_text())
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev != 'cuda' and not a.allow_cpu:
        raise SystemExit('⛔ no GPU visible')
    net = SegformerForSemanticSegmentation.from_pretrained(MODEL).to(dev).eval()
    id2 = {int(i): str(n).lower() for i, n in net.config.id2label.items()}
    print('model %s: %d labels %s' % (MODEL, net.config.num_labels, id2))
    if net.config.num_labels != 2:
        raise SystemExit('⛔ the model is not binary')
    ti = [i for i, n in id2.items() if 'tree' in n or 'canopy' in n]
    if len(ti) != 1:
        print('  label names do not name the tree class; using index 1 (the foreground of a binary model)')
        ti = [1]
    _G.update(dev=dev, tree_index=ti[0])
    model = lambda x: net(pixel_values=x).logits                                   # noqa: E731
    cost = {}
    with torch.inference_mode():
        for ds in a.datasets:
            f = out / ('tree_%s.npz' % ds)
            if f.exists():
                print('  %s: done before' % ds)
                continue
            m = man[ds]
            k, tiles = m['k'], m['tiles']
            if a.limit:
                tiles = tiles[:a.limit]
            P = []                                  # per tile (n_pol, gh, gw): frame sizes can differ (UAVid)
            sec, fw = {p: 0.0 for p in POLICIES}, {p: 0 for p in POLICIES}
            torch.cuda.reset_peak_memory_stats() if dev == 'cuda' else None
            for i, (stem, img, npz) in enumerate(tiles):
                rgb = np.asarray(Image.open(img).convert('RGB'))
                raw = np.load(npz)['gt'].shape
                want = (len(range(0, raw[0], k)), len(range(0, raw[1], k)))
                cur = np.zeros((len(POLICIES),) + want, np.uint8)
                for j, pol in enumerate(POLICIES):
                    sc = SCALE_R[ds] if pol == 'R' else 1.0
                    if pol == 'R' and sc == 1.0:
                        cur[1] = cur[0]
                        continue
                    t0 = time.time()
                    p, n = predict_tile(model, rgb, sc, raw, k, torch)
                    if dev == 'cuda':
                        torch.cuda.synchronize()
                    sec[pol] += time.time() - t0
                    fw[pol] += n
                    if p.shape != want:
                        raise SystemExit('⛔ G-grid: %s %s: map %s, the cache grid is %s' % (ds, stem, p.shape, want))
                    cur[j] = p
                P.append(cur)
                if i == 0:                                                         # G-det
                    p2, _ = predict_tile(model, rgb, 1.0, raw, k, torch)
                    if not np.array_equal(p2, P[0][0]):
                        raise SystemExit('⛔ G-det: %s: the same tile gave two different maps' % ds)
                if (i + 1) % 200 == 0:
                    print('    %s %d / %d  (%.2f s/tile N, %.2f s/tile R)' % (ds, i + 1, len(tiles), sec['N'] / (i + 1),
                                                                             sec['R'] / (i + 1)), flush=True)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else 0.0
            cost = dict(n=len(tiles), peak_gb=peak, **{'s_' + p: sec[p] / len(tiles) for p in POLICIES},
                        **{'fw_' + p: fw[p] / len(tiles) for p in POLICIES})
            np.savez_compressed(f, stems=np.array([t[0] for t in tiles]), cost=json.dumps(cost),
                                **{'p%d' % i: x for i, x in enumerate(P)})
            print('PREDICT %s DONE: %d tiles, N %.2f s/tile (%.1f passes), R %.2f s/tile (%.1f passes), peak %.1f GB'
                  % (ds, len(tiles), cost['s_N'], cost['fw_N'], cost['s_R'], cost['fw_R'], peak), flush=True)


# ============================================================================ score (segov3)
def tile_arrays(flat, g0, nc, bg, w, edges, tree):
    """Per pixel: the base decision and the decision with the tree class removed from the argmax."""
    P = len(g0)
    ar = np.arange(P)
    sc = flat * w

    def dec(pred):
        b = np.clip((flat[ar, pred] * NB).astype(np.int32), 0, NB - 1)
        return np.where((pred != bg) & (b >= edges[pred]), pred, bg)

    d1 = dec(sc.argmax(1))
    sc[:, tree] = -np.inf
    return d1, dec(sc.argmax(1))


def tile_confusions(flat, g0, spec, nc, bg, bases, tree):
    """spec (n_pol, P) uint8 tree probability. Returns B (n_base, nc, ncp) base confusions and
    K (n_pol, n_base, n_thr, nc, ncp) composed confusions."""
    ncp = max(nc, bg + 1)
    base = g0.astype(np.int64) * ncp
    B = np.zeros((len(bases), nc, ncp), np.int32)
    K = np.zeros((spec.shape[0], len(bases), len(THRS), nc, ncp), np.int32)
    cut = np.ceil(THRS * 255 - 1e-9).astype(np.int32)
    for bi, (w, e) in enumerate(bases):
        d1, dx = tile_arrays(flat, g0, nc, bg, w, e, tree)
        B[bi] = np.bincount(base + d1, minlength=nc * ncp).reshape(nc, ncp)
        for pi in range(spec.shape[0]):
            for ti in range(len(THRS)):
                K[pi, bi, ti] = np.bincount(base + np.where(spec[pi] >= cut[ti], tree, dx),
                                            minlength=nc * ncp).reshape(nc, ncp)
    return B, K


def spec_counts(g0, spec, tree):
    """(n_pol, n_thr, 3): tp, fp, fn of the specialist's own tree mask against our labels."""
    cut = np.ceil(THRS * 255 - 1e-9).astype(np.int32)
    y = g0 == tree
    out = np.zeros((spec.shape[0], len(THRS), 3), np.int64)
    for pi in range(spec.shape[0]):
        for ti in range(len(THRS)):
            m = spec[pi] >= cut[ti]
            out[pi, ti] = [(m & y).sum(), (m & ~y).sum(), (~m & y).sum()]
    return out


def _score_tile(i):
    from fair_eval import load_tile
    stem, path = _G['tiles'][i]
    nc, bg, tree = _G['nc'], _G['bg'], _G['tree']
    ncp = max(nc, bg + 1)
    L, gt = load_tile(path, _G['k'])
    spec = _G['P'][i]
    if spec.shape[1:] != gt.shape:
        raise SystemExit('⛔ G-grid: %s: specialist map %s, cache grid %s' % (stem, spec.shape[1:], gt.shape))
    m = gt > 0
    if not m.any():
        return (i, np.zeros((2, nc, ncp), np.int32), np.zeros((len(POLICIES), 2, len(THRS), nc, ncp), np.int32),
                np.zeros((len(POLICIES), len(THRS), 3), np.int64), np.zeros((2, nc, ncp), np.int32))
    flat, g0 = L[:, m].T, gt[m].astype(np.int64) - 1
    sp = spec[:, m]
    B, K = tile_confusions(flat, g0, sp, nc, bg, _G['bases'], tree)
    perfect = np.where(g0 == tree, 255, 0).astype(np.uint8)[None]
    _, Kp = tile_confusions(flat, g0, perfect, nc, bg, _G['bases'], tree)
    if not (np.all(B.sum((1, 2)) == m.sum()) and np.all(K.sum((3, 4)) == m.sum())):
        raise SystemExit('⛔ G-grid: %s: a labelled pixel is not counted once' % stem)
    return i, B, K, spec_counts(g0, sp, tree), Kp[0, :, T_Z]


def iou_of(C):
    C = np.asarray(C, np.float64)
    nc = C.shape[-2]
    tp = C[..., np.arange(nc), np.arange(nc)]
    den = C.sum(-1) + C.sum(-2)[..., :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def land_full(C, real):
    v = iou_of(C)
    with np.errstate(invalid='ignore'):
        return np.nanmean(v[..., real], -1), np.nanmean(v, -1)


def analyse(ds, meta, B, K, SC, Kp, ev, a0=None):
    """B (T, 2, nc, ncp); K (T, pol, 2, thr, nc, ncp); SC (T, pol, thr, 3); Kp (T, 2, nc, ncp).
    a0: step A0's X of draw 0 (T, 2, 2, nc, nc, ncp) or None."""
    from point_budget import scene_keys_of, boot_weights
    real, tree, nc = meta['real'], meta['tree'], meta['nc']
    T = B.shape[0]
    W = boot_weights(scene_keys_of(ds, list(ev)), 0)

    def boot(X):
        return (W @ X.reshape(T, -1).astype(np.float64)).reshape((len(W),) + X.shape[1:])

    Bb, Kb, Kpb = boot(B), boot(K), boot(Kp)
    lb, fb = land_full(Bb, real)                                            # (boot, base)
    lk, fk = land_full(Kb, real)                                            # (boot, pol, base, thr)
    lp, _ = land_full(Kpb, real)

    def ci(v):
        return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]

    sc = SC.sum(0).astype(np.float64)
    siou = 100.0 * sc[..., 0] / np.maximum(sc.sum(-1), 1)                   # (pol, thr)
    res = dict(tree=meta['classes'][tree], n_tiles=T, n_scenes=len(set(scene_keys_of(ds, list(ev)))), cells={})
    iou_b = iou_of(B.sum(0))
    for pi, pol in enumerate(POLICIES):
        for bi, bn in enumerate('AC'):
            g = lk[:, pi, bi, :] - lb[:, bi][:, None]                        # (boot, thr)
            gf = fk[:, pi, bi, :] - fb[:, bi][:, None]
            th = int(np.nanargmax(g[0]))
            iou_z = iou_of(K[:, pi, bi, T_Z].sum(0))
            cell = dict(sam_tree_iou=float(iou_b[bi, tree]), spec_iou_z=float(siou[pi, T_Z]),
                        spec_iou_best=float(siou[pi].max()), base_land=float(lb[0, bi]), base_full=float(fb[0, bi]),
                        Z=ci(g[:, T_Z]), Z_full=ci(gf[:, T_Z]), H=ci(g[:, th]), H_full=ci(gf[:, th]),
                        H_thr=float(THRS[th]), perfect=float(lp[0, bi] - lb[0, bi]),
                        per_class={meta['classes'][c]: [float(iou_b[bi, c]), float(iou_z[c])] for c in range(nc)})
            if a0 is not None:
                from specialist_room import base_and_excl, compose, rates
                tot = a0.sum(0).astype(np.float64)
                Cb, Cx = base_and_excl(tot[bi, 0], tot[bi, 1], tree)
                q = siou[pi, T_Z] / 100.0
                al, pr = rates(q, Cb.sum(-1), tree)
                cell['a0_sim'] = float(land_full(compose(Cb, Cx, tree, al, pr), real)[0] - land_full(Cb, real)[0])
                cell['a0_perfect'] = float(land_full(compose(Cb, Cx, tree, 0.0, 0.0), real)[0]
                                           - land_full(Cb, real)[0])
            res['cells'][pol + bn] = cell
    return res


def cmd_score(a):
    import multiprocessing as mp
    import prompt_ceiling as pc
    from point_budget import edges_of
    out = Path(a.out).expanduser()
    man = json.loads((out / 'manifest.json').read_text())
    res, gates, cost = {}, {}, {}
    for ds in a.datasets:
        f = out / ('tree_%s.npz' % ds)
        if not f.exists():
            print('  %s: no predictions' % ds)
            continue
        z = np.load(f, allow_pickle=False)
        S = pc.selection(ds, a.fair_dir, a.alt_root, draw=0)
        rec, nc, bg, real, s0 = S['rec'], S['nc'], S['bg'], S['real'], S['s0']
        ev = sorted(S['ev'])
        if [str(s) for s in z['stems']] != [str(s) for s in ev]:
            raise SystemExit('⛔ %s: the predicted tiles are not the recorded evaluation tiles of draw 0' % ds)
        tree = rec['classes'].index(TREE[ds])
        Pm = z['P'] if 'P' in z.files else [z['p%d' % i] for i in range(len(ev))]   # stacked (first run) or per tile
        _G.update(nc=nc, bg=bg, tree=tree, k=S['k'], P=Pm, tiles=[(s, S['files_ev'][s]) for s in ev],
                  bases=[(np.ones(nc, np.float32), edges_of(np.full(nc, S['tau']))),
                         (np.asarray(s0['w'], np.float32), edges_of(s0['tau_c']))])
        ncp = max(nc, bg + 1)
        T = len(ev)
        B = np.zeros((T, 2, nc, ncp), np.int32)
        K = np.zeros((T, len(POLICIES), 2, len(THRS), nc, ncp), np.int32)
        SC = np.zeros((T, len(POLICIES), len(THRS), 3), np.int64)
        Kp = np.zeros((T, 2, nc, ncp), np.int32)
        with mp.get_context('fork').Pool(a.workers) as pool:
            for i, b, k_, sc, kp in pool.imap_unordered(_score_tile, range(T), chunksize=4):
                B[i], K[i], SC[i], Kp[i] = b, k_, sc, kp
        lA, lC = (float(land_full(B[:, i].sum(0), real)[0]) for i in range(2))
        gates[ds] = dict(A=[lA, s0['A_land']], C=[lC, s0['C_land']])
        print('  %s gates: A %.3f vs %.3f | C %.3f vs %.3f' % (ds, lA, s0['A_land'], lC, s0['C_land']))
        if abs(lA - s0['A_land']) > TOL_LAND or abs(lC - s0['C_land']) > TOL_LAND:
            raise SystemExit('⛔ G-A/C: %s does not reproduce the recorded land-cover mIoU' % ds)
        a0 = None
        fa = Path(a.a0_dir).expanduser() / ('sp_%s_d0.npz' % ds)
        if fa.exists():
            za = np.load(fa, allow_pickle=False)
            if [str(s) for s in za['ev']] == [str(s) for s in ev]:
                a0 = za['X']
        meta = dict(real=real, tree=tree, nc=nc, classes=rec['classes'])
        res[ds] = analyse(ds, meta, B, K, SC, Kp, ev, a0)
        if a0 is not None:                                                    # G-id
            for bn in 'AC':
                c = res[ds]['cells']['R' + bn]
                if abs(c['perfect'] - c['a0_perfect']) > 1e-6:
                    raise SystemExit('⛔ G-id: %s base %s: ground truth as specialist gives %+.4f, A0 says %+.4f'
                                     % (ds, bn, c['perfect'], c['a0_perfect']))
            gates[ds]['id'] = True
        cost[ds] = json.loads(str(z['cost']))
    if not res:
        raise SystemExit('no predictions to score')
    rows, L = render(res, gates, cost)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(
        predictions=[dict(key=k, text=t, measured=m, ok=bool(o)) for k, _, t, m, o in rows], branch=branch(rows),
        results=res, gates=gates, cost=cost), indent=1))
    for r in rows:
        print('| %s | %s | %s | %s |' % (r[0], r[2][:60], r[3][:200], '✅' if r[4] else '⛔'))
    print('- ' + branch(rows))


def need_of(k, n):
    return min(k, n)


def predictions(res):
    dss = [d for d in DATASETS if d in res]
    n = len(dss)
    rc = {d: res[d]['cells']['RC'] for d in dss}
    rows = []

    def gain_row(key, star, arm, text, need):
        hit = sum(rc[d][arm][0] >= GAIN_BAR and rc[d][arm][1] > 0 for d in dss)
        rows.append((key, star, text + ' on ≥ %d of %d' % (need, n),
                     ', '.join('%s %+.2f [%+.2f, %+.2f]' % (d, *rc[d][arm]) for d in dss), hit >= need_of(need, n)))

    gain_row('T1', '⭐', 'H', 'kill line: with the specialist\'s threshold chosen with hindsight, the composition adds '
             '≥ +%.1f land-cover over base C, scene interval above 0,' % GAIN_BAR, T1_NEED)
    gain_row('T2', '', 'Z', 'zero target labels (threshold 0.5): the composition adds ≥ +%.1f land-cover over base C, '
             'scene interval above 0,' % GAIN_BAR, T2_NEED)
    hit = sum(rc[d]['spec_iou_z'] > rc[d]['sam_tree_iou'] for d in dss)
    rows.append(('T3', '', 'the published premise: the specialist\'s tree IoU (threshold 0.5) exceeds SAM 3\'s at base '
                 'C on ≥ %d of %d' % (T3_NEED, n),
                 ', '.join('%s %.1f vs %.1f' % (d, rc[d]['spec_iou_z'], rc[d]['sam_tree_iou']) for d in dss),
                 hit >= need_of(T3_NEED, n)))
    s4 = [d for d in T4_SETS if d in res]
    dif = {d: res[d]['cells']['RC']['spec_iou_z'] - res[d]['cells']['NC']['spec_iou_z'] for d in s4}
    rows.append(('T4', '', 'resolution matters: specialist IoU at 10 cm/px exceeds native pixels by ≥ %.0f points on '
                 '≥ %d of %s' % (T4_BAR, T4_NEED, ', '.join(T4_SETS)),
                 ', '.join('%s %+.1f' % (d, v) for d, v in dif.items()),
                 sum(v >= T4_BAR for v in dif.values()) >= need_of(T4_NEED, len(s4)) and len(s4) > 0))
    have = [d for d in dss if 'a0_sim' in rc[d]]
    rows.append(('T5', '', 'A0\'s error model is usable: the measured zero-label gain is within %.1f of A0\'s '
                 'simulated gain at the measured specialist IoU on ≥ %d of %d' % (T5_TOL, T5_NEED, n),
                 ', '.join('%s %+.2f vs %+.2f' % (d, rc[d]['Z'][0], rc[d]['a0_sim']) for d in have),
                 len(have) > 0 and sum(abs(rc[d]['Z'][0] - rc[d]['a0_sim']) <= T5_TOL for d in have)
                 >= need_of(T5_NEED, len(have))))
    rows.append(('T6', '', 'safety: the zero-label composition never loses more than %.1f land-cover (all datasets)'
                 % -T6_FLOOR, ', '.join('%s %+.2f' % (d, rc[d]['Z'][0]) for d in dss),
                 all(rc[d]['Z'][0] >= T6_FLOOR for d in dss)))
    return rows


def branch(rows):
    ok = {r[0]: r[4] for r in rows}
    if ok['T1'] and ok['T2']:
        return ('T1 ✅ T2 ✅: a deferral rule is worth building. Next: pre-register the label curve (decide per class '
                'at 5 / 25 tiles whether to defer) and the search for building, road and water specialists.')
    if ok['T1']:
        return ('T1 ✅ T2 ⛔: the specialist has value only with target labels to set its threshold. It joins the '
                'equal-label comparison as one more arm; no zero-label method claim.')
    return ('T1 ⛔: direction A is CLOSED for the only specialist with room. The paper reports the measured answer to '
            'the published premise (T3, T6).')


def render(res, gates, cost):
    rows = predictions(res)
    L = ['# A released tree-cover specialist against SAM 3: scorecard (prereg/predict_specialist_tree.md)', '',
         'Generated by `scripts/specialist_tree.py score` from the prediction list. Specialist: `%s`, as released. '
         'SegEarth-OV3 scores from the recorded caches; recorded evaluation tiles of fair-eval draw 0. Policy N: '
         'native pixels; policy R: resampled to 10 cm/px (primary). Arm Z: specialist threshold 0.5, nothing fitted. '
         'Arm H: threshold chosen with hindsight on the evaluation tiles (a ceiling). Gains are land-cover '
         '(real-class) mIoU over the named base unless marked full; 95%% scene bootstrap. Datasets present: %s.'
         % (MODEL, ', '.join(res)), '',
         '| | | prediction | measured (policy R, base C) | |', '|---|---|---|---|---|']
    for k, star, text, meas, ok in rows:
        L.append('| %s | %s | %s | %s | %s |' % (k, star, text, meas, '✅' if ok else '⛔'))
    L += ['', '**Branch:** ' + branch(rows), '', '## Gates and cost', '',
          '| dataset | tiles | scenes | A ours / record | C ours / record | ground truth as specialist = A0 | '
          's/tile N | s/tile R | passes/tile N | passes/tile R | peak GB |', '|' + '---|' * 11]
    for ds in res:
        g, c = gates[ds], cost.get(ds, {})
        L.append('| %s | %d | %d | %.2f / %.2f | %.2f / %.2f | %s | %s | %s | %s | %s | %s |' % (
            ds, res[ds]['n_tiles'], res[ds]['n_scenes'], *g['A'], *g['C'], '✅' if g.get('id') else 'not checked',
            *['%.2f' % c[k] if k in c else '—' for k in ('s_N', 's_R')],
            *['%.1f' % c[k] if k in c else '—' for k in ('fw_N', 'fw_R', 'peak_gb')]))
    L += ['', '## All arms', '',
          '| dataset (class) | policy | base | SAM 3 tree IoU | specialist IoU at 0.5 | specialist IoU, best threshold '
          '| Z: land-cover | Z: full | H: land-cover (threshold) | H: full | perfect specialist | A0 simulated at the '
          'measured IoU |', '|' + '---|' * 12]
    for ds in res:
        for key, c in res[ds]['cells'].items():
            L.append('| %s (%s) | %s | %s | %.1f | %.1f | %.1f | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] | '
                     '%+.2f [%+.2f, %+.2f] (%.2f) | %+.2f | %+.2f | %s |' % (
                         ds, res[ds]['tree'], key[0], key[1], c['sam_tree_iou'], c['spec_iou_z'], c['spec_iou_best'],
                         *c['Z'], *c['Z_full'], *c['H'], c['H_thr'], c['H_full'][0], c['perfect'],
                         '%+.2f' % c['a0_sim'] if 'a0_sim' in c else '—'))
    L += ['', '## Per-class IoU, policy R, base C: SAM 3 alone → with the specialist at threshold 0.5', '']
    for ds in res:
        pc_ = res[ds]['cells']['RC']['per_class']
        L.append('- **%s:** ' % ds + '; '.join('%s %.1f → %.1f' % (n, v[0], v[1]) for n, v in pc_.items()))
    return rows, L


# ============================================================================ self-tests
def selftest(a):
    rng = np.random.default_rng(3)
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print('  %s %s' % ('✅' if cond else '⛔', name))

    from point_budget import edges_of
    from specialist_room import tile_counts, base_and_excl, compose
    for nc, bg in ((5, 0), (4, 4)):
        ncp = max(nc, bg + 1)
        P = 6000
        g0 = rng.integers(0, nc, P)
        flat = rng.random((P, nc)).astype(np.float32) * 0.6
        flat[np.arange(P), g0] += rng.random(P).astype(np.float32) * 0.4
        flat = np.clip(flat, 0, 0.999)
        w = np.exp(rng.normal(0, 0.3, nc)).astype(np.float32)
        e = edges_of(rng.uniform(0.2, 0.5, nc))
        tree = [c for c in range(nc) if c != bg][1]
        spec = rng.integers(0, 256, (2, P)).astype(np.uint8)
        spec[0, g0 == tree] = np.maximum(spec[0, g0 == tree], 140)
        B, K = tile_confusions(flat, g0, spec, nc, bg, [(w, e)], tree)
        sc = flat * w
        pr = sc.argmax(1)
        d1 = np.where((pr != bg) & (np.clip((flat[np.arange(P), pr] * NB).astype(int), 0, NB - 1) >= e[pr]), pr, bg)
        sc[:, tree] = -np.inf
        px = sc.argmax(1)
        dx = np.where((px != bg) & (np.clip((flat[np.arange(P), px] * NB).astype(int), 0, NB - 1) >= e[px]), px, bg)
        conf = lambda d: np.bincount(g0 * ncp + d, minlength=nc * ncp).reshape(nc, ncp)       # noqa: E731
        chk('nc %d bg %d: base confusion equals the direct rule' % (nc, bg), np.array_equal(B[0], conf(d1)))
        chk('composition at 0.5 equals the direct rule (probability ≥ 0.5 means byte ≥ 128)',
            np.array_equal(K[0, 0, T_Z], conf(np.where(spec[0] >= 128, tree, dx))))
        chk('a stricter threshold never adds tree pixels',
            all(K[0, 0, i][:, tree].sum() >= K[0, 0, i + 1][:, tree].sum() for i in range(len(THRS) - 1)))
        perfect = np.where(g0 == tree, 255, 0).astype(np.uint8)[None]
        _, Kp = tile_confusions(flat, g0, perfect, nc, bg, [(w, e)], tree)
        N1, N2 = tile_counts(flat, g0, nc, bg, w, e)
        Cb, Cx = base_and_excl(N1, N2, tree)
        chk('ground truth as specialist equals A0\'s perfect composition (G-id path)',
            np.allclose(Kp[0, 0, T_Z], compose(Cb.astype(float), Cx.astype(float), tree, 0.0, 0.0)))
        s = spec_counts(g0, spec, tree)
        m = spec[0] >= 128
        chk('specialist counts', list(s[0, T_Z]) == [(m & (g0 == tree)).sum(), (m & (g0 != tree)).sum(),
                                                      (~m & (g0 == tree)).sum()])
    # scoring path end to end on synthetic tiles
    nc, bg, T, tree = 5, 0, 12, 2
    Bs, Ks, Ss, Kps, Xs = [], [], [], [], []
    for t in range(T):
        g0 = rng.integers(0, nc, 2000)
        fl = np.clip(rng.random((2000, nc)).astype(np.float32) * 0.6, 0, 0.999)
        fl[np.arange(2000), g0] = np.clip(fl[np.arange(2000), g0] + 0.3, 0, 0.999)
        sp = np.where(g0 == tree, rng.integers(90, 256, 2000), rng.integers(0, 150, 2000)).astype(np.uint8)
        sp = np.stack([sp, sp])
        bases = [(np.ones(nc, np.float32), edges_of(np.full(nc, 0.3))), (np.ones(nc, np.float32), edges_of(np.full(nc, 0.4)))]
        b, k_ = tile_confusions(fl, g0, sp, nc, bg, bases, tree)
        _, kp = tile_confusions(fl, g0, np.where(g0 == tree, 255, 0).astype(np.uint8)[None], nc, bg, bases, tree)
        Bs.append(b); Ks.append(k_); Ss.append(spec_counts(g0, sp, tree)); Kps.append(kp[0, :, T_Z])
        Xs.append(np.stack([np.stack(tile_counts(fl, g0, nc, bg, w_, e_)) for w_, e_ in bases]))
    meta = dict(real=[1, 2, 3, 4], tree=tree, nc=nc, classes=['background', 'building', 'tree', 'road', 'water'])
    r = analyse('synthetic', meta, np.stack(Bs), np.stack(Ks), np.stack(Ss), np.stack(Kps),
                ['t%d' % t for t in range(T)], np.stack(Xs))
    c = r['cells']['RC']
    chk('analyse: perfect specialist equals A0 (%.4f vs %.4f)' % (c['perfect'], c['a0_perfect']),
        abs(c['perfect'] - c['a0_perfect']) < 1e-9)
    chk('analyse: hindsight ≥ zero-label', c['H'][0] >= c['Z'][0] - 1e-12)
    chk('analyse: perfect ≥ hindsight', c['perfect'] >= c['H'][0] - 1e-9)
    rows, lines = render({'potsdam': r}, {'potsdam': dict(A=[1, 1], C=[1, 1], id=True)},
                         {'potsdam': dict(s_N=.1, s_R=.2, fw_N=1, fw_R=1, peak_gb=2)})
    chk('render: six predictions, four arm rows', len(rows) == 6 and sum(l.startswith('| potsdam (tree)') for l in lines) == 4)

    def fab(z, h, si, sa, sim):
        return dict(Z=[z, z - .3, z + .3], H=[h, h - .3, h + .3], spec_iou_z=si, sam_tree_iou=sa, a0_sim=sim)
    good = {d: dict(cells=dict(RC=fab(3, 4, 80, 50, 3.2), NC=fab(1, 2, 60, 50, 1))) for d in DATASETS}
    bad = {d: dict(cells=dict(RC=fab(-2, 0.5, 40, 50, 1.5), NC=fab(-2, 0, 39, 50, 1))) for d in DATASETS}
    chk('evaluator: planted pass', all(x[4] for x in predictions(good)))
    chk('evaluator: planted fail', not any(x[4] for x in predictions(bad)))
    chk('branches differ', len({branch(predictions(good)), branch(predictions(bad))}) == 2)
    print('SPECIALIST-TREE-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def selftest_predict(a):
    import torch
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print('  %s %s' % ('✅' if cond else '⛔', name))

    chk('window starts cover the image', starts(1024, 1024) == [0] and starts(3072, 1024) == [0, 1024, 2048]
        and starts(2160, 1024) == [0, 1024, 1136] and starts(500, 1024) == [0])

    def fake(x):                                   # "tree" where the first channel is positive, at 1/4 resolution
        z = torch.nn.functional.avg_pool2d(x[:, :1], 4) * 50
        return torch.cat([-z, z], 1)
    _G.update(dev='cpu', tree_index=1)
    rgb = np.zeros((2160, 3840, 3), np.uint8)
    rgb[:, 1920:] = 255
    p, n = predict_tile(fake, rgb, 1.0, (540, 960), 1, torch)
    chk('large frame: 12 windows, grid shape, left half 0 and right half 1',
        n == 12 and p.shape == (540, 960) and p[:, :470].max() == 0 and p[:, 490:].min() == 255)
    rgb = np.zeros((512, 512, 3), np.uint8)
    rgb[256:] = 255
    for sc in (0.5, 0.9, 3.0):
        p, n = predict_tile(fake, rgb, sc, (512, 512), 2, torch)
        chk('scale %.1f: grid (256, 256), top 0 and bottom 1 (%d passes)' % (sc, n),
            p.shape == (256, 256) and p[:120].max() == 0 and p[136:].min() == 255)
    p1, _ = predict_tile(fake, rgb, 1.0, (512, 512), 2, torch)
    p2, _ = predict_tile(fake, rgb, 1.0, (512, 512), 2, torch)
    chk('deterministic', np.array_equal(p1, p2))
    print('SPECIALIST-TREE-PREDICT-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    sub.add_parser('selftest-predict')
    for name in ('prep', 'predict', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--out', default='~/fable_outputs/a1_tree')
        p.add_argument('--datasets', nargs='+', default=DATASETS)
        p.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
        p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    sub.choices['prep'].add_argument('--data-root', default='~/SegEarth-OV-3/data')
    sub.choices['predict'].add_argument('--limit', type=int, default=0)
    sub.choices['predict'].add_argument('--allow-cpu', action='store_true')
    s = sub.choices['score']
    s.add_argument('--a0-dir', default='~/fable_outputs/specialist')
    s.add_argument('--workers', type=int, default=8)
    s.add_argument('--md', default=str(REPO / 'results' / 'specialist_tree' / 'SCORECARD.md'))
    s.add_argument('--json', default=str(REPO / 'results' / 'specialist_tree' / 'specialist_tree.json'))
    a = ap.parse_args()
    {'selftest': selftest, 'selftest-predict': selftest_predict, 'prep': cmd_prep, 'predict': cmd_predict,
     'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
