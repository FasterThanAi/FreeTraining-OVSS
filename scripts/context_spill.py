"""Context spillover: does what SURROUNDS a tile change what SAM 3 predicts INSIDE it?

Pre-registration: prereg/predict_context_spillover.md

Each Potsdam val tile (interior tiles only, so the tile always sits at offset (256, 256) of a
1024 frame) is shown to the model inside surrounds of controlled composition, all cut from OTHER
source images, and only the tile's own 512x512 pixels are scored:

  f     the tile on a flat frame of the source image's mean colour (neutral)
  H<k>  a real 1024 window whose ring (frame minus the tile) is RICH in class k   (top --top)
  L<k>  a real 1024 window whose ring holds <= --low of class k                   (random)

Ground truth of the DONOR images is used only to choose surrounds; nothing about the scored tile
is ever used to choose anything. Spillover of class k = FP rate of k on the tile under H<k> minus
under L<k> (pooled over tiles; delete-one-source-image jackknife t interval).

Per frame the segmentor's own P_fused (dual-head scores BEFORE the presence gate) and S_pres are
read off the model, so the effect is decomposed exactly: the H/L pair is recombined as
dense-from-one x presence-from-the-other (Shapley shares). Gate: recombining a frame with its OWN
presence must reproduce the segmentor's prediction (<= 1e-4 of pixels may differ).

    # GPU, in ~/SegEarth-OV-3 with the segov3 env (~55 min for 308 tiles x 11 frames):
    python ~/FreeTraining-OVSS/scripts/context_spill.py run --config configs/cfg_potsdam.py \\
        --out ~/outputs/spill_potsdam
    # CPU, anywhere:
    python ~/FreeTraining-OVSS/scripts/context_spill.py report --out ~/outputs/spill_potsdam \\
        --md results/spill/potsdam.md --json results/spill/potsdam.json
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_pad as cp  # noqa: E402

GATE_DISAGREE = 1e-4


# ------------------------------------------------------------------ geometry and selection
def interior(boxes, area_hw, W, th, tw):
    """Tiles whose centred W-window lies inside the source image without shifting, so the tile
    sits at offset ((W-tw)//2, (W-th)//2). boxes: {stem: (area, (x0,y0,x1,y1))}."""
    keep = []
    for s, (a, b) in boxes.items():
        win = cp.window(b, area_hw[a], W)
        if win[2:4] == (W, W) and win[4:] == ((W - tw) // 2, (W - th) // 2) \
                and (b[2] - b[0], b[3] - b[1]) == (tw, th):
            keep.append(s)
    return sorted(keep)


def ring_mask(W, ox, oy, th, tw):
    m = np.ones((W, W), bool)
    m[oy:oy + th, ox:ox + tw] = False
    return m


def candidates(gt_canvas, W, stride, ring, nc):
    """Every W-window of every source image on a stride grid, with its RING composition.
    gt_canvas: {area: (H, W) int, nc = no label}. Returns list of (area, x0, y0, share(nc,))."""
    out = []
    for a in sorted(gt_canvas):
        g = gt_canvas[a]
        H, Wd = g.shape
        for y0 in range(0, H - W + 1, stride):
            for x0 in range(0, Wd - W + 1, stride):
                r = g[y0:y0 + W, x0:x0 + W][ring]
                cnt = np.bincount(r[r < nc], minlength=nc).astype(float)
                if cnt.sum() == 0:
                    continue
                out.append((a, x0, y0, cnt / cnt.sum()))
    return out


def pick_surrounds(cands, centre_area, real, rng, top=10, low=0.01):
    """{arm: (area, x0, y0, share)}: H<k> random among the `top` richest-in-k windows of other
    source images, L<k> random among windows of other images with ring share of k <= low.
    If NO window meets `low` (Vaihingen road: impervious surface is in every 1024 ring), L<k> is
    random among the `top` POOREST windows instead (prereg amendment A1). The fallback draws the
    same single integer, so every case that meets `low` is unchanged."""
    other = [c for c in cands if c[0] != centre_area]
    out, fell = {}, []
    for k in real:
        rich = sorted(other, key=lambda c: -c[3][k])[:top]
        poor = [c for c in other if c[3][k] <= low]
        if not poor:
            poor = sorted(other, key=lambda c: c[3][k])[:top]
            fell.append(k)
        if not rich or not poor:
            raise SystemExit(f'⛔ class {k}: no surround from another source image for centre {centre_area}')
        out[f'H{k}'] = rich[rng.integers(len(rich))]
        out[f'L{k}'] = poor[rng.integers(len(poor))]
    out['_fallback'] = fell
    return out


def compose(tile, donor_canvas, x0, y0, W, ox, oy):
    fr = donor_canvas[y0:y0 + W, x0:x0 + W].copy()
    fr[oy:oy + tile.shape[0], ox:ox + tile.shape[1]] = tile
    return fr


def flat(tile, mean, W, ox, oy):
    fr = np.empty((W, W) + tile.shape[2:], tile.dtype)
    fr[...] = np.round(mean).astype(tile.dtype)
    fr[oy:oy + tile.shape[0], ox:ox + tile.shape[1]] = tile
    return fr


# ------------------------------------------------------------------ the decision rule (numpy)
def decide(fused, pres, qidx, ncls, tau, bg):
    """The segmentor's postprocess on one view: P_final = P_fused * S_pres per query, collapse
    queries to classes by max, argmax, raw max below tau -> bg. fused (nq,h,w), pres (nq,)."""
    s = fused * np.asarray(pres, np.float32)[:, None, None]
    qidx = np.asarray(qidx)
    if len(qidx) != ncls:
        s = np.stack([s[qidx == c].max(0) for c in range(ncls)])
    pred = s.argmax(0)
    tau = np.asarray(tau, np.float32)
    thd = tau if tau.ndim == 0 else tau[pred]
    pred[s.max(0) < thd] = bg
    return pred


def per_class_pres(pres, qidx, ncls):
    qidx = np.asarray(qidx)
    return np.array([np.max(np.asarray(pres)[qidx == c]) for c in range(ncls)])


def tile_record(gt, frames, qidx, ncls, tau, bg, real, inner):
    """frames: {arm: (pred (h,w), fused (nq,h,w), pres (nq,))}, all cropped to the tile.
    Returns a dict of small arrays for this tile (confusions for every arm, inner region, the
    two cross recombinations per class, presence per class, gate counts)."""
    rec = dict(conf={}, conf_in={}, pres={}, gate_px=0, gate_diff=0)
    inmask = np.zeros(gt.shape, bool)
    inmask[inner:gt.shape[0] - inner, inner:gt.shape[1] - inner] = True
    for a, (pred, fused, pres) in frames.items():
        mine = decide(fused, pres, qidx, ncls, tau, bg)
        rec['gate_px'] += mine.size
        rec['gate_diff'] += int((mine != pred).sum())
        rec['conf'][a] = cp.confusion(gt, pred.astype(np.int64), ncls)
        rec['conf_in'][a] = cp.confusion(np.where(inmask, gt, ncls), pred.astype(np.int64), ncls)
        rec['pres'][a] = per_class_pres(pres, qidx, ncls)
    for k in real:
        (_, fH, pH), (_, fL, pL) = frames[f'H{k}'], frames[f'L{k}']
        rec['conf'][f'DH{k}PL'] = cp.confusion(gt, decide(fH, pL, qidx, ncls, tau, bg), ncls)
        rec['conf'][f'DL{k}PH'] = cp.confusion(gt, decide(fL, pH, qidx, ncls, tau, bg), ncls)
    return rec


def save_record(path, rec, shares, area):
    flat_ = {f'conf__{a}': c for a, c in rec['conf'].items()}
    flat_.update({f'confin__{a}': c for a, c in rec['conf_in'].items()})
    flat_.update({f'pres__{a}': p for a, p in rec['pres'].items()})
    flat_.update({f'share__{a}': s for a, s in shares.items()})
    np.savez(path, area=area, gate=np.array([rec['gate_px'], rec['gate_diff']]), **flat_)


def load_records(tiles_dir):
    recs = []
    for f in sorted(Path(tiles_dir).glob('*.npz')):
        z = np.load(f)
        r = dict(stem=f.stem, area=str(z['area']), gate=z['gate'], conf={}, conf_in={}, pres={}, share={})
        for key in z.files:
            if '__' in key:
                kind, a = key.split('__', 1)
                {'conf': r['conf'], 'confin': r['conf_in'], 'pres': r['pres'], 'share': r['share']}[kind][a] = z[key]
        recs.append(r)
    return recs


# ------------------------------------------------------------------ statistics
def fp_rate(C, j):
    neg = C.sum() - C[j].sum()
    return 100.0 * (C[:, j].sum() - C[j, j]) / neg if neg else float('nan')


def recall(C, j):
    pos = C[j].sum()
    return 100.0 * C[j, j] / pos if pos else float('nan')


def pooled(recs, arm, field='conf'):
    return sum(r[field][arm] for r in recs)


def jackknife(recs, stat):
    """Delete-one-source-image jackknife: (estimate, se, lo, hi) with a t interval."""
    from math import sqrt
    areas = sorted({r['area'] for r in recs})
    est = stat(recs)
    G = len(areas)
    if G < 3:
        return est, float('nan'), float('nan'), float('nan')
    loo = np.array([stat([r for r in recs if r['area'] != a]) for a in areas])
    se = sqrt((G - 1) / G * np.sum((loo - loo.mean()) ** 2))
    t = T975.get(G - 1, 1.96)
    return est, se, est - t * se, est + t * se


T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
        28: 2.048, 29: 2.045, 30: 2.042, 31: 2.040, 32: 2.037, 33: 2.035, 34: 2.032, 35: 2.030, 36: 2.028,
        37: 2.026, 38: 2.024, 39: 2.023, 40: 2.021}


def analyse(recs, real, names):
    """Everything the pre-registration scores, from per-tile records."""
    out = dict(classes={}, n_tiles=len(recs), n_areas=len({r['area'] for r in recs}))
    gp = sum(int(r['gate'][0]) for r in recs)
    gd = sum(int(r['gate'][1]) for r in recs)
    out['gate_frac'] = gd / max(gp, 1)
    for k in real:
        H, L = f'H{k}', f'L{k}'

        def spill(rs, field='conf', a=H, b=L, j=k):
            return fp_rate(pooled(rs, a, field), j) - fp_rate(pooled(rs, b, field), j)

        S = jackknife(recs, lambda rs: spill(rs))
        Sin = jackknife(recs, lambda rs: spill(rs, 'conf_in'))
        offd = [spill(recs, j=j) for j in real if j != k]
        Rk = recall(pooled(recs, H), k) - recall(pooled(recs, L), k)
        F = lambda arm: fp_rate(pooled(recs, arm), k)  # noqa: E731
        hh, ll, hl, lh = F(H), F(L), F(f'DH{k}PL'), F(f'DL{k}PH')
        pres_eff = 0.5 * ((lh - ll) + (hh - hl))
        dense_eff = 0.5 * ((hl - ll) + (hh - lh))
        dp = np.array([r['pres'][H][k] - r['pres'][L][k] for r in recs])
        absent = [r for r in recs if r['conf'][H][k].sum() == 0]
        hall = float('nan')
        if absent:
            CH, CL = pooled(absent, H), pooled(absent, L)
            hall = 100.0 * (CH[:, k].sum() / CH.sum() - CL[:, k].sum() / CL.sum())
        dmiou = (cp.miou(pooled(recs, H), real) - cp.miou(pooled(recs, L), real))
        shH = float(np.mean([r['share'][H][k] for r in recs]))
        shL = float(np.mean([r['share'][L][k] for r in recs]))
        out['classes'][names[k]] = dict(
            k=k, spill=S, spill_inner=Sin, fp_H=hh, fp_L=ll, offdiag=offd,
            offdiag_mean=float(np.mean(offd)), recall_delta=Rk, pres_effect=pres_eff,
            dense_effect=dense_eff, pres_share=pres_eff / (pres_eff + dense_eff) if (pres_eff + dense_eff) else float('nan'),
            dpres_mean=float(dp.mean()), dpres_pos=float((dp > 0).mean()),
            absent_tiles=len(absent), halluc_pp=hall, dmiou_real=dmiou, ring_share_H=shH, ring_share_L=shL)
    out['f_miou_real'] = cp.miou(pooled(recs, 'f'), real)
    return out


def score(an):
    C = an['classes']
    sig = [n for n, c in C.items() if c['spill'][2] > 0 and c['spill'][0] >= 0.25]
    inner = [n for n, c in C.items() if c['spill_inner'][2] > 0]
    spec = [n for n, c in C.items() if c['spill'][0] > c['offdiag_mean']]
    dpres = [n for n, c in C.items() if c['dpres_mean'] > 0]
    pmed = [n for n, c in C.items() if c['spill'][0] > 0 and c['pres_share'] >= 0.5]
    hall = [n for n, c in C.items() if np.isfinite(c['halluc_pp']) and c['halluc_pp'] >= 1.0]
    kill = all(c['spill'][2] <= 0 <= c['spill'][3] or not np.isfinite(c['spill'][2]) for c in C.values()) \
        and all(abs(c['spill'][0]) < 0.25 for c in C.values())
    P = [('G', f'recombination with own presence reproduces the segmentor (≤ {GATE_DISAGREE:g} of px differ)',
          f'{an["gate_frac"]:.2e}', an['gate_frac'] <= GATE_DISAGREE),
         ('P1', 'spillover S_k ≥ +0.25 pp with jackknife 95% CI > 0, for ≥ 3 of 5 classes',
          f'{len(sig)} of {len(C)} ({", ".join(sig) or "none"})', len(sig) >= 3),
         ('P2', 'non-local: inner 256² (≥ 128 px from the surround) S_k CI > 0 for ≥ 2 classes',
          f'{len(inner)} ({", ".join(inner) or "none"})', len(inner) >= 2),
         ('P3', 'concept-specific: S_k exceeds the mean off-diagonal Δ FP of that surround pair, ≥ 4 of 5',
          f'{len(spec)} of {len(C)}', len(spec) >= 4),
         ('P4', 'presence rises: mean ΔS_pres(k) > 0 for all 5', f'{len(dpres)} of {len(C)}', len(dpres) == len(C)),
         ('P5', 'presence-mediated: Shapley presence share ≥ 50% of a positive S_k, for ≥ 3 classes',
          f'{len(pmed)} ({", ".join(pmed) or "none"})', len(pmed) >= 3),
         ('P6', 'hallucination: on tiles with NO k, H_k raises the k-predicted share by ≥ 1 pp, ≥ 2 classes',
          f'{len(hall)} ({", ".join(hall) or "none"})', len(hall) >= 2),
         ('K', 'KILL: every S_k CI contains 0 and every |S_k| < 0.25 pp', 'fired' if kill else 'not fired', not kill)]
    if not P[0][3]:
        branch = '⛔ Gate failed: the recombination does not reproduce the segmentor. Nothing is read.'
    elif kill:
        branch = ('⛔ KILL: no detectable spillover. SAM 3\'s context gain is local evidence, with no composition '
                  'hazard. Direction closes; reported with the synthetic power figure.')
    elif P[1][3] and P[5][3]:
        branch = ('⭐ P1 and P5 hold: concept spillover exists and runs through the presence gate. Phase 1 '
                  '(own pre-registration): dose-response, Vaihingen, CLIP sliding-window methods as the no-global-'
                  'gate contrast, and a mitigation.')
    elif P[1][3]:
        branch = ('⭐ P1 holds, P5 does not: spillover exists and runs through the DENSE evidence (global '
                  'attention), not the presence gate. Phase 1 as above, mechanism restated.')
    else:
        branch = '⚠️ Partial: spillover on fewer than 3 classes. Report per class; no phase 1 without a new prereg.'
    return P, branch


def score_vaihingen(an):
    """prereg/predict_spillover_vaihingen.md: the Potsdam per-class pattern, as fixed bars."""
    C = an['classes']
    sig = lambda c: c['spill'][2] > 0 and c['spill'][0] >= 0.25  # noqa: E731
    g, b, t, c = C['grass'], C['building'], C['tree'], C['car']
    P = [('G', f'recombination with own presence reproduces the segmentor (≤ {GATE_DISAGREE:g} of px differ)',
          f'{an["gate_frac"]:.2e}', an['gate_frac'] <= GATE_DISAGREE, True),
         ('V1', 'grass AND building: S_k ≥ +0.25 pp with jackknife CI > 0',
          f'grass {g["spill"][0]:+.2f} [{g["spill"][2]:+.2f}, {g["spill"][3]:+.2f}], building {b["spill"][0]:+.2f} '
          f'[{b["spill"][2]:+.2f}, {b["spill"][3]:+.2f}]', sig(g) and sig(b), True),
         ('V2', 'tree AND car immune: point S_k < +0.25 pp',
          f'tree {t["spill"][0]:+.2f}, car {c["spill"][0]:+.2f}', t['spill'][0] < 0.25 and c['spill'][0] < 0.25, True),
         ('V3', 'building goes through the gate: presence part > dense part and presence part > 0',
          f'presence {b["pres_effect"]:+.2f} / dense {b["dense_effect"]:+.2f}',
          b['pres_effect'] > b['dense_effect'] and b['pres_effect'] > 0, True),
         ('V4', 'grass is non-local: inner-256² CI > 0',
          f'{g["spill_inner"][0]:+.2f} [{g["spill_inner"][2]:+.2f}, {g["spill_inner"][3]:+.2f}]',
          g['spill_inner'][2] > 0, True),
         ('V5', 'grass hallucination: on tiles with no grass, ≥ +1 pp grass-labelled (needs ≥ 5 such tiles)',
          f'{g["halluc_pp"]:+.2f} pp on {g["absent_tiles"]} tiles',
          np.isfinite(g['halluc_pp']) and g['halluc_pp'] >= 1.0, g['absent_tiles'] >= 5)]
    ok = {k: (o, sc) for k, _, _, o, sc in P}
    if not ok['G'][0]:
        branch = '⛔ Gate failed: nothing is read.'
    elif ok['V1'][0] and ok['V2'][0]:
        branch = ('⭐ V1 and V2 hold: the class pattern replicates across sensors (RGB 5 cm → IRRG 9 cm). Write it '
                  'up; the mechanism test (does the gate only amplify existing off-class evidence?) and the CLIP '
                  'contrast each get their own pre-registration.')
    elif ok['V1'][0]:
        branch = '⚠️ V1 holds, V2 does not: spillover is broader on Vaihingen. Report per class; the immunity claim is Potsdam-only.'
    else:
        branch = ('⛔ V1 fails: the Potsdam spillover does not replicate on both classes. It stays a one-dataset '
                  'observation in SPILLOVER_RESULTS.md; no phase 2.')
    return [(k, t, m, o if sc else None) for k, t, m, o, sc in P], branch


# ------------------------------------------------------------------ the run loop (injectable)
def process(tiles, boxes, img_canvas, gt_canvas, load_tile, load_gt, infer, real, nc, tau, bg, qidx,
            W, stride, top, low, inner, seed, out, log):
    """infer(frame) -> (pred (W,W), fused (nq,W,W), pres (nq,)) as numpy."""
    any_tile = load_tile(tiles[0])
    th, tw = any_tile.shape[:2]
    ox, oy = (W - tw) // 2, (W - th) // 2
    ring = ring_mask(W, ox, oy, th, tw)
    cands = candidates(gt_canvas, W, stride, ring, nc)
    log(f'  {len(cands)} candidate surrounds from {len(gt_canvas)} source images')
    (out / 'tiles').mkdir(parents=True, exist_ok=True)
    # every surround is chosen BEFORE any inference (each tile has its own rng), so a design gap
    # stops the run at once and the fallback use is logged up front
    picks = [pick_surrounds(cands, boxes[s][0], real, np.random.default_rng([seed, i]), top, low)
             for i, s in enumerate(tiles)]
    for k in real:
        nf = sum(k in p['_fallback'] for p in picks)
        shL = np.mean([p[f'L{k}'][3][k] for p in picks])
        shH = np.mean([p[f'H{k}'][3][k] for p in picks])
        log(f'  class {k}: ring share H {shH:.3f} / L {shL:.3f}; poorest-{top} fallback on {nf} of {len(picks)} tiles')
    t0 = time.time()
    for i, s in enumerate(tiles):
        dst = out / 'tiles' / f'{s}.npz'
        if dst.exists():
            continue
        area = boxes[s][0]
        sur = {a: v for a, v in picks[i].items() if a != '_fallback'}
        tile, gt = load_tile(s), load_gt(s)
        mean = img_canvas(area).reshape(-1, tile.shape[-1]).mean(0)
        frames, shares = {}, {}
        jobs = [('f', flat(tile, mean, W, ox, oy), np.full(nc, np.nan))]
        for a, (da, x0, y0, sh) in sur.items():
            jobs.append((a, compose(tile, img_canvas(da), x0, y0, W, ox, oy), sh))
        for a, fr, sh in jobs:
            pred, fused, pres = infer(fr)
            frames[a] = (pred[oy:oy + th, ox:ox + tw], fused[:, oy:oy + th, ox:ox + tw], pres)
            shares[a] = sh
        rec = tile_record(gt, frames, qidx, nc, tau, bg, real, inner)
        save_record(dst, rec, shares, area)
        if (i + 1) % 10 == 0 or i + 1 == len(tiles):
            g = rec['gate_diff'] / max(rec['gate_px'], 1)
            log(f'  [{i + 1}/{len(tiles)}] {(time.time() - t0) / 60:.1f} min, gate on this tile {g:.1e}')


def sample_tiles(inner_tiles, boxes, per_area, seed):
    rng = np.random.default_rng(seed)
    by = {}
    for s in inner_tiles:
        by.setdefault(boxes[s][0], []).append(s)
    out = []
    for a in sorted(by):
        t = sorted(by[a])
        out += [t[j] for j in sorted(rng.choice(len(t), min(per_area, len(t)), replace=False))]
    return out


# ------------------------------------------------------------------ subcommands
def cmd_run(args):
    sys.path.insert(0, os.getcwd())
    import segearthov3_segmentor  # noqa: F401
    import custom_datasets        # noqa: F401
    import custom_transforms      # noqa: F401
    from PIL import Image
    from mmseg.apis import init_model, inference_model

    stems0, img_dir0, ann_dir0, ext, aext, rzl = cp.dataset(args.config)
    where, stems = {}, []
    for sp in args.splits.split(','):
        # another split of the same dataset: the config's layout with '/val' replaced
        idir = img_dir0 if sp == 'val' else Path(str(img_dir0).replace('/val', f'/{sp}'))
        adir = ann_dir0 if sp == 'val' else Path(str(ann_dir0).replace('/val', f'/{sp}'))
        if not idir.is_dir() or not adir.is_dir():
            raise SystemExit(f'⛔ no {sp} split at {idir} / {adir}')
        st = sorted(q.stem for q in idir.glob(f'*{ext}'))
        clash = set(st) & set(where)
        if clash:
            raise SystemExit(f'⛔ tile names repeat across splits: {sorted(clash)[:3]}')
        where.update({x: (idir, adir) for x in st})
        stems += st
        print(f'  split {sp}: {len(st)} tiles from {idir}')
    stems = sorted(stems)
    names = cp.class_names(args.config)
    nc = len(names)
    model = init_model(args.config, device='cuda')
    if not hasattr(model, 'last_fused') or not hasattr(model, 'last_presence'):
        raise SystemExit('⛔ this segearthov3_segmentor.py is not the instrumented one. Run:\n'
                         '   cp ~/FreeTraining-OVSS/reference/segearthov3_segmentor.py ~/SegEarth-OV-3/')
    bg = int(model.bg_idx)
    if model.prob_thd_vec is not None:
        tau = model.prob_thd_vec.cpu().numpy()
    else:
        tau = np.float32(model.prob_thd)
    qidx = model.query_idx.cpu().numpy()
    real = [c for c in range(nc) if c != bg]
    print(f'{len(stems)} tiles, classes {names}, bg_idx {bg} ({names[bg]}), tau {tau}, queries {len(qidx)}')

    load_img = lambda s: np.array(Image.open(where[s][0] / f'{s}{ext}').convert('RGB'))  # noqa: E731
    load_raw = lambda s: np.array(Image.open(where[s][1] / f'{s}{aext}'))  # noqa: E731
    order = cp.choose_order(stems, load_img, print)
    boxes = cp.boxes_for(stems, order)
    areas = {}
    for s, (a, b) in boxes.items():
        areas.setdefault(a, []).append((s, b))
    hw = {a: (max(b[3] for _, b in t), max(b[2] for _, b in t)) for a, t in areas.items()}
    gt_canvas = {}
    for a, tl in sorted(areas.items()):
        raw, cov, _, dis = cp.paste(tl, load_raw)
        if not cov.all() or dis:
            raise SystemExit(f'⛔ {a}: labels do not reassemble cleanly')
        gt_canvas[a] = cp.gt_from_raw(raw, rzl, nc)
    cache = {}

    def img_canvas(a):
        if a not in cache:
            c, cov, _, dis = cp.paste(areas[a], load_img)
            if not cov.all() or dis:
                raise SystemExit(f'⛔ {a}: images do not reassemble cleanly')
            cache[a] = c
        return cache[a]

    th, tw = load_img(stems[0]).shape[:2]
    inner_tiles = interior(boxes, hw, args.window, th, tw)
    tiles = sample_tiles(inner_tiles, boxes, args.per_area, args.seed)
    print(f'{len(inner_tiles)} interior tiles; sampled {len(tiles)} ({args.per_area} per source image)')
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'meta.json').write_text(json.dumps(dict(
        config=args.config, classes=names, bg=bg, real=real, tau=np.asarray(tau).tolist(), window=args.window,
        stride=args.stride, top=args.top, low=args.low, inner=args.inner, seed=args.seed,
        per_area=args.per_area, order=order, n_tiles=len(tiles), splits=args.splits), indent=1))
    tmpd = Path(tempfile.mkdtemp(prefix='spill_'))
    tmp = tmpd / 'frame.png'

    def infer(fr):
        Image.fromarray(fr).save(tmp)
        r = inference_model(model, str(tmp))
        pred = r.pred_sem_seg.data[0].cpu().numpy()
        fused = model.last_fused.float().cpu().numpy()
        pres = np.asarray(model.last_presence, np.float32)
        if pres.shape[0] != 1 or fused.shape[1:] != pred.shape:
            raise SystemExit(f'⛔ expected one view at frame size: presence {pres.shape}, '
                             f'fused {fused.shape}, pred {pred.shape}')
        return pred, fused, pres[0]

    process(tiles, boxes, img_canvas, gt_canvas, lambda s: load_img(s),
            lambda s: cp.gt_from_raw(load_raw(s), rzl, nc), infer, real, nc, tau, bg, qidx,
            args.window, args.stride, args.top, args.low, args.inner, args.seed, out, print)
    tmp.unlink(missing_ok=True)
    tmpd.rmdir()
    print('done. Next: context_spill.py report --out', out)


def cmd_report(args):
    out = Path(args.out).expanduser()
    meta = json.loads((out / 'meta.json').read_text())
    recs = load_records(out / 'tiles')
    if len(recs) < meta['n_tiles']:
        raise SystemExit(f'⛔ only {len(recs)} of {meta["n_tiles"]} tiles done: the run is incomplete')
    an = analyse(recs, meta['real'], meta['classes'])
    P, branch = (score_vaihingen if args.scorecard == 'vaihingen' else score)(an)
    f = lambda x: f'{x:+.2f}' if np.isfinite(x) else '—'  # noqa: E731
    L = [f'# Context spillover — {args.title}', '',
         f'`{out}` · {an["n_tiles"]} interior tiles from {an["n_areas"]} source images · window {meta["window"]} · '
         f'τ {meta["tau"]} · surrounds from OTHER source images', '',
         f'Arm f (flat surround) real-class mIoU on these tiles: {an["f_miou_real"]:.2f}', '',
         '| class | ring share H / L | FP H / L (%) | **S_k** (pp) [95% CI] | inner S_k [CI] | off-diag mean | '
         'Δ recall | ΔS_pres | presence share | absent tiles: Δ k-pred (pp) | Δ real mIoU (H−L) |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for n, c in an['classes'].items():
        s, si = c['spill'], c['spill_inner']
        L.append(f'| {n} | {c["ring_share_H"]:.2f} / {c["ring_share_L"]:.3f} | {c["fp_H"]:.2f} / {c["fp_L"]:.2f} | '
                 f'**{f(s[0])}** [{f(s[2])}, {f(s[3])}] | {f(si[0])} [{f(si[2])}, {f(si[3])}] | '
                 f'{f(c["offdiag_mean"])} | {f(c["recall_delta"])} | {c["dpres_mean"]:+.3f} '
                 f'({100 * c["dpres_pos"]:.0f}% tiles >0) | {c["pres_share"]:.2f} | '
                 f'{f(c["halluc_pp"])} (n={c["absent_tiles"]}) | {f(c["dmiou_real"])} |')
    L += ['', '| | prediction | measured | |', '|---|---|---|---|']
    for k, txt, m, ok in P:
        L.append(f'| **{k}** | {txt} | {m} | {"— unscorable" if ok is None else ("✅" if ok else "⛔")} |')
    L += ['', '## Branch (fixed in advance)', '', branch]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text('\n'.join(L) + '\n')
    if args.json:
        Path(args.json).write_text(json.dumps(dict(meta=meta, analysis=an,
                                                   predictions=[dict(k=k, text=t, measured=m, ok=None if o is None else bool(o)) for k, t, m, o in P],
                                                   branch=branch), indent=1, default=float))
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--window', type=int, default=1024)
    r.add_argument('--stride', type=int, default=512, help='grid of candidate surround windows')
    r.add_argument('--top', type=int, default=10)
    r.add_argument('--low', type=float, default=0.01)
    r.add_argument('--inner', type=int, default=128, help='margin of the inner region (P2)')
    r.add_argument('--per-area', type=int, default=22)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--splits', default='val', help="comma list; 'train' swaps '/val' in the config's paths")
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--json', default=None)
    p.add_argument('--scorecard', choices=('pilot', 'vaihingen'), default='pilot')
    p.add_argument('--title', default='Potsdam pilot')
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
