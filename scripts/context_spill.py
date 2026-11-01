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
SMOKE_AGREE = 0.80          # operational stop only: below this the config is wrong, not noisy
G0_MIOU = 0.5               # prereg/predict_context_family.md: arm a vs the recorded cache
G0_MIN_TILES = 20           # a reference holding fewer of the run's tiles cannot gate it


def ref_pred(ref_dir, stem, tau, bg):
    """Thresholded prediction of a recorded cache tile, at the cache's stride, or None if the
    tile or its `pred` is missing (histogram-only caches store no prediction)."""
    f = Path(ref_dir) / f'{stem}.npz'
    if not f.is_file():
        return None
    z = np.load(f)
    if 'pred' not in z or 'conf' not in z:
        return None
    meta = Path(ref_dir) / '_meta.json'
    st = int(json.loads(meta.read_text()).get('stride', 1)) if meta.is_file() else 1
    pred = z['pred'].astype(np.int64)
    t = np.asarray(tau, np.float32)
    thr = t[pred] if t.ndim else t
    return np.where(z['conf'].astype(np.float32) < thr, bg, pred), st


def ref_confusion(ref_dir, stems, tau, bg, nc):
    """Pooled confusion of a recorded cache's thresholded prediction over the `stems` it holds
    (cache gt: 0 = ignore, c+1 = class c), and the stems used. A reference made from one split
    (Vaihingen: val) covers only that split's tiles; the caller compares on those alone."""
    C = np.zeros((nc, nc), np.int64)
    used = []
    for s in stems:
        rp = ref_pred(ref_dir, s, tau, bg)
        if rp is None:
            continue
        g = np.load(Path(ref_dir) / f'{s}.npz')['gt'].astype(np.int64) - 1
        C += cp.confusion(np.where(g < 0, nc, g), rp[0], nc)
        used.append(s)
    return C, used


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


# ------------------------------------------------------------------ a layout recovered by edge matching (LoveDA)
def load_layout(path, stems, th, tw):
    """results/context_check/loveda_map.json ({tile file: {component, gx, gy, split}}, written by
    context_dataset_check.py jigsaw). Only 'target' tiles (the evaluated split) are placed, so every
    context pixel comes from the split that is scored. Returns boxes {stem: ('c<comp>', (x0,y0,x1,y1))}
    on each component's own grid, the stems the layout does not place, and the file's sha256."""
    import hashlib
    raw = Path(path).expanduser().read_bytes()
    m = json.loads(raw)
    have = set(stems)
    cells, by = {}, {}
    for name, v in m.items():
        s = Path(name).stem
        if v.get('split') != 'target' or s not in have:
            continue
        key = (int(v['component']), int(v['gx']), int(v['gy']))
        if key in cells:
            raise SystemExit(f'⛔ layout places {cells[key]} and {s} in the same cell {key}')
        cells[key] = s
        by.setdefault(key[0], []).append(key)
    boxes = {}
    for comp, ks in by.items():
        mx, my = min(k[1] for k in ks), min(k[2] for k in ks)
        for k in ks:
            x0, y0 = (k[1] - mx) * tw, (k[2] - my) * th
            boxes[cells[k]] = (f'c{comp}', (x0, y0, x0 + tw, y0 + th))
    return boxes, sorted(have - set(boxes)), hashlib.sha256(raw).hexdigest()


def interior_layout(boxes, W, th, tw):
    """Tiles whose centred W-window is covered by placed tiles (no hole, no shift), so the tile sits
    at offset ((W-tw)//2, (W-th)//2). With a larger W the eligible set only shrinks (windows nest)."""
    cells = {}
    for s, (a, b) in boxes.items():
        cells.setdefault(a, set()).add((b[0] // tw, b[1] // th))
    ox, oy = (W - tw) // 2, (W - th) // 2
    keep = []
    for s, (a, b) in boxes.items():
        x0, y0 = b[0] - ox, b[1] - oy
        if x0 < 0 or y0 < 0:
            continue
        need = {(i, j) for i in range(x0 // tw, (x0 + W - 1) // tw + 1)
                for j in range(y0 // th, (y0 + W - 1) // th + 1)}
        if need <= cells[a]:
            keep.append(s)
    return sorted(keep)


class LayoutCanvas:
    """One component of a layout, never built whole (the largest LoveDA one is 27 x 23 tiles, ~2 GB):
    a slice is assembled from the tiles it touches, and a slice touching a cell with no tile refuses."""

    def __init__(self, area_tiles, load, th, tw, keep=32):
        self.cells = {(b[0] // tw, b[1] // th): s for s, b in area_tiles}
        if len(self.cells) != len(area_tiles):
            raise SystemExit('⛔ two tiles of one layout component share a cell')
        self.load, self.th, self.tw, self.keep = load, th, tw, keep
        self.shape = (max(b[3] for _, b in area_tiles), max(b[2] for _, b in area_tiles))
        self._lru, self._mean = {}, None

    def _tile(self, s):
        if s in self._lru:
            self._lru[s] = self._lru.pop(s)
        else:
            a = self.load(s)
            if a.shape[:2] != (self.th, self.tw):
                raise SystemExit(f'⛔ layout tile {s} is {a.shape[:2]}, not {(self.th, self.tw)}')
            self._lru[s] = a
            while len(self._lru) > self.keep:
                self._lru.pop(next(iter(self._lru)))
        return self._lru[s]

    def __getitem__(self, key):
        sy, sx = key
        y0, y1, x0, x1 = sy.start or 0, sy.stop, sx.start or 0, sx.stop
        if sy.step not in (None, 1) or sx.step not in (None, 1) or y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0:
            raise SystemExit(f'⛔ layout slice [{y0}:{y1}, {x0}:{x1}] is not a plain in-range window')
        out = None
        for j in range(y0 // self.th, (y1 - 1) // self.th + 1):
            for i in range(x0 // self.tw, (x1 - 1) // self.tw + 1):
                s = self.cells.get((i, j))
                if s is None:
                    raise SystemExit(f'⛔ layout window [{y0}:{y1}, {x0}:{x1}] touches cell {(i, j)}, which has no tile')
                a = self._tile(s)
                if out is None:
                    out = np.zeros((y1 - y0, x1 - x0) + a.shape[2:], a.dtype)
                cy0, cx0 = j * self.th, i * self.tw
                ty0, ty1 = max(y0, cy0), min(y1, cy0 + self.th)
                tx0, tx1 = max(x0, cx0), min(x1, cx0 + self.tw)
                out[ty0 - y0:ty1 - y0, tx0 - x0:tx1 - x0] = a[ty0 - cy0:ty1 - cy0, tx0 - cx0:tx1 - cx0]
        return out

    def pixel_mean(self):
        """Mean colour over the component's tiles (the flat arm's 'source image mean')."""
        if self._mean is None:
            tot, n = None, 0
            for s in self.cells.values():
                a = self.load(s)
                v = a.reshape(-1, a.shape[-1]).astype(np.int64).sum(0)
                tot = v if tot is None else tot + v
                n += a.shape[0] * a.shape[1]
            self._mean = tot / n
        return self._mean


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
        if f'H{k}' not in frames or f'L{k}' not in frames:
            continue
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
            W, stride, top, low, inner, seed, out, log, arms=('spill',), thin=1, infer_ab=None, max_tiles=0,
            only=None, save_masks=False):
    """infer(frame) -> (pred (W,W), fused (nq,W,W), pres (nq,)) as numpy.
    arms: 'spill' = f + H<k>/L<k>; 'f' = the flat surround alone; 'a' = the tile alone; 'c' = its REAL window;
    'ab' = the tile inside the batch its recorded cache was made with (infer_ab(stem), same return;
    amendment A1 of prereg/predict_context_family.md, for a pipeline whose output depends on batch-mates).
    thin: score every thin-th tile of the sample. Surrounds are always drawn with the tile's index in
    the FULL sample, so a thinned run uses exactly the surrounds of the unthinned one."""
    if 'ab' in arms and infer_ab is None:
        raise SystemExit("⛔ arm 'ab' needs a batch inference function (--batch-ref)")
    any_tile = load_tile(tiles[0])
    th, tw = any_tile.shape[:2]
    ox, oy = (W - tw) // 2, (W - th) // 2
    (out / 'tiles').mkdir(parents=True, exist_ok=True)
    picks = [{'_fallback': []} for _ in tiles]
    if 'spill' in arms:                        # surrounds are needed by the spill arms alone
        ring = ring_mask(W, ox, oy, th, tw)
        cands = candidates(gt_canvas, W, stride, ring, nc)
        log(f'  {len(cands)} candidate surrounds from {len(gt_canvas)} source images')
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
    keep = list(range(0, len(tiles), thin))
    if max_tiles:                              # an early check on the first tiles of the full run (resumable)
        keep = keep[:max_tiles]
    if only is not None:                       # a few named tiles, at their index in the FULL sample (same surrounds)
        missing = sorted(set(only) - {tiles[i] for i in keep})
        if missing:
            raise SystemExit(f'⛔ --only: {missing} are not in this run\'s (thinned) sample')
        keep = [i for i in keep if tiles[i] in set(only)]
    if save_masks:
        (out / 'masks').mkdir(parents=True, exist_ok=True)
    for n_done, i in enumerate(keep):
        s = tiles[i]
        dst = out / 'tiles' / f'{s}.npz'
        if dst.exists():
            continue
        area = boxes[s][0]
        sur = {a: v for a, v in picks[i].items() if a != '_fallback'}
        tile, gt = load_tile(s), load_gt(s)
        cv = img_canvas(area)
        mean = cv.pixel_mean() if hasattr(cv, 'pixel_mean') else cv.reshape(-1, tile.shape[-1]).mean(0)
        frames, shares = {}, {}
        jobs = []
        if 'spill' in arms or 'f' in arms:     # f alone: prereg/predict_clip_rescale.md
            jobs.append(('f', flat(tile, mean, W, ox, oy), np.full(nc, np.nan)))
        if 'spill' in arms:
            for a, (da, x0, y0, sh) in sur.items():
                jobs.append((a, compose(tile, img_canvas(da), x0, y0, W, ox, oy), sh))
        if 'a' in arms:
            jobs.append(('a', tile, np.full(nc, np.nan)))
        if 'c' in arms:
            bx0, by0 = boxes[s][1][0] - ox, boxes[s][1][1] - oy      # interior: the window is unshifted
            win = img_canvas(area)[by0:by0 + W, bx0:bx0 + W].copy()
            if win.shape[:2] != (W, W) or not np.array_equal(win[oy:oy + th, ox:ox + tw], tile):
                raise SystemExit(f'⛔ {s}: its real window is {win.shape[:2]} or its centre is not the tile')
            jobs.append(('c', win, np.full(nc, np.nan)))
        for a, fr, sh in jobs:
            pred, fused, pres = infer(fr)
            if a != 'a':
                pred, fused = pred[oy:oy + th, ox:ox + tw], fused[:, oy:oy + th, ox:ox + tw]
            if pred.shape != gt.shape:
                raise SystemExit(f'⛔ {s} arm {a}: prediction {pred.shape} vs label {gt.shape}')
            frames[a] = (pred, fused, pres)
            shares[a] = sh
        if 'ab' in arms:
            pred, fused, pres = infer_ab(s)
            if pred.shape != gt.shape:
                raise SystemExit(f'⛔ {s} arm ab: prediction {pred.shape} vs label {gt.shape}')
            frames['ab'], shares['ab'] = (pred, fused, pres), np.full(nc, np.nan)
        rec = tile_record(gt, frames, qidx, nc, tau, bg, real, inner)
        save_record(dst, rec, shares, area)
        if save_masks:                         # for a qualitative figure: predictions and the frames shown
            imgs = {a: fr for a, fr, _ in jobs}
            np.savez_compressed(out / 'masks' / f'{s}.npz', gt=gt.astype(np.uint8), tile=tile,
                                ox=ox, oy=oy, **{f'pred__{a}': frames[a][0].astype(np.uint8) for a in frames},
                                **{f'frame__{a}': imgs[a] for a in imgs if a != 'a'})
        if (n_done + 1) % 10 == 0 or n_done + 1 == len(keep):
            g = rec['gate_diff'] / max(rec['gate_px'], 1)
            log(f'  [{n_done + 1}/{len(keep)}] {(time.time() - t0) / 60:.1f} min, gate on this tile {g:.1e}')


def sample_tiles(inner_tiles, boxes, per_area, seed):
    rng = np.random.default_rng(seed)
    by = {}
    for s in inner_tiles:
        by.setdefault(boxes[s][0], []).append(s)
    out = []
    for a in sorted(by):
        t = sorted(by[a])
        if per_area <= 0:                      # every eligible tile (a layout run)
            out += t
            continue
        out += [t[j] for j in sorted(rng.choice(len(t), min(per_area, len(t)), replace=False))]
    return out


# ------------------------------------------------------------------ subcommands
def cmd_run(args):
    sys.path.insert(0, os.getcwd())
    if args.backend == 'sam3':                 # cwd ~/SegEarth-OV-3, env segov3
        import segearthov3_segmentor  # noqa: F401
        import custom_datasets        # noqa: F401
        import custom_transforms      # noqa: F401
    elif args.backend == 'mmseg':              # cwd ~/SegEarth-OV or ~/ConInfer, env coninfer
        import coninfer_cache         # noqa: F401  registers SegEarthSegmentation + SimFeatUp fallback
    else:                                      # procsam3: cwd ~/ProC-SAM3, env procsam3
        import importlib
        for q in (os.path.join(os.getcwd(), 'configs'), os.getcwd()):
            if q in sys.path:
                sys.path.remove(q)
            sys.path.insert(0, q)
        if not os.path.isfile('eval.py'):
            raise SystemExit('⛔ --backend procsam3 runs from inside ~/ProC-SAM3 (eval.py not found)')
        proc_eval = importlib.import_module('eval')   # their eval.py imports (registers) their modules
    from PIL import Image
    from mmseg.apis import init_model, inference_model

    if bool(args.img_dir) != bool(args.ann_dir) or (args.img_dir and args.rzl is None):
        raise SystemExit('⛔ --img-dir, --ann-dir and --rzl go together (print them with `dirs`)')
    stems0, img_dir0, ann_dir0, ext, aext, rzl = cp.dataset(args.config) if not args.img_dir else \
        (None, Path(args.img_dir), Path(args.ann_dir), None, None, bool(args.rzl))
    if args.img_dir:                           # the SAME tiles as another pipeline's run (`dirs`)
        ext = next(e for e in cp.EXTS if any(img_dir0.glob(f'*{e}')))
        aext = next((e for e in cp.EXTS if any(ann_dir0.glob(f'*{e}'))), ext)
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
    if args.backend == 'sam3':
        model = init_model(args.config, device='cuda')
    else:
        # mmseg's init_model injects model.pretrained / model.train_cfg, which SegEarth-OV's
        # SegEarthSegmentation does not accept (18 Oct). Build it as mmengine's Runner does
        # (the audit's coninfer_cache path), with nothing added to the config's model dict.
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmseg.registry import MODELS
        cfg = Config.fromfile(args.config)
        if args.backend == 'procsam3':         # the SHIPPED prompt pool, never a regenerated one
            m = cfg.get('model', {})
            if m.get('enable_expanded_prompt', False):
                if hasattr(proc_eval, 'normalize_optimize_method'):
                    m['optimize_method'] = proc_eval.normalize_optimize_method(m.get('optimize_method', 'guided'))
                pool = m.get('expanded_prompt_pool_path')
                if not pool or not os.path.isfile(pool):
                    raise SystemExit(f'⛔ prompt pool {pool!r} not found -- refusing to regenerate')
                import hashlib
                print(f'  [frozen] shipped prompt pool {pool}, sha256 '
                      f'{hashlib.sha256(Path(pool).read_bytes()).hexdigest()}')
            cfg.model = m
        init_default_scope(cfg.get('default_scope', 'mmseg'))
        model = MODELS.build(cfg.model)
        model.cfg = cfg
        model.to('cuda').eval()
    if 'test_pipeline' not in model.cfg:       # inference_model reads cfg.test_pipeline
        model.cfg.test_pipeline = model.cfg.test_dataloader.dataset.pipeline
    resize_factor = None
    if args.resize_factor:                     # prereg/predict_clip_rescale.md: keep the tile's own scale
        if args.backend != 'mmseg':
            raise SystemExit('⛔ --resize-factor is for an mmseg pipeline whose test pipeline resizes')
        pl = list(model.cfg.test_pipeline)
        rz = [i for i, st in enumerate(pl) if st.get('type') == 'Resize']
        if len(rz) != 1:
            raise SystemExit(f'⛔ expected one Resize step in the test pipeline, found {len(rz)}: {pl}')
        th0, tw0 = np.array(Image.open(where[stems[0]][0] / f'{stems[0]}{ext}')).shape[:2]
        rz_old = dict(pl[rz[0]])
        resize_factor = rescale_factor(pl[rz[0]], th0, tw0) if args.resize_factor == 'auto' \
            else float(args.resize_factor)
        pl[rz[0]] = dict(type='Resize', scale_factor=resize_factor, keep_ratio=bool(pl[rz[0]].get('keep_ratio')))
        model.cfg.test_pipeline = pl
        rescale_dino(model, pl[rz[0]], resize_factor, rz_old)
        print(f'  resize: {model.cfg.get("test_pipeline")}  (factor {resize_factor:.6f}: a {th0}x{tw0} tile -> '
              f'{round(th0 * resize_factor)}x{round(tw0 * resize_factor)}, a {args.window} frame -> '
              f'{round(args.window * resize_factor)})')
    bg = int(model.bg_idx)
    if args.backend == 'sam3':
        if not hasattr(model, 'last_fused') or not hasattr(model, 'last_presence'):
            raise SystemExit('⛔ this segearthov3_segmentor.py is not the instrumented one. Run:\n'
                             '   cp ~/FreeTraining-OVSS/reference/segearthov3_segmentor.py ~/SegEarth-OV-3/')
        tau = model.prob_thd_vec.cpu().numpy() if model.prob_thd_vec is not None else np.float32(model.prob_thd)
        qidx = model.query_idx.cpu().numpy()
    else:
        t = model.prob_thd
        t = t.detach().cpu().numpy() if hasattr(t, 'detach') else t
        tau = np.asarray(t, np.float32)
        tau = tau if tau.ndim else np.float32(tau)
        qidx = np.arange(nc)
        print(f'  {type(model).__name__}: its final seg_logits are the scores; any presence gate stays '
              f'inside them (not separated), S_pres is recorded as 1')
        print(f'  slide_crop {getattr(model, "slide_crop", "?")}, slide_stride {getattr(model, "slide_stride", "?")}, '
              f'test_pipeline {model.cfg.get("test_pipeline")}')
    real = [c for c in range(nc) if c != bg]
    print(f'{len(stems)} tiles, classes {names}, bg_idx {bg} ({names[bg]}), tau {tau}, queries {len(qidx)}')

    load_img = lambda s: np.array(Image.open(where[s][0] / f'{s}{ext}').convert('RGB'))  # noqa: E731
    load_raw = lambda s: np.array(Image.open(where[s][1] / f'{s}{aext}'))  # noqa: E731
    arms = args.arms.split(',')
    th, tw = load_img(stems[0]).shape[:2]
    elig = args.eligible_window or args.window
    layout_sha = None
    if args.layout:                            # tiles placed by edge matching, not by their names (LoveDA)
        if 'spill' in arms:
            raise SystemExit('⛔ --layout runs arms a, f, c (and ab); spill surrounds are not pre-registered there')
        if elig < args.window:
            raise SystemExit('⛔ --eligible-window must be >= --window (a smaller window must use the same tiles)')
        sizes = {Image.open(where[x][0] / f'{x}{ext}').size for x in stems}
        if sizes != {(tw, th)}:
            raise SystemExit(f'⛔ a layout needs one tile size; found {sorted(sizes)}')
        boxes, unplaced, layout_sha = load_layout(args.layout, stems, th, tw)
        order = f'layout {args.layout}'
        print(f'  layout {args.layout} (sha256 {layout_sha[:12]}): {len(boxes)} tiles placed in '
              f'{len({a for a, _ in boxes.values()})} components; {len(unplaced)} not placed')
    else:
        if args.eligible_window and args.eligible_window != args.window:
            raise SystemExit('⛔ --eligible-window is for a --layout run')
        order = cp.choose_order(stems, load_img, print)
        boxes = cp.boxes_for(stems, order)
    areas = {}
    for s, (a, b) in boxes.items():
        areas.setdefault(a, []).append((s, b))
    hw = {a: (max(b[3] for _, b in t), max(b[2] for _, b in t)) for a, t in areas.items()}
    gt_canvas = {}
    cache = {}
    if args.layout:                            # no label canvas: only the spill arms read one
        canv = {a: LayoutCanvas(sorted(tl), load_img, th, tw) for a, tl in areas.items()}
        img_canvas = canv.__getitem__
        inner_tiles = interior_layout(boxes, elig, th, tw)
    else:
        for a, tl in sorted(areas.items()):
            raw, cov, _, dis = cp.paste(tl, load_raw)
            if not cov.all() or dis:
                raise SystemExit(f'⛔ {a}: labels do not reassemble cleanly')
            gt_canvas[a] = cp.gt_from_raw(raw, rzl, nc)

        def img_canvas(a):
            if a not in cache:
                c, cov, _, dis = cp.paste(areas[a], load_img)
                if not cov.all() or dis:
                    raise SystemExit(f'⛔ {a}: images do not reassemble cleanly')
                cache[a] = c
            return cache[a]

        inner_tiles = interior(boxes, hw, args.window, th, tw)
    tiles = sample_tiles(inner_tiles, boxes, args.per_area, args.seed)
    print(f'{len(inner_tiles)} interior tiles (eligible window {elig}); sampled {len(tiles)} '
          f'({args.per_area or "all"} per source image)')
    if not tiles:
        raise SystemExit('⛔ no eligible tile')
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'meta.json').write_text(json.dumps(dict(
        config=args.config, classes=names, bg=bg, real=real, tau=np.asarray(tau).tolist(), window=args.window,
        stride=args.stride, top=args.top, low=args.low, inner=args.inner, seed=args.seed,
        per_area=args.per_area, order=order, n_tiles=len(range(0, len(tiles), args.thin)), splits=args.splits,
        backend=args.backend, arms=args.arms, thin=args.thin, resize_factor=resize_factor,
        layout=args.layout, layout_sha256=layout_sha, eligible_window=elig, tiles=tiles), indent=1))
    tmpd = Path(tempfile.mkdtemp(prefix='spill_'))
    tmp = tmpd / 'frame.png'

    def unpack(r):
        pred = r.pred_sem_seg.data[0].cpu().numpy()
        if args.backend != 'sam3':
            lg = r.seg_logits.data.float().cpu().numpy()
            if lg.shape != (nc,) + pred.shape:
                raise SystemExit(f'⛔ seg_logits {lg.shape} vs ({nc},) + {pred.shape}')
            return pred, lg, np.ones(nc, np.float32)
        fused = model.last_fused.float().cpu().numpy()
        pres = np.asarray(model.last_presence, np.float32)
        if pres.shape[0] != 1 or fused.shape[1:] != pred.shape:
            raise SystemExit(f'⛔ expected one view at frame size: presence {pres.shape}, '
                             f'fused {fused.shape}, pred {pred.shape}')
        return pred, fused, pres[0]

    def infer(fr):
        Image.fromarray(fr).save(tmp)
        return unpack(inference_model(model, str(tmp)))

    infer_ab = None
    if 'ab' in arms:                           # amendment A1: the tile inside its recorded batch
        if args.backend == 'sam3':
            raise SystemExit("⛔ arm 'ab' is for an mmseg pipeline whose output depends on batch-mates")
        bs = args.batch_ref or int(model.cfg.test_dataloader.get('batch_size', 1))
        by_dir = {}
        for x in stems:                        # mmseg lists a dataset's files in sorted path order
            by_dir.setdefault(where[x][0], []).append(x)
        print(f"  arm ab: each tile inside its batch of {bs} in sorted file order (the recorded cache's batches)")

        def infer_ab(s):
            lst = by_dir[where[s][0]]
            i = lst.index(s)
            batch = lst[i // bs * bs:i // bs * bs + bs]
            rs = inference_model(model, [str(where[x][0] / f'{x}{ext}') for x in batch])
            return unpack(rs[batch.index(s)])

    if args.smoke:                             # the real model through the real path, one tile + one window
        s0 = tiles[0]
        a0, (bx0, by0, _, _) = boxes[s0]
        oy, ox = (args.window - th) // 2, (args.window - tw) // 2       # interior: tile sits centred
        win = img_canvas(a0)[by0 - oy:by0 - oy + args.window, bx0 - ox:bx0 - ox + args.window]
        for nm, fr in (('tile', load_img(s0)), ('window', win)):
            t0 = time.time()
            pred, fused, pres = infer(fr)
            mine = decide(fused, pres, qidx, nc, tau, bg)
            g = float((mine != pred).mean()) if mine.shape == pred.shape else 1.0
            print(f'  smoke {nm} {fr.shape[:2]}: pred {pred.shape}, scores {fused.shape} '
                  f'[{fused.min():.3f}, {fused.max():.3f}], presence {pres.shape}, '
                  f'gate {g:.1e}, classes predicted {sorted(set(np.unique(pred).tolist()))}, {time.time() - t0:.1f} s')
            if not g <= GATE_DISAGREE:
                raise SystemExit(f'⛔ smoke: own decision rule disagrees on {g:.1e} of pixels')
        if args.ref_cache:                     # is this the model behind the recorded cache?
            ref = Path(args.ref_cache).expanduser()
            if not ref.is_dir():
                print(f'  ⚠️ reference cache {ref} not found: same-model check skipped')
            else:
                inref = [t for t in tiles if (ref / f'{t}.npz').is_file()] or tiles
                if len(inref) < len(tiles):
                    print(f'  reference holds {len(inref)} of the {len(tiles)} sampled tiles; checking those')
                for s in dict.fromkeys((inref[0], inref[len(inref) // 2], inref[-1])):
                    rp = ref_pred(ref, s, tau, bg)
                    if rp is None:
                        print(f'  ⚠️ {s}: not in the reference cache, or it holds no prediction '
                              '(a reference made from one split, or a histogram-only cache)')
                        continue
                    pr, st = rp
                    mine = infer(load_img(s))[0][::st, ::st]
                    if infer_ab is not None:   # the cache is batch-made: alone is reported, in-batch decides
                        g = cp.gt_from_raw(load_raw(s), rzl, nc)[::st, ::st]
                        ok = g < nc
                        if pr.shape == mine.shape:
                            print(f'  {s}: tile alone agrees with the cache on {100 * float((mine[ok] == pr[ok]).mean()):.2f}% '
                                  '(batch-dependent pipeline: reported, not gated)')
                        mine = infer_ab(s)[0][::st, ::st]
                    g = cp.gt_from_raw(load_raw(s), rzl, nc)[::st, ::st]
                    if pr.shape != mine.shape:
                        raise SystemExit(f'⛔ {s}: cache prediction {pr.shape} vs ours {mine.shape} at stride {st}: '
                                         'the cache is not on this tile grid')
                    ok = g < nc
                    agree = float((mine[ok] == pr[ok]).mean())
                    print(f'  same-model check {s}: {100 * agree:.2f}% of pixels agree with {ref.name} '
                          f'(stride {st})')
                    if agree < SMOKE_AGREE:
                        raise SystemExit(f'⛔ only {100 * agree:.1f}% agreement with the recorded cache: '
                                         'this is not the same model/config (wrong config?)')
        tmp.unlink(missing_ok=True)
        tmpd.rmdir()
        print('SMOKE PASS')
        return
    process(tiles, boxes, img_canvas, gt_canvas, lambda s: load_img(s),
            lambda s: cp.gt_from_raw(load_raw(s), rzl, nc), infer, real, nc, tau, bg, qidx,
            args.window, args.stride, args.top, args.low, args.inner, args.seed, out, print,
            arms=arms, thin=args.thin, infer_ab=infer_ab, max_tiles=args.max_tiles,
            only=([t for t in args.only.split(',') if t] if args.only else None), save_masks=args.save_masks)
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


def cmd_dirs(args):
    """Print the absolute image dir, label dir and reduce_zero_label of a config's test split, so a
    second pipeline can be run on exactly the same tiles and labels."""
    _, img_dir, ann_dir, _, _, rzl = cp.dataset(args.config)
    print(Path(img_dir).resolve(), Path(ann_dir).resolve(), int(bool(rzl)))


def merge_dirs(dirs, tag):
    """Records of several run dirs of ONE pipeline, merged per tile; arm names get a `tag:` prefix."""
    out = {}
    for d in dirs:
        for r in load_records(Path(d).expanduser() / 'tiles'):
            m = out.setdefault(r['stem'], dict(stem=r['stem'], area=r['area'], conf={}, conf_in={},
                                               gate={tag: np.zeros(2, np.int64)}))
            for a, c in r['conf'].items():
                m['conf'][f'{tag}:{a}'] = c
            for a, c in r['conf_in'].items():
                m['conf_in'][f'{tag}:{a}'] = c
            m['gate'][tag] = m['gate'][tag] + r['gate']
    return out


def analyse_compare(recs, real, names):
    """SAM 3 (tag S) against a second pipeline (tag C) on identical tiles and surrounds."""
    out = dict(n_tiles=len(recs), n_areas=len({r['area'] for r in recs}), classes={})
    for t in ('S', 'C'):
        g = sum(r['gate'][t] for r in recs)
        out[f'gate_{t}'] = float(g[1] / max(g[0], 1))
    # G3: both pipelines scored the same labels (row sums of every arm agree, tile by tile)
    out['gt_mismatch'] = int(sum(int((r['conf']['S:f'].sum(1) != r['conf']['C:f'].sum(1)).any()) for r in recs))

    def S(rs, t, k, field='conf'):
        P = lambda a: sum(r[field][f'{t}:{a}'] for r in rs)  # noqa: E731
        return fp_rate(P(f'H{k}'), k) - fp_rate(P(f'L{k}'), k)

    for k in real:
        c = dict(k=k)
        for t in ('S', 'C'):
            c[f'spill_{t}'] = jackknife(recs, lambda rs, t=t: S(rs, t, k))
            c[f'inner_{t}'] = jackknife(recs, lambda rs, t=t: S(rs, t, k, 'conf_in'))
        c['diff'] = jackknife(recs, lambda rs: S(rs, 'S', k) - S(rs, 'C', k))
        out['classes'][names[k]] = c

    def M(rs, t, a):
        return cp.miou(sum(r['conf'][f'{t}:{a}'] for r in rs), real)

    for t in ('S', 'C'):
        out[f'miou_{t}'] = {a: M(recs, t, a) for a in ('a', 'f', 'c')}
        out[f'ctx_{t}'] = jackknife(recs, lambda rs, t=t: M(rs, t, 'c') - M(rs, t, 'f'))
        out[f'scale_{t}'] = jackknife(recs, lambda rs, t=t: M(rs, t, 'f') - M(rs, t, 'a'))
    out['ctx_diff'] = jackknife(recs, lambda rs: (M(rs, 'S', 'c') - M(rs, 'S', 'f')) - (M(rs, 'C', 'c') - M(rs, 'C', 'f')))
    out['mean_spill_C'] = float(np.mean([c['spill_C'][0] for c in out['classes'].values()]))
    # descriptive, NOT pre-registered: where in the tile the context gain lands, and on which class
    reg = dict(inner=lambda r, t, a: r['conf_in'][f'{t}:{a}'],
               border=lambda r, t, a: r['conf'][f'{t}:{a}'] - r['conf_in'][f'{t}:{a}'])
    out['where'] = {}
    for t in ('S', 'C'):
        for rg, get in reg.items():
            Mr = lambda rs, a, t=t, get=get: cp.miou(sum(get(r, t, a) for r in rs), real)  # noqa: E731
            out['where'][f'{t}:{rg}'] = dict(
                miou={a: Mr(recs, a) for a in ('a', 'f', 'c')},
                ctx=jackknife(recs, lambda rs, Mr=Mr: Mr(rs, 'c') - Mr(rs, 'f')),
                total=jackknife(recs, lambda rs, Mr=Mr: Mr(rs, 'c') - Mr(rs, 'a')))
    out['per_class_ctx'] = {}
    for t in ('S', 'C'):
        ia = cp.ious(sum(r['conf'][f'{t}:a'] for r in recs))
        ic = cp.ious(sum(r['conf'][f'{t}:c'] for r in recs))
        out['per_class_ctx'][t] = {names[k]: (float(ia[k]), float(ic[k])) for k in real}
    return out


def score_compare(an, names):
    """prereg/predict_spillover_clip.md."""
    C = an['classes']
    g, b = C[names[2]], C[names[1]]
    weaker = lambda c: c['spill_C'][0] < 0.5 * c['spill_S'][0] and c['diff'][2] > 0  # noqa: E731
    cs, cc, cd = an['ctx_S'][0], an['ctx_C'][0], an['ctx_diff']
    P = [('G', f'both pipelines: own-rule recombination reproduces the prediction (≤ {GATE_DISAGREE:g})',
          f'SAM 3 {an["gate_S"]:.1e}, CLIP {an["gate_C"]:.1e}',
          an['gate_S'] <= GATE_DISAGREE and an['gate_C'] <= GATE_DISAGREE),
         ('G3', 'identical labels on every tile for both pipelines', f'{an["gt_mismatch"]} tiles differ',
          an['gt_mismatch'] == 0),
         ('C1', f'{names[2]} AND {names[1]}: CLIP S_k < half of SAM 3\'s, and paired CI of (SAM 3 − CLIP) > 0',
          f'{names[2]} {g["spill_S"][0]:+.2f} vs {g["spill_C"][0]:+.2f} [diff CI {g["diff"][2]:+.2f}, {g["diff"][3]:+.2f}]; '
          f'{names[1]} {b["spill_S"][0]:+.2f} vs {b["spill_C"][0]:+.2f} [{b["diff"][2]:+.2f}, {b["diff"][3]:+.2f}]',
          weaker(g) and weaker(b)),
         ('C2', 'context content gain (c − f): CLIP < half of SAM 3\'s, SAM 3 ≥ +2.0, paired CI > 0',
          f'SAM 3 {cs:+.2f}, CLIP {cc:+.2f} [diff CI {cd[2]:+.2f}, {cd[3]:+.2f}]',
          cc < 0.5 * cs and cs >= 2.0 and cd[2] > 0),
         ('C3', 'CLIP spills the other way on average (mean S_k over the 5 classes ≤ 0)',
          f'{an["mean_spill_C"]:+.2f}', an['mean_spill_C'] <= 0)]
    ok = {k: o for k, _, _, o in P}
    if not (ok['G'] and ok['G3']):
        branch = '⛔ A gate failed: nothing is read.'
    elif ok['C1'] and ok['C2']:
        branch = ('⭐ C1 and C2 hold: both the context gain and the spillover are specific to SAM 3 among the two '
                  'pipelines. The context paper states them as properties of frame-level (presence-gated, '
                  'global-attention) concept segmenters, with SegEarth-OV as the contrast.')
    elif ok['C1']:
        branch = ('⚠️ C1 holds, C2 does not: CLIP also gains from real context but does not spill. The gain is '
                  'generic; the hazard is SAM 3\'s.')
    elif ok['C2']:
        branch = ('⚠️ C2 holds, C1 does not: CLIP spills too but gains less from context. The hazard is generic; '
                  'the gain is SAM 3\'s.')
    else:
        branch = ('⚠️ Neither: both effects appear in CLIP as well. The paper\'s claim becomes a protocol claim '
                  'about every pipeline: what surrounds a tile changes its labels, and tile-isolated benchmarks '
                  'hide it.')
    return P, branch


def cmd_compare(args):
    S, C = merge_dirs(args.sam3, 'S'), merge_dirs([args.clip], 'C')
    stems = sorted(set(S) & set(C))
    meta = json.loads((Path(args.clip).expanduser() / 'meta.json').read_text())
    real, names = meta['real'], meta['classes']
    need = ['f', 'a', 'c'] + [f'{h}{k}' for h in 'HL' for k in real]
    recs = []
    for st in stems:
        r = S[st]
        r['conf'].update(C[st]['conf'])
        r['conf_in'].update(C[st]['conf_in'])
        r['gate'].update(C[st]['gate'])
        if all(f'{t}:{a}' in r['conf'] for t in 'SC' for a in need):
            recs.append(r)
    if len(recs) < meta['n_tiles']:
        raise SystemExit(f'⛔ only {len(recs)} of {meta["n_tiles"]} CLIP tiles have every SAM 3 and CLIP arm')
    an = analyse_compare(recs, real, names)
    P, branch = score_compare(an, names)
    f = lambda x: f'{x:+.2f}' if np.isfinite(x) else '—'  # noqa: E731
    ci = lambda t: f'{f(t[0])} [{f(t[2])}, {f(t[3])}]'  # noqa: E731
    L = ['# Context spillover — SAM 3 against a CLIP pipeline (SegEarth-OV), same tiles and surrounds', '',
         f'{an["n_tiles"]} tiles from {an["n_areas"]} source images. Each pipeline uses its published config and '
         'vocabulary; class indices match the ground truth.', '',
         '| class | SAM 3 S_k | CLIP S_k | SAM 3 − CLIP | SAM 3 inner | CLIP inner |', '|---|---|---|---|---|---|']
    for n, c in an['classes'].items():
        L.append(f'| {n} | {ci(c["spill_S"])} | {ci(c["spill_C"])} | {ci(c["diff"])} | {ci(c["inner_S"])} | {ci(c["inner_C"])} |')
    L += ['', '| real-class mIoU | tile alone (a) | flat surround (f) | real window (c) | c − f | f − a |',
          '|---|---|---|---|---|---|']
    for t, lab in (('S', 'SAM 3'), ('C', 'CLIP')):
        m = an[f'miou_{t}']
        L.append(f'| {lab} | {m["a"]:.2f} | {m["f"]:.2f} | {m["c"]:.2f} | {ci(an[f"ctx_{t}"])} | {ci(an[f"scale_{t}"])} |')
    L += [f'| SAM 3 − CLIP | | | | {ci(an["ctx_diff"])} | |', '', '| | prediction | measured | |', '|---|---|---|---|']
    for k, txt, m, ok in P:
        L.append(f'| **{k}** | {txt} | {m} | {"✅" if ok else "⛔"} |')
    L += ['', '## Branch (fixed in advance)', '', branch]
    L += ['', '## Descriptive, NOT pre-registered: where the context gain lands', '',
          f'Inner = the tile\'s central region, ≥ {meta.get("inner", 128)} px from its edge; border = the rest of the '
          'tile. Real-class mIoU.', '',
          '| pipeline, region | a | f | c | c − f | c − a |', '|---|---|---|---|---|---|']
    for t, lab in (('S', 'SAM 3'), ('C', 'CLIP')):
        for rg in ('inner', 'border'):
            w = an['where'][f'{t}:{rg}']
            L.append(f'| {lab}, {rg} | {w["miou"]["a"]:.2f} | {w["miou"]["f"]:.2f} | {w["miou"]["c"]:.2f} | '
                     f'{ci(w["ctx"])} | {ci(w["total"])} |')
    L += ['', '| class | SAM 3 IoU a → c | Δ | CLIP IoU a → c | Δ |', '|---|---|---|---|---|']
    for n in an['per_class_ctx']['S']:
        (sa, sc), (ca, cc_) = an['per_class_ctx']['S'][n], an['per_class_ctx']['C'][n]
        L.append(f'| {n} | {sa:.2f} → {sc:.2f} | {sc - sa:+.2f} | {ca:.2f} → {cc_:.2f} | {cc_ - ca:+.2f} |')
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text('\n'.join(L) + '\n')
    if args.json:
        Path(args.json).write_text(json.dumps(dict(analysis=an, predictions=[dict(k=k, text=t, measured=m, ok=bool(o))
                                                                         for k, t, m, o in P], branch=branch),
                                              indent=1, default=float))
    print('\n'.join(L))



def analyse_family(recs, real, names, tags, refs, taus, bg, nc):
    """prereg/predict_context_family.md: every pipeline on identical tiles and surrounds."""
    out = dict(n_tiles=len(recs), n_areas=len({r['area'] for r in recs}), pipes={})
    S0 = tags[0]
    stems = [r['stem'] for r in recs]
    for t in tags:
        P = out['pipes'][t] = {}
        g = sum(r['gate'][t] for r in recs)
        P['gate'] = float(g[1] / max(g[0], 1))
        P['gt_mismatch'] = int(sum(int((r['conf'][f'{S0}:f'].sum(1) != r['conf'][f'{t}:f'].sum(1)).any())
                                   for r in recs))
        M = lambda rs, a, t=t: cp.miou(sum(r['conf'][f'{t}:{a}'] for r in rs), real)  # noqa: E731
        P['miou'] = {a: M(recs, a) for a in ('a', 'f', 'c')}
        P['ctx_ca'] = jackknife(recs, lambda rs, M=M: M(rs, 'c') - M(rs, 'a'))
        P['ctx_cf'] = jackknife(recs, lambda rs, M=M: M(rs, 'c') - M(rs, 'f'))
        P['spill'] = {}
        P['desc'] = {}                         # descriptive, NOT scored: what a surround does besides FP
        P['ctx_fa'] = jackknife(recs, lambda rs, M=M: M(rs, 'f') - M(rs, 'a'))
        for k in real:
            Sk = lambda rs, k=k, t=t: (fp_rate(sum(r['conf'][f'{t}:H{k}'] for r in rs), k)  # noqa: E731
                                        - fp_rate(sum(r['conf'][f'{t}:L{k}'] for r in rs), k))
            P['spill'][names[k]] = jackknife(recs, Sk)
            Sin = lambda rs, k=k, t=t: (fp_rate(sum(r['conf_in'][f'{t}:H{k}'] for r in rs), k)  # noqa: E731
                                         - fp_rate(sum(r['conf_in'][f'{t}:L{k}'] for r in rs), k))
            Rk = lambda rs, k=k, t=t: (recall(sum(r['conf'][f'{t}:H{k}'] for r in rs), k)  # noqa: E731
                                        - recall(sum(r['conf'][f'{t}:L{k}'] for r in rs), k))
            Dm = lambda rs, k=k, M=M: M(rs, f'H{k}') - M(rs, f'L{k}')  # noqa: E731
            absent = [r for r in recs if r['conf'][f'{t}:H{k}'][k].sum() == 0]
            hall = float('nan')
            if absent:
                CH = sum(r['conf'][f'{t}:H{k}'] for r in absent)
                CL = sum(r['conf'][f'{t}:L{k}'] for r in absent)
                hall = 100.0 * (CH[:, k].sum() / CH.sum() - CL[:, k].sum() / CL.sum())
            P['desc'][names[k]] = dict(spill_inner=jackknife(recs, Sin), recall=jackknife(recs, Rk),
                                       dmiou=jackknife(recs, Dm), absent_tiles=len(absent), halluc_pp=hall)
        P['g0'] = None
        has_ab = all(f'{t}:ab' in r['conf'] for r in recs)
        if has_ab:                             # amendment A1: batch-dependent pipeline
            P['miou']['ab'] = M(recs, 'ab')
            P['batch_effect'] = jackknife(recs, lambda rs, M=M: M(rs, 'ab') - M(rs, 'a'))
        if refs.get(t):
            C, used = ref_confusion(refs[t], stems, taus[t], bg, nc)
            if len(used) >= min(G0_MIN_TILES, len(stems)):
                ref = cp.miou(C, real)
                arm = 'ab' if has_ab else 'a'
                sub = [r for r in recs if r['stem'] in set(used)]
                ours = M(sub, arm)
                P['g0'] = dict(ref=ref, ours=ours, delta=ours - ref, arm=arm, n=len(used))
    return out


def score_family(an, names, new):
    """new: the pipelines this pre-registration adds (G0 required); the rest were scored before."""
    Pp = an['pipes']
    g, b = names[2], names[1]
    pos = lambda c: c[0] >= 0.25 and c[2] > 0  # noqa: E731
    gates = {t: (p['gate'] <= GATE_DISAGREE and p['gt_mismatch'] == 0 and
                 (t not in new or (p['g0'] is not None and abs(p['g0']['delta']) <= G0_MIOU)))
             for t, p in Pp.items()}
    ok_t = [t for t in Pp if gates[t]]
    f1 = {t: Pp[t]['ctx_ca'][2] > 0 for t in ok_t}
    vals = [Pp[t]['ctx_ca'][0] for t in ok_t]
    proc = next((t for t in new if 'proc' in t.lower()), None)
    cin = next((t for t in new if 'coninfer' in t.lower()), None)
    fmt = lambda c: f'{c[0]:+.2f} [{c[2]:+.2f}, {c[3]:+.2f}]'  # noqa: E731
    g0txt = '; '.join(f'{t} ' + (f'{p["g0"]["ours"]:.2f}{" (in its batch, A1)" if p["g0"].get("arm") == "ab" else ""} '
                                 f'vs cache {p["g0"]["ref"]:.2f} (Δ {p["g0"]["delta"]:+.2f}, {p["g0"].get("n", "?")} tiles)'
                                 if p['g0'] else 'no cache') for t, p in Pp.items())
    P = [('G', f'own decision rule reproduces each prediction (≤ {GATE_DISAGREE:g})',
          ', '.join(f'{t} {p["gate"]:.1e}' for t, p in Pp.items()),
          all(p['gate'] <= GATE_DISAGREE for p in Pp.values())),
         ('G3', 'identical labels across pipelines', ', '.join(f'{t} {p["gt_mismatch"]}' for t, p in Pp.items()),
          all(p['gt_mismatch'] == 0 for p in Pp.values())),
         ('G0', f'arm a reproduces each new pipeline\'s recorded cache (|Δ| ≤ {G0_MIOU})', g0txt,
          all(gates[t] for t in new)),
         ('F1', 'context gain c − a > 0 with CI > 0 in all four pipelines',
          '; '.join(f'{t} {fmt(Pp[t]["ctx_ca"])}' for t in Pp),
          len(ok_t) == len(Pp) and all(f1.values())),
         ('F2', 'max − min of the four c − a ≤ 3.0',
          f'{max(vals) - min(vals):.2f}' if vals else 'n/a', len(ok_t) == len(Pp) and max(vals) - min(vals) <= 3.0),
         ('F3', f'{proc}: {g} AND {b} spill (S_k ≥ +0.25 pp, CI > 0)',
          f'{g} {fmt(Pp[proc]["spill"][g])}; {b} {fmt(Pp[proc]["spill"][b])}' if proc else 'n/a',
          bool(proc and gates[proc] and pos(Pp[proc]['spill'][g]) and pos(Pp[proc]['spill'][b]))),
         ('F4', f'{cin}: {g} spills (S_k ≥ +0.25 pp, CI > 0)',
          fmt(Pp[cin]['spill'][g]) if cin else 'n/a',
          bool(cin and gates[cin] and pos(Pp[cin]['spill'][g])))]
    ok = {k: o for k, _, _, o in P}
    lines = []
    bad = [t for t in Pp if not gates[t]]
    if bad:
        lines.append(f'⛔ gate failed for {", ".join(bad)}: not read.')
    if ok['F1']:
        lines.append('⭐ F1 holds: tile-isolated evaluation understates all four pipelines (two backbone families).'
                     + ('' if ok['F2'] else ' ⚠️ F2 fails: by pipeline-dependent amounts; report the spread.'))
    else:
        holds = [t for t in ok_t if f1[t]]
        lines.append(f'⚠️ F1 fails: the claim narrows to {", ".join(holds) or "no pipeline"}.')
    lines.append('⭐ F3 holds: the hazard replicates in a second SAM 3 pipeline.' if ok['F3']
                 else '⛔ F3 fails: the hazard is SegEarth-OV3-specific.')
    lines.append('⭐ F4 holds: a per-scene GMM also spills; the hazard tracks frame-level evidence.' if ok['F4']
                 else 'F4 fails: consistent with local evidence not spilling; not evidence on its own.')
    return P, ' '.join(lines)


def score_family_vaihingen(an, names, new):
    """prereg/predict_context_family_vaihingen.md: VF1–VF6 and that file's branch table (not the Potsdam F-lines)."""
    Pp = an['pipes']
    P0, _ = score_family(an, names, new)       # G, G3, G0 exactly as on Potsdam
    gates0 = {k: o for k, _, _, o in P0[:3]}
    g, b = names[2], names[1]
    pos = lambda c: c[0] >= 0.25 and c[2] > 0  # noqa: E731
    neg = lambda c: c[0] < 0 and c[3] < 0      # noqa: E731
    fmt = lambda c: f'{c[0]:+.2f} [{c[2]:+.2f}, {c[3]:+.2f}]'  # noqa: E731
    gates = {t: (p['gate'] <= GATE_DISAGREE and p['gt_mismatch'] == 0 and
                 (t not in new or (p['g0'] is not None and abs(p['g0']['delta']) <= G0_MIOU)))
             for t, p in Pp.items()}
    ok_t = [t for t in Pp if gates[t]]
    vals = [Pp[t]['ctx_ca'][0] for t in ok_t]
    proc = next((t for t in new if 'proc' in t.lower()), None)
    cin = next((t for t in new if 'coninfer' in t.lower()), None)
    clip = next((t for t in Pp if 'segearth-ov' == t.lower()), None)
    cneg = [k for k, c in Pp[cin]['spill'].items() if neg(c)] if cin else []
    cpos = [k for k, c in Pp[clip]['spill'].items() if pos(c)] if clip else []
    be = Pp[cin].get('batch_effect') if cin else None
    P = P0[:3] + [
        ('VF1', 'context gain c − a > 0 with CI > 0 in all four pipelines',
         '; '.join(f'{t} {fmt(Pp[t]["ctx_ca"])}' for t in Pp),
         len(ok_t) == len(Pp) and all(Pp[t]['ctx_ca'][2] > 0 for t in Pp)),
        ('VF2', 'max − min of the four c − a ≤ 3.0',
         f'{max(vals) - min(vals):.2f}' if vals else 'n/a', len(ok_t) == len(Pp) and max(vals) - min(vals) <= 3.0),
        ('VF3', f'{proc}: {g} AND {b} spill (S_k ≥ +0.25 pp, CI > 0)',
         f'{g} {fmt(Pp[proc]["spill"][g])}; {b} {fmt(Pp[proc]["spill"][b])}' if proc else 'n/a',
         bool(proc and gates[proc] and pos(Pp[proc]['spill'][g]) and pos(Pp[proc]['spill'][b]))),
        ('VF4', f'{cin}: S_k < 0 with CI < 0 for ≥ 3 of {len(Pp[cin]["spill"]) if cin else 5} classes',
         f'{len(cneg)}: {", ".join(cneg) or "none"}', bool(cin and gates[cin] and len(cneg) >= 3)),
        ('VF5', f'{clip}: no class spills (S_k ≥ +0.25 pp and CI > 0)',
         ', '.join(f'{k} {fmt(Pp[clip]["spill"][k])}' for k in cpos) or 'none' if clip else 'n/a',
         bool(clip and gates[clip] and not cpos)),
        ('VF6', f'{cin}: batch effect ab − a > 0 with CI > 0', fmt(be) if be else 'n/a',
         bool(cin and gates[cin] and be and be[2] > 0))]
    ok = {k: o for k, _, _, o in P}
    lines = []
    bad = [t for t in Pp if not gates[t]]
    if bad or not all(gates0.values()):
        lines.append(f'⛔ gate failed for {", ".join(bad) or "a pipeline"}: not read.')
    if ok['VF1']:
        lines.append('⭐ VF1 holds: the protocol claim holds on two datasets and two sensors, four pipelines each.')
    else:
        holds = [t for t in ok_t if Pp[t]['ctx_ca'][2] > 0]
        lines.append('⛔ VF1 fails: the four-pipeline claim is Potsdam-only; Vaihingen is reported pipeline by '
                     f'pipeline (c − a > 0 with CI > 0: {", ".join(holds) or "none"}).')
    lines.append("⭐ VF3 holds: the hazard replicates in the second SAM 3 pipeline on a second sensor." if ok['VF3']
                 else "⛔ VF3 fails: ProC-SAM3's hazard is Potsdam-only (SAM 3's own replicated).")
    lines.append('⭐ VF4 holds: ConInfer\'s contrast is a property of the pipeline, not of Potsdam: frame-level '
                 'evidence changes the tile\'s labels in both families, in opposite directions.' if ok['VF4']
                 else '⛔ VF4 fails: the contrast stays a one-dataset observation.')
    if not ok['VF5']:
        lines.append('⛔ VF5 fails: the "local evidence does not spill" reading of SegEarth-OV is Potsdam-only.')
    lines.append(f'VF6 {"✅" if ok["VF6"] else "⛔"}: the batch dependence {"is" if ok["VF6"] else "is not"} general.')
    return P, ' '.join(lines)


class FactorResize:
    """torchvision Resize by a fixed factor of the input's own size. At a size the old fixed Resize produced it calls
    the same torchvision function with the same arguments, so that case is bit-identical."""
    def __init__(self, factor, old):
        self.factor, self.interpolation, self.max_size, self.antialias = \
            factor, old.interpolation, old.max_size, old.antialias

    def __call__(self, img):
        from torchvision.transforms import functional as TF
        h, w = img.shape[-2:] if hasattr(img, 'shape') else img.size[::-1]
        return TF.resize(img, [round(h * self.factor), round(w * self.factor)], self.interpolation,
                         self.max_size, self.antialias)

    def __repr__(self):
        return f'FactorResize({self.factor})'


def rescale_dino(model, new_step, factor, old_step):
    """prereg/predict_coninfer_rescale.md A1: ConInfer re-opens each frame from disk for its DINOv3 branch and resizes
    it with its own fixed transforms.Resize((448, 448)); its GMM pairs CLIP and DINO patches one to one, so the two
    grids must match. Give the DINO branch the same factor as the test pipeline. No-op for a model without one."""
    tf = getattr(model, 'dino_transform', None)
    if tf is None:
        return
    from torchvision import transforms as T
    steps = getattr(tf, 'transforms', None)
    idx = [i for i, t in enumerate(steps or []) if isinstance(t, (T.Resize, FactorResize))]
    if len(idx) != 1:
        raise SystemExit(f'⛔ expected one Resize in model.dino_transform, found {len(idx)}: {tf}')
    old = steps[idx[0]]
    if isinstance(old, FactorResize):
        if abs(old.factor - factor) > 1e-12:
            raise SystemExit(f'⛔ dino_transform already rescaled by {old.factor}, not {factor}')
        return
    want = tuple(old_step.get('scale') or ())
    if tuple(old.size) != tuple(want[::-1]) or old_step.get('keep_ratio'):
        raise SystemExit(f'⛔ DINO resize {old.size} differs from the test pipeline\'s {old_step}: refusing to guess')
    steps[idx[0]] = FactorResize(factor, old)
    print(f'  dino_transform: {old} -> {steps[idx[0]]}  (prereg A1: DINO grid = CLIP grid)')


def rescale_factor(step, th, tw):
    """The factor mmcv's Resize(scale=(w, h)) applies to a th x tw image: keep_ratio=True, its rescale_size rule;
    keep_ratio=False, the exact resize, which is a single factor only when it keeps the aspect ratio
    (ConInfer's (448, 448) on a square tile)."""
    sc = step.get('scale')
    if not isinstance(sc, (tuple, list)) or len(sc) != 2:
        raise SystemExit(f'⛔ --resize-factor auto needs Resize(scale=(w, h)), got {step}')
    if step.get('keep_ratio'):
        return min(max(sc) / max(th, tw), min(sc) / min(th, tw))
    fw, fh = sc[0] / tw, sc[1] / th
    if abs(fw - fh) > 1e-9:
        raise SystemExit(f'⛔ Resize{tuple(sc)} without keep_ratio changes a {th}x{tw} tile\'s aspect ratio: no one factor')
    return fw


def analyse_rescale(new, old, real, names):
    """prereg/predict_clip_rescale.md: the same pipeline, frames resized by a factor (new) vs the published resize (old)."""
    stems = sorted(new)
    out = dict(n_tiles=len(stems), n_areas=len({new[s]['area'] for s in stems}),
               same_tiles=sorted(new) == sorted(old))
    g = sum(new[s]['gate'] for s in stems)
    out['gate'] = float(g[1] / max(g[0], 1))
    out['a_mismatch'] = int(sum(int(not np.array_equal(new[s]['conf']['a'], old[s]['conf']['a']))
                                for s in stems if s in old))
    recs = [dict(stem=s, area=new[s]['area'],
                 conf={**{f'rs:{a}': new[s]['conf'][a] for a in ('a', 'f', 'c')},
                       **{f'448:{a}': old[s]['conf'][a] for a in ('a', 'f', 'c')}}) for s in stems if s in old]
    M = lambda rs, a: cp.miou(sum(r['conf'][a] for r in rs), real)  # noqa: E731
    out['miou'] = {a: M(recs, a) for a in ('rs:a', 'rs:f', 'rs:c', '448:f', '448:c')}
    for nm, (x, y) in dict(c_rs_a=('rs:c', 'rs:a'), f_rs_a=('rs:f', 'rs:a'), c_rs_f=('rs:c', 'rs:f'),
                           c_rs_448=('rs:c', '448:c'), f_rs_448=('rs:f', '448:f'), c_448_a=('448:c', 'rs:a'),
                           f_448_a=('448:f', 'rs:a')).items():
        out[nm] = jackknife(recs, lambda rs, x=x, y=y: M(rs, x) - M(rs, y))
    out['iou'] = {}
    for a in ('rs:a', '448:c', 'rs:c', '448:f', 'rs:f'):
        C = sum(r['conf'][a] for r in recs)
        out['iou'][a] = {names[k]: float(100.0 * C[k, k] / max(C[k].sum() + C[:, k].sum() - C[k, k], 1)) for k in real}
    return out


def cmd_rescale(args):
    meta_n = json.loads((Path(args.new).expanduser() / 'meta.json').read_text())
    meta_o = json.loads((Path(args.old).expanduser() / 'meta.json').read_text())
    if meta_n['real'] != meta_o['real'] or meta_n['classes'] != meta_o['classes']:
        raise SystemExit('⛔ class layouts differ between the two runs')
    real, names = meta_n['real'], meta_n['classes']
    new = {r['stem']: r for r in load_records(Path(args.new).expanduser() / 'tiles')}
    old = {r['stem']: r for r in load_records(Path(args.old).expanduser() / 'tiles')}
    if getattr(args, 'check_a', False):        # early stop: arm a vs the recorded run on the tiles done so far
        bad = [s for s in new if s not in old or not np.array_equal(new[s]['conf']['a'], old[s]['conf']['a'])]
        print(f'  G-a early check: {len(new)} tiles, {len(bad)} differ from the recorded arm a {bad[:3]}')
        if bad or not new:
            raise SystemExit('⛔ G-a fails: the resize does not reproduce the published tile-alone prediction')
        return
    if len(new) < meta_n['n_tiles']:
        raise SystemExit(f'⛔ only {len(new)} of {meta_n["n_tiles"]} tiles finished in {args.new}')
    an = analyse_rescale(new, old, real, names)
    an['resize_factor'] = meta_n.get('resize_factor')
    f = lambda c: f'{c[0]:+.2f} [{c[2]:+.2f}, {c[3]:+.2f}]'  # noqa: E731
    pos = lambda c: c[2] > 0  # noqa: E731
    gates = an['gate'] <= GATE_DISAGREE and an['a_mismatch'] == 0 and an['same_tiles']
    car = next((n for n in an['iou']['rs:c'] if n.lower() == 'car'), None)
    P = [('G', f'own decision rule reproduces each prediction (≤ {GATE_DISAGREE:g})', f'{an["gate"]:.1e}',
          an['gate'] <= GATE_DISAGREE),
         ('G-a', 'arm a identical to the recorded run, every tile', f'{an["a_mismatch"]} tiles differ',
          an['a_mismatch'] == 0),
         ('G-t', 'the same tiles in both runs', 'identical' if an['same_tiles'] else 'DIFFER', an['same_tiles'])]
    sc = getattr(args, 'scorecard', 'segearth-ov')
    vai = args.dataset.lower() == 'vaihingen'
    if sc == 'coninfer':                       # prereg/predict_coninfer_rescale.md
        if vai:
            P += [('Q1', 'c_rs − a > 0 with CI > 0', f(an['c_rs_a']), gates and pos(an['c_rs_a'])),
                  ('Q3', 'f_rs − f_448 > 0 with CI > 0', f(an['f_rs_448']), gates and pos(an['f_rs_448'])),
                  ('Q4', 'f_rs − a ≥ −2.0 (point)', f(an['f_rs_a']), gates and an['f_rs_a'][0] >= -2.0)]
        else:
            P += [('Q2', 'c_rs − a > 0 with CI > 0', f(an['c_rs_a']), gates and pos(an['c_rs_a']))]
    elif vai:
        P += [('R1', 'c_rs − a > 0 with CI > 0', f(an['c_rs_a']), gates and pos(an['c_rs_a'])),
              ('R2', 'c_rs − c_448 > 0 with CI > 0', f(an['c_rs_448']), gates and pos(an['c_rs_448'])),
              ('R3', 'f_rs − a ≥ −1.0 (point)', f(an['f_rs_a']), gates and an['f_rs_a'][0] >= -1.0)]
    else:
        cr, co = (an['iou']['rs:c'][car], an['iou']['448:c'][car]) if car else (float('nan'),) * 2
        P += [('R4', 'c_rs − a > 0 with CI > 0', f(an['c_rs_a']), gates and pos(an['c_rs_a'])),
              ('R5', 'IoU car: c_rs > c_448 (point)', f'{cr:.2f} vs {co:.2f}', bool(gates and car and cr > co))]
    ok = {k: o for k, _, _, o in P}
    if not gates:
        branch = '⛔ a gate failed: nothing below is read for this dataset.'
    elif sc == 'coninfer':
        key = 'Q1' if vai else 'Q2'
        branch = (f"{key} ✅: ConInfer's context gain holds at matched resolution on {args.dataset}." if ok[key] else
                  f"⛔ {key} fails: on {args.dataset} ConInfer's recorded context gain owed to the coarser view; "
                  "the claim narrows.")
        if vai:
            if ok['Q3'] and ok['Q4']:
                branch += ' Q3 ✅ Q4 ✅: most of the flat-surround cost was resolution.'
            elif ok['Q3']:
                branch += (' Q3 ✅ Q4 ⛔: resolution is part of the flat-surround cost and the rest is not (consistent '
                           'with, not evidence for, a frame-level GMM dominated by the flat pixels).')
            else:
                branch += " ⛔ Q3 fails: resolution is not ConInfer's flat-surround cost."
    elif vai:
        if ok['R3'] and ok['R1']:
            branch = ("⭐ R1 ✅ R3 ✅: Vaihingen's loss was the window protocol halving SegEarth-OV's resolution, not "
                      "context. At matched resolution the real neighbourhood helps (VF1 itself stays ⛔ as scored).")
        elif ok['R3']:
            branch = ('R1 ⛔ R3 ✅: resolution explains the flat-surround cost, but the real neighbourhood still does '
                      'not help SegEarth-OV on Vaihingen; the protocol claim stays per pipeline.')
        else:
            branch = ('⛔ R3 fails: resolution is not the explanation; something else in SegEarth-OV degrades on a '
                      'larger frame. Report as unexplained.')
        if ok['R1'] and not ok['R2']:
            branch += ' R2 ⛔ with R1 ✅: reported as found.'
    else:
        branch = ('R4 ✅: the Potsdam gain holds at matched resolution.' if ok['R4'] else
                  '⛔ R4 fails: the recorded Potsdam c − a owed part of its size to the rescale; the claim narrows.')
    pname, pre = (('ConInfer', 'predict_coninfer_rescale') if sc == 'coninfer' else
                  ('SegEarth-OV', 'predict_clip_rescale'))
    L = [f'# {pname}, {args.dataset}: published resize vs the tile kept at its own scale', '',
         f'{an["n_tiles"]} tiles from {an["n_areas"]} source images. Resize factor {an["resize_factor"]}. '
         f'Real-class mIoU; jackknife 95% intervals over source images. prereg/{pre}.md.', '',
         '| arm | published resize (448) | tile kept at its scale (rs) |', '|---|---|---|',
         f'| a: tile alone | {an["miou"]["rs:a"]:.2f} | {an["miou"]["rs:a"]:.2f} (identical by G-a) |',
         f'| f: flat surround | {an["miou"]["448:f"]:.2f} | {an["miou"]["rs:f"]:.2f} |',
         f'| c: real window | {an["miou"]["448:c"]:.2f} | {an["miou"]["rs:c"]:.2f} |', '',
         '| contrast | published resize | tile kept at its scale |', '|---|---|---|',
         f'| c − a | {f(an["c_448_a"])} | **{f(an["c_rs_a"])}** |',
         f'| f − a | {f(an["f_448_a"])} | {f(an["f_rs_a"])} |',
         f'| c − f | — | {f(an["c_rs_f"])} |', '',
         f'rs − 448 on the same arm: c {f(an["c_rs_448"])}, f {f(an["f_rs_448"])}', '',
         '| class IoU | a | f 448 | f rs | c 448 | c rs |', '|---|---|---|---|---|---|']
    for n in an['iou']['rs:a']:
        L.append(f'| {n} | {an["iou"]["rs:a"][n]:.2f} | {an["iou"]["448:f"][n]:.2f} | {an["iou"]["rs:f"][n]:.2f} | '
                 f'{an["iou"]["448:c"][n]:.2f} | {an["iou"]["rs:c"][n]:.2f} |')
    L += ['', '| | prediction | measured | |', '|---|---|---|---|']
    for k, txt, m, o in P:
        L.append(f'| **{k}** | {txt} | {m} | {"✅" if o else "⛔"} |')
    L += ['', '## Branch (fixed in advance)', '', branch]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text('\n'.join(L) + '\n')
    if args.json:
        Path(args.json).write_text(json.dumps(dict(analysis=an, predictions=[dict(k=k, text=t, measured=m, ok=bool(o))
                                                                                for k, t, m, o in P], branch=branch),
                                              indent=1, default=float))
    print('\n'.join(L))


def cmd_family(args):
    import re
    tags, dirs = ['SAM 3'], {}
    for x in args.pipe:
        n, d = x.split('=', 1)
        tags.append(n)
        dirs[n] = d
    refs = dict(x.split('=', 1) for x in (args.ref or []))
    merged = {'SAM 3': merge_dirs(args.sam3, 'SAM 3')}
    for n, d in dirs.items():
        merged[n] = merge_dirs([d], n)
    meta = json.loads((Path(args.sam3[0]).expanduser() / 'meta.json').read_text())
    real, names, bg = meta['real'], meta['classes'], meta['bg']
    nc = len(names)
    taus = {'SAM 3': meta['tau']}
    for n, d in dirs.items():
        m = json.loads((Path(d).expanduser() / 'meta.json').read_text())
        if m['real'] != real or m['bg'] != bg or len(m['classes']) != nc:
            raise SystemExit(f'⛔ {n}: class layout differs from SAM 3 ({m["classes"]}, bg {m["bg"]})')
        taus[n] = m['tau']
    need = ['f', 'a', 'c'] + [f'{h}{k}' for h in 'HL' for k in real]
    common = sorted(set.intersection(*[set(m) for m in merged.values()]))
    recs = []
    for st in common:
        r = dict(stem=st, area=merged['SAM 3'][st]['area'], conf={}, conf_in={}, gate={})
        for t in tags:
            m = merged[t][st]
            r['conf'].update(m['conf'])
            r['conf_in'].update(m['conf_in'])
            r['gate'].update(m['gate'])
        if all(f'{t}:{a}' in r['conf'] for t in tags for a in need):
            recs.append(r)
    want = min(json.loads((Path(d).expanduser() / 'meta.json').read_text())['n_tiles'] for d in dirs.values())
    if len(recs) < want:
        raise SystemExit(f'⛔ only {len(recs)} of {want} tiles have every arm in every pipeline')
    an = analyse_family(recs, real, names, tags, refs, taus, bg, nc)
    new = [t for t in tags if re.search(args.new_re, t, re.I)]
    P, branch = (score_family_vaihingen if getattr(args, 'scorecard', 'potsdam') == 'vaihingen'
                  else score_family)(an, names, new)
    f = lambda c: f'{c[0]:+.2f} [{c[2]:+.2f}, {c[3]:+.2f}]'  # noqa: E731
    L = ['# Context gain and spillover across four pipelines, same tiles and surrounds', '',
         f'{an["n_tiles"]} {getattr(args, "dataset", "Potsdam")} tiles from {an["n_areas"]} source images. Real-class mIoU; spillover in pp; '
         'jackknife 95% intervals over source images.', '',
         '| pipeline | a | f | c | c − a | c − f |', '|---|---|---|---|---|---|']
    for t, p in an['pipes'].items():
        m = p['miou']
        L.append(f'| {t} | {m["a"]:.2f} | {m["f"]:.2f} | {m["c"]:.2f} | **{f(p["ctx_ca"])}** | {f(p["ctx_cf"])} |')
    L += ['', '| S_k (pp) | ' + ' | '.join(an['pipes']) + ' |', '|---|' + '---|' * len(an['pipes'])]
    for k in real:
        L.append(f'| {names[k]} | ' + ' | '.join(f(p['spill'][names[k]]) for p in an['pipes'].values()) + ' |')
    L += ['', '## What a surround does besides false positives — descriptive, NOT scored', '',
          'Rich (H) minus poor (L) surround in class k. S_k inner: the spill in the tile\'s central 256². '
          'Δ recall: of the tile\'s own k pixels. Δ mIoU: real-class mIoU of the whole tile. '
          'Absent: tiles with no k, change in the share of the tile labelled k (pp).', '',
          'f − a (flat surround vs tile alone): ' + '; '.join(f'{t} {f(p["ctx_fa"])}' for t, p in an['pipes'].items()), '',
          '| pipeline | class | S_k inner | Δ recall of k | Δ real mIoU | absent tiles: Δ k-share |',
          '|---|---|---|---|---|---|']
    for t, p in an['pipes'].items():
        for n, d in p['desc'].items():
            L.append(f'| {t} | {n} | {f(d["spill_inner"])} | {f(d["recall"])} | {f(d["dmiou"])} | '
                     f'{d["halluc_pp"]:+.2f} ({d["absent_tiles"]} tiles) |')
    be = {t: p for t, p in an['pipes'].items() if 'batch_effect' in p}
    if be:
        L += ['', '## Batch dependence — descriptive, NOT scored (amendment A1)', '',
              '| pipeline | a (tile alone) | ab (tile in its recorded batch) | ab − a |', '|---|---|---|---|']
        for t, p in be.items():
            L.append(f'| {t} | {p["miou"]["a"]:.2f} | {p["miou"]["ab"]:.2f} | {f(p["batch_effect"])} |')
    L += ['', '| | prediction | measured | |', '|---|---|---|---|']
    for k, txt, m, o in P:
        L.append(f'| **{k}** | {txt} | {m} | {"✅" if o else "⛔"} |')
    L += ['', '## Branch (fixed in advance)', '', branch]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text('\n'.join(L) + '\n')
    if args.json:
        Path(args.json).write_text(json.dumps(dict(analysis=an, predictions=[dict(k=k, text=t, measured=m, ok=bool(o))
                                                                         for k, t, m, o in P], branch=branch),
                                              indent=1, default=float))
    print('\n'.join(L))

# ------------------------------------------------------------------ LoveDA (prereg/predict_context_loveda.md)
def layout_cells(path, stems):
    """stem -> (component, cx, cy) on each component's own grid (the layout run's boxes in tile units)."""
    boxes, _, sha = load_layout(path, stems, 1, 1)
    return {x: (a, b[0], b[1]) for x, (a, b) in boxes.items()}, sha


def block_of(cell, B):
    a, x, y = cell
    return a if B <= 0 else f'{a}_b{x // B}_{y // B}'


def analyse_context(recs, real, nc, names, cells, B, blocks=(2, 4, 8, 0), domain=None):
    """recs carry conf['a','f','c'] (window 1) and optionally conf['f2','c2'] (window 2), same tiles.
    Clusters for the jackknife: spatial blocks of B x B grid cells inside each component (0 = component)."""
    allc = list(range(nc))
    M = lambda rs, a, keep=real: cp.miou(sum(r['conf'][a] for r in rs), keep)  # noqa: E731
    Mi = lambda rs, a: cp.miou(sum(r['conf_in'][a] for r in rs), real)  # noqa: E731
    arms = [a for a in ('a', 'f', 'c', 'f2', 'c2') if all(a in r['conf'] for r in recs)]
    diffs = [(x, y) for x, y in (('c', 'a'), ('c', 'f'), ('f', 'a'), ('c2', 'a'), ('c2', 'f2'), ('f2', 'a'),
                                 ('c2', 'c')) if x in arms and y in arms]

    def setb(b):
        for r in recs:
            r['area'] = block_of(cells[r['stem']], b)
    out = dict(n_tiles=len(recs), arms=arms, block=B, components=sorted({cells[r['stem']][0] for r in recs}))
    setb(B)
    out['n_clusters'] = len({r['area'] for r in recs})
    out['miou'] = {a: M(recs, a) for a in arms}
    out['miou_full'] = {a: M(recs, a, allc) for a in arms}
    out['d'] = {f'{x}-{y}': jackknife(recs, lambda rs, x=x, y=y: M(rs, x) - M(rs, y)) for x, y in diffs}
    out['d_full'] = {f'{x}-{y}': jackknife(recs, lambda rs, x=x, y=y: M(rs, x, allc) - M(rs, y, allc))
                     for x, y in diffs}
    out['d_inner'] = {f'{x}-{y}': jackknife(recs, lambda rs, x=x, y=y: Mi(rs, x) - Mi(rs, y)) for x, y in diffs
                      if all(x in r['conf_in'] and y in r['conf_in'] for r in recs)}
    out['per_comp'] = {}
    for comp in out['components']:
        rs = [r for r in recs if cells[r['stem']][0] == comp]
        out['per_comp'][comp] = dict(n=len(rs), **{f'{x}-{y}': M(rs, x) - M(rs, y) for x, y in diffs})
    out['blocks'] = {}
    for b in blocks:                           # sensitivity of the interval to the cluster unit
        setb(b)
        out['blocks'][b] = dict(n=len({r['area'] for r in recs}),
                                **{f'{x}-{y}': jackknife(recs, lambda rs, x=x, y=y: M(rs, x) - M(rs, y))
                                   for x, y in diffs})
    setb(B)
    out['iou'] = {}
    for a in arms:
        C = sum(r['conf'][a] for r in recs)
        out['iou'][a] = {names[k]: float(v) for k, v in zip(range(nc), cp.ious(C))}
    out['domain'] = {}
    if domain is not None:                     # descriptive: rural / urban by tile id
        for dn in ('rural', 'urban'):
            rs = [r for r in recs if (int(r['stem']) <= domain) == (dn == 'rural')]
            if rs:
                out['domain'][dn] = dict(n=len(rs), **{f'{x}-{y}': M(rs, x) - M(rs, y) for x, y in diffs})
    return out


def score_context(an, gates, w1='2048', w2='1536'):
    """prereg/predict_context_loveda.md, L1-L5, from analyse_context's dict."""
    d = an['d']
    ok_pos = lambda k: k in d and d[k][2] > 0  # noqa: E731
    ok_neg = lambda k: k in d and d[k][3] < 0  # noqa: E731
    pc = an['per_comp']
    ncomp_pos = sum(v.get('c-f', float('nan')) > 0 for v in pc.values())
    P = [('L1', f'content gain c − f > 0, CI > 0 (window {w1})', ok_pos('c-f')),
         ('L2', f'deployed window beats the tile alone: c − a > 0, CI > 0 (window {w1})', ok_pos('c-a')),
         ('L3', f'the {w2} window beats the tile alone: c2 − a > 0, CI > 0', ok_pos('c2-a')),
         ('L4', f'the flat {w1} surround costs: f − a < 0, CI < 0', ok_neg('f-a')),
         ('L5', f'c − f > 0 in all but at most one of the {len(pc)} components (and ≥ 3)',
          len(pc) >= 3 and ncomp_pos >= max(3, len(pc) - 1))]
    if not all(gates.values()):
        branch = '⛔ a gate failed: no prediction is read'
    elif not P[0][2]:
        branch = ('⛔ L1 fails: the real neighbourhood does not beat a neutral surround on LoveDA. '
                  'The content gain of SPILLOVER_RESULTS §9 (8 of 8 cells) is Potsdam/Vaihingen-only for SAM 3.')
    elif P[1][2] or P[2][2]:
        branch = ('⭐ L1 holds and a deployed window beats the tile alone: tile isolation understates SAM 3 on a '
                  'third dataset (a benchmark whose tiles were never published as an orthophoto). Report both windows.')
    else:
        branch = ('⚠️ L1 holds, L2 and L3 fail: on LoveDA the neighbourhood carries information but a window that '
                  'contains it costs more resolution than it returns. Report as content gain only, not as a protocol gain.')
    return P, branch


def cmd_context(args):
    run = Path(args.run).expanduser()
    meta = json.loads((run / 'meta.json').read_text())
    names, real, bg = meta['classes'], meta['real'], meta['bg']
    nc = len(names)
    recs = {r['stem']: r for r in load_records(run / 'tiles')}
    gates = {}
    lines = [f'# {args.title}', '']
    stems = sorted(recs)
    cells, sha = layout_cells(args.layout, stems)
    gates['layout'] = sha == meta.get('layout_sha256') and set(stems) <= set(cells)
    gates['complete'] = len(stems) == meta.get('n_tiles')
    g = sum(r['gate'] for r in recs.values())
    gfrac = float(g[1] / max(g[0], 1))
    gates['G'] = gfrac <= GATE_DISAGREE
    if args.run2:
        run2 = Path(args.run2).expanduser()
        meta2 = json.loads((run2 / 'meta.json').read_text())
        recs2 = {r['stem']: r for r in load_records(run2 / 'tiles')}
        same = sorted(recs2) == stems and meta2.get('layout_sha256') == sha \
            and meta2.get('eligible_window') == meta.get('eligible_window')
        gtsame = same and all(np.array_equal(recs[x]['conf']['f'].sum(1), recs2[x]['conf']['f'].sum(1)) for x in stems)
        g2 = sum(r['gate'] for r in recs2.values())
        gates['G-t'] = bool(gtsame)
        gates['G (run 2)'] = float(g2[1] / max(g2[0], 1)) <= GATE_DISAGREE
        if gtsame:
            for x in stems:
                for a in ('f', 'c'):
                    recs[x]['conf'][f'{a}2'] = recs2[x]['conf'][a]
                    recs[x]['conf_in'][f'{a}2'] = recs2[x]['conf_in'][a]
    rl = list(recs.values())
    g0 = None
    if args.ref:
        tau = np.asarray(meta['tau'], np.float32)
        tau = tau if tau.ndim else np.float32(tau)
        C, used = ref_confusion(Path(args.ref).expanduser(), stems, tau, bg, nc)
        if len(used) >= min(G0_MIN_TILES, len(stems)):
            sub = [recs[x] for x in used]
            ours = cp.miou(sum(r['conf']['a'] for r in sub), real)
            g0 = dict(ref=cp.miou(C, real), ours=ours, n=len(used))
            g0['delta'] = g0['ours'] - g0['ref']
            gates['G0'] = abs(g0['delta']) <= G0_MIOU
        else:
            gates['G0'] = False
    else:
        gates['G0'] = False
    an = analyse_context(rl, real, nc, names, cells, args.block, domain=args.domain_split)
    w2 = json.loads((Path(args.run2).expanduser() / 'meta.json').read_text())['window'] if args.run2 else 'none'
    P, branch = score_context(an, gates, meta['window'], w2)
    f = lambda v: f'{v[0]:+.2f} [{v[2]:+.2f}, {v[3]:+.2f}]'  # noqa: E731
    lines += [f'{an["n_tiles"]} tiles in {len(an["components"])} components, jackknife over {an["n_clusters"]} '
              f'spatial blocks of {args.block}×{args.block} tiles. Run 1: window {meta["window"]} '
              f'(eligible {meta.get("eligible_window")}); run 2: {args.run2 or "none"}.', '', '## Gates', '',
              '| gate | |', '|---|---|',
              f'| layout file matches the run, every tile placed | {"✅" if gates["layout"] else "⛔"} |',
              f'| run complete ({len(stems)} of {meta.get("n_tiles")}) | {"✅" if gates["complete"] else "⛔"} |',
              f'| G own decision rule | {gfrac:.1e} {"✅" if gates["G"] else "⛔"} |']
    if 'G-t' in gates:
        lines += [f'| G-t run 2 on the same tiles and labels | {"✅" if gates["G-t"] else "⛔"} |',
                  f'| G run 2 | {"✅" if gates["G (run 2)"] else "⛔"} |']
    lines += [f'| G0 arm a vs recorded cache (real-class mIoU, ±{G0_MIOU}) | ' +
              (f'{g0["ours"]:.2f} vs {g0["ref"]:.2f} on {g0["n"]} tiles ' if g0 else 'no reference ') +
              f'{"✅" if gates["G0"] else "⛔"} |', '', '## Scorecard', '',
              '| | prediction | measured | |', '|---|---|---|---|']
    meas = dict(L1=an['d'].get('c-f'), L2=an['d'].get('c-a'), L3=an['d'].get('c2-a'), L4=an['d'].get('f-a'))
    for k, txt, ok in P:
        m = f(meas[k]) if meas.get(k) else ('; '.join(f'{c} {v.get("c-f", float("nan")):+.2f}'
                                                       for c, v in an['per_comp'].items()) if k == 'L5' else 'n/a')
        lines.append(f'| {k} | {txt} | {m} | {"✅" if ok else "⛔"} |')
    lines += ['', f'**Branch:** {branch}', '', '## Real-class mIoU (catch-all excluded) and full mIoU', '',
              '| arm | real-class | full |', '|---|---|---|']
    lines += [f'| {a} | {an["miou"][a]:.2f} | {an["miou_full"][a]:.2f} |' for a in an['arms']]
    lines += ['', f'| difference | real-class [95% CI] | full [95% CI] | inner region (≥ {meta.get("inner", "?")} px from the tile edge) |', '|---|---|---|---|']
    for k in an['d']:
        lines.append(f'| {k} | {f(an["d"][k])} | {f(an["d_full"][k])} | '
                     f'{f(an["d_inner"][k]) if k in an["d_inner"] else ""} |')
    lines += ['', '## Per component (point estimates, real-class)', '',
              '| component | tiles | ' + ' | '.join(an['d']) + ' |', '|---|---|' + '---|' * len(an['d'])]
    for c, v in an['per_comp'].items():
        lines.append(f'| {c} | {v["n"]} | ' + ' | '.join(f'{v[k]:+.2f}' for k in an['d']) + ' |')
    lines += ['', '## Cluster-unit sensitivity (B×B blocks; 0 = whole component)', '',
              '| B | clusters | ' + ' | '.join(an['d']) + ' |', '|---|---|' + '---|' * len(an['d'])]
    for b, v in an['blocks'].items():
        lines.append(f'| {b} | {v["n"]} | ' + ' | '.join(f(v[k]) for k in an['d']) + ' |')
    if an['domain']:
        lines += ['', '## Rural / urban (descriptive, NOT pre-registered as a prediction)', '',
                  '| domain | tiles | ' + ' | '.join(an['d']) + ' |', '|---|---|' + '---|' * len(an['d'])]
        for dn, v in an['domain'].items():
            lines.append(f'| {dn} | {v["n"]} | ' + ' | '.join(f'{v[k]:+.2f}' for k in an['d']) + ' |')
    lines += ['', '## Per-class IoU', '', '| class | ' + ' | '.join(an['arms']) + ' |', '|---|' + '---|' * len(an['arms'])]
    for k in range(nc):
        lines.append(f'| {names[k]}{" *(catch-all)*" if k == bg else ""} | ' +
                     ' | '.join(f'{an["iou"][a][names[k]]:.2f}' for a in an['arms']) + ' |')
    txt = '\n'.join(lines) + '\n'
    print(txt)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(txt)
    if args.json:
        Path(args.json).write_text(json.dumps(dict(gates=gates, g0=g0, analysis=an, branch=branch,
                                                   predictions=[dict(k=k, text=t, ok=bool(o)) for k, t, o in P]),
                                              indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    return gates, P, branch, an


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
    r.add_argument('--per-area', type=int, default=22, help='tiles per source image; 0 = every eligible tile')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--splits', default='val', help="comma list; 'train' swaps '/val' in the config's paths")
    r.add_argument('--backend', choices=('sam3', 'mmseg', 'procsam3'), default='sam3',
                   help='sam3: SegEarth-OV3 (instrumented, presence read off); mmseg: any mmseg segmentor '
                        'returning per-class seg_logits, e.g. SegEarth-OV run from its own clone')
    r.add_argument('--arms', default='spill',
                   help="comma list of: spill (f + H/L), a (tile alone), c (real window), "
                        "ab (tile inside its recorded batch; amendment A1)")
    r.add_argument('--batch-ref', type=int, default=0,
                   help="batch size the reference cache was made with, for arm ab (0: the config's)")
    r.add_argument('--thin', type=int, default=1, help='score every k-th sampled tile (same surrounds)')
    r.add_argument('--img-dir', default=None, help='tiles to use instead of the config\'s (see `dirs`)')
    r.add_argument('--ann-dir', default=None)
    r.add_argument('--rzl', type=int, default=None, help='reduce_zero_label of those labels (1/0)')
    r.add_argument('--max-tiles', type=int, default=0, help='stop after the first N tiles of the run (an early check)')
    r.add_argument('--only', default='', help='comma list of tile stems: run only these, with their recorded surrounds')
    r.add_argument('--save-masks', action='store_true', help='also save per-arm predictions and frames (masks/)')
    r.add_argument('--resize-factor', default='',
                   help="mmseg backend: replace the test pipeline's Resize by Resize(scale_factor=F, keep_ratio) so "
                        "the tile keeps its tile-alone scale inside a larger frame; 'auto' = the factor the "
                        "config's own Resize applies to a tile (prereg/predict_clip_rescale.md)")
    r.add_argument('--layout', default=None, help='tile placement json from context_dataset_check.py jigsaw '
                   '(LoveDA); arms a, f, c only')
    r.add_argument('--eligible-window', type=int, default=0,
                   help='with --layout: choose tiles whose window of THIS size is covered (>= --window), so runs '
                   'at two windows score the same tiles')
    r.add_argument('--smoke', action='store_true', help='build the model, run one tile and one window, check the gate, stop')
    r.add_argument('--ref-cache', default=None, help='with --smoke: recorded cache of the same pipeline to agree with')
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--json', default=None)
    p.add_argument('--scorecard', choices=('pilot', 'vaihingen'), default='pilot')
    p.add_argument('--title', default='Potsdam pilot')
    d = sub.add_parser('dirs')
    d.add_argument('--config', required=True)
    c = sub.add_parser('compare')
    c.add_argument('--sam3', nargs='+', required=True, help='SAM 3 run dirs (spill arms + a,c), merged per tile')
    c.add_argument('--clip', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', default=None)
    rs = sub.add_parser('rescale', help='prereg/predict_clip_rescale.md: a resize-factor run against the recorded one')
    rs.add_argument('--new', required=True, help='run dir with arms a,f,c made with --resize-factor')
    rs.add_argument('--old', required=True, help='the recorded run of the same pipeline (arms a, f, c)')
    rs.add_argument('--dataset', required=True, help='vaihingen (R1-R3) or potsdam (R4-R5)')
    rs.add_argument('--scorecard', choices=('segearth-ov', 'coninfer'), default='segearth-ov',
                    help='which pre-registration scores it: predict_clip_rescale.md or predict_coninfer_rescale.md')
    rs.add_argument('--check-a', action='store_true', help='only check arm a on the tiles done so far, then stop')
    rs.add_argument('--md', default='')
    rs.add_argument('--json', default=None)
    cx = sub.add_parser('context', help='prereg/predict_context_loveda.md: arms a, f, c on a layout run')
    cx.add_argument('--run', required=True, help='layout run, window 2048, arms a,f,c')
    cx.add_argument('--run2', default=None, help='layout run, window 1536, arms f,c, same eligible tiles')
    cx.add_argument('--layout', required=True)
    cx.add_argument('--block', type=int, default=4, help='jackknife cluster = B x B tiles inside a component')
    cx.add_argument('--ref', default=None, help='recorded cache of the same pipeline (gate G0)')
    cx.add_argument('--domain-split', type=int, default=None, help='LoveDA val: ids <= this are rural (3513)')
    cx.add_argument('--title', default='LoveDA: context for SAM 3 from a reassembled layout')
    cx.add_argument('--md', default='')
    cx.add_argument('--json', default=None)
    fm = sub.add_parser('family', help='prereg/predict_context_family.md: SAM 3 against several pipelines')
    fm.add_argument('--sam3', nargs='+', required=True, help='SAM 3 run dirs (spill arms + a,c), merged per tile')
    fm.add_argument('--pipe', action='append', required=True, help='NAME=DIR of another pipeline\'s run')
    fm.add_argument('--ref', action='append', default=None, help='NAME=CACHE: recorded cache for gate G0')
    fm.add_argument('--new-re', default='coninfer|proc', help='pipelines this prereg adds (G0 required)')
    fm.add_argument('--scorecard', choices=('potsdam', 'vaihingen'), default='potsdam',
                    help='which pre-registration scores it: predict_context_family(_vaihingen).md')
    fm.add_argument('--dataset', default='Potsdam', help='name in the report title')
    fm.add_argument('--md', required=True)
    fm.add_argument('--json', default=None)
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report, 'dirs': cmd_dirs, 'compare': cmd_compare,
     'family': cmd_family, 'rescale': cmd_rescale, 'context': cmd_context}[a.cmd](a)


if __name__ == '__main__':
    main()
