"""Height-grounded open-vocabulary decision: does a class NAME's physical height, checked against
the DSM that ships with the benchmark, fix the confusions no rule on SAM 3's scores can reach?
CPU only. Kill test first (ceiling before method), from an existing --cache-full tile cache.

Pre-registration: prereg/predict_height_prior.md   Frozen priors: prereg/height_priors.json

SegEarth-OV3 decides  pred = argmax_c s_c, then s_pred < tau -> bg_idx.   With a height map h:

    pred = argmax_c [ log(w_c * s_c) + beta * log p(h | c) ],   keep iff s_pred >= tau_pred

beta = 1 (Bayes), w = 1 and tau scalar unless a levers config is given. The threshold always
reads the RAW score, exactly as lever 2 does. Where there is no height (nodata) the term is 0.

Arms, all on the same pixels:
  A        published                            C        deployed levers (if --levers-cfg)
  A+L      language prior (frozen, no labels)   C+L      levers + language prior
  A+Lx     language prior, WRONG height         C+O      levers + oracle-CV
           (same box of a different source      A+O      p(h|c) from GT of the OTHER folds'
           image -- the control)                         source images (labelled, honest)
  A+O*     p(h|c) from GT of ALL tiles (peeks -- the ceiling, never a result)

Height: from a float DSM (metres) minus a ground surface (2nd percentile per cell, min over
3x3 cells, bilinear), or from an nDSM given with --ndsm-scale metres/unit.

    python scripts/height_prior.py --cache ~/outputs/potsdam_full/cache \\
        --dsm-dir ~/data/isprs/potsdam_dsm --dsm-glob 'dsm_potsdam_*.tif' --gsd 0.05 --tau 0.1 \\
        --md results/height/potsdam.md
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import context_pad as cp                                              # noqa: E402

INVALID = 255
EPS = 1e-6


# ------------------------------------------------------------------ rasters and heights
def digits(name):
    return tuple(int(x) for x in re.findall(r'\d+', name))


def match_dsm(areas, files):
    """Area 'x_2_13' <-> 'dsm_potsdam_02_13.tif'; 'area1' <-> 'dsm_09cm_matching_area1.tif':
    the area's integers must equal the TRAILING integers of exactly one file name."""
    out = {}
    for a in areas:
        d = digits(a)
        c = [f for f in files if d and digits(f.stem)[-len(d):] == d]
        if len(c) != 1:
            raise SystemExit(f'⛔ area {a!r}: {len(c)} DSM files match {d} '
                             f'({[f.name for f in c][:4]}); narrow --dsm-glob')
        out[a] = c[0]
    if len(set(out.values())) != len(out):
        raise SystemExit('⛔ two areas map to the same DSM file')
    return out


def load_raster(path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    try:
        a = np.array(Image.open(path))
    except Exception:
        try:
            import tifffile
            a = tifffile.imread(str(path))
        except ImportError:
            raise SystemExit(f'⛔ cannot read {path}; install tifffile in a SEPARATE env, or '
                             'convert the DSM to a float .npy')
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.float32)


def bilinear_up(G, H, W, cell):
    gy, gx = G.shape
    y = np.clip((np.arange(H) + 0.5) / cell - 0.5, 0, gy - 1)
    x = np.clip((np.arange(W) + 0.5) / cell - 0.5, 0, gx - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, gy - 1), np.minimum(x0 + 1, gx - 1)
    wy, wx = (y - y0)[:, None], (x - x0)[None, :]
    return ((1 - wy) * (1 - wx) * G[np.ix_(y0, x0)] + (1 - wy) * wx * G[np.ix_(y0, x1)]
            + wy * (1 - wx) * G[np.ix_(y1, x0)] + wy * wx * G[np.ix_(y1, x1)])


def ground_surface(dsm, cell):
    """2nd percentile per cell x cell block; then, over each 3x3 block neighbourhood, the mean
    of the cells within 2 m of its lowest (so building-covered cells never become 'ground' and
    a slope is not biased low); bilinear back to full size."""
    H, W = dsm.shape
    gy, gx = -(-H // cell), -(-W // cell)
    pad = np.pad(dsm, ((0, gy * cell - H), (0, gx * cell - W)), mode='edge')
    blk = pad.reshape(gy, cell, gx, cell).transpose(0, 2, 1, 3).reshape(gy, gx, -1)
    G = np.nanpercentile(blk, 2, axis=2)
    G = np.where(np.isnan(G), np.nanmin(G), G)
    P = np.pad(G, 1, mode='edge')
    V = np.stack([P[i:i + gy, j:j + gx] for i in range(3) for j in range(3)])
    # average the cells within 2 m of the neighbourhood minimum: a building-covered cell sits
    # >= 2.5 m above and is dropped, while a slope stays unbiased (a plain min would sit low)
    keep = V <= V.min(0) + 2.0
    G3 = (V * keep).sum(0) / keep.sum(0)
    return bilinear_up(G3, H, W, cell)


def ndsm_zero(raw, q=30.0):
    """The code an nDSM uses for ground level, WITHOUT labels: the MOST FREQUENT code among the
    lowest 30% of pixels -- ground is the commonest surface. Potsdam's 8-bit lastools JPGs code
    it as 10, not 0 (every class, roads included, bottomed out at 1.1 m before this), and some
    images (5_13, 6_13) also carry no-data zeros that a plain low percentile would pick up."""
    v = raw[np.isfinite(raw)]
    if not v.size:
        return 0.0
    low = np.round(v[v <= np.percentile(v, q)]).astype(np.int64)
    low = low[low >= 0]
    return float(np.bincount(low).argmax()) if low.size else 0.0


def height_map(raw, mode, gsd, ground_m, ndsm_scale, nodata, zero=0.0):
    a = raw.copy()
    if nodata is not None:
        a[a == nodata] = np.nan
    a[a < -1000] = np.nan                                    # common nodata sentinels
    if mode == 'ndsm':
        if zero >= 3:                             # ground coded well above 0 (Potsdam: 10):
            a[a == 0] = np.nan                    # a code of 0 is no-data, not a 1 m pit
        return np.clip((a - zero) * ndsm_scale, 0, None)
    cell = max(1, int(round(ground_m / gsd)))
    return np.clip(a - ground_surface(a, cell), 0, None)


def block_mean_up(a, cell):
    """Local mean over cell x cell blocks (NaN-aware), bilinear back to full size."""
    H, W = a.shape
    gy, gx = -(-H // cell), -(-W // cell)
    pad = np.pad(a, ((0, gy * cell - H), (0, gx * cell - W)), mode='edge')
    G = np.nanmean(pad.reshape(gy, cell, gx, cell), axis=(1, 3))
    G = np.where(np.isnan(G), np.nanmean(G), G)
    return bilinear_up(G, H, W, cell)


def fit_shape(raw, hw, name, slack=2):
    """Some ISPRS rasters are a pixel short of their image (Potsdam 03_13 is 6000x5999). A
    mismatch of at most `slack` px per side is padded with NaN (= no height, the term is 0 there)
    or cropped; anything larger is a misalignment and stops the run."""
    H, W = hw
    h, w = raw.shape[:2]
    if (h, w) == (H, W):
        return raw, None
    if abs(h - H) > slack or abs(w - W) > slack:
        raise SystemExit(f'⛔ {name}: {(h, w)} but tiles cover {(H, W)}')
    out = np.full((H, W), np.nan, np.float32)
    out[:min(h, H), :min(w, W)] = raw[:min(h, H), :min(w, W)]
    return out, f'  note: {name} is {(h, w)} against {(H, W)}; {H * W - min(h, H) * min(w, W)} edge px set to no height'


def fit_ndsm_scale(dsm, ndsm, cell, sat=250):
    """Metres per nDSM unit, WITHOUT labels: DSM = ground + s * nDSM with a smooth ground, so
    the high-pass of the DSM regresses on the high-pass of the nDSM with slope s. Saturated
    (>= sat) and zero nDSM pixels are left out of the fit."""
    hh, ww = min(dsm.shape[0], ndsm.shape[0]), min(dsm.shape[1], ndsm.shape[1])
    dsm, ndsm = dsm[:hh, :ww], ndsm[:hh, :ww]                # tolerate a 1-px size mismatch
    d = dsm.astype(np.float64).copy()
    d[d < -1000] = np.nan
    n = ndsm.astype(np.float64)
    hd, hn = d - block_mean_up(d, cell), n - block_mean_up(n, cell)
    ok = np.isfinite(hd) & np.isfinite(hn) & (n > 0) & (n < sat)
    return float((hd[ok] * hn[ok]).sum() / (hn[ok] ** 2).sum())


def to_bins(h, bin_m, nbins):
    b = np.full(h.shape, INVALID, np.uint8)
    ok = np.isfinite(h)
    b[ok] = np.clip((h[ok] / bin_m).astype(np.int64), 0, nbins - 1)
    return b


# ------------------------------------------------------------------ priors
def load_priors(path):
    P = json.loads(Path(path).read_text())
    nb = int(round(P['max_height_m'] / P['bin_m']))
    return P, nb


def lang_logp(classes, P, nb):
    """Rows of log p(h | c) over height bins, from the class NAME. Synonyms 'a,b' try each.
    Unknown names -> uniform (no information)."""
    centres = (np.arange(nb) + 0.5) * P['bin_m']
    s, mix = P['soft_edge_m'], P['uniform_mix']
    sig = lambda z: 1 / (1 + np.exp(-z))
    rows, used = [], []
    for name in classes:
        key = next((k.strip().lower() for k in name.split(',')
                    if k.strip().lower() in P['priors']), None)
        rng = P['priors'].get(key) if key else None
        p = np.ones(nb) if rng is None else sig((centres - rng[0]) / s) * sig((rng[1] - centres) / s)
        p = p / p.sum()
        p = (1 - mix) * p + mix / nb
        rows.append(np.log(p))
        used.append(f'{name} -> {key or "(unknown)"}: {rng if rng else "uniform"}')
    return np.array(rows), used


def hist_logp(H, alpha=1.0):
    """H: (nc, nb) counts -> log p(h|c) with add-alpha smoothing."""
    p = H + alpha
    return np.log(p / p.sum(1, keepdims=True))


def auc_from_hist(pos, neg):
    """Mann-Whitney AUC that `pos` scores higher than `neg`, from binned counts (ties = 1/2)."""
    pos, neg = pos.astype(float), neg.astype(float)
    n1, n0 = pos.sum(), neg.sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (n1 * n0))


# ------------------------------------------------------------------ the decision
def height_term(logp, hb):
    """(nc,h,w) log p(h|c) at each pixel; 0 where there is no height."""
    ok = hb != INVALID
    return np.where(ok[None], logp[:, np.where(ok, hb, 0)], 0.0)


def decide(S, w, tau, bg, logp=None, hb=None, beta=1.0, term=None):
    """S: (nc,h,w) raw scores; w: (nc,) scale; tau: (nc,) thresholds; hb: (h,w) height bins."""
    z = np.log(w.reshape(-1, 1, 1) * S + EPS)
    if logp is not None:
        z = z + beta * (height_term(logp, hb) if term is None else term)
    pred = z.argmax(0)
    keep = np.take_along_axis(S, pred[None], 0)[0] >= tau[pred]
    pred[~keep] = bg
    return pred


def confusion(gt0, pred, nc):
    m = gt0 > 0
    g = gt0[m].astype(np.int64) - 1
    return np.bincount(nc * g + pred[m], minlength=nc * nc).reshape(nc, nc)


def parse_levers(path, nc):
    t = Path(path).read_text()
    get = lambda k: re.search(k + r'\s*=\s*\[([^\]]*)\]', t)
    ms, mt = get('class_scale'), get('prob_thd')
    if not ms:
        raise SystemExit(f'⛔ {path}: no class_scale=[...]')
    w = np.array([float(v) for v in ms.group(1).split(',') if v.strip()])
    tau = np.array([float(v) for v in mt.group(1).split(',') if v.strip()]) if mt else None
    if len(w) != nc or (tau is not None and len(tau) != nc):
        raise SystemExit(f'⛔ {path}: vector length != {nc} classes')
    return w, tau


# ------------------------------------------------------------------ the run
def run(cache, classes, dsm_files, mode, gsd, ground_m, ndsm_scale, nodata, tau, bg, P, nb,
        levers=None, order='xy', split=None, folds=5, seed=0, betas=(0.5, 2.0), log=print,
        limit=0, ref_files=None, g1_only=False, zero_mode='auto'):
    stems = sorted(p.stem for p in cache.glob('*.npz'))
    if split:
        keep = {s.strip() for s in split}
        stems = [s for s in stems if s in keep]
    bx = cp.boxes_for(stems, order)
    by_area = {}
    for s, (a, b) in bx.items():
        by_area.setdefault(a, []).append((s, b))
    areas = sorted(by_area)
    if limit:
        areas = areas[:limit]
    dmap = match_dsm(areas, dsm_files)
    z0 = np.load(cache / f'{by_area[areas[0]][0][0]}.npz')
    if 'logits' not in z0:
        raise SystemExit('⛔ cache has no `logits`: rebuild with --cache-full')
    nc = z0['logits'].shape[0]
    b0 = by_area[areas[0]][0][1]
    st = (b0[3] - b0[1]) // z0['logits'].shape[1]
    if any(v % st for _, b in bx.values() for v in b):
        raise SystemExit(f'⛔ a tile box is not a multiple of the cache stride {st}')

    scales = {}
    if mode == 'ndsm' and ndsm_scale == 'auto':
        if not ref_files:
            raise SystemExit('⛔ --ndsm-scale auto needs --ref-dsm-dir/--ref-dsm-glob (float DSM)')
        rmap = match_dsm(areas, ref_files)
        cell = max(1, int(round(ground_m / gsd)))
        for a in areas:
            scales[a] = fit_ndsm_scale(load_raster(rmap[a]), load_raster(dmap[a]), cell)
        ndsm_scale = float(np.median(list(scales.values())))
        log(f'  nDSM scale, fitted without labels: median {ndsm_scale:.4f} m/unit '
            f'(per image {min(scales.values()):.4f}–{max(scales.values()):.4f})')
    elif mode == 'ndsm':
        ndsm_scale = float(ndsm_scale)

    zeros = {}
    # ---- pass 1: height-bin map per source image (at cache stride) + GT histograms per image
    hmap, Hc = {}, {a: np.zeros((nc, nb), np.int64) for a in areas}
    for a in areas:
        raw = load_raster(dmap[a])
        AH = max(b[3] for _, b in by_area[a])
        AW = max(b[2] for _, b in by_area[a])
        raw, note = fit_shape(raw, (AH, AW), dmap[a].name)
        if note:
            log(note)
        if mode == 'ndsm' and zero_mode == 'auto':
            zeros[a] = ndsm_zero(raw)
        h = height_map(raw, mode, gsd, ground_m, ndsm_scale, nodata, zeros.get(a, 0.0))
        hmap[a] = to_bins(h, P['bin_m'], nb)[::st, ::st]
        for s, b in by_area[a]:
            g = np.load(cache / f'{s}.npz')['gt']
            hb = hmap[a][b[1] // st: b[1] // st + g.shape[0], b[0] // st: b[0] // st + g.shape[1]]
            m = (g > 0) & (hb != INVALID)
            np.add.at(Hc[a], (g[m].astype(np.int64) - 1, hb[m].astype(np.int64)), 1)
        log(f'  heights: {a} <- {dmap[a].name}')
    Hall = sum(Hc.values())
    if g1_only:                                  # the instrument check: no arm is evaluated
        return dict(conf={}, Hc=Hc, Hall=Hall, Hs={}, used=lang_logp(classes, P, nb)[1],
                    areas=areas, nc=nc, scored=0, stride=st, ndsm_scale=ndsm_scale,
                    scales=scales, zeros=zeros)

    # donors for the wrong-height control: the next source image that can hold a tile (the
    # box is shifted inside it if needed); with a single source image, its own map rotated 180°
    th0, tw0 = z0['gt'].shape
    donor = {}
    for i, a in enumerate(areas):
        donor[a] = next((areas[(i + j) % len(areas)] for j in range(1, len(areas))
                         if hmap[areas[(i + j) % len(areas)]].shape[0] >= th0
                         and hmap[areas[(i + j) % len(areas)]].shape[1] >= tw0), None)
    dmaps = {a: (hmap[donor[a]] if donor[a] else hmap[a][::-1, ::-1]) for a in areas}

    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(len(areas)))
    fold_of = {areas[k]: i % folds for i, k in enumerate(perm)}
    fold_logp = {f: hist_logp(sum((Hc[a] for a in areas if fold_of[a] != f),
                                   np.zeros((nc, nb), np.int64)))
                 for f in range(folds)}
    if len(classes) != nc:
        raise SystemExit(f'⛔ _meta.json lists {len(classes)} classes, cache has {nc}')
    L, used = lang_logp(classes, P, nb)
    Ostar = hist_logp(Hall)

    one, tau_v = np.ones(nc), np.full(nc, tau)
    arms = {'A': (one, tau_v, None, False), 'A+L': (one, tau_v, L, False),
            'A+Lx': (one, tau_v, L, True), 'A+O': (one, tau_v, 'cv', False),
            'A+O*': (one, tau_v, Ostar, False)}
    for bt in betas:
        arms[f'A+L β{bt:g}'] = (one, tau_v, L, False)
    if levers is not None:
        w, tl = levers
        tl = tau_v if tl is None else tl
        arms.update({'C': (w, tl, None, False), 'C+L': (w, tl, L, False),
                     'C+O': (w, tl, 'cv', False), 'C+Lx': (w, tl, L, True)})
    conf = {k: {a: np.zeros((nc, nc), np.int64) for a in areas} for k in arms}
    nr = 400                                     # score log-ratio histogram for the pair AUCs
    Hs = {}
    scored = 0
    for a in areas:
        for s, b in by_area[a]:
            z = np.load(cache / f'{s}.npz')
            S = z['logits'].astype(np.float32)
            g = z['gt']
            sl = (slice(b[1] // st, b[1] // st + g.shape[0]), slice(b[0] // st, b[0] // st + g.shape[1]))
            hb = hmap[a][sl]
            D = dmaps[a]
            dy = min(sl[0].start, D.shape[0] - g.shape[0])
            dx = min(sl[1].start, D.shape[1] - g.shape[1])
            hx = D[dy:dy + g.shape[0], dx:dx + g.shape[1]]
            if hx.shape != g.shape:
                raise SystemExit(f'⛔ wrong-height crop {hx.shape} != tile {g.shape} for {s}')
            scored += int((g > 0).sum())
            terms = {}
            for k, (w_, t_, lp, wrong) in arms.items():
                lp_ = fold_logp[fold_of[a]] if isinstance(lp, str) else lp
                bt = float(k.split('β')[1]) if 'β' in k else 1.0
                hh = hx if wrong else hb
                tm = None
                if lp_ is not None:
                    key = (str(lp) if isinstance(lp, str) else id(lp), wrong)
                    if key not in terms:
                        terms[key] = height_term(lp_, hh)
                    tm = terms[key]
                pred = decide(S, w_, t_, bg, lp_, hh, bt, tm)
                conf[k][a] += confusion(g, pred, nc)
            gg = g.astype(np.int64) - 1
            for (i, j) in pairs_of(z0, nc):
                m = (gg == i) | (gg == j)
                if not m.any():
                    continue
                r = np.log(S[i][m] + EPS) - np.log(S[j][m] + EPS)
                rb = np.clip(((r + 10) / 20 * nr).astype(np.int64), 0, nr - 1)
                h2 = Hs.setdefault((i, j), np.zeros((2, nr), np.int64))
                np.add.at(h2, ((gg[m] == i).astype(np.int64), rb), 1)
        log(f'  scored {a}')
    for k in conf:
        if sum(int(v.sum()) for v in conf[k].values()) != scored:
            raise SystemExit(f'⛔ arm {k} did not score every labelled pixel')
    return dict(conf=conf, Hc=Hc, Hall=Hall, Hs=Hs, used=used, areas=areas, nc=nc,
                fold_of=fold_of, donor=donor, scored=scored, stride=st, ndsm_scale=ndsm_scale,
                scales=scales, zeros=zeros)


def pairs_of(z0, nc):
    """Pairs whose separability is reported: every pair of real classes (small nc)."""
    return [(i, j) for i in range(nc) for j in range(i + 1, nc)]


# ------------------------------------------------------------------ report
def boot(conf_a, conf_b, areas, keep, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([conf_a[a] for a in areas])
    B = np.array([conf_b[a] for a in areas])
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(areas), len(areas))
        d.append(cp.miou(B[idx].sum(0), keep) - cp.miou(A[idx].sum(0), keep))
    d = np.array(d)
    wins = sum(cp.miou(B[i], keep) > cp.miou(A[i], keep) for i in range(len(areas)))
    return np.percentile(d, 2.5), np.percentile(d, 97.5), wins


def report(R, classes, bg, P, tau):
    out = []
    log = out.append
    areas = R['areas']
    log(f'# Height prior — kill test\n')
    log(f'{len(areas)} source images, τ {tau}, catch-all `{classes[bg]}`, cache stride '
        f'{R["stride"]}, {R["scored"]:,} labelled px scored in every arm (asserted).\n')
    g1, med = g1_table(R, classes, P)
    out.extend(g1)
    if not R['conf']:
        return '\n'.join(out), {'median_h': {classes[c]: float(v) for c, v in med.items()}}
    _report_arms(R, classes, bg, P, out, med)
    res = out.pop()
    return '\n'.join(out), res


def g1_table(R, classes, P):
    out = []
    log = out.append
    nc = R['nc']
    if R.get('scales'):
        log(f"nDSM scale fitted without labels: **{R['ndsm_scale']:.4f} m/unit** (per image "
            + ', '.join(f'{a} {v:.4f}' for a, v in sorted(R['scales'].items())) + ')\n')
    if R.get('zeros'):
        log('nDSM ground code fitted without labels (commonest of the lowest 30% codes): '
            + ', '.join(f'{a} {v:.1f}' for a, v in sorted(R['zeros'].items())) + '\n')
    log('## G1 — heights per GT class (must be physically sane before anything is read)\n')
    log('| class | px with height | median h (m) | p10 | p90 | frozen prior |')
    log('|---|---|---|---|---|---|')
    cen = (np.arange(R['Hall'].shape[1]) + 0.5) * P['bin_m']
    med = {}
    for c in range(nc):
        h = R['Hall'][c]
        if h.sum() == 0:
            log(f'| {classes[c]} | 0 | — | — | — | {R["used"][c]} |')
            continue
        cdf = np.cumsum(h) / h.sum()
        q = lambda p: cen[np.searchsorted(cdf, p)]
        med[c] = q(0.5)
        log(f'| {classes[c]} | {int(h.sum()):,} | {q(0.5):.2f} | {q(0.1):.2f} | {q(0.9):.2f} | '
            f'{R["used"][c].split(": ", 1)[1]} |')
    return out, med


def _report_arms(R, classes, bg, P, out, med):
    log = out.append
    nc, areas = R['nc'], R['areas']
    real = [c for c in range(nc) if c != bg]
    tot = {k: sum(v.values()) for k, v in R['conf'].items()}
    m = {k: (cp.miou(c), cp.miou(c, real)) for k, c in tot.items()}
    log('\n## H0 — can height separate the confused pairs better than SAM 3\'s scores?\n')
    log('| pair | AUC height | AUC scores (log ratio) |')
    log('|---|---|---|')
    for (i, j), h2 in sorted(R['Hs'].items()):
        if i == bg or j == bg:
            continue
        ah = auc_from_hist(R['Hall'][i], R['Hall'][j])
        ah = max(ah, 1 - ah)
        asc = auc_from_hist(h2[1], h2[0])
        log(f'| {classes[i]} / {classes[j]} | {ah:.3f} | {asc:.3f} |')
    log('\n## The arms (full mIoU and catch-all-excluded)\n')
    log('| arm | mIoU | Δ vs A | excl. catch-all | Δ |')
    log('|---|---|---|---|---|')
    for k in R['conf']:
        log(f'| {k} | {m[k][0]:.2f} | {m[k][0] - m["A"][0]:+.2f} | {m[k][1]:.2f} | '
            f'{m[k][1] - m["A"][1]:+.2f} |')
    log('\n⚠️ `A+O*` peeks at every tile\'s labels: a ceiling, never a result. `A+O` is fitted on the '
        'other folds\' source images (labelled). `A+L` uses no labels. β rows are a sensitivity, '
        'not a selection.\n')
    log('## Paired bootstrap over source images (2000 draws)\n')
    log('| contrast | Δ mIoU | 95% CI | images improved |')
    log('|---|---|---|---|')
    res = {'miou': m}
    con = [('A', 'A+L'), ('A', 'A+O'), ('A', 'A+O*'), ('A', 'A+Lx')]
    if 'C' in R['conf']:
        con += [('C', 'C+L'), ('C', 'C+O'), ('C', 'C+Lx')]
    for x, y in con:
        lo, hi, wins = boot(R['conf'][x], R['conf'][y], areas, None)
        d = m[y][0] - m[x][0]
        res[f'{y}-{x}'] = (d, lo, hi, wins)
        log(f'| {y} − {x} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {wins}/{len(areas)} |')
    log('\n## Per class IoU\n')
    ks = list(R['conf'])
    log('| class | ' + ' | '.join(ks) + ' |')
    log('|---' * (len(ks) + 1) + '|')
    iu = {k: cp.ious(tot[k]) for k in ks}
    for c in range(nc):
        log(f'| {classes[c]} | ' + ' | '.join(f'{iu[k][c]:.2f}' for k in ks) + ' |')
    res['iou'] = {k: iu[k].tolist() for k in ks}
    res['median_h'] = {classes[c]: float(v) for c, v in med.items()}
    out.append(res)


def gate(R, classes, P, bg):
    """G1 (amendment A2): an ALIGNMENT and SCALE check only. The structurally unambiguous
    classes -- a building (GT median must exceed 2 m) and a road / impervious surface (below
    1 m) -- must sit where they physically are. Otherwise the heights are misaligned or
    mis-scaled: stop. Vegetation medians are a prediction (H8), not part of the gate."""
    cen = (np.arange(R['Hall'].shape[1]) + 0.5) * P['bin_m']
    up = {'building', 'buildings', 'roof'}
    down = {'road', 'impervious surface', 'impervious surfaces', 'pavement'}
    bad, seen = [], 0
    for c, name in enumerate(classes):
        keys = {k.strip().lower() for k in name.split(',')}
        h = R['Hall'][c]
        if h.sum() == 0 or not (keys & (up | down)):
            continue
        seen += 1
        med = cen[np.searchsorted(np.cumsum(h) / h.sum(), 0.5)]
        if keys & up and med < 2.0:
            bad.append(f'{name} median {med:.2f} m, must be above 2 m')
        if keys & down and med > 1.0:
            bad.append(f'{name} median {med:.2f} m, must be below 1 m')
    if seen == 0:
        bad.append('no building or road class to check the heights against')
    return bad


def cache_meta(cache, bg_idx=None):
    """Classes and bg_idx from the `_meta.json` sidecar; a cache written before the sidecar
    existed carries its class names inside every tile, and then --bg-idx must be given (it is
    the segmentor's discard target and cannot be read off the arrays)."""
    f = cache / '_meta.json'
    if f.exists():
        meta = json.loads(f.read_text())
        classes, bg = list(meta['classes']), int(meta['bg_idx'])
        if bg_idx is not None and int(bg_idx) != bg:
            raise SystemExit(f'⛔ --bg-idx {bg_idx} disagrees with {f} ({bg})')
        return classes, bg
    first = next(iter(sorted(cache.glob('*.npz'))), None)
    if first is None:
        raise SystemExit(f'⛔ no .npz files in {cache}')
    z = np.load(first)
    if 'classes' not in z:
        raise SystemExit(f'⛔ {cache} has no _meta.json and its tiles store no class names')
    if bg_idx is None:
        raise SystemExit(f'⛔ {cache} has no _meta.json: pass --bg-idx (the config\'s bg_idx; '
                         'Potsdam and Vaihingen use 5)')
    classes = [str(c) for c in z['classes']]
    if not 0 <= int(bg_idx) < len(classes):
        raise SystemExit(f'⛔ --bg-idx {bg_idx} outside {len(classes)} classes')
    print(f'  no _meta.json: classes from the cached tiles {classes}, bg_idx {bg_idx} '
          f'(`{classes[int(bg_idx)]}`)')
    return classes, int(bg_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--dsm-dir', required=True)
    ap.add_argument('--dsm-glob', required=True)
    ap.add_argument('--mode', choices=('dsm', 'ndsm'), default='dsm')
    ap.add_argument('--gsd', type=float, required=True, help='metres per pixel of the DSM')
    ap.add_argument('--ground-m', type=float, default=25.0, help='ground cell size (pre-registered)')
    ap.add_argument('--ndsm-scale', default='1.0',
                    help="metres per nDSM unit, or 'auto' (fitted against --ref-dsm, no labels)")
    ap.add_argument('--ndsm-zero', choices=('auto', '0'), default='auto',
                    help="nDSM ground code: 'auto' = per-image 1st percentile (no labels)")
    ap.add_argument('--ref-dsm-dir', default=None, help='float DSM, only for --ndsm-scale auto')
    ap.add_argument('--ref-dsm-glob', default=None)
    ap.add_argument('--g1-only', action='store_true',
                    help='instrument check: print the G1 heights table, evaluate NO arm')
    ap.add_argument('--nodata', type=float, default=None)
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--bg-idx', type=int, default=None,
                    help='only for a cache without _meta.json (Potsdam/Vaihingen: 5)')
    ap.add_argument('--priors', default=str(HERE.parent / 'prereg' / 'height_priors.json'))
    ap.add_argument('--levers-cfg', default=None)
    ap.add_argument('--split', default=None, help='file of tile stems to score (held-out)')
    ap.add_argument('--order', default='xy')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first n source images')
    ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--md', default=None)
    args = ap.parse_args()
    cache = Path(args.cache).expanduser()
    classes, bg = cache_meta(cache, args.bg_idx)
    P, nb = load_priors(args.priors)
    files = sorted(Path(args.dsm_dir).expanduser().glob(args.dsm_glob))
    if not files:
        raise SystemExit(f'⛔ no files match {args.dsm_glob} in {args.dsm_dir}')
    levers = parse_levers(args.levers_cfg, len(classes)) if args.levers_cfg else None
    split = Path(args.split).expanduser().read_text().split() if args.split else None
    ref = (sorted(Path(args.ref_dsm_dir).expanduser().glob(args.ref_dsm_glob))
           if args.ref_dsm_dir else None)
    scale = args.ndsm_scale if args.ndsm_scale == 'auto' else float(args.ndsm_scale)
    R = run(cache, classes, files, args.mode, args.gsd, args.ground_m, scale, args.nodata,
            args.tau, bg, P, nb, levers, args.order, split, limit=args.limit, ref_files=ref,
            g1_only=args.g1_only, zero_mode=args.ndsm_zero)
    bad = gate(R, classes, P, bg)
    text, res = report(R, classes, bg, P, args.tau)
    if bad:
        text = ('## ⛔ G1 FAILED — heights misaligned or mis-scaled; nothing below may be read\n\n'
                + '\n'.join(f'- {b}' for b in bad) + '\n\n' + text)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text + '\n')
        Path(args.md).with_suffix('.json').write_text(json.dumps(res, indent=1, default=float))
    if bad and not args.no_gate:
        sys.exit(1)


if __name__ == '__main__':
    main()
