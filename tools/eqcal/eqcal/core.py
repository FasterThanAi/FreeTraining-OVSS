"""Decision rule, histograms, confusion, IoU, and the two calibration levers.

Conventions inside this module (the public tile format is converted in tiles.py):
  * scores  S: float array (n_px, nc), the per-class scores the pipeline takes its argmax over.
  * labels  G: int array (n_px,), class index + 1 (0 = ignore is removed before this point).
  * bg: the class index pixels are sent to when they fall below the threshold. If the label set
    has a catch-all class, bg is its index. If it has none, bg = nc: an UNSCORED sink, so a
    discarded pixel is a false negative for its true class and a false positive for nobody.
  * a threshold tau lives on a grid of NBINS bins: a pixel is kept iff its winning score's bin
    is >= rint(tau * NBINS). This is the published rule ("argmax, then catch-all below tau")
    evaluated on binned scores; with 200 bins the resolution is 0.005.
"""
import numpy as np

NBINS = 200


def edges_of(taus, nbins=NBINS):
    return np.clip(np.rint(np.asarray(taus, float) * nbins).astype(int), 0, nbins)


def hist_at(S, G, w, nc, nbins=NBINS, chunk=2_000_000):
    """(gt, pred, conf-bin) histogram. pred = argmax of w * S, conf = the RAW score of pred, so a
    per-class scale w changes only which class wins and the threshold still reads the raw score."""
    H = np.zeros(nc * nc * nbins, np.int64)
    w = np.asarray(w, float)
    for s in range(0, len(S), chunk):
        blk = S[s:s + chunk]
        pred = np.argmax(blk * w, axis=1)
        conf = blk[np.arange(len(blk)), pred]
        b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
        H += np.bincount((G[s:s + chunk] - 1) * nc * nbins + pred * nbins + b, minlength=nc * nc * nbins)
    return H.reshape(nc, nc, nbins)


def confusion_at(H, taus, bg, nbins=NBINS):
    """Confusion (true x decided) of histogram H under a per-class threshold vector. The decided
    axis is widened to bg + 1 when bg is a sink one past the class list."""
    nc = H.shape[0]
    C = np.zeros((nc, max(nc, bg + 1)), np.int64)
    e = edges_of(taus, nbins)
    for p in range(nc):
        cs = H[:, p, :].sum(1)
        if p == bg:
            C[:, bg] += cs
            continue
        keep = H[:, p, e[p]:].sum(1)
        C[:, p] += keep
        C[:, bg] += cs - keep
    return C


def per_class_iou(C):
    nc = C.shape[0]
    out = np.full(nc, np.nan)
    for k in range(nc):
        den = C[k].sum() + C[:, k].sum() - C[k, k]
        if den > 0:
            out[k] = 100.0 * C[k, k] / den
    return out


def miou(C, bg):
    """(land cover, full): mean IoU over the real classes, and over every class."""
    v = per_class_iou(C)
    real = [i for i in range(len(v)) if i != bg]
    return float(np.nanmean(v[real])), float(np.nanmean(v))


def objective(C, bg, kind):
    v = per_class_iou(C)
    if kind == 'real':
        v = np.array([v[c] for c in range(len(v)) if c != bg])
    return float(np.nanmean(v)) if np.isfinite(v).any() else 0.0


def fit_tau(H, bg, nbins=NBINS, rounds=3, kind='real'):
    """Lever 1: one threshold per class. Starts from the best single global threshold (so it can
    never do worse than that on the calibration tiles), then coordinate ascent per class. With the
    argmax fixed and kind='real' the objective separates by class, so one pass is exact."""
    nc = H.shape[0]
    grid = np.arange(nbins + 1) / nbins

    def sc(t):
        return objective(confusion_at(H, t, bg, nbins), bg, kind)

    best, t0 = max((sc(np.full(nc, t)), t) for t in grid)
    taus = np.full(nc, t0)
    for _ in range(rounds):
        moved = False
        for c in range(nc):
            if c == bg:
                continue
            s_, t_ = max((sc(np.where(np.arange(nc) == c, t, taus)), t) for t in grid)
            if s_ > best + 1e-9:
                best, taus[c], moved = s_, t_, True
        if not moved:
            break
    return taus


def fit_scale(S, G, bg, nc, grid, nbins=NBINS, kind='real', rounds=3, tau_rounds=3):
    """Lever 2: one scale per class before the argmax, thresholds refitted inside every trial.
    Coordinate ascent over a log grid that must contain 1.0 (the published rule), renormalised to
    geometric mean 1 after each pass because only ratios matter to an argmax. Returns
    (w, taus, at_edge) where at_edge lists classes that finished on a grid boundary (their gain is
    a lower bound). This search is a heuristic, not exact: scales move pixels between classes."""
    def score(w):
        H = hist_at(S, G, w, nc, nbins)
        t = fit_tau(H, bg, nbins, tau_rounds, kind)
        return objective(confusion_at(H, t, bg, nbins), bg, kind), t

    grid = np.asarray(grid, float)
    w = np.ones(nc)
    best, taus = score(w)
    edge = dict(max=[], min=[])
    for _ in range(rounds):
        moved = False
        for c in range(nc):
            for cand in grid:
                if cand == w[c]:
                    continue
                trial = w.copy()
                trial[c] = cand
                s_, t_ = score(trial)
                if s_ > best + 1e-9:
                    best, w, taus, moved = s_, trial, t_, True
        edge = dict(max=[c for c in range(nc) if w[c] >= grid.max() - 1e-9],
                    min=[c for c in range(nc) if w[c] <= grid.min() + 1e-9])
        w = w / float(np.exp(np.mean(np.log(w))))
        best, taus = score(w)
        if not moved:
            break
    return w, taus, edge


def decide(pred, conf, edges, bg, nbins=NBINS):
    """The published rule on binned confidence, pixel by pixel (identical to confusion_at)."""
    b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, len(edges) - 1)])
    return np.where(keep, pred, bg)


def tile_confusion(S, G, w, taus, bg, nc, nbins=NBINS):
    """Exact per-tile confusion (nc x max(nc, bg+1)) under (w, taus)."""
    return confusion_at(hist_at(S, G, w, nc, nbins), taus, bg, nbins)
