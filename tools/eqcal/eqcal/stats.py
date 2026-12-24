"""Delete-one-cluster jackknife with a t interval, and the design effect.

With clustered data (tiles cut from a few scenes), a tile-unit interval treats correlated tiles as
independent and is too narrow. The design effect DEFF = SE_scene^2 / SE_tile^2 says by how much.
"""
import math

import numpy as np

from .core import per_class_iou


def _land_full(C, bg):
    v = per_class_iou(C)
    real = [i for i in range(len(v)) if i != bg]
    return float(np.nanmean(v[real])), float(np.nanmean(v))


def t_ppf(q, df):
    """Student t quantile by bisection on the regularised incomplete beta (no scipy needed)."""
    def cdf(x):
        if x == 0:
            return 0.5
        z = df / (df + x * x)
        ib = _betainc(df / 2, 0.5, z)
        return 1 - 0.5 * ib if x > 0 else 0.5 * ib
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cdf(mid) < q else (lo, mid)
    return 0.5 * (lo + hi)


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(400):            # Lentz's continued fraction
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + num / (c if abs(c) > 1e-300 else 1e-300)
        f *= c * d
        if abs(1 - c * d) < 1e-12:
            break
    return math.exp(lbeta) * (f - 1) / a


def group_sums(per_tile, gid, G):
    out = np.zeros((G,) + per_tile.shape[1:], per_tile.dtype)
    np.add.at(out, gid, per_tile)
    return out


def jackknife(per_tile, gid, stat):
    """Delete-one-cluster jackknife of stat(confusion). per_tile: (n_tiles, ...) confusions;
    gid: cluster id per tile (0..G-1). Returns (estimate, se, G)."""
    G = int(gid.max()) + 1
    Cg = group_sums(per_tile, gid, G)
    tot = Cg.sum(0)
    est = stat(tot)
    loo = np.array([stat(tot - Cg[g]) for g in range(G)])
    se = math.sqrt((G - 1) / G * float(np.sum((loo - loo.mean()) ** 2)))
    return est, se, G


def interval(est, se, G, level=0.95):
    t = t_ppf(0.5 + level / 2, max(G - 1, 1))
    return est - t * se, est + t * se


def land_of(bg):
    return lambda C: _land_full(C, bg)[0]


def full_of(bg):
    return lambda C: _land_full(C, bg)[1]


def jackknife_pair(Pa, Pb, gid, stat):
    """Paired delete-one-cluster jackknife of stat(Ca) - stat(Cb) on identical tiles."""
    _, gid = np.unique(gid, return_inverse=True)
    G = int(gid.max()) + 1
    Ga, Gb = group_sums(Pa, gid, G), group_sums(Pb, gid, G)
    ta, tb = Ga.sum(0), Gb.sum(0)
    est = stat(ta) - stat(tb)
    loo = np.array([stat(ta - Ga[g]) - stat(tb - Gb[g]) for g in range(G)])
    se = math.sqrt((G - 1) / G * float(np.sum((loo - loo.mean()) ** 2)))
    return est, se, G


def kendall_tau(x, y):
    n, s = len(x), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return float(s) / (n * (n - 1) / 2) if n > 1 else float('nan')
