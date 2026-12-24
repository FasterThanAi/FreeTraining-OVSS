"""
Certified per-class precision under spatial dependence -- the kill test.

prereg/predict_certified_maps.md fixes every definition, threshold and bar used
here. Read it first; this file only implements it.

THE QUESTION. A per-class threshold can be chosen to carry a GUARANTEE instead of
an mIoU fit: "the pixels this map calls `building` are at least 90% building".
The textbook way (conformal / Learn-then-Test) assumes the calibration samples are
exchangeable. Remote sensing tiles are not: they come in scenes. This script asks
whether that matters, by giving three certificates the same calibration data and
scoring each against the claim it makes, on held-out scenes.

THREE ARMS, one unit of exchangeability each

  PIX    pixels are the unit. Pool the calibration pixels, upper-bound the false
         discovery rate with a Chernoff (binomial KL) bound at level eps.
         CLAIM: pooled held-out precision >= 1 - alpha, except w.p. eps.
  TILE   tiles are the unit. Count calibration tiles whose own precision misses
         1 - alpha, exact binomial test at delta.
         CLAIM: a new tile misses, w.p. <= delta (the procedure fails w.p. eps).
  SCENE  scenes are the unit. Same test over scenes.
         CLAIM: a new scene misses, w.p. <= delta (the procedure fails w.p. eps).

Every arm selects its threshold by fixed-sequence testing from tau = 1 downward
(Learn-then-Test), so the selection itself is covered by the guarantee.

⭐ WHY ONE CLASS AT A TIME IS EXACT. With the argmax fixed, a pixel predicted c
either clears tau_c or goes to the catch-all, so class c's precision depends on
tau_c alone (SEPARABILITY_RESULTS.md, measured 0.000000). Each class is an
independent one-parameter test; nothing couples them.

⛔ AREA FLOOR. An evaluation unit whose predicted area for class c is below 0.1%
of its labelled pixels counts as SATISFYING the claim (it shows essentially none
of the class). The same rule applies at calibration and at evaluation, so the
exchangeability argument is untouched -- the guarantee is about this loss.

    python scripts/certify_test.py --cache ~/outputs/potsdam_full/cache --name potsdam \
        --tau 0.1 --scene-re '^(\\d+_\\d+)_' --expect-miou 57.87
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NBINS = 200
FLOOR = 1e-3          # predicted area below 0.1% of a unit's labelled pixels = no claim made


# ----------------------------------------------------------------------------- statistics
def kl_bern(p, q):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def kl_ucb(phat, n, eps, iters=60):
    """Largest q >= phat with n*KL(phat||q) <= log(1/eps). Valid (1-eps) upper bound
    on a binomial rate (Chernoff). Slightly MORE conservative than Clopper-Pearson,
    so it can only make the PIX arm look better than it is."""
    phat = np.asarray(phat, float)
    n = np.asarray(n, float)
    lo, hi = phat.copy(), np.ones_like(phat)
    target = math.log(1.0 / eps)
    with np.errstate(divide='ignore', invalid='ignore'):
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            ok = n * kl_bern(phat, mid) <= target
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
    return np.where(n > 0, hi, 1.0)


def binom_cdf_table(n, p):
    """cdf[k] = P(Bin(n, p) <= k), k = 0..n, exact in log space."""
    k = np.arange(n + 1)
    logpmf = (np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        for i in k]) + k * math.log(p) + (n - k) * math.log1p(-p))
    m = logpmf.max()
    pmf = np.exp(logpmf - m)
    cdf = np.cumsum(pmf) / pmf.sum()
    return np.minimum(cdf, 1.0)


def fixed_sequence(reject):
    """reject[..., e] for edges e = 0..NBINS-1 (True = 'claim holds at tau=e/NBINS').
    Test from the top edge downward and stop at the first failure. Returns the
    certified edge: the smallest e reached, or NBINS (= abstain, keep nothing)."""
    r = np.asarray(reject)
    nb = r.shape[-1]
    rev = r[..., ::-1]                                  # e = nb-1, nb-2, ...
    fail = ~rev
    first_fail = np.where(fail.any(-1), fail.argmax(-1), nb)
    return nb - first_fail                              # number passed from the top -> edge


# ----------------------------------------------------------------------------- data
def reduce_hists(PT, bg):
    """Per-tile (gt, pred, bin) histograms -> per tile, per class, per EDGE:
    N[t,c,e] pixels kept as c at tau=e/NBINS, TP[t,c,e] correct ones, G[t,c] gt
    pixels of c, V[t] labelled pixels. Edge NBINS keeps nothing."""
    n, nc, _, nb = PT.shape
    P = PT.sum(1).astype(np.int64)                      # (n, pred, bin)
    T = np.stack([PT[:, c, c, :] for c in range(nc)], 1).astype(np.int64)

    def topcum(X):
        z = np.zeros(X.shape[:-1] + (1,), np.int64)
        return np.concatenate([np.cumsum(X[..., ::-1], -1)[..., ::-1], z], -1)
    N, TP = topcum(P), topcum(T)
    G = PT.sum((2, 3)).astype(np.int64)                 # (n, gt)
    V = PT.sum((1, 2, 3)).astype(np.int64)
    real = [c for c in range(nc) if c != bg]
    return N, TP, G, V, real


def unit_loss(N, TP, V, alpha):
    """1 where a unit's precision misses 1-alpha at that edge (area floor applied).
    N, TP: (u, c, e); V: (u,). Returns bool (u, c, e)."""
    floor = (FLOOR * V)[:, None, None]
    fp = N - TP
    with np.errstate(invalid='ignore', divide='ignore'):
        return (N >= np.maximum(floor, 1)) & (fp > alpha * N)


# ----------------------------------------------------------------------------- arms
def certify_pix(N, TP, V, alpha, eps):
    """N, TP pooled: (c, e). Returns certified edge per class."""
    nb = N.shape[-1] - 1
    Nn, fp = N[:, :nb].astype(float), (N - TP)[:, :nb].astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        phat = np.where(Nn > 0, fp / Nn, 0.0)
    ucb = kl_ucb(phat, Nn, eps)
    safe = (Nn < max(FLOOR * V, 1)) | (ucb <= alpha)
    return fixed_sequence(safe)


def certify_units(loss, delta, eps, cdf=None):
    """loss: bool (u, c, e) over calibration units. Binomial test of
    H: P(unit misses) > delta, rejected when P(Bin(u, delta) <= k) <= eps."""
    u = loss.shape[0]
    if cdf is None:
        cdf = binom_cdf_table(u, delta)
    k = loss.sum(0)                                      # (c, e)
    nb = k.shape[-1] - 1
    safe = cdf[k[:, :nb]] <= eps
    return fixed_sequence(safe)


def evaluate(edges, Nu, TPu, Vu, Gu, alpha, real):
    """Score certified edges on held-out units. Returns per class:
    (pooled miss, pooled recall, units missed, units) -- pooled over all units given."""
    out = {}
    for c in real:
        e = int(edges[c])
        Np, TPp, Vp, Gp = Nu[:, c, e].sum(), TPu[:, c, e].sum(), Vu.sum(), Gu[:, c].sum()
        # ⭐ CHARITABLE to the pooled claim: a miss needs the held-out FDR to exceed alpha by
        # more than 2 binomial standard errors OF THE HELD-OUT ESTIMATE, so finite held-out
        # noise can never be what fails PIX. Negligible at real-cache pixel counts.
        pool_miss = bool(Np >= max(FLOOR * Vp, 1) and
                         (Np - TPp) / Np > alpha + 2 * math.sqrt(alpha * (1 - alpha) / Np))
        rec = float(TPp / Gp) if Gp > 0 else float('nan')
        lu = unit_loss(Nu[:, c:c + 1, e:e + 1], TPu[:, c:c + 1, e:e + 1], Vu, alpha)[:, 0, 0]
        out[c] = (pool_miss, rec, int(lu.sum()), int(lu.size))
    return out


def scene_sums(X, sid, ns):
    out = np.zeros((ns,) + X.shape[1:], X.dtype)
    np.add.at(out, sid, X)
    return out


# ----------------------------------------------------------------------------- experiment
def run(PT, sid, bg, names, alpha, delta, eps, splits, holdout, seed, fit_splits=0,
        progress=True):
    """The whole experiment on per-tile histograms PT (n, nc, nc, nbins) and scene ids."""
    from tau_cv import fit as lever1_fit             # noqa: E402  (only needed for the cost rows)
    rng = np.random.default_rng(seed)
    N, TP, G, V, real = reduce_hists(PT, bg)
    n = len(sid)
    ns = int(sid.max()) + 1
    sN, sTP, sG, sV = (scene_sums(X, sid, ns) for X in (N, TP, G, V))
    h = max(3, int(round(holdout * ns)))
    if ns - h < 3:
        raise SystemExit(f'{ns} scenes is too few to hold out {h}')
    cdf_scene = binom_cdf_table(ns - h, delta)
    arms = ('PIX', 'TILE', 'SCENE')
    rec = {a: {c: [] for c in real} for a in arms}
    rnd = {c: [] for c in real}
    lev = {c: [] for c in real}
    t0 = time.time()
    for s in range(splits):
        hs = rng.choice(ns, h, replace=False)
        te_s = np.zeros(ns, bool)
        te_s[hs] = True
        tr_s = ~te_s
        te_t, tr_t = te_s[sid], tr_s[sid]
        # ---- certify on calibration scenes
        e_pix = certify_pix(sN[tr_s].sum(0), sTP[tr_s].sum(0), sV[tr_s].sum(), alpha, eps)
        tl = unit_loss(N[tr_t], TP[tr_t], V[tr_t], alpha)
        e_tile = certify_units(tl, delta, eps)
        sl = unit_loss(sN[tr_s], sTP[tr_s], sV[tr_s], alpha)
        e_scene = certify_units(sl, delta, eps, cdf_scene)
        for a, e in zip(arms, (e_pix, e_tile, e_scene)):
            ev_s = evaluate(e, sN[te_s], sTP[te_s], sV[te_s], sG[te_s], alpha, real)
            ev_t = evaluate(e, N[te_t], TP[te_t], V[te_t], G[te_t], alpha, real)
            for c in real:
                pm, r, ms, us = ev_s[c]
                _, _, mt, ut = ev_t[c]
                rec[a][c].append(dict(cert=int(e[c]) < NBINS, edge=int(e[c]), pool_miss=pm,
                                      recall=r, scene_miss=ms, scenes=us, tile_miss=mt, tiles=ut))
        # ---- the same PIX certificate on a RANDOM-tile split of matched size (P2)
        m = int(te_t.sum())
        perm = rng.permutation(n)
        rte = np.zeros(n, bool)
        rte[perm[:m]] = True
        e_r = certify_pix(N[~rte].sum(0), TP[~rte].sum(0), V[~rte].sum(), alpha, eps)
        ev_r = evaluate(e_r, N[rte], TP[rte], V[rte], G[rte], alpha, real)
        for c in real:
            rnd[c].append(dict(cert=int(e_r[c]) < NBINS, pool_miss=ev_r[c][0]))
        # ---- the usual lever-1 fit on the same calibration tiles (descriptive cost row)
        if s < fit_splits:
            taus = lever1_fit(PT[tr_t].sum(0).astype(np.int64), bg, NBINS, objective='real')
            e_l = np.clip(np.rint(taus * NBINS).astype(int), 0, NBINS)
            ev_l = evaluate(e_l, sN[te_s], sTP[te_s], sV[te_s], sG[te_s], alpha, real)
            for c in real:
                pm, r, ms, us = ev_l[c]
                lev[c].append(dict(pool_miss=pm, recall=r, scene_miss=ms, scenes=us))
        if progress and ((s + 1) % 25 == 0 or s + 1 == splits):
            print(f'  split {s + 1}/{splits}  ({time.time() - t0:.0f}s)', flush=True)
    return summarise(rec, rnd, lev, real, names, splits, ns, h, n)


def rate(num, den):
    return float(num / den) if den else float('nan')


def summarise(rec, rnd, lev, real, names, splits, ns, h, n):
    min_cert = max(1, int(math.ceil(0.10 * splits)))     # a rate needs >= 10% of splits certified
    per = {}
    for c in real:
        row = {}
        for a, R in rec.items():
            L = R[c]
            cs = [x for x in L if x['cert']]
            row[a] = dict(
                certified_frac=len(cs) / len(L),
                rated=len(cs) >= min_cert,
                V_pool=rate(sum(x['pool_miss'] for x in cs), len(cs)),
                V_scene=rate(sum(x['scene_miss'] for x in cs), sum(x['scenes'] for x in cs)),
                V_tile=rate(sum(x['tile_miss'] for x in cs), sum(x['tiles'] for x in cs)),
                # abstaining keeps nothing, so its held-out recall is 0 by definition
                recall_med=float(np.nanmedian([x['recall'] if x['cert'] else 0.0 for x in L])),
                tau_med=float(np.median([x['edge'] / NBINS for x in L])))
        cs = [x for x in rnd[c] if x['cert']]
        row['PIX_random'] = dict(certified_frac=len(cs) / len(rnd[c]), rated=len(cs) >= min_cert,
                                 V_pool=rate(sum(x['pool_miss'] for x in cs), len(cs)))
        if lev[c]:
            L = lev[c]
            row['LEVER1'] = dict(
                V_pool=rate(sum(x['pool_miss'] for x in L), len(L)),
                V_scene=rate(sum(x['scene_miss'] for x in L), sum(x['scenes'] for x in L)),
                recall_med=float(np.nanmedian([x['recall'] for x in L])))
        per[names[c]] = row

    def cache_mean(arm, key):
        v = [per[names[c]][arm][key] for c in real if per[names[c]][arm].get('rated')]
        v = [x for x in v if np.isfinite(x)]
        return (float(np.mean(v)) if v else float('nan')), len(v)
    agg = {}
    for arm in ('PIX', 'TILE', 'SCENE', 'PIX_random'):
        for key in ('V_pool', 'V_scene', 'V_tile'):
            if arm == 'PIX_random' and key != 'V_pool':
                continue
            m, k = cache_mean(arm, key)
            agg[f'{arm}.{key}'] = m
            agg[f'{arm}.{key}.n_classes'] = k
    for arm in ('PIX', 'TILE', 'SCENE'):
        agg[f'{arm}.recall_med'] = float(np.median([per[names[c]][arm]['recall_med'] for c in real]))
        agg[f'{arm}.certified_frac'] = float(np.mean([per[names[c]][arm]['certified_frac'] for c in real]))
    return dict(per_class=per, aggregate=agg, splits=splits, scenes=ns, holdout_scenes=h, tiles=n,
                min_certified_splits=min_cert)


# ----------------------------------------------------------------------------- cache I/O
def scene_ids(files, scene_re, scene_block, per_tile):
    stems = [f.stem for f in files]
    if per_tile:
        keys = stems
    elif scene_block:
        keys = [str(int(re.sub(r'\D', '', s)) // scene_block) for s in stems]
    else:
        rx = re.compile(scene_re)
        keys = []
        for s in stems:
            m = rx.search(s)
            if m is None:
                raise SystemExit(f'⛔ --scene-re {scene_re!r} matched nothing on {s!r}; '
                                 f'every tile must belong to a scene')
            keys.append(m.group(1) if m.groups() else m.group(0))
    uniq = sorted(set(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    return np.array([pos[k] for k in keys]), uniq


def fmt(x, p=3):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{p}f}'


def write_md(path, res, a):
    agg, per = res['aggregate'], res['per_class']
    L = [f'# Certification kill test — {a.name}', '',
         f'`{a.cache}` · {res["tiles"]} tiles · {res["scenes"]} scenes · hold out '
         f'{res["holdout_scenes"]} scenes × {res["splits"]} splits · α={a.alpha} δ={a.delta} '
         f'ε={a.eps} · seed {a.seed}', '',
         f'G2 published-τ mIoU from the cache: **{fmt(res["gate_miou"], 2)}** '
         f'(expected {fmt(a.expect_miou, 2) if a.expect_miou else "—"}) → '
         f'{"✅" if res["gate_ok"] else "⛔"}', '',
         '## Cache-level rates (mean over rated classes)', '',
         '| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |',
         '|---|---|---|---|---|---|---|',
         f'| PIX, scene split | pooled precision | {fmt(agg["PIX.V_pool"])} | ε={a.eps} | '
         f'{agg["PIX.V_pool.n_classes"]} | {fmt(agg["PIX.certified_frac"], 2)} | {fmt(agg["PIX.recall_med"])} |',
         f'| PIX, random-tile split | pooled precision | {fmt(agg["PIX_random.V_pool"])} | ε={a.eps} | '
         f'{agg["PIX_random.V_pool.n_classes"]} | | |',
         f'| PIX vs scene claim | per new scene | {fmt(agg["PIX.V_scene"])} | δ+ε={a.delta + a.eps:.2f} | '
         f'{agg["PIX.V_scene.n_classes"]} | | |',
         f'| TILE | per new tile | {fmt(agg["TILE.V_tile"])} | δ+ε={a.delta + a.eps:.2f} | '
         f'{agg["TILE.V_tile.n_classes"]} | {fmt(agg["TILE.certified_frac"], 2)} | {fmt(agg["TILE.recall_med"])} |',
         f'| SCENE | per new scene | {fmt(agg["SCENE.V_scene"])} | δ+ε={a.delta + a.eps:.2f} | '
         f'{agg["SCENE.V_scene.n_classes"]} | {fmt(agg["SCENE.certified_frac"], 2)} | {fmt(agg["SCENE.recall_med"])} |',
         '', '## Per class', '',
         '| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | '
         'cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |',
         '|---|---|---|---|---|---|---|---|---|']
    for k, r in per.items():
        lv = r.get('LEVER1', {})
        L.append(f'| {k} | {fmt(r["PIX"]["V_pool"])} | {fmt(r["PIX_random"]["V_pool"])} | '
                 f'{fmt(r["PIX"]["V_scene"])} | {fmt(r["TILE"]["V_tile"])} | {fmt(r["SCENE"]["V_scene"])} | '
                 f'{fmt(r["PIX"]["certified_frac"], 2)}/{fmt(r["TILE"]["certified_frac"], 2)}/'
                 f'{fmt(r["SCENE"]["certified_frac"], 2)} | {fmt(r["PIX"]["recall_med"])}/'
                 f'{fmt(r["TILE"]["recall_med"])}/{fmt(r["SCENE"]["recall_med"])} | '
                 f'{fmt(lv.get("V_pool"))} / {fmt(lv.get("V_scene"))} / {fmt(lv.get("recall_med"))} |')
    L += ['', f'A class is *rated* in an arm when that arm certifies it in ≥ {res["min_certified_splits"]} '
          f'of {res["splits"]} splits. The scorecard across caches is `scripts/certify_score.py`.', '']
    Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(path).expanduser().write_text('\n'.join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--tau', type=float, required=True, help='published tau, for gate G2 only')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--scene-re', default=None)
    g.add_argument('--scene-block', type=int, default=0, help='scene = numeric stem // block (LoveDA)')
    g.add_argument('--scene-per-tile', action='store_true', help='every tile is its own scene (DLRSD)')
    ap.add_argument('--exclude-re', default=None)
    ap.add_argument('--expect-miou', type=float, default=None)
    ap.add_argument('--expect-scenes', type=int, default=None)
    ap.add_argument('--alpha', type=float, default=0.10)
    ap.add_argument('--delta', type=float, default=0.20)
    ap.add_argument('--eps', type=float, default=0.10)
    ap.add_argument('--splits', type=int, default=200)
    ap.add_argument('--holdout', type=float, default=0.20)
    ap.add_argument('--fit-splits', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', required=True)
    ap.add_argument('--md', required=True)
    a = ap.parse_args()

    import labels
    from tau_cv import per_tile_hists
    from tau_oracle import confusion_at, miou
    LB = labels.from_cache(a.cache)
    nc, bg = LB.n, LB.bg - 1
    print(f'  classes: {LB}')
    files = sorted(Path(a.cache).expanduser().glob('*.npz'))
    if a.exclude_re:
        rx = re.compile(a.exclude_re)
        before = len(files)
        files = [f for f in files if not rx.search(f.stem)]
        print(f'  --exclude-re dropped {before - len(files)} of {before}')
    sid, uniq = scene_ids(files, a.scene_re, a.scene_block, a.scene_per_tile)
    sizes = np.bincount(sid)
    print(f'  {len(files)} tiles, {len(uniq)} scenes (sizes {sizes.min()}-{sizes.max()})')
    # ---- G0: the scene structure is what the project recorded
    if a.expect_scenes is not None and len(uniq) != a.expect_scenes:
        raise SystemExit(f'⛔ G0: {len(uniq)} scenes, expected {a.expect_scenes}. Stop.')
    if not a.scene_per_tile and len(uniq) < 10:
        raise SystemExit(f'⛔ G0: {len(uniq)} scenes is fewer than the pre-registered minimum of 10')
    PT = per_tile_hists(files, nc, NBINS)
    # ---- G2: the cache reproduces the published-tau number
    gm = miou(confusion_at(PT.sum(0).astype(np.int64), np.full(nc, a.tau), bg, NBINS))
    ok = a.expect_miou is None or abs(gm - a.expect_miou) <= 0.10
    print(f'  G2 published-tau mIoU {gm:.2f} (expected {a.expect_miou}) -> {"ok" if ok else "FAIL"}')
    if not ok:
        raise SystemExit('⛔ G2 failed: the cache does not reproduce its recorded baseline. Stop.')
    res = run(PT, sid, bg, LB.names, a.alpha, a.delta, a.eps, a.splits, a.holdout, a.seed, a.fit_splits)
    res.update(name=a.name, cache=a.cache, gate_miou=gm, gate_ok=ok, alpha=a.alpha, delta=a.delta,
               eps=a.eps, seed=a.seed, scene_rule=dict(re=a.scene_re, block=a.scene_block,
                                                       per_tile=a.scene_per_tile, exclude=a.exclude_re))
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(res, indent=1))
    write_md(a.md, res, a)
    agg = res['aggregate']
    print(f'CERTIFY {a.name}: PIX V_pool {fmt(agg["PIX.V_pool"])} (random {fmt(agg["PIX_random.V_pool"])}) | '
          f'PIX V_scene {fmt(agg["PIX.V_scene"])} | TILE V_tile {fmt(agg["TILE.V_tile"])} | '
          f'SCENE V_scene {fmt(agg["SCENE.V_scene"])} | wrote {a.json}')


if __name__ == '__main__':
    main()
