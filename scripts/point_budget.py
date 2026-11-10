"""Point budget: can a design-based sample of labelled POINTS replace 200 densely labelled calibration tiles for the
two fitted parameter sets (per-class threshold, per-class scale)?  Pre-registration: prereg/predict_point_budget.md.

CPU only. For each dataset and each recorded SegEarth-OV3 fair-eval draw (results/fair/<ds>_SegEarth-OV3.json), the
pool is every labelled grid pixel of the draw's calibration tiles. Arms (all scored exactly on the draw's recorded
evaluation tiles):
  D<n>        dense: fair_eval.py's own fit on n tiles (n = all tiles is the record; a gate)
  U<m>        m points drawn uniformly from the pool, without replacement
  S<m>        m points stratified by the model's predicted class (equal allocation), design weights N_h / m_h
  T<n>x<p>    p points in each of n tiles (the nested subsets of Stage B), design weights N_t / p_t
  CK<M>/CH<M> the click estimator of prereg/predict_click_calibration.md with the exact K / with K = N(0); lever 1
Rung B = per-class threshold fitted on the sample; rung C = per-class scale + threshold fitted on the same sample.
The fits are fair_eval.py's rules (same grids, same start, same strict-improvement rule, same tie-break), written so
that they also take weighted samples; on unweighted input they must reproduce the recorded parameters (gate G-D).

    python scripts/point_budget.py selftest
    python scripts/point_budget.py run --dataset loveda --out ~/fable_outputs/pointbudget
    python scripts/point_budget.py score --dir ~/fable_outputs/pointbudget --md results/pointbudget/SCORECARD.md \\
        --json results/pointbudget/pointbudget.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NB = 200
SEED = 2026
DRAWS = [0, 1, 2]
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
MS = [100, 300, 1000, 3000, 10000]          # point budgets
REPS = 10                                    # repetitions per sampled arm and draw
DENSE = [5, 25, 200]                         # dense tiles (the last one must be the record's calibration set)
ALLOC = [(25, 40), (50, 20), (100, 10), (200, 5)]   # (tiles, points per tile): 1000 points each
CLICK_M = 300                                # clicks per class in the click estimator (its registered budget)
PRIMARY_M = 1000
W_MIN, W_MAX, W_STEPS, ROUNDS = 0.40, 2.50, 11, 3    # fair_eval.py's defaults, as recorded
TOL_LAND = 0.005                             # gates: recorded A/B/C land-cover mIoU
B_BOOT = 1000
CODE = dict(U=1, S=2, T=3, CK=4)
# bars (prereg section 6)
P1_SHARE, P1_NEED = 0.90, 4
P2_MARGIN, P2_NEED = -0.25, 4
P3_NEED = 4
P4_MARGIN, P4_NEED = 0.25, 3
P5_NEED = 4
P6_SHARE, P6_SETS = 0.80, ('loveda', 'uavid')
M_MAX = MS[-1]


def wgrid():
    return np.exp(np.linspace(np.log(W_MIN), np.log(W_MAX), W_STEPS))


# ============================================================================ the two fits (weighted or not)
def iou_curves(H, real):
    """H (nc, nc, NB): (gt, pred, bin) counts or weights. Returns I (NB + 1, len(real)): the IoU (in %) of each real
    class when its threshold is k / NB, NaN where undefined. Depends on that class's threshold alone."""
    H = np.asarray(H, np.float64)
    nc = H.shape[0]
    gt = H.sum((1, 2))
    z = np.zeros((nc, 1))
    P = np.concatenate([H.sum(0)[:, ::-1].cumsum(1)[:, ::-1], z], 1)                  # kept pixels predicted c
    TP = np.concatenate([H[np.arange(nc), np.arange(nc)][:, ::-1].cumsum(1)[:, ::-1], z], 1)
    den = gt[:, None] + P - TP
    with np.errstate(invalid='ignore', divide='ignore'):
        I = np.where(den > 0, 100.0 * TP / den, np.nan)
    return np.ascontiguousarray(I[real].T)


def _row_mean(M):
    """nanmean of each row; 0.0 for a row with no finite value (tau_cv.obj_miou's rule)."""
    fin = np.isfinite(M)
    cnt = fin.sum(1)
    return np.where(cnt > 0, np.where(fin, M, 0.0).sum(1) / np.maximum(cnt, 1), 0.0)


def fit_tau_fast(H, bg, rounds=ROUNDS):
    """tau_cv.fit(H, bg, NB, rounds, objective='real'), vectorised over the threshold grid. Same start (best single
    threshold, ties to the higher one), same coordinate order, same strict-improvement rule (> best + 1e-9), same
    tie-break. Takes float (weighted) histograms. Returns (taus, objective)."""
    nc = H.shape[0]
    real = [c for c in range(nc) if c != bg]
    I = iou_curves(H, real)
    g = _row_mean(I)
    best = float(g.max())
    k0 = int(np.flatnonzero(g == g.max()).max())
    ks = np.full(len(real), k0)
    cur = I[k0].copy()
    for _ in range(rounds):
        moved = False
        for j in range(len(real)):
            M = np.repeat(cur[None], NB + 1, 0)
            M[:, j] = I[:, j]
            s = _row_mean(M)
            sc = float(s.max())
            if sc > best + 1e-9:
                kt = int(np.flatnonzero(s == s.max()).max())
                best, ks[j], cur[j], moved = sc, kt, I[kt, j], True
        if not moved:
            break
    taus = np.full(nc, k0 / NB)
    taus[real] = ks / NB
    return taus, best


def whist(S, G0, w, nc, wt=None, chunk=2_000_000):
    """argmax_reorder.hist_at with 0-indexed labels and optional per-pixel weights: the argmax uses the scaled
    scores, the bin uses the raw score of the winner."""
    H = np.zeros(nc * nc * NB, np.float64 if wt is not None else np.int64)
    n = len(S)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        blk = S[s:e]
        pred = np.argmax(blk * w, axis=1)
        conf = blk[np.arange(e - s), pred]
        b = np.clip((conf * NB).astype(np.int32), 0, NB - 1)
        H += np.bincount(G0[s:e].astype(np.int64) * nc * NB + pred * NB + b,
                         weights=None if wt is None else wt[s:e], minlength=nc * nc * NB)
    return H.reshape(nc, nc, NB)


def fit_scale_w(S, G0, bg, nc, wt=None, grid=None, rounds=ROUNDS, tau_rounds=ROUNDS):
    """argmax_reorder.fit_scale (objective 'real') with optional weights: coordinate ascent on w, thresholds
    refitted inside every evaluation, geometric mean renormalised to 1 after each pass."""
    grid = wgrid() if grid is None else grid

    def score(w):
        taus, best = fit_tau_fast(whist(S, G0, w, nc, wt), bg, tau_rounds)
        return best, taus

    w = np.ones(nc)
    best, taus = score(w)
    for _ in range(rounds):
        moved = False
        for c in range(nc):
            cur = w[c]
            for cand in grid:
                if cand == cur:
                    continue
                trial = w.copy()
                trial[c] = cand
                sc, tt = score(trial)
                if sc > best + 1e-9:
                    best, w, taus, moved = sc, trial, tt, True
        w = w / float(np.exp(np.mean(np.log(w))))
        best, taus = score(w)
        if not moved:
            break
    return w, taus


def fit_both(S, G0, bg, nc, wt=None):
    """Rung B and rung C from one sample: (tau_b, w, tau_c)."""
    tb, _ = fit_tau_fast(whist(S, G0, np.ones(nc), nc, wt), bg)
    w, _ = fit_scale_w(S, G0, bg, nc, wt)
    tc, _ = fit_tau_fast(whist(S, G0, w, nc, wt), bg)
    return tb, w, tc


# ============================================================================ sampling designs
def sample_uniform(N, m, rng):
    return np.sort(rng.choice(N, min(m, N), replace=False)), None


def sample_strat(strata_idx, m, rng):
    """strata_idx: list of index arrays (one per stratum). Equal allocation (water-filling, never more than a stratum
    holds), uniform without replacement inside each stratum, weight N_h / m_h."""
    from click_calibration import allocate_equal
    Nh = np.array([len(x) for x in strata_idx], np.int64)
    mh = allocate_equal(Nh, m)
    idx, wt = [], []
    for h, ix in enumerate(strata_idx):
        if mh[h] == 0:
            continue
        idx.append(rng.choice(ix, int(mh[h]), replace=False))
        wt.append(np.full(int(mh[h]), Nh[h] / mh[h]))
    idx, wt = np.concatenate(idx), np.concatenate(wt)
    o = np.argsort(idx, kind='stable')
    return idx[o], wt[o]


def sample_tiles(bounds, p, rng):
    """bounds: list of (start, end) pool ranges, one per chosen tile. p points uniformly without replacement in each
    tile (all of them if it holds fewer), weight N_t / p_t."""
    idx, wt = [], []
    for a, b in bounds:
        n = b - a
        if n == 0:
            continue
        k = min(p, n)
        idx.append(a + rng.choice(n, k, replace=False))
        wt.append(np.full(k, n / k))
    idx, wt = np.concatenate(idx), np.concatenate(wt)
    o = np.argsort(idx, kind='stable')
    return idx[o], wt[o]


def fit_clicks_K(Hpool, bg, M, rng, exact):
    """prereg/predict_click_calibration.md's estimator (M clicks per class over 20 score strata, isotonic curve,
    threshold from the rebuilt IoU), with the class's true pixel count K (exact) or K = N(0)."""
    from click_calibration import sample_clicks, curve_from_clicks, law_tau, strata_edges
    edges = strata_edges(NB)
    nc = Hpool.shape[0]
    taus, used = np.zeros(nc), 0
    for c in range(nc):
        if c == bg:
            continue
        col = Hpool[:, c, :].astype(np.int64)
        n_b = col.sum(0).astype(float)
        if n_b.sum() == 0:
            continue
        m, k, N_s = sample_clicks(col, c, M, 'strat', rng, edges)
        used += int(m.sum())
        q_b = curve_from_clicks(m, k, N_s, edges, NB)
        K = float(Hpool[c].sum()) if exact else float(n_b.sum())
        taus[c] = law_tau(n_b, q_b, K, NB)
    return taus, used


# ============================================================================ exact scoring of one evaluation tile
_G = {}


def edges_of(taus):
    return np.clip(np.rint(np.asarray(taus, float) * NB).astype(int), 0, NB)


def score_flat(flat, g0, nc, bg, EB, W, EC, kchunk=8):
    """flat (P, nc) float32 scores, g0 (P,) 0-indexed labels. Returns confusions CB (len(EB), nc, ncp) at w = 1 and
    CC (len(W), nc, ncp) under each scale, by the segmentor's rule (fair_eval.decide)."""
    ncp = max(nc, bg + 1)
    P = len(g0)
    ar = np.arange(P)
    base = g0.astype(np.int64) * ncp

    def conf(pred, b, e):
        dec = np.where((pred != bg) & (b >= e[pred]), pred, bg)
        return np.bincount(base + dec, minlength=nc * ncp).reshape(nc, ncp)

    p1 = flat.argmax(1)
    b1 = np.clip((flat[ar, p1] * NB).astype(np.int32), 0, NB - 1)
    CB = np.stack([conf(p1, b1, e) for e in EB]).astype(np.int32)
    CC = np.zeros((len(W), nc, ncp), np.int32)
    for s in range(0, len(W), kchunk):
        Wc = W[s:s + kchunk]
        pw = (flat[None] * Wc[:, None, :]).argmax(2)
        for i in range(len(Wc)):
            bw = np.clip((flat[ar, pw[i]] * NB).astype(np.int32), 0, NB - 1)
            CC[s + i] = conf(pw[i], bw, EC[s + i])
    return CB, CC


def _eval_tile(job):
    from fair_eval import load_tile
    s, path, k = job
    nc, bg, EB, W, EC = _G['nc'], _G['bg'], _G['EB'], _G['W'], _G['EC']
    L, gt = load_tile(path, k)
    m = gt > 0
    ncp = max(nc, bg + 1)
    if not m.any():
        return s, np.zeros((len(EB), nc, ncp), np.int32), np.zeros((len(W), nc, ncp), np.int32)
    CB, CC = score_flat(L[:, m].T, gt[m].astype(np.int64) - 1, nc, bg, EB, W, EC)
    n = int(m.sum())
    if not (np.all(CB.sum((1, 2)) == n) and np.all(CC.sum((1, 2)) == n)):
        raise SystemExit('⛔ G-ev: %s: an arm does not count every labelled pixel' % s)
    return s, CB, CC


def iou_batch(C):
    """C (..., nc, ncp) -> per-class IoU (..., nc), NaN where undefined (tau_oracle.per_class_iou)."""
    C = np.asarray(C, np.float64)
    nc = C.shape[-2]
    tp = C[..., np.arange(nc), np.arange(nc)]
    den = C.sum(-1) + C.sum(-2)[..., :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def land_full(C, real):
    v = iou_batch(C)
    with np.errstate(invalid='ignore'):
        return np.nanmean(v[..., real], -1), np.nanmean(v, -1)


# ============================================================================ run one dataset
def dense_sizes(ncal):
    out = [n for n in DENSE if n < ncal] + [ncal]
    return out


def run_dataset(ds, fair_dir, alt_root, out, workers, log=print):
    import multiprocessing as mp
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile, cache_stride
    t0 = time.time()
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    Ss = [pc.selection(ds, fair_dir, alt_root, draw=d) for d in DRAWS]           # V0: recorded digests
    S0 = Ss[0]
    rec, nc, bg, real = S0['rec'], S0['nc'], S0['bg'], S0['real']
    ncp = max(nc, bg + 1)
    kc = S0['k'] if not S0['sep'] else int(rec['grid_stride']) // cache_stride(S0['cal_cache'])
    log('%s: %d classes, catch-all/sink index %d, tau %.3f, grid stride %d' % (ds, nc, bg, S0['tau'], S0['grid']))
    sub = sb.subsamples(S0, rec)                                                    # the record's lever-2 subsample
    need = sorted(set().union(*[set(S['cal']) for S in Ss]))
    cal = {}
    for i, s in enumerate(need):
        L, gt = load_tile(S0['files_cal'][s], kc)
        m = gt > 0
        cal[s] = (L[:, m].T.astype(np.float16), (gt[m].astype(np.int16) - 1), pc.hist_of(L, gt).astype(np.int64))
    log('  %d calibration tiles loaded (%.0f s)' % (len(need), time.time() - t0))
    meta = dict(dataset=ds, nc=nc, bg=bg, real=real, classes=rec['classes'], tau=S0['tau'], draws=[],
                ms=MS, reps=REPS, alloc=ALLOC, click_m=CLICK_M, workers=workers)
    for S in Ss:
        d, s0 = S['draw'], S['s0']
        td = time.time()
        cals = sorted(S['cal'])
        ncal = len(cals)
        B, C = {}, {}                              # arm -> tau ; arm -> (w, tau)
        used = {}
        # ---- dense arms: fair_eval.py's rule on the nested subsets of Stage B
        for n in dense_sizes(ncal):
            cn = sb.cal_subset(S, n)
            tb, _ = fit_tau_fast(sum(cal[s][2] for s in cn), bg)
            Sx = np.concatenate([sub[s][0] for s in cn if s in sub])
            Gx = np.concatenate([sub[s][1] for s in cn if s in sub]).astype(np.int64) - 1
            w, _ = fit_scale_w(Sx, Gx, bg, nc)
            tc, _ = fit_tau_fast(whist(Sx, Gx, w, nc), bg)
            B['D%d' % n], C['D%d' % n] = tb, (w, tc)
            used['D%d' % n] = int(sum(len(cal[s][1]) for s in cn))
            log('  draw %d D%d fitted (%.0f s)' % (d, n, time.time() - td))
        full = 'D%d' % ncal
        gD = dict(tau_b=bool(np.allclose(B[full], s0['tau_b'])), w=bool(np.allclose(C[full][0], s0['w'])),
                  tau_c=bool(np.allclose(C[full][1], s0['tau_c'])))
        if not all(gD.values()):
            raise SystemExit('⛔ G-D: %s draw %d: the dense fit does not reproduce the recorded parameters (%s)'
                             % (ds, d, gD))
        # ---- the pool of this draw
        Sp = np.concatenate([cal[s][0] for s in cals])
        Gp = np.concatenate([cal[s][1] for s in cals]).astype(np.int64)
        ends = np.cumsum([len(cal[s][1]) for s in cals])
        bounds = dict(zip(cals, zip(np.concatenate([[0], ends[:-1]]).tolist(), ends.tolist())))
        N = len(Gp)
        p1 = np.concatenate([Sp[a:a + 2_000_000].astype(np.float32).argmax(1) for a in range(0, N, 2_000_000)])
        strata = [np.flatnonzero(p1 == h) for h in range(nc)]
        Hpool = sum(cal[s][2] for s in cals)
        if int(Hpool.sum()) != N:
            raise SystemExit('⛔ pool and histograms disagree on the number of labelled pixels')

        def fit_points(name, idx, wt):
            if wt is not None and abs(float(wt.sum()) - fit_points.total) > 1e-6 * fit_points.total:
                raise SystemExit('⛔ G-w: %s: design weights sum to %.1f, the pool holds %d'
                                 % (name, wt.sum(), fit_points.total))
            tb, w, tc = fit_both(Sp[idx].astype(np.float32), Gp[idx], bg, nc, wt)
            B[name], C[name] = tb, (w, tc)
            used[name] = int(len(idx))

        fit_points.total = N
        for m in MS:
            for r in range(REPS):
                fit_points('U%d_r%d' % (m, r), *sample_uniform(N, m, np.random.default_rng([SEED, d, CODE['U'], m, r])))
                fit_points('S%d_r%d' % (m, r), *sample_strat(strata, m, np.random.default_rng([SEED, d, CODE['S'], m, r])))
        for n, p in ALLOC:
            if n > ncal:
                continue
            cn = sb.cal_subset(S, n)
            fit_points.total = int(sum(bounds[s][1] - bounds[s][0] for s in cn))
            for r in range(REPS):
                fit_points('T%dx%d_r%d' % (n, p, r),
                           *sample_tiles([bounds[s] for s in cn], p, np.random.default_rng([SEED, d, CODE['T'], n, p, r])))
        for r in range(REPS):                      # the same clicks for both; only K differs
            B['CK%d_r%d' % (CLICK_M, r)], u = fit_clicks_K(Hpool, bg, CLICK_M, np.random.default_rng(
                [SEED, d, CODE['CK'], CLICK_M, r]), True)
            B['CH%d_r%d' % (CLICK_M, r)], _ = fit_clicks_K(Hpool, bg, CLICK_M, np.random.default_rng(
                [SEED, d, CODE['CK'], CLICK_M, r]), False)
            used['CK%d_r%d' % (CLICK_M, r)] = used['CH%d_r%d' % (CLICK_M, r)] = u
        log('  draw %d: %d rung-B and %d rung-C fits on a pool of %d labelled pixels (%.0f s)'
            % (d, len(B), len(C), N, time.time() - td))
        del Sp, Gp, p1, strata
        # ---- exact scoring on the recorded evaluation tiles
        armsB, armsC = ['A'] + sorted(B), sorted(C)
        EB = np.stack([edges_of(np.full(nc, S['tau']))] + [edges_of(B[a]) for a in armsB[1:]])
        W = np.stack([C[a][0] for a in armsC])
        EC = np.stack([edges_of(C[a][1]) for a in armsC])
        _G.update(nc=nc, bg=bg, EB=EB, W=W, EC=EC)
        ev = sorted(S['ev'])
        jobs = [(s, S['files_ev'][s], S['k']) for s in ev]
        CB = np.zeros((len(ev), len(armsB), nc, ncp), np.int32)
        CC = np.zeros((len(ev), len(armsC), nc, ncp), np.int32)
        pos = {s: i for i, s in enumerate(ev)}
        te = time.time()
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                for s, cb, cc in pool.imap_unordered(_eval_tile, jobs, chunksize=4):
                    CB[pos[s]], CC[pos[s]] = cb, cc
        else:
            for j in jobs:
                s, cb, cc = _eval_tile(j)
                CB[pos[s]], CC[pos[s]] = cb, cc
        lA = float(land_full(CB[:, 0].sum(0), real)[0])
        lB = float(land_full(CB[:, armsB.index(full)].sum(0), real)[0])
        lC = float(land_full(CC[:, armsC.index(full)].sum(0), real)[0])
        gates = dict(D=gD, A=[lA, s0['A_land']], B=[lB, s0['B_land']], C=[lC, s0['C_land']])
        log('  draw %d gates: A %.3f vs %.3f | B %.3f vs %.3f | C %.3f vs %.3f  (scored %d tiles in %.0f s)'
            % (d, lA, s0['A_land'], lB, s0['B_land'], lC, s0['C_land'], len(ev), time.time() - te))
        for k_ in 'ABC':
            if abs(gates[k_][0] - gates[k_][1]) > TOL_LAND:
                raise SystemExit('⛔ G-%s: %s draw %d: rung %s land-cover %.3f, the record says %.3f'
                                 % (k_, ds, d, k_, gates[k_][0], gates[k_][1]))
        np.savez_compressed(out / ('pb_%s_d%d.npz' % (ds, d)), ev=np.array(ev), armsB=np.array(armsB),
                            armsC=np.array(armsC), CB=CB, CC=CC)
        meta['draws'].append(dict(draw=d, seed=s0['seed'], pool=N, n_cal=ncal, n_ev=len(ev), full=full, gates=gates,
                                  used=used, seconds=time.time() - td,
                                  params={a: dict(tau_b=B[a].tolist(), **({'w': C[a][0].tolist(),
                                                                          'tau_c': C[a][1].tolist()} if a in C else {}))
                                          for a in B}))
        log('  draw %d done (%.0f s)' % (d, time.time() - td))
    meta['seconds'] = time.time() - t0
    (out / ('pb_%s.json' % ds)).write_text(json.dumps(meta))
    log('RUN %s DONE (%.0f s)' % (ds, time.time() - t0))


def cmd_run(a):
    run_dataset(a.dataset, a.fair_dir, a.alt_root, a.out, a.workers)


# ============================================================================ score
def base_of(arm):
    return arm.rsplit('_r', 1)[0]


def load_units(d):
    d = Path(d).expanduser()
    res = {}
    for f in sorted(d.glob('pb_*.json')):
        meta = json.loads(f.read_text())
        ds = meta['dataset']
        draws = []
        for dm in meta['draws']:
            z = np.load(d / ('pb_%s_d%d.npz' % (ds, dm['draw'])))
            draws.append(dict(meta=dm, ev=[str(x) for x in z['ev']], armsB=[str(x) for x in z['armsB']],
                              armsC=[str(x) for x in z['armsC']], CB=z['CB'], CC=z['CC']))
        res[ds] = dict(meta=meta, draws=draws)
    return res


def table_of(unit):
    """{rung: {base arm: (draws, reps) land-cover}}, the same for full mIoU, and A per draw."""
    real = unit['meta']['real']
    land, full = {'B': {}, 'C': {}}, {'B': {}, 'C': {}}
    A, Af = [], []
    for dr in unit['draws']:
        for rung, arms, Cm in (('B', dr['armsB'], dr['CB']), ('C', dr['armsC'], dr['CC'])):
            l, f = land_full(Cm.sum(0, dtype=np.int64), real)
            per = {}
            for i, a in enumerate(arms):
                if a == 'A':
                    A.append(float(l[i]))
                    Af.append(float(f[i]))
                    continue
                per.setdefault(base_of(a), []).append((float(l[i]), float(f[i])))
            for b, v in per.items():
                land[rung].setdefault(b, []).append([x[0] for x in v])
                full[rung].setdefault(b, []).append([x[1] for x in v])
    cv = lambda t: {r: {b: np.array(v) for b, v in t[r].items()} for r in t}      # noqa: E731
    return cv(land), cv(full), np.array(A), np.array(Af)


def gain(land, A, rung, arm):
    """Mean over repetitions, then over draws, of land-cover(arm) - land-cover(A)."""
    return float((land[rung][arm].mean(1) - A).mean())


def scene_keys_of(ds, tiles):
    import prompt_stageb as sb
    return sb.scene_keys(ds, tiles) if ds in sb.SCENE else list(tiles)


def boot_weights(keys, draw, B=B_BOOT):
    uniq = sorted(set(keys))
    g = np.array([uniq.index(k) for k in keys])
    rs = np.random.default_rng([SEED, draw, 4242])
    W = np.ones((B, len(keys)))
    for b in range(1, B):
        W[b] = np.bincount(rs.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[g]
    return W


def diff_ci(ds, unit, rung, arm_a, arm_b):
    """land-cover(arm_a) - land-cover(arm_b), each the mean over its repetitions; point and 95% scene bootstrap
    (resamples paired across arms, averaged across draws)."""
    real = unit['meta']['real']
    acc = []
    for dr in unit['draws']:
        arms, Cm = (dr['armsB'], dr['CB']) if rung == 'B' else (dr['armsC'], dr['CC'])
        W = boot_weights(scene_keys_of(ds, dr['ev']), dr['meta']['draw'])
        T = Cm.shape[0]

        def boot(base):
            ix = [i for i, a in enumerate(arms) if (a == 'A' if base == 'A' else base_of(a) == base)]
            v = [land_full((W @ Cm[:, i].reshape(T, -1).astype(np.float64)).reshape((len(W),) + Cm.shape[2:]),
                           real)[0] for i in ix]
            return np.mean(v, 0)
        acc.append(boot(arm_a) - boot(arm_b))
    v = np.mean(acc, 0)
    return float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))


def need_of(k, n):
    return k if n >= 5 else max(1, math.ceil(k * n / 5))


def predictions(res):
    """The prediction list of prereg/predict_point_budget.md section 6. Every verdict is generated here."""
    dss = [d for d in DATASETS if d in res] + [d for d in res if d not in DATASETS]
    n = len(dss)
    T = {ds: table_of(res[ds]) for ds in dss}
    fullarm = {ds: res[ds]['draws'][0]['meta']['full'] for ds in dss}
    Sx, Ux = 'S%d' % PRIMARY_M, 'U%d' % PRIMARY_M
    small = {ds: 'D%d' % max([x for x in DENSE if x < res[ds]['draws'][0]['meta']['n_cal']][-1:] or [0]) for ds in dss}
    al = {ds: [a for a in sorted(T[ds][0]['C']) if a.startswith('T')] for ds in dss}

    def tkey(a):
        return int(a[1:].split('x')[0])
    out, info = [], {}
    # P1
    sh = {ds: gain(T[ds][0], T[ds][2], 'C', Sx) / gain(T[ds][0], T[ds][2], 'C', fullarm[ds]) for ds in dss}
    ok1 = sum(v >= P1_SHARE for v in sh.values()) >= need_of(P1_NEED, n)
    out.append(('P1', '⭐', 'kill line: %d stratified points reach ≥ %.0f%% of the dense gain of all calibration tiles '
                '(rung C − A, land-cover) on ≥ %d of 5' % (PRIMARY_M, 100 * P1_SHARE, P1_NEED),
                ', '.join('%s %.0f%%' % (ds, 100 * sh[ds]) for ds in dss), ok1))
    # P1b
    m90 = {}
    for ds in dss:
        gd = gain(T[ds][0], T[ds][2], 'C', fullarm[ds])
        ok = [m for m in MS if 'S%d' % m in T[ds][0]['C'] and gain(T[ds][0], T[ds][2], 'C', 'S%d' % m) / gd >= P1_SHARE]
        m90[ds] = min(ok) if ok else None
    ok1b = sum(v is not None for v in m90.values()) >= need_of(P1_NEED, n)
    out.append(('P1b', '', 'second tier: some budget ≤ %d stratified points reaches that level on ≥ %d of 5'
                % (M_MAX, P1_NEED), ', '.join('%s %s' % (ds, m90[ds] if m90[ds] else '> %d' % M_MAX) for ds in dss),
                ok1b))
    # P2
    ci2 = {ds: diff_ci(ds, res[ds], 'C', Sx, small[ds]) for ds in dss}
    ok2 = sum(v[0] >= P2_MARGIN for v in ci2.values()) >= need_of(P2_NEED, n)
    out.append(('P2', '', '%d points are not worse than 25 dense tiles: rung C, S − D25 ≥ %.2f on ≥ %d of 5'
                % (PRIMARY_M, P2_MARGIN, P2_NEED),
                ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((ds,) + ci2[ds]) for ds in dss), ok2))
    # P3
    ci3 = {ds: diff_ci(ds, res[ds], 'C', Sx, Ux) for ds in dss}
    ok3 = sum(v[0] > 0 for v in ci3.values()) >= need_of(P3_NEED, n)
    out.append(('P3', '', 'control: stratifying by the predicted class beats uniform points at %d (rung C, S − U > 0) '
                'on ≥ %d of 5' % (PRIMARY_M, P3_NEED),
                ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((ds,) + ci3[ds]) for ds in dss), ok3))
    # P4
    ci4 = {}
    for ds in dss:
        if len(al[ds]) >= 2:
            hi, lo = max(al[ds], key=tkey), min(al[ds], key=tkey)
            ci4[ds] = (hi, lo) + diff_ci(ds, res[ds], 'C', hi, lo)
    ok4 = sum(v[2] >= P4_MARGIN for v in ci4.values()) >= need_of(P4_NEED, n)
    out.append(('P4', '', 'allocation: at 1000 points, many tiles with few points beat few tiles with many '
                '(rung C, T200x5 − T25x40 ≥ %+.2f) on ≥ %d of 5' % (P4_MARGIN, P4_NEED),
                ', '.join('%s %+.2f [%+.2f, %+.2f]' % (ds, v[2], v[3], v[4]) for ds, v in ci4.items()), ok4))
    # P5
    worst = {ds: float((T[ds][0]['C'][Sx] - T[ds][2][:, None]).min()) for ds in dss}
    ok5 = sum(v >= 0 for v in worst.values()) >= need_of(P5_NEED, n)
    out.append(('P5', '', 'safety: no repetition of the %d-point fit falls below the published setting '
                '(worst rung C − A ≥ 0) on ≥ %d of 5' % (PRIMARY_M, P5_NEED),
                ', '.join('%s %+.2f' % (ds, worst[ds]) for ds in dss), ok5))
    # P6
    ck, ch = 'CK%d' % CLICK_M, 'CH%d' % CLICK_M
    r6 = {ds: (gain(T[ds][0], T[ds][2], 'B', ck) / gain(T[ds][0], T[ds][2], 'B', fullarm[ds]),
               gain(T[ds][0], T[ds][2], 'B', ch) / gain(T[ds][0], T[ds][2], 'B', fullarm[ds])) for ds in dss}
    sets6 = [ds for ds in P6_SETS if ds in r6] or dss[:1]
    ok6 = all(r6[ds][0] >= P6_SHARE and r6[ds][0] > r6[ds][1] for ds in sets6)
    out.append(('P6', '', 'the ceiling named in CLICK_CALIBRATION_RESULTS.md (lever 1): %d clicks per class with the '
                'exact K reach ≥ %.0f%% of the dense threshold gain on LoveDA and UAVid, and more than with K = N(0)'
                % (CLICK_M, 100 * P6_SHARE),
                ', '.join('%s %.0f%% (K = N(0): %.0f%%)' % (ds, 100 * r6[ds][0], 100 * r6[ds][1]) for ds in dss), ok6))
    info.update(share=sh, m90=m90, ci2=ci2, ci3=ci3, ci4={k: v[2:] for k, v in ci4.items()}, worst=worst,
                click={k: list(v) for k, v in r6.items()}, small=small, fullarm=fullarm,
                d200_minus_s={ds: diff_ci(ds, res[ds], 'C', fullarm[ds], Sx) for ds in dss})
    return out, info, T, dss


def branch(ok, n):
    L = []
    if n < 5:
        L.append('⚠️ INCOMPLETE: %d of 5 datasets present; no branch is taken.' % n)
    if ok['P1']:
        L.append('P1 ✅: about %d labelled points fit both parameter sets as well as the dense calibration tiles. '
                 'Next, under its own pre-registration (GPU, after Stage C): learned prompts and a student trained '
                 'from the same points (step B1). The audit paper may state its prices in points as well as tiles.'
                 % PRIMARY_M)
    elif ok['P1b']:
        L.append('P1 ⛔, P1b ✅: direction B is CLOSED as a method (no B1). The measured curve goes into the audit '
                 'paper as one paragraph on the label unit, with no method claim.')
    else:
        L.append('P1 ⛔, P1b ⛔: CLOSED. Up to %d points do not replace the dense tiles; the label unit of the paper '
                 'stays the tile. Reported as a measured negative.' % M_MAX)
    if not ok['P3']:
        L.append('P3 ⛔: no claim about stratification; uniform points are reported beside the stratified ones.')
    if not ok['P4']:
        L.append('P4 ⛔: no claim that spreading a fixed number of points over more tiles matters in this pool.')
    if not ok['P5']:
        L.append('P5 ⛔: a %d-point fit can fall below the published setting; it is reported with its worst case.'
                 % PRIMARY_M)
    L.append('P6 %s: %s' % ('✅' if ok['P6'] else '⛔',
                            'the earlier click estimator was limited by K = N(0), as CLICK_CALIBRATION_RESULTS.md read it.'
                            if ok['P6'] else
                            'the earlier click failure is not explained by K alone; lever 1 from 300 clicks per class is '
                            'not claimed.'))
    return L


def cmd_score(a):
    res = load_units(a.dir)
    if not res:
        raise SystemExit('no pb_*.json under %s' % a.dir)
    P, info, T, dss = predictions(res)
    ok = {p[0]: bool(p[4]) for p in P}
    L = ['# Point budget: scorecard (prereg/predict_point_budget.md)', '',
         'Generated by `scripts/point_budget.py score` from the prediction list. SegEarth-OV3, the three recorded '
         'fair-eval draws per dataset, every arm scored exactly on the draw\'s recorded evaluation tiles. Gains are '
         'land-cover (real-class) mIoU over the published setting A, mean of %d repetitions and three draws, unless '
         'marked full. Rung B: per-class threshold. Rung C: per-class scale + threshold. Datasets present: %s.'
         % (REPS, ', '.join(dss)), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    for pid, star, text, meas, good in P:
        L.append('| %s | %s | %s | %s | %s |' % (pid, star, text, meas, '✅' if good else '⛔'))
    L += ['', '**Branches:**', ''] + ['- ' + x for x in branch(ok, len(dss))]
    L += ['', '## Gates', '', '| dataset | draw | pool (labelled px) | dense fit = record (τ_b, w, τ_c) | A ours / record | '
          'B ours / record | C ours / record |', '|---|---|---|---|---|---|---|']
    for ds in dss:
        for dr in res[ds]['draws']:
            g = dr['meta']['gates']
            L.append('| %s | %d | %d | %s | %.2f / %.2f | %.2f / %.2f | %.2f / %.2f |' % (
                ds, dr['meta']['draw'], dr['meta']['pool'], '✅' if all(g['D'].values()) else '⛔',
                g['A'][0], g['A'][1], g['B'][0], g['B'][1], g['C'][0], g['C'][1]))
    js = dict(predictions=[dict(id=p[0], text=p[2], measured=p[3], ok=bool(p[4])) for p in P], info=info, per={})
    for ds in dss:
        land, full, A, Af = T[ds]
        u = res[ds]['draws'][0]['meta']['used']
        fa = info['fullarm'][ds]
        gd = gain(land, A, 'C', fa)
        L += ['', '## %s' % ds, '', 'A: land-cover %.2f, full %.2f (mean of draws). Dense gain of all calibration tiles: '
              'rung B %+.2f, rung C %+.2f.' % (A.mean(), Af.mean(), gain(land, A, 'B', fa), gd), '',
              '| arm | labelled pixels or points | rung B − A | rung C − A (sd over fits; worst fit) | share of the '
              'dense rung-C gain | full mIoU: rung C − A |', '|---|---|---|---|---|---|']
        order = sorted([b for b in land['C'] if b.startswith('D')], key=lambda x: int(x[1:])) \
            + ['U%d' % m for m in MS if 'U%d' % m in land['C']] + ['S%d' % m for m in MS if 'S%d' % m in land['C']] \
            + sorted([b for b in land['C'] if b.startswith('T')], key=lambda x: int(x[1:].split('x')[0]))
        per = {}
        for b in order:
            gC = land['C'][b] - A[:, None]
            row = dict(points=u.get(b, u.get(b + '_r0')), B=gain(land, A, 'B', b), C=float(gC.mean(1).mean()),
                       C_sd=float(gC.std()), C_min=float(gC.min()), share=float(gC.mean(1).mean() / gd),
                       C_full=float((full['C'][b].mean(1) - Af).mean()))
            per[b] = row
            L.append('| %s | %d | %+.2f | %+.2f (%.2f; %+.2f) | %.0f%% | %+.2f |' % (
                b, row['points'], row['B'], row['C'], row['C_sd'], row['C_min'], 100 * row['share'], row['C_full']))
        for b in ('CK%d' % CLICK_M, 'CH%d' % CLICK_M):
            if b in land['B']:
                per[b] = dict(points=u.get(b + '_r0'), B=gain(land, A, 'B', b))
                L.append('| %s (%s) | %d | %+.2f | — | — | — |' % (b, 'exact K' if b.startswith('CK') else 'K = N(0)',
                                                                per[b]['points'], per[b]['B']))
        c = info['d200_minus_s'][ds]
        L += ['', 'Dense fit − %d stratified points, rung C: %+.2f [%+.2f, %+.2f] (95%% scene bootstrap).'
              % ((PRIMARY_M,) + tuple(c))]
        # per-class, rung C: S(primary) and the dense fit against A
        real, names = res[ds]['meta']['real'], res[ds]['meta']['classes']
        acc = {k: [] for k in ('A', 'D', 'S')}
        for dr in res[ds]['draws']:
            vB = iou_batch(dr['CB'].sum(0, dtype=np.int64))
            vC = iou_batch(dr['CC'].sum(0, dtype=np.int64))
            acc['A'].append(vB[dr['armsB'].index('A')])
            acc['D'].append(vC[dr['armsC'].index(fa)])
            acc['S'].append(np.mean([vC[i] for i, x in enumerate(dr['armsC']) if base_of(x) == 'S%d' % PRIMARY_M], 0))
        with np.errstate(invalid='ignore'):
            m_ = {k: np.nanmean(v, 0) for k, v in acc.items()}
        L += ['', '| class | A | dense, rung C | %d points, rung C | points − dense |' % PRIMARY_M, '|---|---|---|---|---|']
        for i, nm in enumerate(names[:len(m_['A'])]):
            L.append('| %s%s | %.2f | %.2f | %.2f | %+.2f |' % (nm, '' if i in real else '*', m_['A'][i], m_['D'][i],
                                                                m_['S'][i], m_['S'][i] - m_['D'][i]))
        L.append('')
        L.append('(* = catch-all, not in the land-cover mean.)  CPU time: %.0f s.' % res[ds]['meta']['seconds'])
        js['per'][ds] = dict(A_land=float(A.mean()), A_full=float(Af.mean()), arms=per,
                             gates=[dr['meta']['gates'] for dr in res[ds]['draws']],
                             pool=[dr['meta']['pool'] for dr in res[ds]['draws']], seconds=res[ds]['meta']['seconds'])
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(txt)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(js, indent=1, default=lambda o: None if o is None else float(o)))
    return P, info


# ============================================================================ self-test (synthetic, CPU)
def selftest(a):
    import subprocess
    import tempfile
    import shutil
    from tau_cv import fit as fit_ref
    from tau_oracle import confusion_at, per_class_iou
    from argmax_reorder import fit_scale as fit_scale_ref, hist_at
    okall = [True]

    def check(c, msg):
        print('  %s %s' % ('✅' if c else '⛔', msg))
        okall[0] = okall[0] and bool(c)

    rng = np.random.default_rng(0)
    # 1. the vectorised threshold fit is tau_cv.fit, on dense, sparse and absent-class histograms, catch-all or sink
    same, objs, cases = True, True, 0
    for trial in range(240):
        nc = int(rng.integers(3, 8))
        bg = [0, nc - 1, nc][trial % 3]
        lam = [200.0, 3.0, 0.15, 0.02][trial % 4]
        H = rng.poisson(lam, (nc, nc, NB)).astype(np.int64)
        H[np.arange(nc), np.arange(nc)] += rng.poisson(lam * 3 * np.linspace(0.2, 2, NB), (nc, NB))
        if trial % 5 == 0:
            H[int(rng.integers(0, nc))] = 0                          # a class with no labelled pixel
        t_ref = fit_ref(H, bg, NB, rounds=3, objective='real')
        t_new, best = fit_tau_fast(H, bg, 3)
        v = per_class_iou(confusion_at(H, t_new, bg, NB))
        v = np.array([v[c] for c in range(nc) if c != bg])
        o = float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
        same &= bool(np.array_equal(t_ref, t_new))
        objs &= abs(o - best) < 1e-9
        cases += 1
    check(same and objs, 'threshold fit: identical to tau_cv.fit on %d random histograms (dense, sparse, absent '
          'classes; catch-all first, last, and a sink), and its objective is the confusion\'s' % cases)
    # 2. weighted histogram and the scale fit
    nc, n = 5, 6000
    S = (rng.uniform(0, 1, (n, nc)) ** 2).astype(np.float16).astype(np.float32)
    S *= np.array([1.0, 0.5, 1.0, 1.7, 0.8], np.float32)
    S = S.clip(0, 1)
    pred = (S / np.array([1.0, 0.5, 1.0, 1.7, 0.8])).argmax(1)
    G0 = np.where(rng.uniform(0, 1, n) < 0.75, pred, rng.integers(0, nc, n)).astype(np.int64)
    w = np.array([1.0, 1.8, 0.7, 0.6, 1.2])
    check(np.array_equal(whist(S, G0, w, nc), hist_at(S, G0 + 1, w, nc, NB))
          and np.allclose(whist(S, G0, w, nc, np.ones(n)), whist(S, G0, w, nc)),
          'weighted histogram: equals argmax_reorder.hist_at; unit weights change nothing')
    rep = np.concatenate([np.arange(n), np.arange(0, n, 3)])
    wt = np.ones(n)
    wt[::3] = 2.0
    check(np.allclose(whist(S, G0, w, nc, wt), whist(S[rep], G0[rep], w, nc)),
          'weighted histogram: a weight of 2 equals a duplicated point')
    okf = True
    for bg in (0, nc):
        w_ref, _ = fit_scale_ref(S, G0 + 1, bg, nc, NB, wgrid(), 'real', ROUNDS, ROUNDS, verbose=False)
        w_new, t_new = fit_scale_w(S, G0, bg, nc)
        t_ref = fit_ref(hist_at(S, G0 + 1, w_ref, nc, NB), bg, NB, rounds=ROUNDS, objective='real')
        okf &= bool(np.allclose(w_ref, w_new) and np.allclose(t_ref, t_new) and np.any(np.abs(w_new - 1) > 0.05))
        w_wt, t_wt = fit_scale_w(S, G0, bg, nc, np.full(n, 3.0))
        okf &= bool(np.allclose(w_wt, w_new) and np.allclose(t_wt, t_new))
    check(okf, 'scale fit: identical to argmax_reorder.fit_scale (catch-all and sink), finds w != 1, and a constant '
          'weight changes nothing')
    # 3. sampling designs
    N = 5000
    p1 = rng.choice(4, N, p=[0.6, 0.3, 0.09, 0.01])
    strata = [np.flatnonzero(p1 == h) for h in range(4)]
    ix, wt = sample_strat(strata, 400, np.random.default_rng(1))
    cnt = np.bincount(p1[ix], minlength=4)
    check(len(ix) == 400 and len(set(ix.tolist())) == 400 and abs(wt.sum() - N) < 1e-6
          and cnt[3] == len(strata[3]) and cnt[0] == cnt[1],
          'stratified design: %d distinct points, a small stratum is taken whole (%d), the rest split equally, '
          'weights sum to the pool' % (len(ix), cnt[3]))
    ixa, wta = sample_strat(strata, N, np.random.default_rng(1))
    check(len(ixa) == N and np.allclose(wta, 1.0), 'stratified design: the whole pool has weight 1 everywhere')
    y = (rng.uniform(0, 1, N) < np.array([0.1, 0.5, 0.9, 0.3])[p1]).astype(float)
    est = [float((y[i_] * w_).sum()) for i_, w_ in (sample_strat(strata, 300, np.random.default_rng(k)) for k in range(400))]
    check(abs(np.mean(est) - y.sum()) < 4 * np.std(est) / 20, 'stratified design: the weighted total is unbiased '
          '(mean of 400 samples %.0f, truth %.0f)' % (np.mean(est), y.sum()))
    bnd = [(0, 1000), (1000, 1010), (1010, 5000)]
    ixt, wtt = sample_tiles(bnd, 25, np.random.default_rng(2))
    check(len(ixt) == 25 + 10 + 25 and abs(wtt.sum() - N) < 1e-6 and len(set(ixt.tolist())) == len(ixt),
          'per-tile design: p points per tile, a small tile is taken whole, weights sum to the pool')
    ixu, wtu = sample_uniform(N, 300, np.random.default_rng(3))
    check(wtu is None and len(set(ixu.tolist())) == 300, 'uniform design: distinct points, no weights')
    # 4. exact scoring of a tile equals the histogram path
    ok4 = True
    for bg in (0, nc):
        W = np.stack([np.ones(nc), w])
        tb = rng.integers(0, NB, nc) / NB
        tc = rng.integers(0, NB, nc) / NB
        CB, CC = score_flat(S, G0, nc, bg, np.stack([edges_of(tb)]), W, np.stack([edges_of(tb), edges_of(tc)]))
        ok4 &= bool(np.array_equal(CB[0], confusion_at(hist_at(S, G0 + 1, np.ones(nc), nc, NB), tb, bg, NB))
                    and np.array_equal(CC[0], CB[0])
                    and np.array_equal(CC[1], confusion_at(hist_at(S, G0 + 1, w, nc, NB), tc, bg, NB))
                    and CC[1].sum() == n)
    check(ok4, 'tile scoring: per-pixel decisions equal tau_oracle.confusion_at on the histogram (catch-all and sink), '
          'every labelled pixel counted')
    # 5. the click estimator: all pixels clicked and the exact K is the dense optimum of each class
    H = np.zeros((3, 3, NB), np.int64)
    bins = (np.arange(NB) + 0.5) / NB
    for c in (1, 2):
        dens = (4000 * np.exp(-0.5 * ((bins - 0.5) / 0.2) ** 2)).astype(int)
        q = 1 / (1 + np.exp(-(bins - (0.35 if c == 1 else 0.6)) / 0.05))
        H[c, c] = (dens * q).astype(int)
        H[3 - c, c] = dens - H[c, c]
        H[c, 0, 0] = 30000 if c == 1 else 500
    t_ex, used = fit_clicks_K(H, 0, 10 ** 9, np.random.default_rng(0), True)
    t_hat, _ = fit_clicks_K(H, 0, 10 ** 9, np.random.default_rng(0), False)
    t_d, _ = fit_tau_fast(H, 0)
    check(used == int(H[:, 1:].sum()) and np.all(np.abs(t_ex[1:] - t_d[1:]) <= 0.03) and t_hat[1] != t_ex[1],
          'click estimator: every pixel clicked + the exact K gives the dense thresholds (within the 0.05 strata); '
          'K = N(0) moves the class that loses pixels to the catch-all (%.3f vs %.3f)' % (t_hat[1], t_ex[1]))
    # 6. end to end on fake caches: fair_eval.py writes the record, run_dataset must reproduce it (G-D, G-A/B/C)
    from stage0_ceiling import synth_records
    import prompt_ceiling as pc
    tmp = Path(tempfile.mkdtemp(prefix='pointbudget_'))
    g = globals()
    keep = {k: g[k] for k in ('MS', 'REPS', 'DENSE', 'ALLOC', 'CLICK_M', 'PRIMARY_M', 'M_MAX', 'B_BOOT')}
    try:
        g.update(MS=[60, 400, 4000], REPS=3, DENSE=[5, 25], ALLOC=[(5, 80), (25, 16)], CLICK_M=60, PRIMARY_M=400,
                 M_MAX=4000, B_BOOT=40)
        fair0 = synth_records(tmp, np.random.default_rng(5), 1.0, tiles=60)
        fair = tmp / 'fair_fe'
        fair.mkdir()
        for ds, sink in (('d1', False), ('d5', True)):
            rec0 = json.loads((Path(fair0) / ('%s_SegEarth-OV3.json' % ds)).read_text())
            for f in sorted(Path(rec0['cache']).glob('%s_t*.npz' % ds)):         # unequal class scales, so w != 1
                z = dict(np.load(f))
                z['logits'] = (z['logits'].astype(np.float32) * np.array([1.0, 0.55, 1.0, 1.6])[:, None, None]) \
                    .clip(0, 1).astype(np.float16)
                np.savez_compressed(f, **z)
            cmd = [sys.executable, str(Path(__file__).resolve().parent / 'fair_eval.py'), '--cache', rec0['cache'],
                   '--name', 'SegEarth-OV3', '--dataset', ds, '--tau', '0.3', '--grid-stride', '2', '--calib', '25',
                   '--json', str(fair / ('%s_SegEarth-OV3.json' % ds))]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-2000:])
            check(r.returncode == 0, 'fair_eval.py runs on the fake %s cache (it writes the record)' % ds)
            rec = json.loads((fair / ('%s_SegEarth-OV3.json' % ds)).read_text())
            rec['real'] = rec0['real']
            (fair / ('%s_SegEarth-OV3.json' % ds)).write_text(json.dumps(rec))
            try:
                run_dataset(ds, str(fair), None, tmp / 'out', 2 if not sink else 1, log=lambda *x: None)
                ran = True
            except SystemExit as e:
                print('   ', e)
                ran = False
            check(ran, 'run on fake %s (%s): draws reproduce the record (V0), the dense fit reproduces its thresholds '
                  'and scale (G-D) and its A, B, C land-cover (G-A/B/C)' % (ds, 'sink' if sink else 'catch-all'))
        res = load_units(tmp / 'out')
        u = res['d1']['draws'][0]
        check(u['CC'].shape[1] == 2 + 2 * 3 * 3 + 2 * 3 and u['CB'].shape[1] == 1 + u['CC'].shape[1] + 2 * 3
              and u['meta']['used']['S400_r0'] == 400 and u['meta']['used']['T25x16_r0'] <= 400,
              'arms: %d at rung C, %d at rung B (with A and the click arms); budgets as declared'
              % (u['CC'].shape[1], u['CB'].shape[1]))
        land, full, A, Af = table_of(res['d1'])
        check(abs(A[0] - u['meta']['gates']['A'][1]) < TOL_LAND
              and abs(land['C']['D25'][0, 0] - u['meta']['gates']['C'][1]) < TOL_LAND,
              'scorer: recomputes the recorded A and C land-cover from the saved per-tile confusions')
        big, sml = gain(land, A, 'C', 'S4000'), gain(land, A, 'C', 'S60')
        dn = gain(land, A, 'C', 'D25')
        check(dn > 0.5 and abs(big - dn) < abs(sml - dn) + 0.3 and big > 0.6 * dn,
              'more points approach the dense fit: gain %.2f (60) -> %.2f (4000) vs dense %.2f' % (sml, big, dn))
        P, info = cmd_score(argparse.Namespace(dir=str(tmp / 'out'), md=str(tmp / 'S.md'), json=str(tmp / 'S.json')))
        txt = (tmp / 'S.md').read_text()
        check(len(P) == 7 and 'INCOMPLETE' in txt and all(('| %s |' % p[0]) in txt for p in P)
              and json.loads((tmp / 'S.json').read_text())['predictions'][0]['id'] == 'P1',
              'scorecard: generated from the prediction list (7 predictions), marked incomplete with 2 of 5 datasets')
        c = diff_ci('d1', res['d1'], 'C', 'S400', 'S400')
        c2 = diff_ci('d1', res['d1'], 'C', 'D25', 'S400')
        check(c == (0.0, 0.0, 0.0) and c2[1] <= c2[0] <= c2[2], 'scene bootstrap: an arm against itself is 0; the '
              'point lies inside its interval')
        # the branch table, on synthetic verdicts
        b1 = branch(dict(P1=True, P1b=True, P3=True, P4=True, P5=True, P6=True), 5)
        b2 = branch(dict(P1=False, P1b=True, P3=False, P4=False, P5=False, P6=False), 5)
        b3 = branch(dict(P1=False, P1b=False, P3=True, P4=True, P5=True, P6=True), 5)
        check('B1' in b1[0] and 'CLOSED as a method' in b2[0] and 'measured negative' in b3[0] and len(b2) == 5
              and need_of(4, 5) == 4 and need_of(4, 2) == 2,
              'branches: P1 ✅ -> B1; P1 ⛔ P1b ✅ -> closed as a method; both ⛔ -> measured negative')
        # a broken record must stop the run
        rb = json.loads((fair / 'd1_SegEarth-OV3.json').read_text())
        rb['seeds'][0]['w'] = [x * 1.1 for x in rb['seeds'][0]['w']]
        (fair / 'd1_SegEarth-OV3.json').write_text(json.dumps(rb))
        try:
            run_dataset('d1', str(fair), None, tmp / 'out2', 1, log=lambda *x: None)
            caught = False
        except SystemExit as e:
            caught = 'G-D' in str(e)
        check(caught, 'G-D stops a run whose recorded scale differs from the dense fit')
    finally:
        g.update(keep)
        shutil.rmtree(tmp, ignore_errors=True)
    print('POINT-BUDGET-SELFTEST %s' % ('PASS' if okall[0] else 'FAIL'))
    if not okall[0]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    r = sp.add_parser('run')
    r.add_argument('--dataset', required=True, choices=DATASETS)
    r.add_argument('--fair-dir', default=str(Path(__file__).resolve().parent.parent / 'results' / 'fair'))
    r.add_argument('--alt-root', default='~/outputs/resolve_hist')
    r.add_argument('--out', required=True)
    r.add_argument('--workers', type=int, default=8)
    s = sp.add_parser('score')
    s.add_argument('--dir', required=True)
    s.add_argument('--md', default=None)
    s.add_argument('--json', default=None)
    a = ap.parse_args()
    {'selftest': selftest, 'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
