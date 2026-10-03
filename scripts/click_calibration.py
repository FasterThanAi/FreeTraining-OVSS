"""Per-class thresholds from CLICKS instead of dense tiles.

THE IDEA. `THRESHOLD_LAW_RESULTS.md` showed the IoU-optimal threshold of a class is
fixed by three per-class quantities, with the argmax held fixed:

    n(b)  pixels the class WINS in confidence bin b      -- needs no labels
    K     the class's true pixel count                   -- K ~ N(0), no labels
                                                             (costs 0.01-0.33 mIoU)
    q(b)  the fraction of n(b) that is correct           -- needs labels

    TP(t) = sum_{b>=t} q(b) n(b)      IoU(t) = TP / (N(t) + K - TP)

and that rebuilding IoU(t) from a monotone q and K recovers the swept optimum on 54
of 54 classes, with q needed only to about +/-0.05. So the 200 dense calibration
tiles are mostly spent measuring things that are FREE (n, K). The only labelled
object is one precision curve per class, and a precision curve can be estimated
from POINT LABELS -- an annotator answering "is this pixel class c?" for pixels the
model assigned to c.

WHAT THIS SCRIPT DOES (CPU only, from existing caches). Clicks are SIMULATED by
sampling pixels from the calibration folds' (gt, pred, bin) histogram: sampling a
pixel uniformly from a set and reading its label is a hypergeometric draw on the
counts, so no pixel array is needed. Same folds as `tau_cv.py` (same seed, same
branches), so the dense arm reproduces the recorded five-fold numbers.

ARMS, all evaluated on the held-out fold against the published tau on the SAME
pixels:
  dense_all     the current method: coordinate-ascent sweep on every calibration
                tile (`tau_cv.fit`, objective real). The REFERENCE.
  law_exact     q and K exact on the calibration tiles. ⛔ GATE: must equal
                dense_all (separability says the two are the same optimum).
  law_Khat      q exact, K = N(0). The known label-free-K cost.
  dense_n       the current method on n random calibration tiles (n = 10, 25, 200)
  click_strat_M M clicks per real class, spread EQUALLY over 20 score strata
                (width 0.05), monotone (isotonic) fit, n(b) and K = N(0) from all
                calibration tiles unlabelled. ⭐ THE CANDIDATE.
  click_unif_M  M clicks per class drawn uniformly over the class's pixels.
                CONTROL: is spreading over the score axis doing the work?

Pre-registration: `prereg/predict_click_calibration.md`. Nothing about the
estimator (strata, allocation, isotonic, K = N(0)) may change after a real cache
has been read.

    python scripts/click_calibration.py --cache ~/outputs/loveda_full_all/cache \\
        --tau 0.5 --md ~/outputs/clicks/loveda.md
    python scripts/test_click_calibration.py       # synthetic, no cache needed
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                             # noqa: E402
import folds as foldlib                                   # noqa: E402
from tau_cv import per_tile_hists, fit as dense_fit, obj_miou   # noqa: E402
from tau_oracle import confusion_at, miou, NBINS          # noqa: E402
from threshold_law import isotonic                        # noqa: E402

N_STRATA = 20          # pre-registered: 20 score strata of width 0.05
CLICK_SIZES = (50, 100, 300, 1000)
PRIMARY_M = 300
DENSE_SIZES = (10, 25, 200)


# ----------------------------------------------------------------- the estimator
def law_tau(n_b, q_b, K, nbins):
    """argmax_t of the rebuilt IoU(t). n_b, q_b are length-nbins arrays."""
    n_b = np.asarray(n_b, float)
    tp_b = np.asarray(q_b, float) * n_b
    N = np.concatenate([n_b[::-1].cumsum()[::-1], [0.0]])
    TP = np.concatenate([tp_b[::-1].cumsum()[::-1], [0.0]])
    U = N + K - TP
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(U > 0, TP / np.maximum(U, 1e-12), 0.0)
    # ties go to the HIGHEST threshold, as in tau_cv.fit (max over (score, t))
    best = iou.max()
    return int(np.flatnonzero(iou >= best - 1e-12).max()) / nbins


def strata_edges(nbins, n_strata=N_STRATA):
    return np.linspace(0, nbins, n_strata + 1).round().astype(int)


def allocate_equal(N_s, M):
    """Water-filling: M clicks spread as equally as possible over strata that hold
    pixels, never more clicks than a stratum has pixels. Deterministic."""
    N_s = np.asarray(N_s, np.int64)
    m = np.zeros_like(N_s)
    left = int(min(M, N_s.sum()))
    while left > 0:
        open_ = np.flatnonzero(m < N_s)
        if open_.size == 0:
            break
        share = max(left // open_.size, 1)
        for s in open_:
            add = int(min(share, N_s[s] - m[s], left))
            m[s] += add
            left -= add
            if left == 0:
                break
    return m


def sample_clicks(col, c, M, mode, rng, edges):
    """Simulate M point labels on the pixels class c wins.

    col : (n_gt, nbins) GT composition of those pixels by bin.
    Returns per-stratum (clicks m_s, correct k_s).
    """
    S = len(edges) - 1
    N_s = np.array([col[:, edges[s]:edges[s + 1]].sum() for s in range(S)], np.int64)
    G_s = np.array([col[c, edges[s]:edges[s + 1]].sum() for s in range(S)], np.int64)
    if mode == 'strat':
        m = allocate_equal(N_s, M)
    elif mode == 'unif':
        tot = int(N_s.sum())
        m = (rng.multivariate_hypergeometric(N_s, min(M, tot), method='marginals')
             if tot > 0 else np.zeros(S, np.int64))
    else:
        raise ValueError(mode)
    k = np.zeros(S, np.int64)
    for s in range(S):
        if m[s] > 0:
            k[s] = rng.hypergeometric(G_s[s], N_s[s] - G_s[s], m[s])
    return m, k, N_s


def curve_from_clicks(m, k, N_s, edges, nbins):
    """Isotonic (non-decreasing in score) precision per stratum, weighted by clicks,
    expanded to bins. Strata holding pixels but no clicks take the nearest
    clicked neighbour's value (lower first), which keeps the curve monotone."""
    S = len(m)
    have = np.flatnonzero(m > 0)
    q_s = np.zeros(S)
    if have.size:
        q_s[have] = isotonic(k[have] / m[have], m[have].astype(float))
        for s in range(S):
            if m[s] == 0:
                lo = have[have < s]
                q_s[s] = q_s[lo.max()] if lo.size else q_s[have.min()]
    q_b = np.zeros(nbins)
    for s in range(S):
        q_b[edges[s]:edges[s + 1]] = q_s[s]
    return q_b


def bin_precision_iso(col, c):
    """Per-bin precision from labelled pixels, isotonic, weighted by pixel count."""
    tot = col.sum(0).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        pb = np.where(tot > 0, col[c] / np.maximum(tot, 1), 0.0)
    return isotonic(pb, tot)


def fit_law(Hpool, bg, nbins, q_of_class, K_mode):
    """Threshold vector from the law. q_of_class(c, col) -> per-bin precision."""
    nc = Hpool.shape[0]
    taus = np.zeros(nc)
    for c in range(nc):
        if c == bg:
            continue
        col = Hpool[:, c, :].astype(np.float64)
        n_b = col.sum(0)
        if n_b.sum() == 0:
            taus[c] = 0.0
            continue
        K = float(Hpool[c].sum()) if K_mode == 'exact' else float(n_b.sum())
        taus[c] = law_tau(n_b, q_of_class(c, col), K, nbins)
    return taus


def fit_clicks(Hpool, bg, nbins, M, mode, rng, edges):
    nc = Hpool.shape[0]
    used = 0
    taus = np.zeros(nc)
    for c in range(nc):
        if c == bg:
            continue
        col = Hpool[:, c, :].astype(np.int64)
        n_b = col.sum(0).astype(float)
        if n_b.sum() == 0:
            continue
        m, k, N_s = sample_clicks(col, c, M, mode, rng, edges)
        used += int(m.sum())
        q_b = curve_from_clicks(m, k, N_s, edges, nbins)
        taus[c] = law_tau(n_b, q_b, float(n_b.sum()), nbins)
    return taus, used


# ----------------------------------------------------------------- folds
def make_folds(files, n, nfolds, rng, group_re=None, stratify_re=None):
    """IDENTICAL to tau_cv.py's branches, so the partitions match the recorded
    runs. Asserted by test_click_calibration.py against tau_cv.py itself."""
    gid = sid = None
    if group_re:
        pat = re.compile(group_re)
        keys = []
        for f in files:
            mm = pat.search(f.stem)
            if mm is None:
                raise SystemExit(f'--group-re matched nothing on {f.stem!r}')
            keys.append(mm.group(1) if mm.groups() else mm.group(0))
        uniq = sorted(set(keys))
        pos = {g: i for i, g in enumerate(uniq)}
        gid = np.array([pos[k] for k in keys])
    if stratify_re:
        sid, _ = foldlib.parse_keys(files, stratify_re, '--stratify-re')
    if gid is None and sid is None:
        order = rng.permutation(n)
        folds = np.array_split(order, nfolds)
    elif sid is not None:
        folds = foldlib.stratified(sid, nfolds, rng)
    else:
        gperm = rng.permutation(gid.max() + 1)
        gof = np.empty(gid.max() + 1, dtype=int)
        for kk, part in enumerate(np.array_split(gperm, nfolds)):
            gof[part] = kk
        owner = gof[gid]
        folds = [np.where(owner == kk)[0] for kk in range(nfolds)]
    return folds, gid, sid


def draw_subset(pool, size, gid, sid, rng):
    """n calibration tiles from the pool, honouring grouping / stratification."""
    pool = np.asarray(pool)
    if size >= len(pool):
        return pool
    if gid is not None:
        gp = rng.permutation(np.unique(gid[pool]))
        take, cnt = [], 0
        for g in gp:
            if cnt >= size:
                break
            take.append(g)
            cnt += int((gid[pool] == g).sum())
        return pool[np.isin(gid[pool], take)]
    if sid is not None:
        tr, _ = foldlib.stratified_draw(sid[pool], size, len(pool), rng)
        return pool[tr]
    return pool[rng.permutation(len(pool))[:size]]


# ----------------------------------------------------------------- evaluation
def run(PT, bg, nc, tau_pub, folds, gid, sid, seed, repeats, click_sizes,
        dense_sizes, log=print):
    """Returns {arm: list of per-fold mean gains}, plus per-fold extras."""
    nbins = PT.shape[-1]
    edges = strata_edges(nbins)
    pub = np.full(nc, tau_pub)
    rng = np.random.default_rng(seed + 1)          # separate from the fold stream
    res, real, info = {}, {}, {'clicks': {}, 'base': [], 'gate': []}

    def add(arm, g, r):
        res.setdefault(arm, []).append(g)
        real.setdefault(arm, []).append(r)

    for kf, te in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != kf])
        Hpool = PT[tr].sum(0).astype(np.int64)
        Hte = PT[te].sum(0).astype(np.int64)

        def score(taus):
            C = confusion_at(Hte, taus, bg, nbins)
            return miou(C), obj_miou(C, bg, 'real') * 100
        b_full, b_real = score(pub)
        info['base'].append(b_full)

        def gain(taus):
            f, r = score(taus)
            return f - b_full, r - b_real

        t_dense = dense_fit(Hpool, bg, nbins, objective='real')
        add('dense_all', *gain(t_dense))
        t_lx = fit_law(Hpool, bg, nbins, lambda c, col: bin_q(col, c), 'exact')
        g_lx = gain(t_lx)
        add('law_exact', *g_lx)
        info['gate'].append(abs(g_lx[0] - res['dense_all'][-1]))
        add('law_Khat', *gain(fit_law(Hpool, bg, nbins,
                                      lambda c, col: bin_q(col, c), 'Khat')))
        for n in dense_sizes:
            gs, rs, gl, rl = [], [], [], []
            for _ in range(repeats):
                sub = draw_subset(tr, n, gid, sid, rng)
                Hsub = PT[sub].sum(0).astype(np.int64)
                g = gain(dense_fit(Hsub, bg, nbins, objective='real'))
                gs.append(g[0]); rs.append(g[1])
                # dense LABELS on n tiles, but n(b) and K from the whole pool
                g2 = gain(fit_law_mixed(Hpool, Hsub, bg, nbins))
                gl.append(g2[0]); rl.append(g2[1])
            add(f'dense_{n}', np.mean(gs), np.mean(rs))
            add(f'denselaw_{n}', np.mean(gl), np.mean(rl))
        for M in click_sizes:
            for mode in ('strat', 'unif'):
                gs, rs, us = [], [], []
                for _ in range(repeats):
                    taus, used = fit_clicks(Hpool, bg, nbins, M, mode, rng, edges)
                    g = gain(taus)
                    gs.append(g[0]); rs.append(g[1]); us.append(used)
                add(f'click_{mode}_{M}', np.mean(gs), np.mean(rs))
                info['clicks'].setdefault(M, []).append(np.mean(us))
        log(f'  fold {kf + 1}: base {b_full:.2f} | dense_all {res["dense_all"][-1]:+.2f}'
            f' | law_exact {g_lx[0]:+.2f} | click_strat_{PRIMARY_M} '
            f'{res.get(f"click_strat_{PRIMARY_M}", [np.nan])[-1]:+.2f}')
    return res, real, info


def bin_q(col, c):
    """Exact per-bin precision on the calibration pool (no smoothing)."""
    tot = col.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(tot > 0, col[c] / np.maximum(tot, 1), 0.0)


def fit_law_mixed(Hpool, Hsub, bg, nbins):
    """q from the labelled subset (isotonic per bin), n(b) and K = N(0) from the
    unlabelled pool. Isolates 'use the free counts' from 'use clicks'."""
    nc = Hpool.shape[0]
    taus = np.zeros(nc)
    for c in range(nc):
        if c == bg:
            continue
        n_b = Hpool[:, c, :].sum(0).astype(float)
        if n_b.sum() == 0:
            continue
        csub = Hsub[:, c, :].astype(float)
        q_b = bin_precision_iso(csub, c) if csub.sum() > 0 else np.zeros(nbins)
        taus[c] = law_tau(n_b, q_b, float(n_b.sum()), nbins)
    return taus


# ----------------------------------------------------------------- report
def report(res, real, info, args, nfolds, nreal):
    def st(v):
        v = np.asarray(v, float)
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), int((v > 0).sum())

    ref = np.mean(res['dense_all'])
    md = ['# Per-class thresholds from clicks\n',
          f'- cache: `{args.cache}` | published τ **{args.tau}** | {nfolds}-fold, '
          f'seed {args.seed}, {args.repeats} draws per sampled arm',
          f'- {nreal} real classes; clicks are **per class** '
          f'(total = M × {nreal})',
          f'- fold baselines (published τ, held out): '
          + ', '.join(f'{b:.2f}' for b in info['base']) + '\n',
          '⛔ **Gate G1** (law with exact q and K must equal the dense sweep): max '
          f'|Δ| over folds = **{max(info["gate"]):.3f}** mIoU '
          + ('✅' if max(info['gate']) <= 0.05 else '⛔ FAILED — do not read below') + '\n',
          '| arm | Δ full mIoU | sd | folds + | Δ excl. catch-all | share of dense_all |',
          '|---|---|---|---|---|---|']
    order = (['dense_all', 'law_exact', 'law_Khat']
             + [f'dense_{n}' for n in DENSE_SIZES]
             + [f'denselaw_{n}' for n in DENSE_SIZES]
             + [f'click_{m}_{M}' for M in CLICK_SIZES for m in ('strat', 'unif')])
    for a in order:
        if a not in res:
            continue
        mu, sd, pos = st(res[a])
        share = f'{100 * mu / ref:.0f}%' if ref > 0.25 else '—'
        md.append(f'| `{a}` | **{mu:+.2f}** | {sd:.2f} | {pos}/{nfolds} | '
                  f'{np.mean(real[a]):+.2f} | {share} |')
    md.append('\nClicks actually used per class (mean over folds), by budget: '
              + ', '.join(f'M={M}: {np.mean(v) / max(nreal, 1):.0f}'
                          for M, v in info['clicks'].items()) + '\n')

    p = PRIMARY_M
    cs = np.mean(res[f'click_strat_{p}'])
    cu = np.mean(res[f'click_unif_{p}'])
    d25 = np.mean(res['dense_25'])
    md += ['## Predictions (prereg/predict_click_calibration.md)\n',
           '| | test | value | |', '|---|---|---|---|',
           f'| **K1** | click_strat_{p} ≥ 80% of dense_all | '
           f'{cs:+.2f} vs {ref:+.2f} ({100 * cs / ref:.0f}%) | '
           + ('✅' if ref > 0 and cs >= 0.8 * ref else '⛔') + ' |',
           f'| **K2** | click_strat_{p} − dense_25 ≥ +0.5 | {cs - d25:+.2f} | '
           + ('✅' if cs - d25 >= 0.5 else '⛔') + ' |',
           f'| **K3** | click_strat_{p} > click_unif_{p} | {cs - cu:+.2f} | '
           + ('✅' if cs > cu else '⛔') + ' |',
           f'| *K4* | gain of click_strat_{p} clears the project gate '
           f'(mean − 2sd > 0, every fold +) | '
           f'{st(res[f"click_strat_{p}"])[0] - 2 * st(res[f"click_strat_{p}"])[1]:+.2f}, '
           f'{st(res[f"click_strat_{p}"])[2]}/{nfolds} | '
           + ('✅' if (st(res[f"click_strat_{p}"])[0] - 2 * st(res[f"click_strat_{p}"])[1] > 0
                      and st(res[f"click_strat_{p}"])[2] == nfolds) else '⛔') + ' |']
    md.append('\n⚠️ The verdicts above are per cache. K1–K3 are scored across caches '
              'in the prereg (≥ 4 of 6); read this table, not one cache, before '
              'concluding anything.')
    return '\n'.join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--exclude-re', default=None)
    ap.add_argument('--group-re', default=None)
    ap.add_argument('--stratify-re', default=None)
    ap.add_argument('--limit', type=int, default=0, help='smoke test only')
    ap.add_argument('--md', default=None)
    args = ap.parse_args()
    if args.group_re and args.stratify_re:
        raise SystemExit('--group-re and --stratify-re are opposite corrections')

    LB = labels.from_cache(args.cache)
    nc, bg = LB.n, LB.bg - 1
    print(f'  classes: {LB}')
    files = sorted(Path(args.cache).expanduser().glob('*.npz'))
    if args.exclude_re:
        ex = re.compile(args.exclude_re)
        files = [f for f in files if not ex.search(f.stem)]
    if args.limit:
        files = files[:args.limit]
    n = len(files)
    print(f'{n} tiles | published τ = {args.tau} | {args.folds}-fold')
    PT = per_tile_hists(files, nc, NBINS)
    rng = np.random.default_rng(args.seed)
    folds, gid, sid = make_folds(files, n, args.folds, rng,
                                 args.group_re, args.stratify_re)
    res, real, info = run(PT, bg, nc, args.tau, folds, gid, sid, args.seed,
                          args.repeats, CLICK_SIZES, DENSE_SIZES)
    nreal = sum(1 for c in range(nc) if c != bg)
    text = report(res, real, info, args, len(folds), nreal)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f'\nwritten: {p}')


if __name__ == '__main__':
    main()
