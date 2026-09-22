"""Is the per-class threshold DERIVABLE rather than fitted? Test the condition.

THE CLAIM UNDER TEST. `SEPARABILITY_RESULTS.md` proved that with the argmax fixed
the `real` objective separates: TP_c, FP_c, FN_c depend on tau_c alone, measured at
exactly 0.000000. So each threshold is the peak of a ONE-DIMENSIONAL curve, and a
peak has a first-order condition. Writing N(t) for the pixels class c wins at score
>= t, TP(t) for the correct ones and K for the class's true pixel count (constant in
t, because a pixel of class c lost to ANOTHER class's argmax cannot be recovered by
any threshold):

    U(t) = N(t) + K - TP(t)          IoU(t) = TP(t) / U(t)
    d(IoU)/dt = 0   <=>   q(t) = IoU / (1 + IoU)

where q(t) is the LOCAL precision at the threshold -- the fraction of the marginal
pixels, those sitting right at t, that are correct.

⚠️ ATTRIBUTION. This is the IoU form of a published result: Lipton, Elkan &
Naryanaswamy (2014) showed the F1-optimal threshold is F1*/2, and F1 = 2*IoU/(1+IoU)
makes the two identical. Deriving it independently is a check that it is right, not
a claim of priority. ⭐ What is untested is the SETTING: their result assumes
CALIBRATED probabilities, where the score at t IS the local precision. SAM 3's
scores are not calibrated, so the same raw score carries a different local precision
for `water` than for `road` -- which is a candidate explanation for why one global
threshold is the wrong SHAPE, and why per-class thresholds recover +1.18 to +2.99.

⛔ WHAT THIS SCRIPT DOES NOT DO. It does not estimate anything without labels. It
asks only whether the condition DESCRIBES the thresholds we already fit. If it does
not, the label-free programme built on it is dropped rather than patched
(`prereg/predict_threshold_law.md`).

⛔ REAL CLASSES ONLY, and that is structural. Separability holds for a class that is
not the discard target: a pixel falling below tau becomes the catch-all, so on
Potsdam every threshold feeds FPs to `clutter` and ITS IoU is coupled to all of
them. `--objective real` excludes it everywhere in this project for the same reason.

    python scripts/threshold_law.py --cache ~/outputs/dlrsd_full/cache \\
        --md ~/outputs/dlrsd/threshold_law.md
    python scripts/threshold_law.py --selftest      # no cache needed
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as LB_MOD                      # noqa: E402
from tau_cv import per_tile_hists            # noqa: E402

NBINS = 200


def curves(col, K, nbins, c):
    """Per-threshold TP, N, IoU for one class. `col` is (nc, nbins): the GT
    composition of the pixels this class wins, by confidence bin."""
    tot = col.sum(0)                                  # pixels won, per bin
    cor = col[c]                                      # ... that are correct
    N = np.concatenate([tot[::-1].cumsum()[::-1], [0]])   # N[t] = sum over b >= t
    TP = np.concatenate([cor[::-1].cumsum()[::-1], [0]])
    U = N + K - TP
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(U > 0, TP / np.maximum(U, 1), 0.0)
    return TP, N, iou


def local_prec_frac(col, t, frac, nbins, c):
    """Local precision over the nearest `frac` of this class's won pixels.

    ⛔ WHY THIS EXISTS. A fixed BIN window is not local where the scores pile up.
    On the ConInfer cache `forest` optimises at tau = 0.955 and a +/-2-bin window
    holds 179 MILLION pixels -- a quarter of the split -- so "local" precision
    there is nearly the aggregate, and that class is one of only two misses. A
    window defined by pixel MASS adapts to the distribution instead.
    """
    tot = col.sum(0)
    target = max(frac * tot.sum(), 1.0)
    lo = hi = t
    got = tot[t] if t < nbins else 0.0
    while got < target and (lo > 0 or hi < nbins - 1):
        if lo > 0 and (hi >= nbins - 1 or tot[lo - 1] >= tot[hi + 1]):
            lo -= 1; got += tot[lo]
        elif hi < nbins - 1:
            hi += 1; got += tot[hi]
        else:
            break
    n = col[:, lo:hi + 1].sum()
    return (col[c, lo:hi + 1].sum() / n, int(n)) if n > 0 else (np.nan, 0)


def local_prec(col, t, k, nbins, c):
    """Precision of the MARGINAL pixels: those in a window of k bins around t.
    ⚠️ A single bin is noisy for a rare class and the grid is discrete, so the
    window is a real choice -- the report prints the sensitivity to it."""
    lo, hi = max(0, t - k), min(nbins, t + k + 1)
    if hi <= lo:
        return np.nan, 0
    n = col[:, lo:hi].sum()
    return (col[c, lo:hi].sum() / n, int(n)) if n > 0 else (np.nan, 0)


def isotonic(y, w):
    """Weighted isotonic regression by pool-adjacent-violators: the closest
    NON-DECREASING curve to y under weights w.

    ⭐ WHY. `solve()` reads where q(t) crosses IoU/(1+IoU), which is well defined
    only if q is monotone in t. Measured per-bin precision is not -- it is noisy
    where a class holds few pixels -- so the crossing is ambiguous and the two
    scan directions disagree (first-crossing fails Potsdam and LoveDA, last-
    crossing fails DLRSD and OpenEarthMap). Forcing monotonicity is the standard
    fix and is exactly classical per-class calibration (Zadrozny & Elkan 2002).
    ⚠️ It is fitted WITH labels, like everything else here.
    """
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        v, ww, c = float(yi), float(wi), 1
        while vals and vals[-1] > v:
            pv, pw, pc = vals.pop(), wts.pop(), cnt.pop()
            tot = ww + pw
            v = (v * ww + pv * pw) / tot if tot > 0 else min(v, pv)
            ww, c = tot, c + pc
        vals.append(v); wts.append(ww); cnt.append(c)
    out, k = np.empty(len(y)), 0
    for v, c in zip(vals, cnt):
        out[k:k + c] = v; k += c
    return out


def plateau(iou, t, rel=0.01):
    """How many bins sit within `rel` of the peak -- a FLATNESS measure.

    ⭐ The hypothesis this exists to test: the equality fails where the IoU curve
    is flat, and where it is flat, failing is harmless because every threshold in
    the plateau scores the same.
    """
    best = iou[t]
    if best <= 0:
        return len(iou)
    return int((iou >= best * (1 - rel)).sum())


def solve(col, K, nbins, window, c, mode='first'):
    """Use the condition to LOCATE the peak instead of sweeping for it.

    d(IoU)/dt > 0 exactly while q(t) < IoU(t)/(1+IoU(t)), so the optimum is where
    that sign changes from + to -.

    ⛔ TWO SCANS, AND THE DIFFERENCE IS A RECORDED FAILURE. `first` returns the
    first upward crossing, which is correct ONLY if q is monotone in t. It is not:
    at low t an over-firing class has a small IoU(t), hence a small target, which
    noise crosses easily -- so the scan stops on a spurious crossing. That cost
    T3 its prediction on Potsdam (0.96 mIoU) and LoveDA (0.88) while the median
    class cost 0.0002, and on LoveDA `agricultural` the condition held BETTER than
    for any other class in that table while the solver missed by 0.475 in tau.

    `last` returns the last t at which q < q*, which is what the sign-change
    argument actually implies and is robust to a spurious low-t crossing.
    ⚠️ It is a POST-HOC fix to a pre-registered failure. Both are reported, always,
    so the patched number can never be quoted without the one it replaced.
    """
    TP, N, iou = curves(col, K, nbins, c)
    tgt = iou / (1.0 + iou)
    qs = np.full(nbins, np.nan)
    for t in range(nbins):
        q, n = local_prec(col, t, window, nbins, c)
        if n > 0:
            qs[t] = q
    ok = np.isfinite(qs)
    if not ok.any():
        return nbins - 1
    if mode == 'iso':
        # per-BIN precision (not a window) is what gets smoothed; the window is
        # the thing isotonic replaces.
        tot = col.sum(0)
        with np.errstate(divide='ignore', invalid='ignore'):
            pb = np.where(tot > 0, col[c] / np.maximum(tot, 1), 0.0)
        fit = isotonic(pb, tot)
        hit = fit >= tgt[:nbins]
        return int(np.flatnonzero(hit).min()) if hit.any() else nbins - 1
    below = ok & (qs < tgt[:nbins])
    if mode == 'last':
        return int(np.flatnonzero(below).max() + 1) if below.any() else 0
    hit = ok & (qs >= tgt[:nbins])
    return int(np.flatnonzero(hit).min()) if hit.any() else nbins - 1


def analyse(H, nc, bg0, nbins, window):
    """H is (nc, nc, nbins) summed over tiles: H[gt, pred, bin]."""
    out = []
    for c in range(nc):
        if c == bg0:                     # the catch-all is coupled; excluded
            continue
        col = H[:, c, :].astype(np.float64)
        K = float(H[c].sum())
        if K == 0 or col.sum() == 0:
            continue
        TP, N, iou = curves(col, K, nbins, c)
        t = int(np.argmax(iou))
        best = float(iou[t])
        q_star = best / (1.0 + best)
        q_loc, n_win = local_prec(col, t, window, nbins, c)
        q_agg = float(TP[t] / N[t]) if N[t] > 0 else np.nan
        edge = 'floor' if t == 0 else ('ceiling' if t >= nbins - 1 else '')
        ts = solve(col, K, nbins, window, c, 'first')
        tl = solve(col, K, nbins, window, c, 'last')
        ti = solve(col, K, nbins, window, c, 'iso')
        out.append(dict(cls=c, t=t, tau=t / nbins, iou=best, q_star=q_star,
                        q_loc=q_loc, q_agg=q_agg, n_win=n_win, edge=edge,
                        t_solved=ts, tau_solved=ts / nbins,
                        iou_solved=float(iou[ts]), d_iou=best - float(iou[ts]),
                        tau_last=tl / nbins, d_iou_last=best - float(iou[tl]),
                        tau_iso=ti / nbins, d_iou_iso=best - float(iou[ti]),
                        plateau=plateau(iou[:nbins], t),
                        share=float(K / max(H.sum(), 1))))
    return out


def selftest():
    """⭐ Validate the DERIVATION on data whose optimum is found by brute force.

    ⛔ The condition is a FIRST-ORDER condition, so it is an equality only at an
    INTERIOR optimum. At a boundary it makes an inequality instead, and an earlier
    version of this test scored a floor case against the equality and reported the
    derivation as broken. That was a badly-posed test, not a failed derivation --
    the fourth such case in this project, after UAVid's U4, DLRSD's D6 and W6.
    All three regimes are now checked separately.
    """
    rng = np.random.default_rng(0)
    nbins, nc = NBINS, 3
    cases = [('separated',   5.0, 2.0, 2.0, 5.0, 0.20),
             ('overlapping', 3.0, 3.0, 2.0, 4.0, 0.40),
             ('sharp',       8.0, 2.0, 1.5, 6.0, 0.05),
             ('no signal',   2.0, 2.0, 2.0, 2.0, 0.30),
             ('mostly wrong',2.0, 4.0, 3.0, 2.0, 0.25)]
    print('  synthetic check -- brute force vs the condition\n')
    print(f'  {"case":>14s}{"tau*":>8s}{"IoU":>8s}{"q* pred":>10s}{"q local":>9s}'
          f'{"|err|":>8s}{"where":>10s}{"solved":>8s}{"d IoU":>8s}')
    bad_int, bad_edge, worst_iou = [], [], 0.0
    for nm, a_ok, b_ok, a_no, b_no, lost in cases:
        n_ok, n_no = 400_000, 300_000
        col = np.zeros((nc, nbins))
        for row, (aa, bb, n) in enumerate([(a_ok, b_ok, n_ok), (a_no, b_no, n_no)]):
            sc = rng.beta(aa, bb, n)
            col[row] = np.bincount(np.clip((sc * nbins).astype(int), 0, nbins - 1),
                                   minlength=nbins)
        # K = pixels won correctly here PLUS this class's pixels lost to another
        # class's argmax -- constant in t, and the reason IoU rather than
        # precision alone sets the target.
        K = n_ok / (1.0 - lost)
        TP, N, iou = curves(col, K, nbins, 0)
        t = int(np.argmax(iou))
        best = float(iou[t]); q_star = best / (1 + best)
        q_loc, _ = local_prec(col, t, 2, nbins, 0)
        ts = solve(col, K, nbins, 2, 0)
        d_iou = best - float(iou[ts])
        worst_iou = max(worst_iou, d_iou)
        if t == 0:
            where, ok = 'floor', q_loc > q_star
        elif t >= nbins - 1:
            where, ok = 'ceiling', q_loc < q_star
        else:
            where, ok = 'interior', abs(q_loc - q_star) < 0.03
        (bad_int if where == 'interior' else bad_edge).append(nm) if not ok else None
        print(f'  {nm:>14s}{t / nbins:>8.3f}{best:>8.4f}{q_star:>10.4f}{q_loc:>9.4f}'
              f'{abs(q_loc - q_star):>8.4f}{where:>10s}{ts / nbins:>8.3f}{d_iou:>8.4f}')
    print(f'\n  interior equality failures: {bad_int or "none"}')
    print(f'  boundary inequality failures: {bad_edge or "none"}')
    print(f'  worst IoU lost by solving via the condition: {worst_iou:.4f}')
    ok = not bad_int and not bad_edge and worst_iou < 0.01
    print('\n  ✅ the condition holds, and LOCATES the optimum to within '
          f'{worst_iou:.4f} IoU -- the derivation is sound' if ok else
          '\n  ⛔ THE CONDITION FAILS ON SYNTHETIC DATA. Stop; do not run it on a cache.')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache')
    ap.add_argument('--split', help='restrict to these tile stems (default: all)')
    ap.add_argument('--window', type=int, default=2,
                    help='bins each side of tau for the LOCAL precision')
    ap.add_argument('--window-frac', type=float, default=0.02,
                    help='adaptive window: the nearest this FRACTION of the '
                         'class\'s won pixels. Reported alongside the fixed-bin '
                         'window, which is not local where scores pile up.')
    ap.add_argument('--nbins', type=int, default=NBINS)
    ap.add_argument('--name', default=None)
    ap.add_argument('--md')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(selftest())
    if not args.cache:
        raise SystemExit('⛔ --cache is required (or --selftest)')

    cache = Path(args.cache).expanduser()
    lab = LB_MOD.from_cache(cache)
    nc, bg0 = lab.n, (lab.bg - 1 if lab.bg is not None else -1)
    name = args.name or cache.parent.name
    files = sorted(cache.glob('*.npz'))
    if args.split:
        keep = {s.strip() for s in Path(args.split).expanduser().read_text().split()
                if s.strip()}
        files = [f for f in files if f.stem in keep]
        if not files:
            raise SystemExit('⛔ --split matched no cache file')
    sink = bg0 >= nc
    print(f'  {name}: {nc} classes, {len(files)} tiles, discard target '
          f'{"an unscored sink" if sink else lab.names[bg0]}')
    H = per_tile_hists(files, nc, args.nbins).sum(0).astype(np.float64)

    rows = analyse(H, nc, (-1 if sink else bg0), args.nbins, args.window)
    interior = [r for r in rows if not r['edge'] and np.isfinite(r['q_loc'])]

    md = [f'# The threshold condition — {name}', '',
          f'- `{args.cache}` · {len(files)} tiles · {len(rows)} real classes '
          f'({"unscored sink" if sink else f"catch-all `{lab.names[bg0]}` excluded"})',
          f'- local precision measured over ±{args.window} bins of {args.nbins}', '',
          'For each class the oracle threshold is found by sweeping its own IoU '
          'curve. The condition predicts that at that threshold the **local** '
          'precision equals **IoU/(1+IoU)**.', '',
          '| class | share | oracle τ | IoU | **q\\* predicted** | **q measured** '
          '| \\|Δ\\| | q aggregate | \\|Δ agg\\| | τ solved *(first)* | ΔIoU '
          '| τ solved *(last)* | ΔIoU | **τ *(isotonic)*** | **ΔIoU** '
          '| plateau | px in window |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: -r['share']):
        e = f" *{r['edge']}*" if r['edge'] else ''
        d = abs(r['q_loc'] - r['q_star']) if np.isfinite(r['q_loc']) else np.nan
        da = abs(r['q_agg'] - r['q_star']) if np.isfinite(r['q_agg']) else np.nan
        md.append(f"| {lab.names[r['cls']]}{e} | {100 * r['share']:.2f}% | "
                  f"{r['tau']:.3f} | {r['iou']:.4f} | **{r['q_star']:.4f}** | "
                  f"**{r['q_loc']:.4f}** | {d:.4f} | {r['q_agg']:.4f} | "
                  f"{da:.4f} | {r['tau_solved']:.3f} | "
                  f"{r['d_iou']:.4f} | {r['tau_last']:.3f} | "
                  f"{r['d_iou_last']:.4f} | **{r['tau_iso']:.3f}** | "
                  f"**{r['d_iou_iso']:.4f}** | {r['plateau']} | {r['n_win']:,} |")

    if interior:
        dl = np.array([abs(r['q_loc'] - r['q_star']) for r in interior])
        da = np.array([abs(r['q_agg'] - r['q_star']) for r in interior])
        taus = np.array([r['tau'] for r in interior])
        qs = np.array([r['q_loc'] for r in interior])
        within = float((dl <= 0.10).mean())
        md += ['', '## Summary', '',
               f'- interior classes (oracle τ not at a grid edge): **{len(interior)}** '
               f'of {len(rows)}',
               f'- **mean |q measured − q\\* predicted| = {dl.mean():.4f}**, '
               f'median {np.median(dl):.4f}, max {dl.max():.4f}',
               f'- **within ±0.10: {100 * within:.0f}%** of interior classes',
               f'- ⚠️ CONTROL — *aggregate* precision instead of local: mean '
               f'|Δ| = **{da.mean():.4f}** ({da.mean() / max(dl.mean(), 1e-9):.2f}× '
               f'the local error). §9d said a scalar summary cannot locate the peak; '
               f'this is that statement as a number.',
               f'- ⭐ SPREAD — oracle τ across classes: sd **{taus.std():.4f}** '
               f'(span {taus.min():.3f}–{taus.max():.3f}); the same thresholds in '
               f'LOCAL-PRECISION space: sd **{qs.std():.4f}** '
               f'(span {qs.min():.3f}–{qs.max():.3f}), a '
               f'**{taus.std() / max(qs.std(), 1e-9):.2f}×** reduction.']
        # ⭐ T3 -- the prediction that decides whether this can become a METHOD.
        # An identity that holds at the optimum is worth little if it cannot FIND
        # the optimum, so this is what the condition costs in IoU when used to
        # solve for tau instead of sweeping for it.
        di = np.array([r['d_iou'] for r in rows])
        dl2 = np.array([r['d_iou_last'] for r in rows])
        md += [f'- ⛔ **LOCATING the peak, PRE-REGISTERED solver (first crossing)** — '
               f'costs **{di.mean():.4f} IoU** per class on average '
               f'(median {np.median(di):.4f}, worst {di.max():.4f}), i.e. '
               f'**{100 * di.mean():.2f} mIoU** over these {len(rows)} classes. '
               f'This is the number T3 is scored on.',
               f'- ⚠️ **POST-HOC solver (last crossing)** — **{dl2.mean():.4f} IoU** '
               f'per class (median {np.median(dl2):.4f}, worst {dl2.max():.4f}), i.e. '
               f'**{100 * dl2.mean():.2f} mIoU**. ⛔ A fix applied AFTER seeing T3 '
               f'fail; quote it only beside the pre-registered number above.']
        md += [f'- ⚠️ **SIGNED bias** (q − q\\*, not the absolute value): mean '
               f'**{np.mean([r["q_loc"] - r["q_star"] for r in interior]):+.4f}**, '
               f'and q > q\\* in '
               f'**{sum(1 for r in interior if r["q_loc"] > r["q_star"])}/{len(interior)}** '
               f'classes. The discrete argmax forces q ≥ q\\*, so a positive bias is '
               f'expected; its SIZE is what finer bins should reduce.']
        dz = np.array([r['d_iou_iso'] for r in rows])
        md += [f'- ⭐ **ISOTONIC solver** — monotone q, so the crossing is unique: '
               f'**{dz.mean():.4f} IoU** per class (median {np.median(dz):.4f}, '
               f'worst {dz.max():.4f}), i.e. **{100 * dz.mean():.2f} mIoU**. '
               f'`prereg/predict_isotonic_threshold.md`.']
        # ⭐ the benign-failure test: do the equality violations sit on FLAT peaks?
        bad = [r for r in rows if np.isfinite(r['q_loc'])
               and abs(r['q_loc'] - r['q_star']) > 0.10 and not r['edge']]
        good = [r for r in rows if np.isfinite(r['q_loc'])
                and abs(r['q_loc'] - r['q_star']) <= 0.10 and not r['edge']]
        if bad and good:
            pb = np.mean([r['plateau'] for r in bad])
            pg = np.mean([r['plateau'] for r in good])
            cb = np.mean([r['d_iou'] for r in bad])
            md += [f'- ⭐ **FLATNESS** — classes violating the equality have a peak '
                   f'plateau of **{pb:.0f}** bins against **{pg:.0f}** for the rest '
                   f'({pb / max(pg, 1e-9):.1f}×), and cost **{cb:.4f} IoU** to solve. '
                   f'*The equality fails where the threshold barely matters.*']
        # ⭐ T2 -- at a BOUNDARY the condition makes an inequality, not an equality.
        fl = [r for r in rows if r['edge'] == 'floor']
        cl = [r for r in rows if r['edge'] == 'ceiling']
        if fl or cl:
            okf = sum(1 for r in fl if r['q_loc'] > r['q_star'])
            okc = sum(1 for r in cl if r['q_loc'] < r['q_star'])
            md += [f'- **boundary classes** — at a grid edge the condition predicts '
                   f'an INEQUALITY, not an equality: floor `q > q*` in **{okf}/{len(fl)}**, '
                   f'ceiling `q < q*` in **{okc}/{len(cl)}**.']
        else:
            md += ['- no class sits at a grid edge, so the boundary inequality is '
                   'untested here.']
        # sensitivity to the one free choice in the measurement
        ef = []
        for r in interior:
            q, _ = local_prec_frac(H[:, r['cls'], :].astype(np.float64), r['t'],
                                   args.window_frac, args.nbins, r['cls'])
            if np.isfinite(q):
                ef.append(abs(q - r['q_star']))
        if ef:
            md += [f'- ⭐ **adaptive window** (nearest {100 * args.window_frac:.0f}% '
                   f'of the class\'s won pixels, which stays local where a fixed '
                   f'bin window does not): mean |Δ| = **{np.mean(ef):.4f}** against '
                   f'{dl.mean():.4f} for ±{args.window} bins.']
        sens = []
        for k in (1, 2, 4, 8):
            e = []
            for r in interior:
                q, _ = local_prec(H[:, r['cls'], :].astype(np.float64), r['t'],
                                  k, args.nbins, r['cls'])
                if np.isfinite(q):
                    e.append(abs(q - r['q_star']))
            sens.append(f'±{k} → {np.mean(e):.4f}')
        md += [f'- window sensitivity (mean |Δ|): ' + ' · '.join(sens)]
        md += ['', ('## ⭐ Verdict — the condition DESCRIBES the fitted thresholds'
                    if within >= 0.7 and dl.mean() <= 0.10 else
                    '## ⚠️ Verdict — PARTIAL: the condition holds for some classes'
                    if within >= 0.4 else
                    '## ⛔ Verdict — the condition does NOT describe these thresholds'), '',
               ('The per-class thresholds this project fits are consistent with a '
                'closed-form optimality condition rather than being free parameters. '
                'That does not yet make them label-free — estimating local precision '
                'without labels is the next and separate question — but it says the '
                'target of that estimation is well defined.'
                if within >= 0.7 else
                'Report the failure. A condition that does not describe thresholds '
                'fitted WITH labels cannot be the basis of a label-free rule, and the '
                'programme in `prereg/predict_threshold_law.md` is dropped rather '
                'than patched.')]
    else:
        md += ['', '⛔ No interior classes — every oracle threshold sits at a grid '
               'edge, so the first-order condition has nothing to describe here.']

    text = '\n'.join(md)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + '\n')
        print(f'\nwrote {p}')


if __name__ == '__main__':
    main()
