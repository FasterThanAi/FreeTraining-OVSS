"""Can the threshold be found from the CURVE and one SCALAR, without the sweep?

WHERE THIS COMES FROM. @THRESHOLD_LAW_RESULTS.md §10: an isotonic estimate of the
local precision curve plus the condition q = IoU/(1+IoU) returns the swept oracle
threshold exactly on 52 of 54 classes. ⛔ But that solver reads IoU(t) to build its
own target, and IoU(t) IS the sweep -- so it proved the condition exact and reduced
supervision by nothing.

WHAT THIS SCRIPT REMOVES. Reconstruct IoU(t) from the curve instead of reading it:

    n(b)    pixels class c wins in bin b            LABEL-FREE (just count)
    N(t)    = sum_{b>=t} n(b)                       LABEL-FREE
    q(b)    local precision in bin b                the CURVE
    TP(t)   = sum_{b>=t} q(b) n(b)                  from the curve
    K       the class's true pixel count            ONE SCALAR
    IoU(t)  = TP(t) / (N(t) + K - TP(t))

So the labelled input collapses to **one curve and one number per class**. This
script measures how accurate each has to be, BEFORE anything is built to estimate
them -- the @DROP_CATCHALL_RESULTS.md rule.

⛔ STILL SUPERVISED. q and K are taken from labels here. The question is not "does
this work unsupervised" but "what would an unsupervised estimator have to achieve",
which is a spec, not a method.

⭐ K IS A QUANTIFICATION PROBLEM, not a segmentation one -- "how many pixels of this
class exist", which has its own literature (BBSE; Saerens et al.'s EM). Naming that
matters: if K must be known to within a few percent, the remaining step is a studied
but hard problem; if a factor of two will do, it is nearly free.

    python scripts/threshold_reconstruct.py --cache ~/outputs/dlrsd_full/cache \\
        --md ~/outputs/threshold_law/dlrsd_recon.md
    python scripts/threshold_reconstruct.py --selftest
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as LB_MOD                                   # noqa: E402
from tau_cv import per_tile_hists                         # noqa: E402
from threshold_law import isotonic, curves, NBINS         # noqa: E402

K_SCALES = [0.5, 0.7, 0.9, 1.0, 1.1, 1.5, 2.0]
Q_BIAS = [-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10]


def fit_curve(col, c):
    """The monotone local-precision curve, and the per-bin counts it weights."""
    n = col.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.where(n > 0, col[c] / np.maximum(n, 1), 0.0)
    return isotonic(p, n), n


def solve_recon(q, n, K, nbins):
    """Solve using ONLY the curve and K -- IoU is reconstructed, never read."""
    N = np.concatenate([n[::-1].cumsum()[::-1], [0]])
    TP = np.concatenate([(q * n)[::-1].cumsum()[::-1], [0]])
    U = N + K - TP
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(U > 0, TP / np.maximum(U, 1e-9), 0.0)
    tgt = iou / (1.0 + iou)
    hit = q >= tgt[:nbins]
    return int(np.flatnonzero(hit).min()) if hit.any() else nbins - 1


def analyse(H, nc, bg0, nbins):
    out = []
    for c in range(nc):
        if c == bg0:
            continue
        col = H[:, c, :].astype(np.float64)
        K = float(H[c].sum())
        if K == 0 or col.sum() == 0:
            continue
        q, n = fit_curve(col, c)
        _, _, true_iou = curves(col, K, nbins, c)     # the SWEEP, for scoring only
        t_star = int(np.argmax(true_iou))
        best = float(true_iou[t_star])
        row = dict(cls=c, t_star=t_star, tau_star=t_star / nbins, best=best,
                   K=K, N0=float(n.sum()), ratio=float(n.sum() / max(K, 1)))
        t0 = solve_recon(q, n, K, nbins)
        row['t0'], row['tau0'] = t0, t0 / nbins
        row['cost0'] = best - float(true_iou[t0])
        for a in K_SCALES:
            t = solve_recon(q, n, K * a, nbins)
            row[f'K{a}'] = best - float(true_iou[t])
        for d in Q_BIAS:
            t = solve_recon(np.clip(q + d, 0.0, 1.0), n, K, nbins)
            row[f'Q{d}'] = best - float(true_iou[t])
        t = solve_recon(q, n, float(n.sum()), nbins)     # naive label-free K
        row['costN0'] = best - float(true_iou[t])
        out.append(row)
    return out


def selftest():
    """Synthetic, optimum known by brute force. Checks the RECONSTRUCTION, which
    is the only new arithmetic here."""
    rng = np.random.default_rng(0)
    nbins, nc = NBINS, 3
    print('  reconstruction check -- IoU rebuilt from the curve and K alone\n')
    print(f'  {"case":>14s}{"tau*":>8s}{"tau recon":>11s}{"IoU lost":>10s}')
    worst = 0.0
    for nm, a1, b1, a2, b2, lost in [('separated', 5., 2., 2., 5., .20),
                                     ('overlapping', 3., 3., 2., 4., .40),
                                     ('sharp', 8., 2., 1.5, 6., .05),
                                     ('weak', 2., 3., 2.5, 2., .35)]:
        n_ok, n_no = 400_000, 300_000
        col = np.zeros((nc, nbins))
        for r, (aa, bb, nn) in enumerate([(a1, b1, n_ok), (a2, b2, n_no)]):
            sc = rng.beta(aa, bb, nn)
            col[r] = np.bincount(np.clip((sc * nbins).astype(int), 0, nbins - 1),
                                 minlength=nbins)
        K = n_ok / (1.0 - lost)
        q, n = fit_curve(col, 0)
        _, _, iou = curves(col, K, nbins, 0)
        t_star = int(np.argmax(iou))
        t = solve_recon(q, n, K, nbins)
        d = float(iou[t_star]) - float(iou[t])
        worst = max(worst, d)
        print(f'  {nm:>14s}{t_star / nbins:>8.3f}{t / nbins:>11.3f}{d:>10.4f}')
    ok = worst < 0.005
    print(f'\n  worst IoU lost {worst:.4f}')
    print('  ✅ the reconstruction recovers the optimum' if ok else
          '  ⛔ RECONSTRUCTION IS WRONG -- stop, do not run it on a cache.')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache')
    ap.add_argument('--nbins', type=int, default=NBINS)
    ap.add_argument('--name')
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
    print(f'  {name}: {nc} classes, {len(files)} tiles')
    H = per_tile_hists(files, nc, args.nbins).sum(0).astype(np.float64)
    rows = analyse(H, nc, (-1 if bg0 >= nc else bg0), args.nbins)
    if not rows:
        raise SystemExit('⛔ no scorable classes')

    mi = lambda k: 100 * float(np.mean([r[k] for r in rows]))   # noqa: E731
    md = [f'# Reconstructing the threshold from the curve and K — {name}', '',
          f'- `{args.cache}` · {len(files)} tiles · {len(rows)} real classes · '
          f'{args.nbins} bins',
          '- `IoU(t)` is **rebuilt** from the monotone precision curve and the '
          'class pixel count. The sweep is used only to SCORE the choice.', '',
          '| class | oracle τ | **τ recon** | **mIoU lost** | K | N(0)/K | naive K=N(0) |',
          '|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: -r['K']):
        md.append(f"| {lab.names[r['cls']]} | {r['tau_star']:.3f} | "
                  f"**{r['tau0']:.3f}** | **{100 * r['cost0']:.2f}** | "
                  f"{int(r['K']):,} | {r['ratio']:.2f}× | "
                  f"{100 * r['costN0']:.2f} |")

    md += ['', '## How wrong may K be?', '',
           '| K̂ / K | ' + ' | '.join(f'{a:g}×' for a in K_SCALES) + ' |',
           '|---|' + '---|' * len(K_SCALES),
           '| **mIoU lost** | ' + ' | '.join(f"**{mi(f'K{a}'):.2f}**" for a in K_SCALES) + ' |',
           '', '## How wrong may the curve be?', '',
           '| bias added to q | ' + ' | '.join(f'{d:+.2f}' for d in Q_BIAS) + ' |',
           '|---|' + '---|' * len(Q_BIAS),
           '| **mIoU lost** | ' + ' | '.join(f"**{mi(f'Q{d}'):.2f}**" for d in Q_BIAS) + ' |']

    # ⭐ THE VERDICT IS GENERATED FROM THE PREDICTION LIST, not written by hand.
    # Four pre-registered predictions have already been lost to reports that did
    # not print them (T2, T3, I4, I5). This makes that impossible.
    ratios = np.array([r['ratio'] for r in rows])
    checks = [
        ('R1', 'reconstruction is faithful: true curve + true K costs < 0.5 mIoU',
         mi('cost0') < 0.5, f"{mi('cost0'):.2f} mIoU"),
        ('R2', 'K̂ anywhere in 0.7–1.5× costs < 0.5 mIoU',
         max(mi(f'K{a}') for a in (0.7, 0.9, 1.0, 1.1, 1.5)) < 0.5,
         'worst ' + f"{max(mi(f'K{a}') for a in (0.7, 0.9, 1.0, 1.1, 1.5)):.2f} mIoU"),
        ('R3', 'a ±0.05 bias in the curve costs < 0.5 mIoU',
         max(mi('Q-0.05'), mi('Q0.05')) < 0.5,
         f"−0.05 → {mi('Q-0.05'):.2f}, +0.05 → {mi('Q0.05'):.2f} mIoU"),
        ('R4', 'the naive label-free K = N(0) FAILS (≥ 0.5 mIoU), so K is not free',
         mi('costN0') >= 0.5, f"{mi('costN0'):.2f} mIoU"),
        ('R5', 'N(0)/K spans more than 3× across classes',
         float(ratios.max() / max(ratios.min(), 1e-9)) > 3.0,
         f"{ratios.min():.2f}× to {ratios.max():.2f}×"),
    ]
    md += ['', '## Predictions, scored', '', '| | prediction | measured | |',
           '|---|---|---|---|']
    for tag, txt, ok, val in checks:
        md.append(f"| **{tag}** | {txt} | {val} | {'✅' if ok else '⛔'} |")
    md += ['', f"**{sum(1 for _, _, ok, _ in checks if ok)} of {len(checks)} hold.** "
           '⛔ Every number here is label-derived; this prices what an unsupervised '
           'estimator must achieve and is not one.']
    text = '\n'.join(md)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + '\n')
        print(f'\nwrote {p}')


if __name__ == '__main__':
    main()
