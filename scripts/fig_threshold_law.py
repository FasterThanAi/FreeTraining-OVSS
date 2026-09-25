"""The figure that explains the per-class threshold in one picture.

WHY IT EXISTS. Mid-project review feedback, 23 Sep: the calculation of tau and w,
and whether IoU and the threshold are related, were both asked and neither was
answered well. @HOW_THE_FIT_WORKS.md answers them in words; this draws the second
one, which is the half that needs a picture.

ONE PANEL PER CLASS, everything on a 0-1 axis:

    IoU(t)            the curve the fit is climbing. Its peak is tau*.
    q(t)              LOCAL precision -- of the pixels sitting AT t, what
                      fraction are correct. Faint = raw per bin, bold = isotonic.
    IoU(t)/(1+IoU(t)) the TARGET. The condition says q meets it at the peak.

⭐ The point the picture makes that a table cannot: the vertical line through the
IoU peak passes through the crossing of the other two curves. That is the whole
claim, and a viewer checks it by eye in a second.

⚠️ The raw q is drawn faintly ON PURPOSE. It is visibly noisy, which is why the
crossing has to be read off a monotone fit -- @THRESHOLD_LAW_RESULTS.md §10, where
a naive scan of the raw curve cost up to 1.06 mIoU.

Every plotted number is printed, so the figure can be checked against
@THRESHOLD_LAW_RESULTS.md rather than trusted.

    python scripts/fig_threshold_law.py --cache ~/outputs/loveda_full_all/cache \\
        --auto --out docs/fig13_threshold_law
    python scripts/fig_threshold_law.py --cache ~/outputs/dlrsd_full/cache \\
        --classes water,airplane,grass --out docs/fig13_threshold_law_dlrsd
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as LB_MOD                                        # noqa: E402
from tau_cv import per_tile_hists                              # noqa: E402
from threshold_law import isotonic, curves, NBINS              # noqa: E402

C_IOU, C_Q, C_TGT, C_PEAK = '#1f77b4', '#d62728', '#2ca02c', '#444444'


def per_class(H, c, nbins):
    col = H[:, c, :].astype(np.float64)
    K = float(H[c].sum())
    n = col.sum(0)
    if K == 0 or n.sum() == 0:
        return None
    with np.errstate(divide='ignore', invalid='ignore'):
        raw = np.where(n > 0, col[c] / np.maximum(n, 1), np.nan)
    q = isotonic(np.nan_to_num(raw, nan=0.0), n)
    _, _, iou = curves(col, K, nbins, c)
    iou = iou[:nbins]
    t = int(np.argmax(iou))
    return dict(t=t, tau=t / nbins, iou=iou, q=q, raw=raw, n=n,
                best=float(iou[t]), tgt=iou / (1.0 + iou),
                q_at=float(q[t]), q_star=float(iou[t] / (1 + iou[t])),
                share=float(K / max(H.sum(), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--classes', help='comma-separated class NAMES to draw')
    ap.add_argument('--auto', action='store_true',
                    help='pick the lowest-τ, median-τ and highest-τ classes, which '
                         'is the most informative trio: the same rule, opposite answers')
    ap.add_argument('--nbins', type=int, default=NBINS)
    ap.add_argument('--name', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cache = Path(args.cache).expanduser()
    lab = LB_MOD.from_cache(cache)
    nc, bg0 = lab.n, (lab.bg - 1 if lab.bg is not None else -1)
    name = args.name or cache.parent.name
    files = sorted(cache.glob('*.npz'))
    print(f'  {name}: {nc} classes, {len(files)} tiles')
    H = per_tile_hists(files, nc, args.nbins).sum(0).astype(np.float64)

    stats = {c: per_class(H, c, args.nbins) for c in range(nc)
             if c != bg0 and per_class(H, c, args.nbins) is not None}
    if not stats:
        raise SystemExit('⛔ no scorable classes')

    if args.classes:
        want = [x.strip() for x in args.classes.split(',') if x.strip()]
        idx = []
        for w in want:
            m = [c for c in stats if lab.names[c] == w]
            if not m:
                raise SystemExit(f'⛔ no class named {w!r}; have: '
                                 f'{[lab.names[c] for c in stats]}')
            idx += m
    else:
        # ⭐ Interior classes only: a class optimising at 0.000 has its peak on the
        # boundary, where the condition makes an INEQUALITY and the crossing the
        # picture is about does not exist. Drawing one would illustrate the wrong
        # thing (@THRESHOLD_LAW_RESULTS.md §10).
        inner = [c for c in stats if 0 < stats[c]['t'] < args.nbins - 1]
        if len(inner) < 3:
            inner = list(stats)
        order = sorted(inner, key=lambda c: stats[c]['tau'])
        idx = [order[0], order[len(order) // 2], order[-1]]

    fig, axes = plt.subplots(1, len(idx), figsize=(4.6 * len(idx), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    x = (np.arange(args.nbins) + 0.5) / args.nbins
    print(f'\n  {"class":>14s}{"tau*":>8s}{"IoU":>8s}{"q* target":>11s}'
          f'{"q measured":>12s}{"|diff|":>9s}{"share":>8s}')
    for ax, c in zip(axes, idx):
        s = stats[c]
        ax.plot(x, s['raw'], color=C_Q, lw=0.7, alpha=0.25)
        ax.plot(x, s['q'], color=C_Q, lw=2.0,
                label='local precision $q(\\tau)$  (monotone fit)')
        ax.plot(x, s['tgt'], color=C_TGT, lw=1.8, ls='--',
                label='target  $\\mathrm{IoU}/(1+\\mathrm{IoU})$')
        ax.plot(x, s['iou'], color=C_IOU, lw=2.0,
                label='IoU$(\\tau)$  — the curve being climbed')
        ax.axvline(s['tau'], color=C_PEAK, lw=1.2, ls=':')
        ax.plot([s['tau']], [s['best']], 'o', color=C_IOU, ms=7, zorder=5)
        ax.plot([s['tau']], [s['q_star']], 'o', color=C_TGT, ms=7, zorder=5)
        ax.set_title(f"{lab.names[c]}   ($\\tau^\\star$ = {s['tau']:.3f})", fontsize=11)
        ax.set_xlabel('threshold $\\tau$')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(alpha=0.25, lw=0.5)
        ax.annotate(f"IoU {s['best']:.2f}\ntarget {s['q_star']:.3f}",
                    xy=(s['tau'], s['q_star']), xytext=(8, -38),
                    textcoords='offset points', fontsize=9, color=C_PEAK)
        print(f"  {lab.names[c]:>14s}{s['tau']:>8.3f}{s['best']:>8.4f}"
              f"{s['q_star']:>11.4f}{s['q_at']:>12.4f}"
              f"{abs(s['q_at'] - s['q_star']):>9.4f}{100 * s['share']:>7.2f}%")
    axes[0].set_ylabel('IoU  /  precision')
    axes[0].legend(loc='upper left', fontsize=8.5, framealpha=0.92)
    fig.suptitle(f'The threshold is where the marginal pixels stop paying — {name}',
                 fontsize=12.5, y=0.99)
    fig.text(0.5, 0.005,
             'The dotted line marks the IoU peak. It passes through the crossing of '
             'the other two curves: at the best threshold, the fraction of pixels '
             'AT the threshold that are correct equals IoU/(1+IoU).',
             ha='center', fontsize=9, style='italic')
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=200)
        print(f'  wrote {out}.{ext}')
    print('\n  ⚠️ `q measured` here is the ISOTONIC curve at tau*, which is what the '
          'figure draws.\n     @THRESHOLD_LAW_RESULTS.md reports a +/-2-bin WINDOW '
          'instead, so the two columns\n     legitimately differ (DLRSD `bare soil`: '
          '0.218 here, 0.303 there). Two estimators\n     of the same quantity -- '
          'compare `tau*`, `IoU` and `q* target`, which must match.')


if __name__ == '__main__':
    main()
