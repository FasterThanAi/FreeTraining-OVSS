"""Can the precision CURVE be estimated without labels? The last step, or the end.

WHERE THIS COMES FROM. @THRESHOLD_LAW_RESULTS.md §11 reduced the supervision this
method needs to exactly one object per class:

    n(b), N(t)   counts over predictions                    already label-free
    K            the class's true pixel count               ⭐ N(0) costs 0.01-0.33 mIoU
    q(b)         LOCAL PRECISION in bin b                   ⛔ still from labels

and priced the accuracy that object needs: a +/-0.05 bias on the whole curve costs
at most 0.08 mIoU across seven caches, +/-0.10 at most 0.31. **This tries to
estimate q(b) with no labels at all and scores it against that.**

THE PROXIES, all computed from arrays the cache already holds:

  identity   q(b) = b/nbins         ⛔ THE NULL -- "the scores are calibrated".
                                    This paper's premise is that they are not, so
                                    a proxy that cannot beat it is worthless.
  agree      P(semantic head's top-1 == instance head's top-1 | bin b)
  agree_all  P(both heads' top-1 == the fused prediction | bin b)
  mixture    two-component Gaussian mixture on logit(score), fitted by EM per
             class; q(b) is the posterior of the higher-mean component

⚠️ `agree` is expected to be BIASED HIGH: two heads can agree and both be wrong.
@WEEK3 §9d measured cross-head agreement as a per-class SCALAR (rho +0.886 against
precision) and it bought nothing; this asks whether it works as a CURVE.

⚠️ `mixture` assumes correct pixels are the higher-scoring component. That is the
calibration assumption in weak form, and a class where it fails is a finding.

⛔ EVERY PROXY IS MONOTONISED (isotonic) before use, because §10 showed the
crossing is only well defined on a monotone curve.

    python scripts/threshold_labelfree.py --cache ~/outputs/dlrsd_full/cache \\
        --md ~/outputs/threshold_law/dlrsd_lf.md
    python scripts/threshold_labelfree.py --selftest
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as LB_MOD                                        # noqa: E402
from threshold_law import isotonic, curves, NBINS              # noqa: E402
from threshold_reconstruct import solve_recon                  # noqa: E402

PROXIES = ['identity', 'agree', 'agree_all', 'mixture']


def load(files, nc, nbins):
    """One pass: the truth histogram, and the label-free agreement counts.

    H[gt, pred, bin]  -- for scoring only
    A[pred, bin]      -- pixels where the two heads' own top-1 classes agree
    B[pred, bin]      -- ... and both equal the fused prediction
    """
    H = np.zeros((nc, nc, nbins), np.int64)
    A = np.zeros((nc, nbins), np.int64)
    B = np.zeros((nc, nbins), np.int64)
    heads = True
    for i, f in enumerate(files):
        z = np.load(f)
        if heads and not {'spred', 'ipred'} <= set(z.files):
            heads = False
            print('  ⚠️ cache has no spred/ipred -- the agreement proxies are '
                  'unavailable here (they were added for WEEK3 §9d)')
        gt = z['gt'].astype(np.int32)
        m = gt > 0
        if not m.any():
            continue
        pred = np.clip(z['pred'].astype(np.int32)[m], 0, nc - 1)
        b = np.clip((z['conf'].astype(np.float32)[m] * nbins).astype(np.int32),
                    0, nbins - 1)
        np.add.at(H, (gt[m] - 1, pred, b), 1)
        if heads:
            sp = np.clip(z['spred'].astype(np.int32)[m], 0, nc - 1)
            ip = np.clip(z['ipred'].astype(np.int32)[m], 0, nc - 1)
            ag = sp == ip
            np.add.at(A, (pred[ag], b[ag]), 1)
            al = ag & (sp == pred)
            np.add.at(B, (pred[al], b[al]), 1)
        if (i + 1) % 250 == 0 or i + 1 == len(files):
            print(f'  {i + 1}/{len(files)}')
    return H, A, B, heads


def mixture_curve(n, nbins, iters=200):
    """Two-component Gaussian EM on logit(score), weighted by bin counts.

    Returns the posterior of the HIGHER-mean component per bin -- a label-free
    stand-in for "is this pixel correct", under the assumption that correct
    pixels score higher. No labels are read anywhere in this function.
    """
    centres = (np.arange(nbins) + 0.5) / nbins
    x = np.log(np.clip(centres, 1e-4, 1 - 1e-4) / (1 - np.clip(centres, 1e-4, 1 - 1e-4)))
    w = n.astype(np.float64)
    if w.sum() < 10 or (w > 0).sum() < 4:
        return np.full(nbins, np.nan)
    mu = np.array([np.average(x, weights=w) - 1.0, np.average(x, weights=w) + 1.0])
    sd = np.full(2, max(np.sqrt(np.average((x - mu.mean()) ** 2, weights=w)), 0.5))
    pi = np.array([0.5, 0.5])
    for _ in range(iters):
        d = np.stack([pi[k] * np.exp(-0.5 * ((x - mu[k]) / sd[k]) ** 2) / sd[k]
                      for k in range(2)])
        tot = d.sum(0)
        if not np.all(np.isfinite(tot)) or (tot <= 0).all():
            return np.full(nbins, np.nan)
        r = d / np.maximum(tot, 1e-300)
        nk = (r * w).sum(1)
        if (nk < 1e-6).any():
            break
        pi = nk / nk.sum()
        mu = (r * w * x).sum(1) / nk
        sd = np.sqrt(np.maximum((r * w * (x - mu[:, None]) ** 2).sum(1) / nk, 1e-6))
    hi = int(np.argmax(mu))
    d = np.stack([pi[k] * np.exp(-0.5 * ((x - mu[k]) / sd[k]) ** 2) / sd[k]
                  for k in range(2)])
    tot = d.sum(0)
    return np.where(tot > 0, d[hi] / np.maximum(tot, 1e-300), np.nan)


def build(proxy, col, A, B, c, nbins):
    """A monotone label-free estimate of q(b). `col` is used ONLY for its column
    sums, which are prediction counts and carry no label information."""
    n = col.sum(0)
    if proxy == 'identity':
        raw = (np.arange(nbins) + 0.5) / nbins
    elif proxy == 'agree':
        raw = np.where(n > 0, A[c] / np.maximum(n, 1), np.nan)
    elif proxy == 'agree_all':
        raw = np.where(n > 0, B[c] / np.maximum(n, 1), np.nan)
    elif proxy == 'mixture':
        raw = mixture_curve(n, nbins)
    else:
        raise ValueError(proxy)
    if not np.isfinite(raw).any():
        return None
    raw = np.nan_to_num(raw, nan=0.0)
    return isotonic(raw, n)


def analyse(H, A, B, nc, bg0, nbins, heads):
    rows = []
    for c in range(nc):
        if c == bg0:
            continue
        col = H[:, c, :].astype(np.float64)
        K = float(H[c].sum())
        n = col.sum(0)
        if K == 0 or n.sum() == 0:
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            p = np.where(n > 0, col[c] / np.maximum(n, 1), 0.0)
        q_true = isotonic(p, n)
        _, _, true_iou = curves(col, K, nbins, c)
        best = float(true_iou[int(np.argmax(true_iou))])
        r = dict(cls=c, best=best, K=K, N0=float(n.sum()))
        for px in PROXIES:
            if px in ('agree', 'agree_all') and not heads:
                r[f'{px}_lf'] = r[f'{px}_sup'] = r[f'{px}_err'] = np.nan
                continue
            q = build(px, col, A, B, c, nbins)
            if q is None:
                r[f'{px}_lf'] = r[f'{px}_sup'] = r[f'{px}_err'] = np.nan
                continue
            # ⭐ FULLY label-free: estimated curve AND K = N(0).
            r[f'{px}_lf'] = best - float(true_iou[solve_recon(q, n, n.sum(), nbins)])
            # ⚠️ Semi-supervised control: estimated curve, TRUE K. Isolates which
            # of the two inputs is doing the damage.
            r[f'{px}_sup'] = best - float(true_iou[solve_recon(q, n, K, nbins)])
            r[f'{px}_err'] = float(np.average(np.abs(q - q_true), weights=np.maximum(n, 1e-9)))
            r[f'{px}_bias'] = float(np.average(q - q_true, weights=np.maximum(n, 1e-9)))
        rows.append(r)
    return rows


def selftest():
    """Synthetic: a class whose correct pixels score higher. The MIXTURE should
    recover a usable curve; `identity` should not, because the scores are
    deliberately miscalibrated (squashed into [0, 0.5])."""
    rng = np.random.default_rng(0)
    nbins, nc = NBINS, 2
    col = np.zeros((nc, nbins))
    s_ok = rng.beta(5, 2, 300_000) * 0.5            # correct, but squashed low
    s_no = rng.beta(2, 5, 300_000) * 0.5
    for r, s in enumerate([s_ok, s_no]):
        col[r] = np.bincount(np.clip((s * nbins).astype(int), 0, nbins - 1),
                             minlength=nbins)
    K = 300_000 / 0.8
    n = col.sum(0)
    _, _, iou = curves(col, K, nbins, 0)
    t_star = int(np.argmax(iou)); best = float(iou[t_star])
    print(f'  synthetic: oracle tau {t_star / nbins:.3f}, IoU {best:.4f}\n')
    print(f'  {"proxy":>10s}{"tau":>8s}{"IoU lost":>10s}')
    got = {}
    for px in ('identity', 'mixture'):
        q = build(px, col, None, None, 0, nbins)
        t = solve_recon(q, n, K, nbins)
        got[px] = best - float(iou[t])
        print(f'  {px:>10s}{t / nbins:>8.3f}{got[px]:>10.4f}')
    ok = got['mixture'] < 0.02 and got['mixture'] < got['identity']
    print('\n  ✅ the mixture recovers a usable curve and beats the calibrated-score '
          'null' if ok else
          '\n  ⛔ the mixture FAILS on data built for it -- fix before running on a cache.')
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
    H, A, B, heads = load(files, nc, args.nbins)
    rows = analyse(H.astype(np.float64), A, B, nc, (-1 if bg0 >= nc else bg0),
                   args.nbins, heads)
    if not rows:
        raise SystemExit('⛔ no scorable classes')

    def mi(k):
        v = [r[k] for r in rows if np.isfinite(r.get(k, np.nan))]
        return 100 * float(np.mean(v)) if v else float('nan')

    def av(k):
        v = [r[k] for r in rows if np.isfinite(r.get(k, np.nan))]
        return float(np.mean(v)) if v else float('nan')

    md = [f'# A label-free precision curve — {name}', '',
          f'- `{args.cache}` · {len(files)} tiles · {len(rows)} real classes · '
          f'{args.nbins} bins' + ('' if heads else ' · ⚠️ **no cross-head arrays**'),
          '- **fully label-free** = estimated curve **and** `K = N(0)`. The '
          'semi-supervised column keeps the true `K`, to show which input hurts.',
          '- the gate is @THRESHOLD_LAW_RESULTS.md §11: a ±0.05 curve bias costs '
          '≤ 0.08 mIoU, so a proxy worth having should land well under 0.5.', '',
          '| proxy | **mIoU lost, FULLY label-free** | mIoU lost, true K | '
          'curve error | curve bias |', '|---|---|---|---|---|']
    for px in PROXIES:
        tag = '⛔ **null** ' if px == 'identity' else ''
        md.append(f"| {tag}`{px}` | **{mi(f'{px}_lf'):.2f}** | {mi(f'{px}_sup'):.2f} "
                  f"| {av(f'{px}_err'):.4f} | {av(f'{px}_bias'):+.4f} |")

    live = [p for p in PROXIES if p != 'identity' and np.isfinite(mi(f'{p}_lf'))]
    best_px = min(live, key=lambda p: mi(f'{p}_lf')) if live else None
    checks = []
    if best_px:
        checks = [
            ('C1', 'some label-free proxy costs < 0.5 mIoU, fully unsupervised',
             mi(f'{best_px}_lf') < 0.5, f"best `{best_px}` at {mi(f'{best_px}_lf'):.2f} mIoU"),
            ('C2', 'the best proxy beats the calibrated-score null',
             mi(f'{best_px}_lf') < mi('identity_lf'),
             f"{mi(f'{best_px}_lf'):.2f} vs null {mi('identity_lf'):.2f}"),
            ('C3', 'the best proxy\'s curve error is < 0.10',
             av(f'{best_px}_err') < 0.10, f"{av(f'{best_px}_err'):.4f}"),
            ('C4', '`mixture` beats `agree`',
             (np.isfinite(mi('agree_lf')) and mi('mixture_lf') < mi('agree_lf')),
             f"mixture {mi('mixture_lf'):.2f} vs agree {mi('agree_lf'):.2f}"),
            ('C5', '`agree` is biased HIGH (two heads agree and are both wrong)',
             np.isfinite(av('agree_bias')) and av('agree_bias') > 0,
             f"{av('agree_bias'):+.4f}"),
        ]
        md += ['', '## Predictions, scored', '', '| | prediction | measured | |',
               '|---|---|---|---|']
        for tag, txt, ok, val in checks:
            md.append(f"| **{tag}** | {txt} | {val} | {'✅' if ok else '⛔'} |")
        md += ['', f"**{sum(1 for _, _, ok, _ in checks if ok)} of {len(checks)} hold.**"]
    md += ['', '⛔ The curve error and bias columns are scored against the labelled '
           'curve, and are diagnostics only — no proxy reads them.']
    text = '\n'.join(md)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + '\n')
        print(f'\nwrote {p}')


if __name__ == '__main__':
    main()
