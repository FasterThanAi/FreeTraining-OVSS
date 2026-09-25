"""The lever-2 "opportunity" rule, computed exactly as pre-registered.

    python scripts/opportunity_rule.py            # reads results/explainer/*.npz

Pre-registration: prereg/predict_opportunity_rule.md (2ba00a9), committed before
this script existed. Every choice below is the one written there; nothing is
tuned here. CPU only, seconds.

Predictor: calibration-tile histogram at the baseline (w = 1, published tau).
Outcome:   lever-2 gain C - B on the disjoint evaluation tiles, from the same
           export (recomputed here, not transcribed).
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'results' / 'explainer'
CELLS = [('loveda', 'LoveDA'), ('potsdam', 'Potsdam'), ('dlrsd', 'DLRSD'),
         ('uavid', 'UAVid'), ('uavid_lowveg', 'UAVid-lowveg'), ('vaihingen', 'Vaihingen')]
NB = 200

sys.path.insert(0, str(REPO / 'explainer'))
from make_figures import confusion, iou_vec                          # noqa: E402


def kept_counts(H, tau, bg):
    """K[g, p]: gt g kept as p (score >= tau, or p is the catch-all).
    Discarded pixels (lever 1's mass) are left out entirely."""
    nc = H.shape[0]
    e = int(np.rint(tau * NB))
    K = np.zeros((nc, nc), np.int64)
    for p in range(nc):
        K[:, p] = H[:, p, :].sum(1) if p == bg else H[:, p, e:].sum(1)
    return K


def cell(name):
    d = dict(np.load(DATA / f'{name}.npz'))
    m = json.loads((DATA / f'{name}.json').read_text())
    names, bg, tau = m['classes'], m['bg'], m['tau']
    nc = len(names)
    real = [c for c in range(nc) if c != bg]

    # ---- outcome: C - B on the evaluation tiles ----------------------------
    mB = np.nanmean(iou_vec(confusion(d['H_held_w1'], d['tau_B'], bg)))
    mC = np.nanmean(iou_vec(confusion(d['H_held_w'], d['tau_C'], bg)))

    # ---- predictor: calibration tiles, baseline ----------------------------
    H = d['H_cal_w1']
    K = kept_counts(H, tau, bg)
    gt_tot = H.sum((1, 2)).astype(float)                 # every gt-c pixel
    col = K.sum(0).astype(float)                          # kept predictions per class
    prec = np.divide(np.diag(K), col, out=np.zeros(nc), where=col > 0)
    rec = np.divide(np.diag(K), gt_tot, out=np.zeros(nc), where=gt_tot > 0)
    err = 1 - prec
    err[col == 0] = 0.0                                   # a class that never predicts steals nothing

    def comp(c):
        share = K[c].astype(float) / gt_tot[c]
        share[c] = 0.0
        return share

    # starved class: largest P - R gap among real classes; tie -> more pixels
    gap = {c: prec[c] - rec[c] for c in real}
    starved = max(real, key=lambda c: (round(gap[c], 12), gt_tot[c]))
    sh = comp(starved)
    top = int(np.argmax(sh))
    O = 100 * sh[top] * err[top]
    O_sum = 100 * float((sh * err).sum())
    pi = gt_tot[real] / gt_tot[real].sum()
    O_W = 100 * float(sum(p * (comp(c) * err).sum() for p, c in zip(pi, real)))
    return dict(name=name, outcome=mC - mB, starved=names[starved], gap=gap[starved] * 100,
                P=prec[starved] * 100, R=rec[starved] * 100, top=names[top],
                share=sh[top] * 100, err=err[top] * 100, O=O, O_sum=O_sum, O_W=O_W)


def spearman_exact(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    rho = np.corrcoef(rx, ry)[0, 1]
    n = len(x)
    perms = [np.corrcoef(rx, np.array(p))[0, 1] for p in itertools.permutations(range(n))]
    p = np.mean(np.abs(perms) >= abs(rho) - 1e-12)
    return rho, p


def main():
    rows = [cell(n) | {'label': lab} for n, lab in CELLS if (DATA / f'{n}.npz').is_file()]
    print('\n| cell | outcome C−B | starved (P, R, gap) | top competitor | share % | its error % '
          '| **O** | O_sum | O_W |')
    print('|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['label']} | {r['outcome']:+.2f} | `{r['starved']}` ({r['P']:.1f}, {r['R']:.1f}, "
              f"{r['gap']:+.1f}) | `{r['top']}` | {r['share']:.1f} | {r['err']:.1f} | "
              f"**{r['O']:.2f}** | {r['O_sum']:.2f} | {r['O_W']:.2f} |")
    y = [r['outcome'] for r in rows]
    print()
    res = {}
    for k in ('O', 'O_sum', 'O_W'):
        rho, p = spearman_exact([r[k] for r in rows], y)
        res[k] = (rho, p)
        order = ' > '.join(r['label'] for r in sorted(rows, key=lambda r: -r[k]))
        print(f'  {k:<6} rho {rho:+.3f}  exact p {p:.3f}   order: {order}')
    print(f"  outcome        order: {' > '.join(r['label'] for r in sorted(rows, key=lambda r: -r['outcome']))}")

    # ---- predictions, scored mechanically --------------------------------
    lab = {r['label']: r for r in rows}
    def rank(k, name):
        return [r['label'] for r in sorted(rows, key=lambda r: -r[k])].index(name) + 1
    n = len(rows)
    print('\n  PREDICTIONS (prereg/predict_opportunity_rule.md)')
    o1 = res['O'][0] >= 0.80
    print(f"  O1 primary rho >= 0.80            {'HOLDS' if o1 else 'FAILS'}  (rho {res['O'][0]:+.3f})")
    print(f"  O2 primary fails, on UAVid         {'HOLDS' if not o1 else 'FAILS (O1 held)'};"
          f" UAVid starved class = `{lab['UAVid']['starved']}`, primary rank {rank('O', 'UAVid')}/{n}"
          f" vs outcome rank {rank('outcome', 'UAVid')}/{n}")
    print(f"  O3 class-free W rho >= 0.80        {'HOLDS' if res['O_W'][0] >= 0.80 else 'FAILS'}"
          f"  (rho {res['O_W'][0]:+.3f})")
    for k in ('O', 'O_sum', 'O_W'):
        rk = rank(k, 'LoveDA')
        print(f"  O4 LoveDA in bottom half under {k:<5} {'HOLDS' if rk > n / 2 else 'FAILS'}  (rank {rk}/{n})")
    o5 = lab['UAVid-lowveg']['O_W'] < lab['UAVid']['O_W']
    print(f"  O5 UAVid-lowveg below UAVid (W)    {'HOLDS' if o5 else 'FAILS'}"
          f"  ({lab['UAVid-lowveg']['O_W']:.2f} vs {lab['UAVid']['O_W']:.2f})")
    closed = (not o1) and res['O_W'][0] < 0.80
    print(f"\n  CLOSURE (O1 and O3 both fail): {'FIRES -- the rule is not a result' if closed else 'does not fire'}")


if __name__ == '__main__':
    main()
