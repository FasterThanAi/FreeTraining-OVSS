"""What if every WRONG-CLASS pixel were fixed? And every DISCARDED one? And one pair?

    python scripts/error_ceilings.py            # reads results/explainer/*.npz, CPU, seconds

Peeking-oracle ceilings (the DROP_CATCHALL_RESULTS rule: price an idea before
building it), computed on the evaluation tiles at rung C -- the method as it
stands, both levers applied. Every ceiling moves pixels onto the diagonal of
the real confusion matrix; nothing is fitted.

  discard   a real-class pixel sent to the catch-all / sink        -> its true class
  confusion a real-class pixel predicted as ANOTHER real class      -> its true class
  pair k    only the confusions inside the k most-confused real pairs (both
            directions): the most a pairwise arbiter for those pairs could buy

The pair rows price "competitive scoring for confused pairs" before any code
exists. An arbiter can only be worse than its oracle.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'results' / 'explainer'
sys.path.insert(0, str(REPO / 'explainer'))
from make_figures import confusion, iou_vec                       # noqa: E402

CELLS = [('loveda', 'LoveDA'), ('potsdam', 'Potsdam'), ('dlrsd', 'DLRSD'),
         ('uavid', 'UAVid'), ('uavid_lowveg', 'UAVid low-veg'), ('vaihingen', 'Vaihingen')]


def miou(C, real=None):
    v = iou_vec(C)
    return float(np.nanmean(v if real is None else v[real]))


def fixed(C, cells):
    D = C.copy()
    for g, p in cells:
        D[g, g] += D[g, p]
        D[g, p] = 0
    return D


def cell(name):
    d = dict(np.load(DATA / f'{name}.npz'))
    m = json.loads((DATA / f'{name}.json').read_text())
    names, bg = m['classes'], m['bg']
    nc = len(names)
    real = [c for c in range(nc) if c != bg]
    C = confusion(d['H_held_w'], d['tau_C'], bg)
    tot_real = C[real].sum()
    disc = [(g, bg) for g in real]
    conf = [(g, p) for g in real for p in real if p != g]
    pairs = sorted(((C[i, j] + C[j, i], i, j) for a, i in enumerate(real) for j in real[a + 1:]),
                   reverse=True)
    def pair_cells(k):
        return [c for _, i, j in pairs[:k] for c in ((i, j), (j, i))]
    rows = dict(C=C, disc=fixed(C, disc), conf=fixed(C, conf),
                both=fixed(C, disc + conf), p1=fixed(C, pair_cells(1)), p3=fixed(C, pair_cells(3)))
    out = dict(name=name, sink=bg >= nc,
               disc_share=100 * sum(C[g, p] for g, p in disc) / tot_real,
               conf_share=100 * sum(C[g, p] for g, p in conf) / tot_real,
               pairs=[(f'{names[i]}↔{names[j]}', 100 * n / tot_real) for n, i, j in pairs[:3]])
    for k, M in rows.items():
        out[k] = miou(M)
        out[k + '_real'] = miou(M, real)
    return out


def main():
    rows = [cell(n) | {'label': lab} for n, lab in CELLS if (DATA / f'{n}.npz').is_file()]
    print('\n## Where the remaining error is, at rung C (both levers), evaluation tiles\n')
    print('| dataset | real px wrong CLASS | real px DISCARDED | top confused pairs (% of real px) |')
    print('|---|---|---|---|')
    for r in rows:
        print(f"| {r['label']} | {r['conf_share']:.1f}% | {r['disc_share']:.1f}%"
              f"{' *(sink)*' if r['sink'] else ''} | "
              + ', '.join(f'{p} {s:.1f}%' for p, s in r['pairs']) + ' |')
    print('\n## Oracle ceilings, full mIoU (catch-all-excluded in brackets)\n')
    print('| dataset | C (method) | fix ALL wrong-class | fix ALL discards | fix both '
          '| fix top-1 pair | fix top-3 pairs |')
    print('|---|---|---|---|---|---|---|')
    for r in rows:
        f = lambda k: f"{r[k]:.2f} ({r[k + '_real']:.2f})"
        g = lambda k: f"**{r[k] - r['C']:+.2f}**"
        print(f"| {r['label']} | {f('C')} | {f('conf')} {g('conf')} | {f('disc')} {g('disc')} | "
              f"{f('both')} | {f('p1')} {g('p1')} | {f('p3')} {g('p3')} |")


if __name__ == '__main__':
    main()
