"""Paired cross-pipeline comparison from two `argmax_reorder.py --json` files (same folds).

Prints per rung: full and catch-all-excluded mIoU for both arms, the paired difference
(mean ± sd over folds, folds where the challenger is ahead), and the per-class Δ at A and C.

    python scripts/audit_compare.py --base ~/outputs/audit/ov3.json \
        --challenger ~/outputs/audit/procsam3.json --name ProC-SAM3 --md ~/outputs/audit/compare.md
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(p):
    j = json.loads(Path(p).expanduser().read_text())
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--challenger', required=True)
    ap.add_argument('--name', default='challenger')
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    B, C = load(a.base), load(a.challenger)
    if B['classes'] != C['classes'] or B['bg'] != C['bg']:
        raise SystemExit('class lists or catch-all differ between the two files')
    if len(B['folds']) != len(C['folds']):
        raise SystemExit('fold counts differ')
    cls, bg = B['classes'], B['bg']
    real = [i for i in range(len(cls)) if i != bg]
    L = [f'# {a.name} vs base, paired over {len(B["folds"])} identical folds\n',
         '| rung | metric | base | ' + a.name + ' | Δ mean ± sd | folds ahead |',
         '|---|---|---|---|---|---|']
    out = {}
    for r in 'ABC':
        for metric, idx in (('full', list(range(len(cls)))), ('excl. catch-all', real)):
            b = np.array([np.nanmean(np.array(f[r])[idx]) for f in B['folds']])
            c = np.array([np.nanmean(np.array(f[r])[idx]) for f in C['folds']])
            d = c - b
            out[(r, metric)] = d
            L.append(f'| {r} | {metric} | {b.mean():.2f} | {c.mean():.2f} | '
                     f'**{d.mean():+.2f} ± {d.std(ddof=1):.2f}** | {(d > 0).sum()}/{len(d)} |')
    L += ['\n## Per class: Δ IoU (challenger − base), mean over folds\n',
          '| class | at A | at B | at C |', '|---|---|---|---|']
    for i, n in enumerate(cls):
        v = [np.mean([cf[r][i] - bf[r][i] for bf, cf in zip(B['folds'], C['folds'])])
             for r in 'ABC']
        L.append(f'| {n}{" *(catch-all)*" if i == bg else ""} | {v[0]:+.2f} | '
                 f'{v[1]:+.2f} | {v[2]:+.2f} |')
    text = '\n'.join(L)
    print(text)
    if a.md:
        Path(a.md).expanduser().write_text(text)


if __name__ == '__main__':
    main()
