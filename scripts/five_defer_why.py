#!/usr/bin/env python
"""Why D2, D3 and D4 of prereg/predict_five_defer.md failed (descriptive, CPU, from the saved counts).  python scripts/five_defer_why.py -> results/five_defer/why.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'benchmark')]
import evaluate as E             # noqa: E402
import five_defer as D           # noqa: E402
import five_draws as fd          # noqa: E402

land, R = [int(c) for c in E.split('dlrsd')['land_cover']], {}
for arm in D.ARMS:
    rows = []
    for d in fd.NEW:
        z = np.load(D.OUT / ('%s_d%d.npz' % (arm, d)))
        U = json.loads(str(z['meta']))['U']
        lab = [c for c in land if c not in U]
        C = {k: z[k].sum(0).astype(float) for k in D.KEYS}
        I = {k: E.iou(C[k]) for k in D.KEYS}
        n = C['A'].sum()
        rows.append(dict(draw=d, lab_to_missing={k: 100 * C[k][np.ix_(lab, U)].sum() / n for k in D.KEYS}, missing_found={k: 100 * C[k][np.ix_(U, U)].sum() / n for k in D.KEYS},
                         parts={p: float(sum((I[a] - I[b])[c] for c in lab) / len(land)) for p, (a, b) in dict(threshold=('P', 'A'), adapt=('S', 'P'), keep=('D', 'S'), total=('D', 'A')).items()},
                         missing_part=float(sum((I['D'] - I['A'])[c] for c in U) / len(land)), all={k: float(np.nanmean(I[k][land])) for k in D.KEYS}))
    m = lambda f: float(np.mean([f(r) for r in rows]))  # noqa: E731
    R[arm] = dict(rows=rows, lab_to_missing={k: m(lambda r: r['lab_to_missing'][k]) for k in D.KEYS}, missing_found={k: m(lambda r: r['missing_found'][k]) for k in D.KEYS},
                  parts={p: m(lambda r: r['parts'][p]) for p in ('threshold', 'adapt', 'keep', 'total')}, missing_part=m(lambda r: r['missing_part']),
                  without_first_draw={p: float(np.mean([r['all'][p[0]] - r['all'][p[2]] for r in rows[1:]])) for p in ('D-X', 'D-A')})
    print(arm, json.dumps({k: v for k, v in R[arm].items() if k != 'rows'}, indent=1))
(D.RES / 'why.json').write_text(json.dumps(R, indent=1))
