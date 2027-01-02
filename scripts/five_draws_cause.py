#!/usr/bin/env python
"""Why adapting with 5 tiles lost on LoveDA and DLRSD (descriptive, after the scores; results/five_draws/cause.json, READING.md).
Each class's change in IoU, split by its share of the labelled pixels in the five tiles: absent, under 3%, the rest. CPU.
  python scripts/five_draws_cause.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / 'benchmark')]
import evaluate as E             # noqa: E402
import five_draws as f           # noqa: E402
import prompt_stageb as sb       # noqa: E402
from fair_eval import load_tile  # noqa: E402

J = {}
for ds in f.DS:
    sp = E.split(ds)
    land, rows = np.array(sp['land_cover']), []
    for d in range(10):
        S = f.selection(ds, draw=d)
        ev, A = f.load(ds, d)
        n = sum(np.bincount(load_tile(S['files_cal'][t], 1)[1].ravel(), minlength=S['nc'] + 1)[1:S['nc'] + 1] for t in sb.cal_subset(S, 5)).astype(float)
        share = 100 * n[land] / n.sum()
        I = {a: E.iou(A[a].sum(0).astype(float))[land] for a in ('P_A', 'FT', 'LR')}
        row = dict(draw=d, absent=int((share == 0).sum()), rare=int(((share > 0) & (share < 3)).sum()), classes=len(land), share={sp['classes'][c]: float(x) for c, x in zip(land, share)})
        for a in ('FT', 'LR'):
            x = I[a] - I['P_A']
            row[a] = dict(total=float(E.miou(A[a], land) - E.miou(A['P_A'], land)), diou={sp['classes'][c]: float(v) for c, v in zip(land, x)},
                          **{k: float(np.nansum(x[m]) / len(land)) for k, m in (('absent', share == 0), ('rare', (share > 0) & (share < 3)), ('rest', share >= 3))})
            if abs(sum(row[a][k] for k in ('absent', 'rare', 'rest')) - row[a]['total']) > 0.02:
                raise SystemExit('the three parts do not add up: %s %d %s' % (ds, d, a))
        rows.append(row)
    J[ds] = rows
    new = rows[3:]
    print(ds, 'absent', [r['absent'] for r in rows], '| new draws, mean part of the change absent/rare/rest', {a: [round(float(np.mean([r[a][k] for r in new])), 2) for k in ('absent', 'rare', 'rest')] for a in ('FT', 'LR')})
b = [(r['share']['barren'], r['FT']['diou']['barren'], r['LR']['diou']['barren']) for r in J['loveda']]
print('LoveDA barren: share, FT, LR', [tuple(round(v, 1) for v in x) for x in b])
(f.RES / 'cause.json').write_text(json.dumps(J, indent=1))
