#!/usr/bin/env python
"""Scene-bootstrap intervals for the change on never-labelled classes with CLIP as the base model (descriptive, 1 Jan 2027; the
pre-registered card, results/clip_base/SCORECARD.md, has only means). Same estimator as the card's other intervals
(fusion_ext.ci_diff: three draws, paired), on the never-labelled classes.   python scripts/clip_unlabelled_ci.py   (CPU)"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fusion_ext as fx  # noqa: E402

rec = json.loads((HERE.parent / 'results/clip_base/clip_base.json').read_text())['U_change']
out = {}
for ds in ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd'):
    Z = [np.load(Path('~/fable_outputs/clip_base').expanduser() / ('D_%s_d%d.npz' % (ds, d))) for d in range(3)]
    for p in range(3):
        U = json.loads(str(Z[0]['meta']))['parts'][str(p)]
        for k in ('FT_X', 'LR_X'):
            c = fx.ci_diff(ds, [([str(e) for e in z['ev']], z['U%d_%s' % (p, k)], z['U%d_P' % p]) for z in Z], U)
            r = rec[k]['%s|%d' % (ds, p)]
            if abs(c[0] - r) > 0.005:
                raise SystemExit('mean differs from the card: %s %d %s %.3f %.3f' % (ds, p, k, c[0], r))
            out.setdefault(k, {})['%s|%d' % (ds, p)] = [float(x) for x in c[:3]]
for k, v in out.items():
    print(k, 'mean below 0:', sum(x[0] < 0 for x in v.values()), ' interval below 0:', sum(x[2] < 0 for x in v.values()), 'of', len(v),
          {c: [round(y, 2) for y in x] for c, x in v.items() if x[2] >= 0})
(HERE.parent / 'results/clip_base/unlabelled_ci.json').write_text(json.dumps(out, indent=1))
print('CLIP-UNLABELLED-CI DONE (every mean equals the card)')
