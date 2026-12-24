"""CPU, descriptive (after the scorecard): how much of C3's failure (adapted CLIP below the small network) comes from the two
small-object classes, `car` and `human`? Same confusions and intervals as the scorecard; the classes are only left out of the mean.
    python scripts/clip_c3_cause.py --json results/clip_base/c3_cause.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clip_card as cc       # noqa: E402
import fusion_ext as fx      # noqa: E402

SMALL = {'car', 'human'}
ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='~/fable_outputs/clip_base')
ap.add_argument('--json', required=True)
a = ap.parse_args()
out = {}
for stage, n in ((1, 25), (2, 200)):
    for ds in ('potsdam', 'vaihingen', 'uavid'):
        Z = cc.load(Path(a.dir).expanduser(), ds, stage)
        if Z is None:
            continue
        real, cl = Z[0][1]['real'], Z[0][1]['classes']
        big = [c for c in real if cl[c] not in SMALL]
        S = [np.load(cc.STC / ('C_%s_d%d_n%d.npz' % (ds, d, n)))['SS'] for d in cc.DRAWS]
        for k in ('FT', 'LR'):
            r = {t: fx.ci_diff(ds, [(Z[i][2], Z[i][0]['%s_%d' % (k, n)], S[i]) for i in range(3)], c) for t, c in (('all', real), ('without_small', big))}
            out['%s_%s_%d' % (ds, k, n)] = r
            print('%-10s %s n=%-3d minus the network: all classes %s, without %s %s' % (ds, k, n, cc.fmt(r['all']), sorted(set(cl) & SMALL), cc.fmt(r['without_small'])))
Path(a.json).write_text(json.dumps(out, indent=1))
