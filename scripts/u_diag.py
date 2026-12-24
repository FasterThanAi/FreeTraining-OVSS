#!/usr/bin/env python
"""Descriptive diagnosis of part U (prereg/predict_fusion_ext.md; not a prediction, no new rule): per-class IoU of the
reference and of the neutral rule, and where each true class's pixels go, from the stored per-tile confusions.

  python scripts/u_diag.py --dir ~/fable_outputs/fusion_ext --json results/fusion_ext/u_diag.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def iou(c):
    nc = c.shape[0]
    tp = np.diag(c[:, :nc]).astype(float)
    den = c.sum(1) + c.sum(0)[:nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100 * tp / den, np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--json', required=True)
    a = p.parse_args()
    d = Path(a.dir).expanduser()
    out = {}
    for ds in ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']:
        C, meta = {}, None
        for k in range(3):
            z = np.load(d / ('U_%s_d%d.npz' % (ds, k)))
            meta = json.loads(str(z['meta']))
            for arm in ('R_U', 'U_keep'):
                C[arm] = C.get(arm, 0) + z[arm].sum(0).astype(np.int64)
        cls, U = meta['classes'], meta['unseen']
        rec = dict(classes=cls, unseen=U, iou={arm: [None if np.isnan(x) else float(x) for x in iou(C[arm])] for arm in C},
                   share={arm: (100 * C[arm] / C[arm].sum(1, keepdims=True)).round(2).tolist() for arm in C})
        # the labelled class that loses most, and the class that takes its pixels under the neutral rule
        seen = [c for c in meta['real'] if c not in U]
        drop = {c: rec['iou']['U_keep'][c] - rec['iou']['R_U'][c] for c in seen}
        worst = min(drop, key=drop.get)
        sh = np.array(rec['share']['U_keep'])[worst]
        to = int(np.argmax([sh[j] if j != worst else -1 for j in range(len(sh))]))
        rec['worst'] = dict(cls=cls[worst], drop=float(drop[worst]), iou_ref=rec['iou']['R_U'][worst],
                            iou_keep=rec['iou']['U_keep'][worst], to=cls[to] if to < len(cls) else 'sink',
                            to_unseen=to in U, share_keep=float(sh[to]), share_ref=float(np.array(rec['share']['R_U'])[worst][to]))
        out[ds] = rec
        w = rec['worst']
        print('%s: labelled class losing most %s %+.1f (%.1f -> %.1f); %.1f%% of its pixels go to %s%s (reference %.1f%%)' % (
            ds, w['cls'], w['drop'], w['iou_ref'], w['iou_keep'], w['share_keep'], w['to'],
            ' (unlabelled)' if w['to_unseen'] else '', w['share_ref']))
    Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
