#!/usr/bin/env python
"""Root cause of F5 / F6 (prereg/predict_spec_ft.md), descriptive, CPU, saved confusions only.

UAVid never-labelled unit (200 frames, road and vegetation never labelled): per-class IoU, where each never-labelled
class's predictions come from, and the unit's reproduction of the recorded fine-tune (sam3ft_anchor.json, arm FT).

    python scripts/spec_ft_diag.py [--out ~/fable_outputs/spec_ft] [--json results/spec_ft/f5_diag.json]
    python scripts/spec_ft_diag.py selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
NAMES = ['clutter', 'building', 'road', 'car', 'tree', 'vegetation', 'human']
DRAWS = [0, 1, 2]


def iou(C):
    tp = np.diag(C).astype(float)
    den = C.sum(0) + C.sum(1) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return 100 * tp / den


def flows(C, k):
    """row k: where ground-truth class k goes; col k: what predicted class k is made of (shares)."""
    return dict(gt_to={n: float(v) for n, v in zip(NAMES, C[k] / C[k].sum())},
                pred_from={n: float(v) for n, v in zip(NAMES, C[:, k] / C[:, k].sum())},
                pred_share_of_all=float(C[:, k].sum() / C.sum()))


def selftest():
    C = np.array([[8, 2], [1, 9]])
    v = iou(C)
    ok = abs(v[0] - 800 / 11) < 1e-9 and abs(v[1] - 900 / 12) < 1e-9
    f = flows(np.pad(C, ((0, 5), (0, 5))) + np.eye(7, dtype=int), 0)
    ok &= abs(sum(f['gt_to'].values()) - 1) < 1e-12 and abs(sum(f['pred_from'].values()) - 1) < 1e-12
    print('SPECFT-DIAG-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default='run')
    ap.add_argument('--out', default='~/fable_outputs/spec_ft')
    ap.add_argument('--json', default=str(REPO / 'results/spec_ft/f5_diag.json'))
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    U = Path(a.out).expanduser() / 'units'
    res = {}
    for arm in 'PD':
        r = res[arm] = {}
        for key, f in (('zero', 'A'), ('nU', 'B')):
            Cs = [np.load(U / f'uavid_{arm}_d{d}_{key}.npz')[f].sum(0).astype(float) for d in DRAWS]
            unseen = json.loads(str(np.load(U / f'uavid_{arm}_d0_{key}.npz')['meta'])).get('unseen', [2, 5])
            C = sum(Cs)
            v = iou(C)
            per_draw = [iou(c) for c in Cs]
            lab = [c for c in range(1, 7) if c not in unseen]
            r[key] = dict(iou={n: float(x) for n, x in zip(NAMES, v)},
                          never_per_draw=[float(np.mean(p[unseen])) for p in per_draw],
                          lab_per_draw=[float(np.mean(p[lab])) for p in per_draw],
                          flows={NAMES[k]: flows(C, k) for k in (2, 4, 5)})
        meta = [json.loads(str(np.load(U / f'uavid_{arm}_d{d}_nU.npz')['meta'])) for d in DRAWS]
        r['words'] = meta[0]['words']
        r['tau_mean'] = {n: float(x) for n, x in zip(NAMES, np.mean([m['tau'] for m in meta], 0))}
    rec = json.loads((REPO / 'results/sam3ft/sam3ft_anchor.json').read_text())['per']['uavid']
    ft = rec['per_class']['FT']
    res['record_FT'] = dict(never=float(np.mean([ft[c] for c in rec['U']])),
                            lab=float(np.mean([ft[c] for c in rec['real'] if c not in rec['U']])), U=rec['U'])
    Path(a.json).write_text(json.dumps(res, indent=1))
    for arm in 'PD':
        print(arm, 'FT(unit)', ' '.join('%s %.1f' % kv for kv in res[arm]['nU']['iou'].items()))
    print('record FT never %.2f lab %.2f' % (res['record_FT']['never'], res['record_FT']['lab']))


if __name__ == '__main__':
    main()
