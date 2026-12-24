#!/usr/bin/env python
"""Descriptive (not pre-registered): part V (classes never labelled at 25 tiles). For every unit, dataset and draw,
the fitted fusion weight alpha (alpha = 0 makes every rule equal the reference) and, on the near-synonym unit, the
IoU of the held class and of its labelled partner under the reference, neutral and gated rules (pooled confusion of
the 300 evaluation tiles).

  python scripts/v_diag.py --out ~/fable_outputs/unseen25 --json results/unseen25/v_diag.json
  python scripts/v_diag.py selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

DS = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')


def k_ok(kv):
    return not isinstance(kv[1], list)


def iou(C, k):
    tp = C[k, k]
    den = C[k].sum() + C[:, k].sum() - tp
    return float(100 * tp / den) if den else float('nan')


def selftest():
    C = np.zeros((3, 4), np.int64)
    C[0, 0], C[0, 1], C[1, 1], C[2, 3] = 6, 2, 4, 5
    assert abs(iou(C, 0) - 75.0) < 1e-9 and abs(iou(C, 1) - 100 * 4 / 6) < 1e-9 and iou(C, 2) == 0.0
    print('V-DIAG-SELFTEST PASS')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        return selftest()
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--json', required=True)
    p.add_argument('--plan', default=str(Path(__file__).resolve().parent.parent / 'results/unseen25/plan.json'))
    a = p.parse_args()
    d_out = Path(a.out).expanduser()
    plan = json.loads(Path(a.plan).read_text())
    rec = {'note': 'descriptive, not pre-registered; IoU on the 300 evaluation tiles of each draw', 'draws': {}}
    for unit in ('third', 'syn'):
        for ds in DS:
            for d in range(3):
                z = np.load(d_out / ('V_%s_%s_d%d.npz' % (unit, ds, d)), allow_pickle=True)
                meta = json.loads(str(z['meta']))
                r = dict(alpha=meta['alpha'])
                # root cause (15 Nov): labelled classes that lose > 3 IoU under the neutral rule, and where they go
                R_, K_ = z['R_U'].sum(0), z['U_keep'].sum(0)
                cls = meta['classes']
                r['losses'] = [dict(cls=cls[k], ref=iou(R_, k), keep=iou(K_, k),
                                    to={(cls[t] if t < len(cls) else 'catch-all'): float(100 * K_[k, t] / K_[k].sum())
                                        for t in np.argsort(-K_[k])[:2]})
                               for k in meta['real'] if k not in meta['unseen'] and iou(K_, k) - iou(R_, k) < -3]
                if unit == 'syn':
                    for arm, k in (('ref', 'R_U'), ('keep', 'U_keep'), ('gate', 'U_gate')):
                        C = z[k].sum(0)
                        r['partner_' + arm] = iou(C, plan[ds]['partner'])
                        r['held_' + arm] = iou(C, plan[ds]['held'])
                rec['draws']['%s|%s|%d' % (unit, ds, d)] = r
                print(unit, ds, d, ' '.join('%s %.2f' % kv for kv in r.items() if k_ok(kv)), '| losses:', '; '.join('%s %.1f->%.1f to %s' % (x['cls'], x['ref'], x['keep'], max(x['to'], key=x['to'].get)) for x in r['losses']))
    al = [v['alpha'] for v in rec['draws'].values()]
    rec['alpha_zero'] = [k for k, v in rec['draws'].items() if v['alpha'] == 0]
    rec['n_draws'] = len(al)
    Path(a.json).write_text(json.dumps(rec, indent=1))
    print('alpha = 0 in %d of %d unit-dataset-draws: %s' % (len(rec['alpha_zero']), len(al), rec['alpha_zero']))


if __name__ == '__main__':
    main()
