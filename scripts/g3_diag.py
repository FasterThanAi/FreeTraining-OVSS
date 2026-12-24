#!/usr/bin/env python
"""Descriptive (not pre-registered): why the network alone collapses in part G3 (LoveDA labels from one region).
Root-cause check requested 15 Nov: is it our code, or the labels? For each draw: the class shares of the 25 labelled
tiles (region vs Stage C's random 25 tiles of the same draw) and the network-alone IoU per class, both on the
evaluation tiles of G3 and, for the random draw, Stage C's own.

  python scripts/g3_diag.py --loveda ~/data/loveda --json results/label_curve/g3_diag.json
  python scripts/g3_diag.py selftest
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

NAMES = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural']
LC = Path('~/fable_outputs/label_curve').expanduser()
PCD = Path('~/outputs/promptc').expanduser()


def iou(C, k):
    tp = C[k, k]
    den = C[k].sum() + C[:, k].sum() - tp
    return float(100 * tp / den) if den else float('nan')


def shares(tiles, gt_of):
    h = np.zeros(8, np.int64)
    for t in tiles:
        h += np.bincount(gt_of(str(t)).ravel(), minlength=8)[:8]
    tot = h[1:].sum()                         # LoveDA masks: 0 no-data, 1..7 = background..agricultural
    return {NAMES[i - 1]: float(100 * h[i] / tot) for i in range(1, 8)}


def selftest():
    C = np.array([[5, 0], [5, 10]])
    assert abs(iou(C, 0) - 50.0) < 1e-9 and abs(iou(C, 1) - 100 * 10 / 15) < 1e-9
    s = shares(['a'], lambda t: np.array([[1, 2], [2, 0]]))
    assert abs(s['background'] - 100 / 3) < 1e-9 and abs(s['building'] - 200 / 3) < 1e-9
    print('G3-DIAG-SELFTEST PASS')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        return selftest()
    p = argparse.ArgumentParser()
    p.add_argument('--loveda', required=True)
    p.add_argument('--json', required=True)
    a = p.parse_args()
    from PIL import Image
    root = Path(a.loveda).expanduser() / 'Val'

    def gt_of(t):
        for dom in ('Rural', 'Urban'):
            f = root / dom / 'masks_png' / (t + '.png')
            if f.is_file():
                return np.array(Image.open(f))
        raise SystemExit('no mask for %s' % t)
    rec = {'note': 'descriptive, not pre-registered; class shares of labelled pixels (%), network-alone IoU',
           'draws': {}}
    for d in range(3):
        zr = np.load(LC / ('R_loveda_d%d_n25.npz' % d), allow_pickle=True)
        mr = json.loads(str(zr['meta']))
        zc = np.load(PCD / ('C_loveda_d%d_n25.npz' % d), allow_pickle=True)
        mc = json.loads(str(zc['meta']))
        real = mr['real']
        r = dict(region=mr['region'],
                 region_share=shares(mr['students']['f']['tiles'], gt_of),
                 random_share=shares(mc['students']['f']['tiles'] if 'f' in mc['students'] else
                                     sorted(set(mc['halves'][0]) | set(mc['halves'][1])), gt_of),
                 region_net=({NAMES[k]: iou(zr['SS'].sum(0), k) for k in real}),
                 random_net=({NAMES[k]: iou(zc['SS'].sum(0), k) for k in real}))
        rec['draws'][str(d)] = r
        print('draw %d (region %d)' % (d, r['region']))
        for k in real:
            n = NAMES[k]
            print('   %-12s share region %5.1f%% random %5.1f%% | network IoU region %5.1f random %5.1f' % (
                n, r['region_share'][n], r['random_share'][n], r['region_net'][n], r['random_net'][n]))
    xs = [(v['region_share'][n], v['region_net'][n]) for v in rec['draws'].values() for n in NAMES[1:]]
    from scipy.stats import spearmanr
    rec['spearman_share_vs_region_net'] = float(spearmanr([x for x, _ in xs], [y for _, y in xs]).correlation)
    low = [(dd, n) for dd, v in rec['draws'].items() for n in NAMES[1:] if v['region_share'][n] < 2.5]
    rec['rare_classes'] = [dict(draw=dd, cls=n, share=rec['draws'][dd]['region_share'][n],
                                net=rec['draws'][dd]['region_net'][n]) for dd, n in low]
    Path(a.json).write_text(json.dumps(rec, indent=1))
    print('rank correlation, labelled share vs network IoU (18 class-draws): %.2f' % rec['spearman_share_vs_region_net'])


if __name__ == '__main__':
    main()
