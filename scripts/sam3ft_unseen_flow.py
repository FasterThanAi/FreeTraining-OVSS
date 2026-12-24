"""Where the pixels of never-labelled classes go: published SegEarth-OV3 vs SAM 3 fine-tuned without them.

Descriptive, CPU, recorded files only (written 25 Nov 2026 after phase P3; not a pre-registered prediction).
Inputs: Stage B's published arm P_U (`~/outputs/promptb/pub_<ds>_d<d>.npz`) and phase P3's FT_B
(`$SAM3FT_OUT/F_<ds>_d<d>_U.npz`, 200 tiles, the unseen classes ignored in training, their tau = published).
Confusion matrices: rows = ground truth, columns = prediction; column `bg` = discarded (catch-all / DLRSD sink).
For the pixels of the never-labelled classes (three draws pooled) it reports the share kept, given to a labelled
class, given to another never-labelled class, or discarded; and the share of labelled-class pixels the
never-labelled classes take. It cannot say whether a move comes from the never-labelled query's own score falling
or from a labelled class's score rising: that needs per-query scores (GPU).

  python scripts/sam3ft_unseen_flow.py selftest
  python scripts/sam3ft_unseen_flow.py run --json results/sam3ft/unseen_flow.json
"""
import argparse
import json
import os
import sys

import numpy as np

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
FT = os.path.join(os.environ.get('SAM3FT_OUT', os.path.expanduser('~/fable_outputs/sam3ft')), 'F_%s_d%d_U.npz')
PB = os.path.expanduser('~/outputs/promptb/pub_%s_d%d.npz')


def flow(C, U, real, bg):
    """C: pooled confusion (nc, ncp). Shares (%) of never-labelled pixels by outcome."""
    C = C.astype(float)
    seen = [c for c in real if c not in U]
    R = C[U]
    tot = R.sum()
    own = sum(C[c, c] for c in U)
    to_seen = R[:, seen].sum()
    to_other = sum(C[c, u] for c in U for u in U if u != c)
    disc = R[:, bg].sum() if bg not in U else 0.0
    return dict(kept=100 * own / tot, to_labelled=100 * to_seen / tot, to_other_unlabelled=100 * to_other / tot,
                discarded=100 * disc / tot, labelled_px_taken=100 * C[seen][:, U].sum() / C[seen].sum())


def iou_of(C, c):
    return C[c, c] / max(C[c].sum() + C[:, c].sum() - C[c, c], 1)


def run(js):
    out = {}
    for ds in DATASETS:
        S = {'P_U': 0, 'FT_U': 0}
        iou = {'P_U': [], 'FT_U': []}
        for d in range(3):
            f, p = np.load(FT % (ds, d)), np.load(PB % (ds, d))
            if list(f['ev']) != list(p['ev']):
                raise SystemExit('evaluation tiles differ: %s draw %d' % (ds, d))
            m = json.loads(str(f['meta']))
            U, real, bg = m['unseen'], m['real'], m['bg']
            for k, C in (('P_U', p['P_U']), ('FT_U', f['FT_B'])):
                Cs = C.sum(0).astype(float)
                S[k] = S[k] + Cs
                iou[k].append([iou_of(Cs, c) for c in U])
        r = dict(unseen=U, bg=bg)
        for k in S:
            r[k] = flow(S[k], U, real, bg)
            r[k]['per_class_iou'] = dict(zip(map(str, U), (100 * np.mean(np.array(iou[k]), axis=0)).round(2).tolist()))
        out[ds] = r
        print('%-9s' % ds + '  '.join('%s kept %.1f | to labelled %.1f | to other unlabelled %.1f | discarded %.1f | '
                                       'labelled px taken %.1f' % (k, r[k]['kept'], r[k]['to_labelled'],
                                                                  r[k]['to_other_unlabelled'], r[k]['discarded'],
                                                                  r[k]['labelled_px_taken']) for k in S))
    with open(js, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', js)


def selftest():
    # 3 classes + catch-all column 3; class 1 never labelled
    C = np.zeros((3, 4))
    C[0] = [8, 1, 0, 1]
    C[1] = [2, 5, 1, 2]
    C[2] = [0, 1, 9, 0]
    r = flow(C, [1], [0, 1, 2], 3)
    ok = (abs(r['kept'] - 50) < 1e-9 and abs(r['to_labelled'] - 30) < 1e-9 and abs(r['discarded'] - 20) < 1e-9
          and abs(r['to_other_unlabelled']) < 1e-9 and abs(r['labelled_px_taken'] - 100 * 2 / 20) < 1e-9
          and abs(iou_of(C, 1) - 5 / (10 + 7 - 5)) < 1e-9)
    print('SAM3FT-UNSEEN-FLOW-SELFTEST', 'PASS' if ok else 'FAIL', r)
    return 0 if ok else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'run'])
    ap.add_argument('--json', default='results/sam3ft/unseen_flow.json')
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == 'selftest' else run(a.json))
