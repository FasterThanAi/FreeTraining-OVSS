"""Cells with a third of the classes unlabelled (draw 0, 25 tiles): frozen memory against the recorded fine-tune units of the paper (three training runs)."""
import json
from pathlib import Path

import numpy as np

B = Path('~/fable_outputs').expanduser()


def unit(ds, p, seed):
    d = B / 'sam3ft_anchor25' if p == 1 and seed == 0 else B / 'held' / ('ft_p%d_o%d' % (p, seed))
    z = np.load(d / ('Y_FT_%s_d0.npz' % ds))
    return json.loads(str(z['meta'])), z


def cells(ds, J, D, z, iou, boot):
    out, real = [], J['land_cover']
    for p in range(3):
        U, L = real[p::3], [c for c in real if c not in real[p::3]]
        m, d, FT, DX = z['d0_U%d' % p], z['d0_U%dD' % p], [], []
        for s in (0, 1000, 2000):
            meta, y = unit(ds, p, s)
            if meta['U'] != U or list(y['ev']) != list(D['ev']) or sorted(meta['cal']) != sorted(D['n25']):
                raise SystemExit('G-unit: %s group %d seed %d is another unit' % (ds, p, s))
            FT.append(y['X']), DX.append(y['DX'])
        P = y['PA']
        same = all(np.array_equal(d[:, :, u], P[:, :, u]) for u in U)
        ev = [D['ev']] * 3
        out.append(dict(ds=ds, group=p, names=[J['classes'][u] for u in U], zero=round(float(iou(P.sum(0), U)), 2), memory=round(float(iou(m.sum(0), U)), 2), ft=round(float(np.mean([iou(f.sum(0), U) for f in FT])), 2),
                        mem_ft=boot([m] * 3, FT, ev, ds, U), mem_zero=boot([m], [P], ev[:1], ds, U), lab_defer=boot([d] * 3, DX, ev, ds, L), lab_mem_zero=boot([d], [P], ev[:1], ds, L), defer_exact=bool(same)))
    return out
