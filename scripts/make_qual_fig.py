#!/usr/bin/env python
"""Qualitative figure for the equal-label paper (prereg/predict_fusion_ext.md, part K maps). Per dataset, the draw-0
evaluation tile at the median of the per-tile change in pixel accuracy (fused minus tuned), and the tile at the 10th
percentile (a failure case). No tile is picked by eye.

  python scripts/make_qual_fig.py --maps ~/fable_outputs/fusion_ext --out paper_equal/fig_qual.png \
      --json results/fusion_ext/qual_tiles.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')


def pick(maps):
    """maps: {tile: (4, H, W)} = zero-label, tuned, fused, ground truth (-1 = unlabelled). Returns the median and
    10th-percentile tiles of fused-minus-tuned pixel accuracy, and every tile's change."""
    ch = {}
    for t, m in maps.items():
        g = m[3]
        lab = g >= 0
        if not lab.any():
            continue
        ch[t] = float((m[2][lab] == g[lab]).mean() - (m[1][lab] == g[lab]).mean())
    ts = sorted(ch, key=lambda t: (ch[t], t))
    v = np.array([ch[t] for t in ts])
    med = ts[int(np.argmin(np.abs(v - np.median(v))))]
    p10 = ts[int(np.argmin(np.abs(v - np.percentile(v, 10))))]
    return med, p10, ch


def palette(n, bg):
    """One colour per class; the catch-all (or DLRSD's undecided sink) is light grey, unlabelled ground truth black."""
    import matplotlib
    cm = matplotlib.colormaps['tab20']
    cols = [cm(i)[:3] for i in range(20) if i not in (14, 15)]
    pal = np.array([cols[i % len(cols)] for i in range(n)])
    pal[bg] = (0.85, 0.85, 0.85)
    return pal


def colour(lbl, pal, bg_col=(0, 0, 0)):
    out = np.zeros(lbl.shape + (3,))
    for c in range(len(pal)):
        out[lbl == c] = pal[c]
    out[(lbl < 0) | (lbl >= len(pal))] = bg_col
    return out


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import prompt_ceiling as pc
    import prompt_stageb as sb
    p = argparse.ArgumentParser()
    p.add_argument('--maps', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--json', required=True)
    p.add_argument('--img', nargs='*', default=[], help='ds=DIR for the evaluation images')
    a = p.parse_args()
    imgdir = dict(x.split('=', 1) for x in a.img)
    rows, rec = [], {}
    for ds in DATASETS:
        f = Path(a.maps).expanduser() / ('maps_%s.npz' % ds)
        if not f.is_file():
            continue
        z = np.load(f)
        maps = {str(t): z['m%d' % i] for i, t in enumerate(z['tiles'])}
        med, p10, ch = pick(maps)
        S = pc.selection(ds, draw=0)
        k0 = Path(a.maps).expanduser() / ('K_%s_d0.npz' % ds)
        alpha = json.loads(str(np.load(k0)['meta']))['alphas']['S'] if k0.is_file() else None
        rec[ds] = dict(median=med, p10=p10, change_median=ch[med], change_p10=ch[p10], n=len(ch),
                       classes=S['rec']['classes'], bg=S['bg'], alpha_draw0=alpha)
        for t, kind in ((med, 'median'), (p10, '10th pct.')):
            rows.append((ds, t, kind, maps[t], S))
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(len(rows), 6, figsize=(11.6, 2.05 * len(rows)),
                           gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1, 0.62]))
    ax = np.atleast_2d(ax)
    for i, (ds, t, kind, m, S) in enumerate(rows):
        pal = palette(max(S['nc'], S['bg'] + 1), S['bg'])
        try:
            im = np.asarray(Image.open(sb.img_of(t, imgdir[ds])).convert('RGB'))
            im = np.asarray(Image.fromarray(im).resize((m.shape[2], m.shape[1])))
        except (KeyError, SystemExit):
            im = np.zeros(m.shape[1:] + (3,))
        panels = [im / 255.0 if im.max() > 1 else im] + [colour(m[j], pal) for j in (0, 1, 2, 3)]
        for j, pn in enumerate(panels):
            ax[i, j].imshow(pn)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
        ax[i, 0].set_ylabel('%s\n%s' % (NAME[ds], kind), fontsize=8)
        ax[i, 5].axis('off')
        if kind == 'median':
            names = list(S['rec']['classes']) + (['undecided'] if S['bg'] >= len(S['rec']['classes']) else [])
            hs = [Patch(color=pal[c], label=nm) for c, nm in enumerate(names)] + [Patch(color='k', label='no label')]
            ax[i, 5].legend(handles=hs, loc='upper left', fontsize=6, frameon=False, borderaxespad=0,
                            ncol=2 if len(hs) > 9 else 1, handlelength=1, columnspacing=0.6)
    for j, tt in enumerate(['image', 'no labels', 'tuned (25)', 'fused (25)', 'ground truth', '']):
        ax[0, j].set_title(tt, fontsize=9)
    plt.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.out, dpi=150)
    Path(a.json).write_text(json.dumps(rec, indent=1))
    for ds, r in rec.items():
        print('%s: median tile %s (%+.3f), 10th percentile %s (%+.3f), of %d; alpha on draw 0: %s' % (
            ds, r['median'], r['change_median'], r['p10'], r['change_p10'], r['n'], r['alpha_draw0']))


if __name__ == '__main__':
    main()
