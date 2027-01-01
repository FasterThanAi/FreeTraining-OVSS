#!/usr/bin/env python
"""The supplement's two map figures at page size, each in two parts (the one-page versions of make_qual_fig.py and qual_ft.py were taller
than the page). Same tiles (read from the committed JSON, re-derived here and compared), same maps, same colours.   CPU:
    python scripts/fig_maps_supp.py --img loveda=DIR potsdam=DIR ...      -> paper_equal/fig_qual_{a,b}.pdf, fig_qual_ft_{a,b}.pdf"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
PARTS = dict(a=['loveda', 'potsdam', 'vaihingen'], b=['uavid', 'dlrsd'])


def rows_fused():
    import prompt_ceiling as pc
    from make_qual_fig import pick
    J = json.loads((ROOT / 'results/fusion_ext/qual_tiles.json').read_text())
    for ds in NAME:
        z = np.load(Path('~/fable_outputs/fusion_ext').expanduser() / ('maps_%s.npz' % ds))
        maps = {str(t): z['m%d' % i] for i, t in enumerate(z['tiles'])}
        med, p10, _ = pick(maps)
        if (med, p10) != (J[ds]['median'], J[ds]['p10']):
            raise SystemExit('tiles differ from the record: ' + ds)
        S = pc.selection(ds, draw=0)
        yield from ((ds, t, k, maps[t], S) for t, k in ((med, 'median'), (p10, '10th pct.')))


def rows_ft():
    from qual_ft import load_all, acc, pick
    J = json.loads((ROOT / 'results/qual_ft/qual_tiles.json').read_text())
    for ds, (S, per) in load_all('~/fable_outputs/qual_ft').items():
        sh = {t: np.stack([m[0].astype(np.int64), m[1].astype(np.int64), m[2].astype(np.int64) - 1]) for t, m in per.items()}
        ch = {t: (None if acc(m[1], m[2]) is None else acc(m[1], m[2]) - acc(m[0], m[2])) for t, m in sh.items()}
        med, p10 = pick(ch)
        if (med, p10) != (J[ds]['median'], J[ds]['p10']):
            raise SystemExit('tiles differ from the record: ' + ds)
        yield from ((ds, t, k, sh[t], S) for t, k in ((med, 'median'), (p10, '10th pct.')))


def draw(rows, titles, out, imgdir, panel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from PIL import Image
    import prompt_stageb as sb
    from make_qual_fig import palette, colour
    plt.rcParams.update({'font.family': 'serif', 'pdf.fonttype': 42})
    n, gap, left, top, leg = len(titles), 0.05, 0.38, 0.2, 1.3
    hs = [panel * m.shape[1] / m.shape[2] for _, _, _, m, _ in rows]
    hs2 = [max(h, 0.62) for h in hs]
    W, H = left + n * (panel + gap) + leg, top + sum(h + gap for h in hs2)
    fig, y = plt.figure(figsize=(W, H)), H - top
    for i, (ds, t, kind, m, S) in enumerate(rows):
        pal = palette(max(S['nc'], S['bg'] + 1), S['bg'])
        im = Image.open(sb.img_of(t, imgdir[ds])).convert('RGB').resize((m.shape[2], m.shape[1]))
        for j, pn in enumerate([np.asarray(im) / 255.0] + [colour(x, pal) for x in m]):
            ax = fig.add_axes([(left + j * (panel + gap)) / W, (y - hs[i]) / H, panel / W, hs[i] / H])
            ax.imshow(pn, interpolation='nearest', aspect='auto')
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=8, pad=3)
            if j == 0:
                ax.set_ylabel('%s\n%s' % (NAME[ds], kind), fontsize=7, labelpad=2)
        if kind == 'median':
            names = list(S['rec']['classes']) + (['undecided'] if S['bg'] >= len(S['rec']['classes']) else [])
            h = [Patch(color=pal[c], label=nm) for c, nm in enumerate(names)] + [Patch(color='k', label='no label')]
            fig.legend(handles=h, loc='upper left', bbox_to_anchor=((left + n * (panel + gap)) / W, y / H), fontsize=6.5 if len(h) < 12 else 5.5,
                       frameon=False, borderaxespad=0, handlelength=1, labelspacing=0.25 if len(h) < 12 else 0.12)
        y -= hs2[i] + gap
    fig.savefig(out, dpi=250)
    plt.close(fig)
    print('%s %.2f x %.2f in' % (out.name, W, H))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--img', nargs='+', required=True)
    imgdir = dict(x.split('=', 1) for x in p.parse_args().img)
    for stem, R, ti, pw in (('fig_qual', list(rows_fused()), ['image', 'no labels', 'tuned (25)', 'fused (25)', 'ground truth'], 1.06),
                            ('fig_qual_ft', list(rows_ft()), ['image', 'no labels', 'fine-tuned (25)', 'ground truth'], 1.2)):
        for part, D in PARTS.items():
            draw([r for r in R if r[0] in D], ti, ROOT / 'paper_equal' / ('%s_%s.pdf' % (stem, part)), imgdir, pw)
    print('FIG-MAPS-SUPP DONE (tiles equal the records)')
