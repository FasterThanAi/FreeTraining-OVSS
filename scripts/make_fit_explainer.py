#!/usr/bin/env python3
"""Figures and numbers for docs/fit_explainer/fit_explainer.tex (how the per-class threshold and scale are fitted).

Everything real comes from the recorded Potsdam SegEarth-OV3 fair-eval record (draw 0) and its caches, through the
same functions the experiments use; the label-budget table is parsed from results/pointbudget/SCORECARD.md. The toy
examples are invented on purpose (they are labelled as toys) and their tables are computed here, not typed.

  python scripts/make_fit_explainer.py            # CPU, about 2 minutes; writes docs/fit_explainer/{numbers.tex,*.pdf}
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
OUT = REPO / 'docs' / 'fit_explainer'
DS = 'potsdam'


def toy_threshold():
    """Ten pixels the model called `water`: (score, truly water?)."""
    px = [(0.90, 1), (0.80, 1), (0.70, 1), (0.60, 0), (0.50, 1), (0.40, 0), (0.30, 1), (0.20, 0), (0.10, 0), (0.05, 0)]
    rows = []
    for tau in (0.05, 0.25, 0.45, 0.65, 0.85):
        keep = [(s, t) for s, t in px if s >= tau]
        tp = sum(t for _, t in keep)
        fp = len(keep) - tp
        fn = sum(t for _, t in px) - tp
        rows.append((tau, len(keep), tp, fp, fn, tp / (tp + fp + fn)))
    return px, rows


def toy_scale():
    """Six pixels, two classes: (tree score, grass score, truth)."""
    px = [(0.40, 0.45, 'tree'), (0.42, 0.50, 'tree'), (0.38, 0.44, 'tree'), (0.60, 0.30, 'tree'),
          (0.30, 0.55, 'grass'), (0.40, 0.50, 'grass')]
    out = {}
    for w in (1.0, 1.3):
        pred = ['tree' if w * t > g else 'grass' for t, g, _ in px]
        iou = {}
        for c in ('tree', 'grass'):
            tp = sum(p == c and y == c for p, (_, _, y) in zip(pred, px))
            fp = sum(p == c and y != c for p, (_, _, y) in zip(pred, px))
            fn = sum(p != c and y == c for p, (_, _, y) in zip(pred, px))
            iou[c] = tp / (tp + fp + fn)
        out[w] = (pred, iou)
    return px, out


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile, cache_stride
    from point_budget import NB, iou_curves, fit_tau_fast, whist, wgrid

    OUT.mkdir(parents=True, exist_ok=True)
    S = pc.selection(DS, str(REPO / 'results' / 'fair'), '~/outputs/resolve_hist', draw=0)
    rec, nc, bg, real, s0 = S['rec'], S['nc'], S['bg'], S['real'], S['s0']
    names = rec['classes']
    kc = S['k'] if not S['sep'] else int(rec['grid_stride']) // cache_stride(S['cal_cache'])
    cals = sorted(S['cal'])
    H = sum(pc.hist_of(*load_tile(S['files_cal'][s], kc)).astype(np.int64) for s in cals)
    tb, obj_b = fit_tau_fast(H, bg)
    assert np.allclose(tb, s0['tau_b']), 'the threshold fit does not reproduce the record'
    I = iou_curves(H, real)                                   # (NB + 1, classes)
    taus = np.arange(NB + 1) / NB
    cols = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#7f7f7f']
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for j, c in enumerate(real):
        ax.plot(taus, I[:, j], color=cols[j], lw=1.8, label=names[c])
        ax.plot([tb[c]], [I[int(round(tb[c] * NB)), j]], 'o', color=cols[j], ms=7)
    ax.axvline(S['tau'], color='k', ls='--', lw=1)
    ax.text(S['tau'] + 0.01, 95, 'published threshold', fontsize=8)
    ax.set_xlabel('threshold of the class'); ax.set_ylabel('IoU of the class (%)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 100); ax.legend(fontsize=8, ncol=1, loc='upper right'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'fig_tau.pdf'); plt.close(fig)

    # ---- the scale: the record's lever-2 subsample of this draw's calibration tiles
    sub = sb.subsamples(S, rec)
    Sx = np.concatenate([sub[s][0] for s in cals if s in sub])
    Gx = np.concatenate([sub[s][1] for s in cals if s in sub]).astype(np.int64) - 1
    tree, grass = names.index('tree'), names.index('grass')
    grid = wgrid()
    objs, it, ig = [], [], []
    for cand in grid:
        w = np.ones(nc); w[tree] = cand
        Hw = whist(Sx, Gx, w, nc)
        t, o = fit_tau_fast(Hw, bg)
        Iw = iou_curves(Hw, real)
        objs.append(o)
        it.append(Iw[int(round(t[tree] * NB)), real.index(tree)])
        ig.append(Iw[int(round(t[grass] * NB)), real.index(grass)])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(grid, it, 'o-', color=cols[real.index(tree)], label='tree IoU')
    ax.plot(grid, ig, 's-', color=cols[real.index(grass)], label='grass IoU')
    ax.plot(grid, objs, 'k^-', lw=2, label='mean IoU of the five classes')
    ax.set_xscale('log'); ax.set_xticks(grid); ax.set_xticklabels(['%.2f' % g for g in grid], fontsize=7)
    ax.minorticks_off()
    ax.set_xlabel('multiplier on the tree score (all other classes kept at 1)'); ax.set_ylabel('IoU (%)')
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'fig_scale.pdf'); plt.close(fig)
    best = int(np.argmax(objs))

    # ---- numbers
    M = []

    def mac(name, val):
        M.append('\\newcommand{\\%s}{%s}' % (name, val))

    mac('fxNcal', len(cals)); mac('fxNev', len(S['ev'])); mac('fxTauPub', '%.2f' % S['tau'])
    mac('fxGridSteps', NB + 1); mac('fxWsteps', len(grid)); mac('fxWmin', '%.2f' % grid[0]); mac('fxWmax', '%.2f' % grid[-1])
    mac('fxNclasses', len(real)); mac('fxNparams', 2 * len(real))
    mac('fxWgridList', ', '.join('%.2f' % g for g in grid))
    mac('fxTreeOneObj', '%.1f' % objs[int(np.argmin(np.abs(grid - 1)))]); mac('fxTreeBestW', '%.2f' % grid[best])
    mac('fxTreeBestObj', '%.1f' % objs[best])
    mac('fxTreeOneIoU', '%.1f' % it[int(np.argmin(np.abs(grid - 1)))]); mac('fxTreeBestIoU', '%.1f' % it[best])
    for k_, key in (('A', 'A_land'), ('B', 'B_land'), ('C', 'C_land')):
        mac('fxLand' + k_, '%.1f' % s0[key])
    rows = []
    for c in real:
        rows.append('%s & %.2f & %.3f & %.2f & %.3f & %.1f & %.1f & %.1f \\\\' % (
            names[c], S['tau'], s0['tau_b'][c], s0['w'][c], s0['tau_c'][c], s0['A'][c], s0['B'][c], s0['C'][c]))
    M.append('\\newcommand{\\fxParamRows}{%s}' % '\n'.join(rows))
    px, trows = toy_threshold()
    M.append('\\newcommand{\\fxToyPixels}{%s}' % ' & '.join('%.2f' % s for s, _ in px))
    M.append('\\newcommand{\\fxToyTruth}{%s}' % ' & '.join('yes' if t else 'no' for _, t in px))
    M.append('\\newcommand{\\fxToyRows}{%s}' % '\n'.join(
        '%.2f & %d & %d & %d & %d & %d/%d = %.2f \\\\' % (t, k, tp, fp, fn, tp, tp + fp + fn, v)
        for t, k, tp, fp, fn, v in trows))
    mac('fxToyBest', '%.2f' % max(trows, key=lambda r: r[-1])[0])
    px2, sc = toy_scale()
    M.append('\\newcommand{\\fxToyScaleRows}{%s}' % '\n'.join(
        '%d & %.2f & %.2f & %s & %s & %.2f & %s \\\\' % (i + 1, t, g, y, sc[1.0][0][i], 1.3 * t, sc[1.3][0][i])
        for i, (t, g, y) in enumerate(px2)))
    for w, tag in ((1.0, 'One'), (1.3, 'Up')):
        mac('fxToyTree' + tag, '%.2f' % sc[w][1]['tree']); mac('fxToyGrass' + tag, '%.2f' % sc[w][1]['grass'])
        mac('fxToyMean' + tag, '%.2f' % np.mean(list(sc[w][1].values())))
    # ---- label budget, parsed from the generated point-budget scorecard
    txt = (REPO / 'results' / 'pointbudget' / 'SCORECARD.md').read_text()
    lab = []
    for ds in ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd'):
        sec = txt.split('## %s\n' % ds)[1].split('\n## ')[0]
        v = {}
        for arm in ('D5', 'D25', 'D200'):
            m = re.search(r'^\| %s \| \d+ \| ([+-][\d.]+) \| ([+-][\d.]+) ' % arm, sec, re.M)
            v[arm] = (m.group(1), m.group(2))
        lab.append('%s & %s & %s & %s & %s & %s & %s \\\\' % (ds, v['D5'][0], v['D25'][0], v['D200'][0],
                                                              v['D5'][1], v['D25'][1], v['D200'][1]))
    M.append('\\newcommand{\\fxLabelRows}{%s}' % '\n'.join(x.replace('-', '$-$').replace('+', '$+$') for x in lab))
    (OUT / 'numbers.tex').write_text('% generated by scripts/make_fit_explainer.py; do not edit\n' + '\n'.join(M) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
