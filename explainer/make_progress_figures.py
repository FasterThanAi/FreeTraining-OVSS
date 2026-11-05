"""Figures for explainer/progress_report.tex (research progress, 10 Oct - 5 Nov 2026).

Where a structured results file exists it is read directly (label-value curves, batch orders).
Every other number is copied from the results file named beside it; nothing is invented and
nothing is computed from a cache (the caches live on the workstation).

    python explainer/make_progress_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle            # noqa: E402
import numpy as np                                                  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'progress_figs'
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
VIOLET, RED, YELLOW = '#6250d6', '#e34948', '#eda100'
GREY, INK, INK2, GRID = '#9a9893', '#0b0b0b', '#52514e', '#e4e3df'
PALE = '#f1f0ec'

plt.rcParams.update({
    'font.size': 9.5, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 10.5, 'axes.titleweight': 'bold', 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'lines.linewidth': 2,
})


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ timeline
def timeline():
    """Work streams after 10 Oct, from the dates in CLAUDE.md and the results files."""
    rows = [
        ('Student line closed', 10, 12, GREY),
        ('Equal-calibration evaluation', 12, 15, BLUE),
        ('Directions A, B, G', 17, 17.9, GREY),
        ('Tile context and spillover', 18, 22.9, ORANGE),
        ('Audit wave 2 (RSCLIP)', 28, 30, BLUE),
        ('GSD and GID', 25, 33, VIOLET),
        ('Label value and price list', 31, 33, AQUA),
        ('Calibration draws, LoveDA blocks', 32, 34, AQUA),
        ('Statistical checks, reviews v3-v5', 34, 36, INK2),
        ('ConInfer batch orders (A2)', 35, 36, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, (lab, s, e, c) in enumerate(rows[::-1]):
        ax.barh(i, e - s, left=s, height=0.55, color=c, alpha=0.9)
        ax.text(s - 0.2, i, lab, ha='right', va='center', fontsize=8.5, color=INK)
    ticks = [10, 13, 17, 20, 23, 27, 31, 33, 36]
    labels = ['10 Oct', '13 Oct', '17 Oct', '20 Oct', '23 Oct', '27 Oct', '31 Oct', '2 Nov', '5 Nov']
    ax.set_xticks(ticks, labels)
    ax.set_yticks([])
    ax.set_xlim(2, 37)
    ax.grid(axis='y', visible=False)
    ax.spines['left'].set_visible(False)
    save(fig, 'p00_timeline')


# ------------------------------------------------------------------ protocol diagram
def protocol():
    fig, ax = plt.subplots(figsize=(10, 2.7))
    ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 2.7)
    boxes = [
        (0.1, 'Method X\nas published\n(its own tau, prompts)', '#f1f0ec', 'rung A'),
        (2.55, '200 labelled tiles\n(same draw for\nevery method)', '#e3eefb', 'shared budget'),
        (5.0, 'Fit one threshold\nper class\n(lever 1)', '#fde9df', 'rung B'),
        (7.45, '+ one score scale\nper class\n(lever 2)', '#fde9df', 'rung C'),
    ]
    for x, t, c, tag in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.75), 2.2, 1.35, boxstyle='round,pad=0.05', fc=c, ec=GREY))
        ax.text(x + 1.1, 1.42, t, ha='center', va='center', fontsize=9, color=INK)
        ax.text(x + 1.1, 0.45, tag, ha='center', va='center', fontsize=8.5, color=INK2,
                style='italic')
    for x in (2.33, 4.78, 7.23):
        ax.annotate('', xy=(x + 0.2, 1.42), xytext=(x - 0.02, 1.42),
                    arrowprops=dict(arrowstyle='->', color=INK2, lw=1.4))
    ax.text(5, 2.45, 'Every method is scored on the same held-out tiles at A and at C; '
            'the ranking at A is the published one, the ranking at C the equal-budget one.',
            ha='center', fontsize=8.5, color=INK2)
    save(fig, 'p01_protocol')


# ------------------------------------------------------------------ fair evaluation slopes
def fair_slopes():
    """prereg/predict_realistic_eval.md outcome tables (land cover, mean of 3 draws)."""
    data = {
        'LoveDA': {'SegEarth-OV3': (47.68, 49.89), 'SegEarth-OV': (38.17, 44.47),
                   'SCLIP': (34.71, 41.87), 'ClearCLIP': (34.20, 41.64), 'GEM': (34.97, 41.63),
                   'ConInfer': (39.11, 41.09), 'NACLIP': (33.77, 40.95),
                   'MaskCLIP': (28.55, 35.25), 'vanilla': (27.71, 34.15)},
        'Potsdam': {'SegEarth-OV3': (65.98, 72.29), 'ProC-SAM3': (66.60, 72.08),
                    'SegEarth-OV': (53.38, 59.12), 'ConInfer': (53.33, 57.33),
                    'SCLIP': (48.81, 55.91), 'GEM': (47.47, 55.77), 'NACLIP': (46.60, 55.61),
                    'ClearCLIP': (47.52, 55.53), 'MaskCLIP': (40.20, 49.85),
                    'vanilla': (38.31, 45.75)},
        'Vaihingen': {'SegEarth-OV3': (71.62, 74.15), 'SegEarth-OV': (32.51, 45.19),
                      'NACLIP': (31.71, 40.11), 'GEM': (30.70, 40.02), 'SCLIP': (30.12, 39.67),
                      'ClearCLIP': (29.76, 39.26), 'MaskCLIP': (28.78, 37.31),
                      'vanilla': (23.25, 29.43)},
        'DLRSD': {'SegEarth-OV3': (37.90, 43.74), 'SegEarth-OV': (30.75, 35.58),
                  'NACLIP': (27.71, 32.08), 'GEM': (28.83, 33.39), 'SCLIP': (28.20, 33.03),
                  'ClearCLIP': (27.92, 32.90), 'MaskCLIP': (21.44, 24.95),
                  'vanilla': (23.54, 28.72)},
        'UAVid': {'SegEarth-OV3': (57.15, 64.82), 'SegEarth-OV': (38.39, 41.44),
                  'NACLIP': (33.79, 39.42), 'SCLIP': (34.72, 39.20), 'GEM': (34.38, 38.77),
                  'ClearCLIP': (33.13, 38.32), 'MaskCLIP': (30.06, 37.49),
                  'vanilla': (19.44, 26.66)},
    }
    col = {'SegEarth-OV3': ORANGE, 'ProC-SAM3': YELLOW, 'ConInfer': VIOLET, 'SegEarth-OV': BLUE}
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 4.0), sharey=False)
    for ax, (ds, d) in zip(axes, data.items()):
        for m, (a, c) in d.items():
            colr = col.get(m, GREY)
            lw = 2.0 if m in col else 1.1
            ax.plot([0, 1], [a, c], '-o', color=colr, lw=lw, ms=3.5)
        ax.set_xticks([0, 1], ['A\npublished', 'C\nequal budget'])
        ax.set_xlim(-0.2, 1.2)
        ax.set_title(ds)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('land-cover mIoU')
    handles = [plt.Line2D([], [], color=c, lw=2) for c in col.values()]
    handles.append(plt.Line2D([], [], color=GREY, lw=1.1))
    fig.legend(handles, list(col) + ['older CLIP methods'], loc='lower center', ncol=5,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, 'p02_fair_slopes')


# ------------------------------------------------------------------ challenger audit
def audit():
    """AUDIT_*_RESULTS.md, B50_TRAINSPLIT_RESULTS.md, results/audit_wave2/SCORECARD.md."""
    rows = [
        ('ProC-SAM3 vs SegEarth-OV3, LoveDA', -0.58, -0.42),
        ('ProC-SAM3 vs SegEarth-OV3, Potsdam', +0.56, -0.27),
        ('ConInfer (b8) vs SegEarth-OV, LoveDA', +0.95, -3.41),
        ('ConInfer (b8) vs SegEarth-OV, Potsdam', -0.08, -1.92),
        ('ConInfer (b50) vs SegEarth-OV, LoveDA', +3.65, +0.13),
        ('ConInfer (b50) vs SegEarth-OV, Potsdam', +2.74, +1.60),
        ('RSCLIP vs SegEarth-OV, LoveDA', +0.95, -0.88),
        ('RSCLIP vs SegEarth-OV, Potsdam', +0.57, +0.11),
        ('RSCLIP vs SegEarth-OV, Vaihingen', -0.58, -0.64),
        ('RSCLIP vs SegEarth-OV, DLRSD', +0.28, +0.25),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (lab, a, c) in enumerate(rows[::-1]):
        ax.plot([a, c], [i, i], color=GREY, lw=1.2, zorder=1)
        ax.scatter([a], [i], color=BLUE, s=34, zorder=2)
        ax.scatter([c], [i], color=ORANGE, s=34, zorder=2)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=8.5)
    ax.set_xlabel('challenger minus base, land-cover mIoU')
    ax.scatter([], [], color=BLUE, label='at the published setting (A)')
    ax.scatter([], [], color=ORANGE, label='after equal calibration (C)')
    ax.legend(loc='lower right', fontsize=8.5)
    save(fig, 'p03_audit')


# ------------------------------------------------------------------ DEFF and resolvability
def resolvability():
    """RESOLVABILITY_RESULTS.md (phase 1, phase 2)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'width_ratios': [1.1, 1]})
    ds = ['LoveDA\n(17 id blocks)', 'Potsdam\n(14 images)', 'UAVid\n(7 flights)',
          'Vaihingen\n(17 areas)', 'DLRSD\n(control)']
    deff = [8.24, 7.19, 7.00, 3.23, 1.00]
    bars = a1.bar(range(5), deff, color=[BLUE, BLUE, BLUE, BLUE, GREY], width=0.6)
    for b, v in zip(bars, deff):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.15, f'{v:.2f}', ha='center', fontsize=8.5)
    a1.axhline(1, color=INK2, lw=0.8, ls='--')
    a1.set_xticks(range(5), ds, fontsize=8.5)
    a1.set_ylabel('design effect (DEFF)')
    a1.set_title('Variance of one method\'s score, scene vs tile unit')
    cats = ['resolved,\nnewer better', 'resolved,\nnewer worse', 'tile-significant\nonly',
            'unresolved\nat both units']
    vals = [14, 5, 7, 3]
    colr = [AQUA, RED, YELLOW, GREY]
    b2 = a2.bar(range(4), vals, color=colr, width=0.6)
    for b, v in zip(b2, vals):
        a2.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha='center', fontsize=9)
    a2.set_xticks(range(4), cats, fontsize=8.5)
    a2.set_ylabel('published steps (of 29)')
    a2.set_title('Published steps, by verdict at the scene unit')
    fig.tight_layout()
    save(fig, 'p04_resolvability')


# ------------------------------------------------------------------ certified maps
def certify():
    """CERTIFIED_MAPS_RESULTS.md §1 (pre-registered columns)."""
    caches = ['Potsdam\nSAM 3', 'Vaihingen\nSAM 3', 'UAVid\nSAM 3', 'LoveDA\nSAM 3',
              'DLRSD\nSAM 3', 'Potsdam\nConInfer', 'LoveDA\nConInfer']
    pix = [0.445, 0.411, 0.346, 0.342, 0.247, 0.133, 0.083]
    tile = [0.179, 0.175, 0.159, 0.178, 0.112, 0.143, 0.053]
    scene = [0.104, 0.066, 0.119, 0.099, 0.112, 0.019, 0.002]
    x = np.arange(len(caches)); w = 0.26
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(x - w, pix, w, color=RED, label='pixel-pooled (nominal 0.10)')
    ax.bar(x, tile, w, color=BLUE, label='per tile (nominal 0.30)')
    ax.bar(x + w, scene, w, color=AQUA, label='per scene (nominal 0.30)')
    ax.axhline(0.10, color=RED, lw=0.9, ls='--')
    ax.axhline(0.30, color=BLUE, lw=0.9, ls=':')
    ax.set_xticks(x, caches, fontsize=8.5)
    ax.set_ylabel('held-out miss rate')
    ax.legend(ncol=3, fontsize=8.5, loc='upper right')
    ax.set_ylim(0, 0.55)
    save(fig, 'p05_certify')


# ------------------------------------------------------------------ context arms diagram
def context_arms():
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6))
    titles = ['a: tile alone\n(published)', 'b: mirror-padded', 'f: flat colour',
              'e: wrong neighbourhood', 'c: real neighbourhood']
    rng = np.random.default_rng(3)
    base = rng.random((32, 32))
    for ax, t, kind in zip(axes, titles, 'abfec'):
        ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(t, fontsize=8.5)
        if kind == 'a':
            ax.imshow(base[8:24, 8:24], extent=(1, 3, 1, 3), cmap='Greens', vmin=-0.4, vmax=1.4)
        elif kind == 'b':
            m = np.pad(base[8:24, 8:24], 8, mode='reflect')
            ax.imshow(m, extent=(0, 4, 0, 4), cmap='Greens', vmin=-0.4, vmax=1.4)
        elif kind == 'f':
            ax.add_patch(Rectangle((0, 0), 4, 4, fc='#c9c7c1'))
            ax.imshow(base[8:24, 8:24], extent=(1, 3, 1, 3), cmap='Greens', vmin=-0.4, vmax=1.4)
        elif kind == 'e':
            ax.imshow(rng.random((32, 32)), extent=(0, 4, 0, 4), cmap='Oranges', vmin=-0.4,
                      vmax=1.4)
            ax.imshow(base[8:24, 8:24], extent=(1, 3, 1, 3), cmap='Greens', vmin=-0.4, vmax=1.4)
        else:
            ax.imshow(base, extent=(0, 4, 0, 4), cmap='Greens', vmin=-0.4, vmax=1.4)
        ax.add_patch(Rectangle((1, 1), 2, 2, fill=False, ec=RED, lw=1.6))
        if kind != 'a':
            ax.add_patch(Rectangle((0, 0), 4, 4, fill=False, ec=GREY, lw=0.8))
    fig.text(0.5, -0.02, 'Red square: the 512 x 512 benchmark tile, the only pixels scored. '
             'Grey square: the 1024 x 1024 frame the model sees.', ha='center', fontsize=8.5,
             color=INK2)
    save(fig, 'p06_context_arms')


# ------------------------------------------------------------------ context decomposition
def context_decomp():
    """CONTEXT_PADDING_RESULTS.md §7 (controls) and §2."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.4))
    steps = ['f - a\nframe size only', 'e - f\nany real imagery', 'c - e\nthe right\nneighbourhood']
    pot = [-0.23, 1.71, 2.73]; vai = [-0.60, 0.52, 2.87]
    x = np.arange(3); w = 0.36
    a1.bar(x - w / 2, pot, w, color=BLUE, label='Potsdam (total c - a = +4.20)')
    a1.bar(x + w / 2, vai, w, color=ORANGE, label='Vaihingen (total +2.79)')
    for xi, v in zip(x - w / 2, pot):
        a1.text(xi, v + (0.08 if v >= 0 else -0.3), f'{v:+.2f}', ha='center', fontsize=8)
    for xi, v in zip(x + w / 2, vai):
        a1.text(xi, v + (0.08 if v >= 0 else -0.3), f'{v:+.2f}', ha='center', fontsize=8)
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_xticks(x, steps, fontsize=8.5)
    a1.set_ylabel('change in mIoU (SAM 3)')
    a1.set_title('Where the context gain comes from')
    a1.legend(fontsize=8, loc='upper left')
    # per class e-f vs c-e, Potsdam
    cls = ['tree', 'grass', 'car', 'road', 'building']
    ef = [9.42, 6.32, 1.57, -1.25, -2.67]
    ce = [0.68, 1.07, 2.77, 3.15, 6.63]
    xx = np.arange(5)
    a2.bar(xx - w / 2, ef, w, color=AQUA, label='e - f: any realistic surroundings')
    a2.bar(xx + w / 2, ce, w, color=VIOLET, label='c - e: its own neighbourhood')
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks(xx, cls)
    a2.set_ylabel('change in class IoU')
    a2.set_title('Two kinds of context (Potsdam, per class)')
    a2.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    save(fig, 'p07_context_decomp')


# ------------------------------------------------------------------ context gain across pipelines
def context_family():
    """SPILLOVER_RESULTS.md §8, §9, §10, §11 (real-class mIoU, c - a with 95% intervals)."""
    pipes = ['SAM 3', 'ProC-SAM3', 'SegEarth-OV', 'ConInfer']
    pot = [(4.49, 2.10, 6.88), (2.75, 0.30, 5.21), (4.53, 2.67, 6.38), (5.31, 2.53, 8.10)]
    vai = [(3.03, 1.75, 4.31), (1.56, 0.58, 2.54), (-3.57, -4.33, -2.81), (3.52, 1.78, 5.26)]
    rs_pot = {2: (1.76, 0.98, 2.54), 3: (-4.90, -8.80, -1.00)}
    rs_vai = {2: (0.61, 0.22, 1.00), 3: (-7.70, -9.95, -5.46)}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(4); w = 0.2
    def bars(off, vals, c, lab, hatch=None):
        for i, v in enumerate(vals):
            if v is None:
                continue
            m, lo, hi = v
            ax.bar(x[i] + off, m, w, color=c, hatch=hatch, edgecolor='white' if not hatch else c,
                   fc=c if not hatch else 'white', label=lab if i == 0 or lab is None else None)
            ax.errorbar(x[i] + off, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.9, capsize=2)
    bars(-1.5 * w, pot, BLUE, 'Potsdam, deployed window')
    bars(-0.5 * w, vai, ORANGE, 'Vaihingen, deployed window')
    bars(0.5 * w, [rs_pot.get(i) for i in range(4)], BLUE, None, '////')
    bars(1.5 * w, [rs_vai.get(i) for i in range(4)], ORANGE, None, '////')
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, pipes)
    ax.set_ylabel('c - a, real-class mIoU')
    h = [Rectangle((0, 0), 1, 1, fc=BLUE), Rectangle((0, 0), 1, 1, fc=ORANGE),
         Rectangle((0, 0), 1, 1, fc='white', ec=INK2, hatch='////')]
    ax.legend(h, ['Potsdam (published input size)', 'Vaihingen (published input size)',
                  'tile kept at its own scale (rescale runs)'], fontsize=8, loc='lower left')
    save(fig, 'p08_context_family')


# ------------------------------------------------------------------ spillover heatmap
def spill_heat():
    """SPILLOVER_RESULTS.md §8 table (Potsdam) and results/spill/vaihingen_family.md."""
    cls = ['road', 'building', 'grass', 'tree', 'car']
    pipes = ['SAM 3', 'ProC-SAM3', 'SegEarth-OV', 'ConInfer']
    pot = np.array([[2.15, 3.54, 7.51, 0.17, 0.04], [0.61, 4.21, 8.45, 0.13, 0.05],
                    [0.56, -0.19, 0.12, -0.27, -0.18], [-6.43, -4.83, -7.01, -10.83, -1.34]])
    sig_p = np.array([[0, 1, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]])
    vai = np.array([[-0.02, 1.49, 1.03, -0.06, 0.05], [0.46, 1.00, 0.42, 0.27, 0.04],
                    [0.29, -1.37, 0.47, 0.34, 0.21], [-0.84, -2.29, -1.78, -13.86, -1.16]])
    sig_v = np.array([[0, 1, 1, 0, 1], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 1, 1]])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2))
    for ax, M, S, t in zip(axes, (pot, vai), (sig_p, sig_v), ('Potsdam', 'Vaihingen')):
        im = ax.imshow(M, cmap='RdBu_r', vmin=-12, vmax=12, aspect='auto')
        for i in range(4):
            for j in range(5):
                ax.text(j, i, f'{M[i, j]:+.2f}' + ('*' if S[i, j] else ''), ha='center',
                        va='center', fontsize=8,
                        color='white' if abs(M[i, j]) > 7 else INK)
        ax.set_xticks(range(5), cls); ax.set_yticks(range(4), pipes)
        ax.grid(False); ax.set_title(t)
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label('S_k, pp (rich minus poor surround)')
    save(fig, 'p09_spill_heat')


# ------------------------------------------------------------------ label value curves
def lev_curves():
    d = json.load(open(ROOT / 'results/label_value/loveda.json'))
    ns = d['ns']
    xs = [0.6] + ns[1:]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    show = {'SCLIP-pub': GREY, 'GEM-pub': VIOLET, 'NACLIP': AQUA, 'SegEarth-OV': BLUE}
    for m, c in show.items():
        if m not in d['methods']:
            continue
        vals = np.mean([r['vals'] for r in d['methods'][m]['per_draw']], axis=0)
        ax.plot(xs, vals, '-o', color=c, ms=3.5, label=f'{m} with n labelled tiles')
    tgt = np.mean([r['vals'][0] for r in d['methods']['SegEarth-OV']['per_draw']])
    ax.axhline(tgt, color=BLUE, ls='--', lw=1)
    ax.text(190, tgt - 0.55, 'target: SegEarth-OV as published', color=BLUE, fontsize=8.5, ha='right')
    nac = np.mean([r['vals'] for r in d['methods']['NACLIP']['per_draw']], axis=0)
    cell = [c for c in d['cells'] if c.get('older') == 'NACLIP' and c.get('newer') == 'SegEarth-OV']
    if cell:
        lev = cell[0]['lev']
        ax.axvline(lev, color=AQUA, ls=':', lw=1)
        ax.text(lev * 1.07, 32.2, f'NACLIP reaches the target\nat about {lev:.0f} tiles (its price)',
                color=INK2, fontsize=8)
    ax.set_xscale('log')
    ax.set_xticks(xs, ['0'] + [str(n) for n in ns[1:]])
    ax.minorticks_off()
    ax.set_xlabel('labelled calibration tiles (lever 1 only)')
    ax.set_ylabel('land-cover mIoU, LoveDA')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, 'p10_lev_curves')


# ------------------------------------------------------------------ prices table chart
def prices():
    """results/stat_checks/checks.md §1 (ten draws, nested bootstrap)."""
    rows = [
        ('LoveDA MaskCLIP-pub -> SCLIP-pub', 9, 6, 14), ('LoveDA SCLIP-pub -> GEM-pub', 5, 4, 6),
        ('LoveDA GEM-pub -> ClearCLIP', 0.5, 0.5, 0.5), ('LoveDA NACLIP -> SegEarth-OV', 18, 11, 30),
        ('LoveDA SegEarth-OV -> ConInfer', 14, 7, 111),
        ('Potsdam MaskCLIP-pub -> SCLIP-pub', 250, 250, 250), ('Potsdam GEM-pub -> ClearCLIP', 111, 35, 250),
        ('Potsdam NACLIP -> SegEarth-OV', 250, 250, 250), ('Potsdam SegEarth-OV -> ConInfer', 56, 9, 250),
        ('Potsdam SegEarth-OV3 -> ProC-SAM3', 62, 34, 165),
        ('Vaihingen MaskCLIP-pub -> SCLIP-pub', 4, 3, 4), ('Vaihingen GEM-pub -> ClearCLIP', 3, 2, 3),
        ('Vaihingen ClearCLIP -> NACLIP', 2, 2, 2), ('Vaihingen NACLIP -> SegEarth-OV', 0.5, 0.5, 1),
        ('UAVid MaskCLIP-pub -> SCLIP-pub', 3, 2, 4), ('UAVid SCLIP-pub -> GEM-pub', 5, 3, 250),
        ('UAVid GEM-pub -> ClearCLIP', 7, 4, 250), ('UAVid ClearCLIP -> NACLIP', 2, 0.5, 3),
        ('UAVid NACLIP -> SegEarth-OV', 250, 250, 250),
        ('DLRSD MaskCLIP -> SCLIP', 250, 250, 250), ('DLRSD SCLIP -> GEM', 42, 40, 45),
        ('DLRSD NACLIP -> SegEarth-OV', 250, 250, 250),
    ]
    free = [('Potsdam: real neighbourhood (+5.04)', 250), ('Vaihingen: real neighbourhood (+3.51)', 250),
            ('UAVid: one word, "low vegetation" (+4.30)', 250)]
    fig, ax = plt.subplots(figsize=(9, 7.0))
    y = 0
    labels = []
    for lab, v in free[::-1]:
        ax.scatter([v], [y], marker='>', color=RED, s=40, zorder=3)
        labels.append(lab); y += 1
    y += 0.6; labels.append('');
    for lab, m, lo, hi in rows[::-1]:
        c = BLUE if m < 200 else GREY
        ax.plot([lo, hi], [y, y], color=c, lw=1.2)
        ax.scatter([m], [y], color=c, s=26, zorder=3, marker='o' if m < 200 else '>')
        labels.append(lab); y += 1
    ax.set_xscale('log')
    ax.set_xlim(0.4, 330)
    ax.axvline(200, color=INK2, ls='--', lw=0.9)
    ax.text(205, y - 0.5, '200-tile budget', fontsize=8, color=INK2)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100, 250], ['<1', '1', '2', '5', '10', '20', '50',
                                                          '100', '>200'])
    ax.minorticks_off()
    yt = list(range(3)) + [3] + [3.6 + i for i in range(len(rows))]
    ax.set_yticks([0, 1, 2] + [3.6 + i for i in range(len(rows))],
                  [l for l in labels if l != ''], fontsize=7.8)
    ax.set_xlabel('price in labelled calibration tiles (point and 95% nested-bootstrap interval)')
    ax.grid(axis='y', visible=False)
    save(fig, 'p11_prices')


# ------------------------------------------------------------------ LoveDA calibration arms
def calib_arms():
    """CALIB_DRAWS_RESULTS.md (S2 table)."""
    steps = ['MaskCLIP\n-> SCLIP', 'SCLIP\n-> GEM', 'GEM\n-> ClearCLIP', 'NACLIP\n-> SegEarth-OV',
             'SegEarth-OV\n-> ConInfer b50']
    N = [(9, 6, 14), (5, 4, 6), (0.5, 0.5, 0.5), (18, 11, 30), (14, 7, 111)]
    B = [(8, 6, 10), (5, 4, 6), (0.5, 0.5, 0.5), (20, 13, 65), (13, 7, 49)]
    C = [(250, 11, 250), (15, 4, 250), (0.5, 0.5, 4), (250, 76, 250), (250, 14, 250)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(5); w = 0.22
    for off, arr, c, lab in ((-w, N, BLUE, 'tile-random draws (arm N)'),
                             (0, B, AQUA, 'spatial 4x4 blocks (S-block)'),
                             (w, C, RED, 'whole other regions (S-comp)')):
        for i, (m, lo, hi) in enumerate(arr):
            ax.plot([x[i] + off] * 2, [lo, hi], color=c, lw=1.4)
            ax.scatter([x[i] + off], [m], color=c, s=30, zorder=3,
                       label=lab if i == 0 else None, marker='o' if m < 200 else '^')
    ax.set_yscale('log')
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100, 250], ['<1', '1', '2', '5', '10', '20', '50',
                                                          '100', '>200'])
    ax.minorticks_off()
    ax.axhline(200, color=INK2, ls='--', lw=0.9)
    ax.set_xticks(x, steps, fontsize=8.5)
    ax.set_ylabel('price, labelled tiles')
    ax.legend(fontsize=8, loc='upper left')
    save(fig, 'p12_calib_arms')


# ------------------------------------------------------------------ batch orders
def batch_orders():
    """results/batchperm/*.json via SCORECARD.md values."""
    sc = (ROOT / 'results/batchperm/SCORECARD.md').read_text().splitlines()
    data = {}
    ds = None
    for ln in sc:
        if ln.startswith('## loveda'):
            ds = 'LoveDA'
        elif ln.startswith('## potsdam'):
            ds = 'Potsdam'
        elif ln.startswith('## Predictions'):
            ds = None
        elif ds and ln.startswith('| ') and ln.split('|')[1].strip().isdigit():
            p = [c.strip() for c in ln.split('|')[1:-1]]
            b, order, full = int(p[0]), p[1], float(p[2])
            gap = float(p[5]) if p[5] else None
            data.setdefault(ds, []).append((b, order, full, gap))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    rng = np.random.default_rng(0)
    for ax, ds in zip(axes, ('LoveDA', 'Potsdam')):
        r8 = [f for b, o, f, g in data[ds] if b == 8 and o.startswith('perm')]
        r50 = [f for b, o, f, g in data[ds] if b == 50 and o.startswith('perm')]
        s8 = [f for b, o, f, g in data[ds] if b == 8 and o.startswith('sorted')][0]
        s50 = [f for b, o, f, g in data[ds] if b == 50 and o == 'sorted'][0]
        ax.scatter(0 + rng.uniform(-0.08, 0.08, len(r8)), r8, color=GREY, s=22, label='random order')
        ax.scatter(1 + rng.uniform(-0.12, 0.12, len(r50)), r50, color=GREY, s=22)
        ax.scatter([0], [s8], color=ORANGE, s=60, marker='D', label='sorted order (as released)')
        ax.scatter([1], [s50], color=ORANGE, s=60, marker='D')
        ax.set_xticks([0, 1], [f'batch 8\n({len(r8)} random orders)', f'batch 50\n({len(r50)} random orders)'])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(ds)
        ax.set_ylabel('ConInfer full mIoU, all tiles')
    axes[0].legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    save(fig, 'p13_batch_orders')
    return data


if __name__ == '__main__':
    for f in (timeline, protocol, fair_slopes, audit, resolvability, certify, context_arms,
              context_decomp, context_family, spill_heat, lev_curves, prices, calib_arms,
              batch_orders):
        f()
        print('wrote', f.__name__)
