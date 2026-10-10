"""Figures for explainer/fit_walkthrough.tex: how lever 1 (per-class threshold) and lever 2 (per-class
scale) are computed, step by step, from one tile to the fitted numbers.

Every number in the figures is produced by the PROJECT'S OWN fitting code, imported unchanged:
  argmax_reorder.hist_at     the (true class, picked class, score bin) count table
  tau_oracle.confusion_at    count table + threshold vector -> confusion matrix
  tau_cv.fit                 lever 1: best single threshold, then coordinate ascent per class
  argmax_reorder.fit_scale   lever 2: 11 candidate scales, thresholds refitted inside every trial
The logged re-implementations below exist only to RECORD the intermediate steps for the pictures;
the script asserts that they return exactly what the project functions return.

Two data sources:
  default         a small synthetic dataset (5 classes, 200 calibration + 300 held-out tiles),
                  built so the two failure types of the real data appear clearly. Runs anywhere.
  --cache DIR     a real `--cache-full` cache from the workstation (needs `logits`), e.g.
                  python explainer/make_fit_walkthrough.py --cache ~/outputs/loveda_full_all/cache \
                         --tau 0.5 --out explainer/walk_figs_loveda
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle            # noqa: E402
from matplotlib.colors import ListedColormap                         # noqa: E402
import matplotlib.ticker                                             # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
from tau_oracle import confusion_at, per_class_iou, NBINS            # noqa: E402
from tau_cv import fit as tau_fit, obj_miou                          # noqa: E402
from argmax_reorder import hist_at, fit_scale, score_w              # noqa: E402
from vocab_calibrate import W_GRID                                   # noqa: E402

BLUE, ORANGE, AQUA, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#e34948'
GREY, INK, INK2, GRID = '#9a9893', '#0b0b0b', '#52514e', '#e4e3df'
CLASS_COLS = ['#d9d7d0', '#2a78d6', '#1fb6c9', '#9bd16b', '#1b7f3b', '#eda100', '#e87ba4',
              '#6250d6', '#e34948', '#008300']
NAMED = {'background': '#d9d7d0', 'clutter': '#d9d7d0', 'building': '#e34948', 'road': '#8a8984',
         'water': '#2a78d6', 'barren': '#c8a165', 'forest': '#1b7f3b', 'tree': '#1b7f3b',
         'agricultural': '#eda100', 'grass': '#9bd16b', 'low vegetation': '#9bd16b', 'car': '#6250d6',
         'human': '#e87ba4'}


def colors(names):
    return [NAMED.get(n, CLASS_COLS[i % len(CLASS_COLS)]) for i, n in enumerate(names)]


plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'lines.linewidth': 2,
})
OBJ = 'real'


# ------------------------------------------------------------------ data
def _smooth(a, k=3, it=2):
    for _ in range(it):
        p = np.pad(a, ((k, k), (k, k)), mode='edge')
        c = np.cumsum(np.cumsum(p, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0)))
        n = 2 * k + 1
        a = (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)
    return a


def synthetic(n_tiles, seed, size=48):
    """5 classes; 0 = catch-all 'background'. Built so that:
       water is under-confident and rarely wrong   -> wants a LOW threshold;
       building fires at mid scores on background  -> wants a HIGH threshold;
       grass out-scores tree on many tree pixels   -> no threshold helps, lever 2 does."""
    names = ['background', 'building', 'water', 'grass', 'tree']
    prior = np.array([0.25, 0.15, 0.15, 0.25, 0.20])
    rng = np.random.default_rng(seed)
    nc = len(names)
    B = lambda a, b, sh: rng.beta(a, b, sh)                         # noqa: E731
    tiles = []
    for _ in range(n_tiles):
        fields = np.stack([_smooth(rng.random((size, size)), 4, 3) for _ in range(nc)])
        fields += np.log(prior)[:, None, None] * 0.05
        gt = np.argmax(fields, 0)
        own = {0: (1.2, 14), 1: (7, 2.0), 2: (3.0, 3.4), 3: (6, 2.5), 4: (5, 2.4)}
        L = B(1.0, 9.0, (nc, size, size))                           # low score for absent classes
        for k in range(nc):
            m = gt == k
            L[k][m] = B(*own[k], m.sum())
        m0 = gt == 0
        L[1][m0] = B(3.2, 3.4, m0.sum())                            # building fires on background
        m4 = gt == 4
        L[3][m4] = B(4.4, 2.6, m4.sum())                            # grass competes on tree pixels
        L[2] = np.where(gt == 2, L[2], B(1.0, 12.0, (size, size)))  # water rarely fires elsewhere
        L = np.stack([_smooth(L[k], 1, 1) for k in range(nc)]).astype(np.float32)
        tiles.append(dict(logits=np.clip(L, 0, 0.999), gt=(gt + 1).astype(np.int32)))
    return tiles, names, 0


def real_cache(d, n_cal, n_eval, seed):
    files = sorted(glob.glob(os.path.join(d, '*.npz')))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    pick = [files[i] for i in order[: n_cal + n_eval]]
    z = np.load(pick[0])
    names = [str(c) for c in z['classes']]
    meta = Path(d) / '_meta.json'
    bg = json.load(open(meta))['bg_idx'] if meta.exists() else 0
    tiles = [dict(path=f, stem=Path(f).stem) for f in pick]          # read one at a time, on demand
    return tiles[:n_cal], tiles[n_cal:], names, bg


def load(t):
    if 'path' not in t:
        return t
    z = np.load(t['path'])
    if 'logits' not in z.files:
        raise SystemExit(f"{t['path']} has no `logits`: this needs a --cache-full cache")
    return dict(logits=z['logits'].astype(np.float32), gt=z['gt'].astype(np.int32))


def table(tiles, w, nc):
    """Exact count table over every labelled pixel, one tile at a time."""
    H = np.zeros((nc, nc, NBINS), np.int64)
    for t in tiles:
        t = load(t)
        m = t['gt'] > 0
        H += hist_at(t['logits'][:, m].T.astype(np.float32), t['gt'][m].astype(np.int32), w, nc, NBINS)
    return H


def flatten(tiles, nsub, rng):
    S, G = [], []
    for t in tiles:
        t = load(t)
        m = t['gt'] > 0
        s = t['logits'][:, m].T
        g = t['gt'][m]
        if nsub and len(g) > nsub:
            sel = rng.choice(len(g), nsub, replace=False)
            s, g = s[sel], g[sel]
        S.append(s); G.append(g)
    return np.concatenate(S).astype(np.float32), np.concatenate(G).astype(np.int32)


# ------------------------------------------------------------------ logged fits
def fit_tau_logged(H, bg, nbins, rounds=6):
    """tau_cv.fit, recording every step. Asserted equal to tau_cv.fit below."""
    nc = H.shape[0]
    grid = np.arange(nbins + 1) / nbins
    sc_of = lambda t: obj_miou(confusion_at(H, t, bg, nbins), bg, OBJ)   # noqa: E731
    glob_curve = [sc_of(np.full(nc, t)) for t in grid]
    best, t0 = max(zip(glob_curve, grid))
    taus = np.full(nc, t0)
    log = [dict(step='start: best single threshold', cls=None, tau=taus.copy(), obj=best)]
    sweeps = {}
    for r in range(rounds):
        moved = False
        for c in range(nc):
            if c == bg:
                continue
            curve = [sc_of(np.where(np.arange(nc) == c, t, taus)) for t in grid]
            sweeps.setdefault(r, {})[c] = curve
            sc, st = max(zip(curve, grid))
            if sc > best + 1e-9:
                best, taus[c], moved = sc, st, True
            log.append(dict(step=f'pass {r + 1}', cls=c, tau=taus.copy(), obj=best, moved=sc > best - 1e-12))
        if not moved:
            break
    return taus, log, sweeps, glob_curve


def fit_scale_logged(S, G, bg, nc, nbins, grid, rounds=3, tau_rounds=3):
    """argmax_reorder.fit_scale, recording every trial. Asserted equal below."""
    w = np.ones(nc)
    best, taus = score_w(S, G, w, bg, nc, nbins, OBJ, tau_rounds)
    trials = [dict(kind='start', cls=None, cand=1.0, obj=best, taus=taus.copy(), w=w.copy(), kept=True)]
    passes = []
    for r in range(rounds):
        moved = False
        for c in range(nc):
            cur = w[c]
            for cand in grid:
                if cand == cur:
                    continue
                trial = w.copy(); trial[c] = cand
                sc, tt = score_w(S, G, trial, bg, nc, nbins, OBJ, tau_rounds)
                kept = sc > best + 1e-9
                trials.append(dict(kind='trial', r=r, cls=c, cand=float(cand), obj=sc, taus=tt.copy(),
                                   w=trial.copy(), kept=kept))
                if kept:
                    best, w, taus, moved = sc, trial, tt, True
        before = w.copy()
        w = w / float(np.exp(np.mean(np.log(w))))
        best, taus = score_w(S, G, w, bg, nc, nbins, OBJ, tau_rounds)
        passes.append(dict(r=r, before=before, after=w.copy(), obj=best, taus=taus.copy()))
        trials.append(dict(kind='renorm', r=r, cls=None, cand=None, obj=best, taus=taus.copy(),
                           w=w.copy(), kept=True))
        if not moved:
            break
    return w, taus, trials, passes


# ------------------------------------------------------------------ drawing helpers
def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf'); fig.savefig(out / f'{name}.png', dpi=160); plt.close(fig)


def box(ax, x, y, w, h, text, fc, fs=8.8, ec=GREY, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK,
            weight='bold' if bold else 'normal')


def arrow(ax, x0, y0, x1, y1, col=INK2, lw=1.4, text=None, ty=0.0):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color=col, lw=lw))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + ty, text, ha='center', fontsize=8, color=col)


def classmap(ax, lab, names, title, bgval=None):
    cmap = ListedColormap(colors(names) + ['#ffffff'])
    ax.imshow(lab, cmap=cmap, vmin=0, vmax=len(names), interpolation='nearest')
    ax.set_title(title, fontsize=9.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


# ------------------------------------------------------------------ figures: lever 1
def f_overview1(out):
    fig, ax = plt.subplots(figsize=(11, 4.4)); ax.axis('off'); ax.set_xlim(0, 11); ax.set_ylim(0, 4.4)
    box(ax, 0.1, 3.0, 1.9, 1.0, 'ONE labelled tile\n(image + true labels)', '#f1f0ec')
    box(ax, 2.5, 3.0, 2.1, 1.0, 'SAM 3 forward pass\n(slow: the only\ngraphics-card step)', '#e3eefb')
    box(ax, 5.1, 3.0, 2.6, 1.0, 'for EVERY pixel save 3 numbers:\ntrue class, picked class,\nwinning score', '#fde9df')
    box(ax, 8.2, 3.0, 2.7, 1.0, 'repeat for all 200\ncalibration tiles\n(millions of pixels)', '#f1f0ec')
    for x0, x1 in ((2.0, 2.5), (4.6, 5.1), (7.7, 8.2)):
        arrow(ax, x0, 3.5, x1, 3.5)
    box(ax, 8.2, 1.55, 2.7, 1.0, 'COUNT TABLE\n[true class, picked class,\nscore range (200 ranges)]', '#dff3ea', bold=True)
    arrow(ax, 9.55, 3.0, 9.55, 2.55)
    box(ax, 5.1, 1.55, 2.6, 1.0, 'for one class: try 201\nthresholds 0.000 ... 1.000,\nscore each from the table', '#e3eefb')
    arrow(ax, 8.2, 2.05, 7.7, 2.05)
    box(ax, 2.5, 1.55, 2.1, 1.0, 'keep the best;\nnext class;\nrepeat passes', '#e3eefb')
    arrow(ax, 5.1, 2.05, 4.6, 2.05)
    box(ax, 0.1, 1.55, 1.9, 1.0, 'one threshold\nper class', '#dff3ea', bold=True)
    arrow(ax, 2.5, 2.05, 2.0, 2.05)
    box(ax, 2.5, 0.1, 6.0, 0.9, 'everything below the dashed line is arithmetic on the count table: seconds on an ordinary processor,\n'
        'no image is opened again and SAM 3 is never run again', '#ffffff', fs=8.5)
    ax.plot([0.1, 10.9], [2.78, 2.78], ls='--', color=GREY, lw=1)
    ax.text(5.5, 4.25, 'Lever 1: from one tile to one threshold per class', ha='center', fontsize=12, weight='bold')
    save(fig, out, 'w01_overview_lever1')


def f_one_tile(out, tile, names, bg, real_sheet=None):
    gt = tile['gt'] - 1
    L = tile['logits']
    pred = np.argmax(L, 0); conf = L.max(0)
    fig = plt.figure(figsize=(11, 3.6))
    axs = [fig.add_axes([0.01 + i * 0.205, 0.12, 0.19, 0.74]) for i in range(4)]
    classmap(axs[0], gt, names, '1. true class (ground truth)')
    classmap(axs[1], pred, names, '2. class SAM 3 picked (argmax)')
    im = axs[2].imshow(conf, cmap='viridis', vmin=0, vmax=1); axs[2].set_title('3. winning score (0 to 1)', fontsize=9.5)
    axs[2].set_xticks([]); axs[2].set_yticks([]); axs[2].grid(False)
    cb = fig.add_axes([0.01 + 2 * 0.205, 0.06, 0.19, 0.03]); fig.colorbar(im, cax=cb, orientation='horizontal')
    # zoom table of 5 pixels
    ax = axs[3]; ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    rows, rng_ = [], np.random.default_rng(1)
    inner = np.zeros_like(gt, bool); inner[4:-4, 4:-4] = True
    for k in range(len(names)):
        cand = np.argwhere((gt == k) & inner)
        if len(cand):
            rows.append(tuple(cand[rng_.integers(len(cand))]))
    rows = rows[:5]
    ax.text(0.5, 0.97, 'five example pixels', ha='center', fontsize=9.5, weight='bold')
    hdr = ['true', 'picked', 'score', 'range']
    X = [0.0, 0.33, 0.66, 0.86]
    for j, h in enumerate(hdr):
        ax.text(X[j], 0.86, h, fontsize=8.2, weight='bold')
    for i, (r, c) in enumerate(rows):
        s = conf[r, c]
        vals = [names[gt[r, c]], names[pred[r, c]], f'{s:.3f}', str(min(int(s * NBINS), NBINS - 1))]
        for j, v in enumerate(vals):
            ax.text(X[j], 0.74 - i * 0.14, v, fontsize=7.8,
                    color=RED if (j == 1 and pred[r, c] != gt[r, c]) else INK)
        for a in axs[:3]:
            a.add_patch(Rectangle((c - 1.5, r - 1.5), 3, 3, fill=False, ec='white', lw=1.5))
            a.text(c + 2.5, r + 1, str(i + 1), color='white', fontsize=7, weight='bold')
    ax.text(0.02, -0.05, 'range no. = score × 200, rounded down\n(score 0.437 → range 87)', fontsize=7.8, color=INK2)
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in colors(names)]
    fig.legend(handles, names, loc='lower center', ncol=len(names), bbox_to_anchor=(0.42, -0.07), fontsize=8.5)
    save(fig, out, 'w02_one_tile')


def f_count_table(out, H, names, bg, show=(2, 1)):
    nc = H.shape[0]
    fig, axes = plt.subplots(1, len(show), figsize=(11, 3.2))
    for ax, p in zip(axes, show):
        M = H[:, p, :].astype(float)
        im = ax.imshow(np.log10(1 + M), aspect='auto', cmap='Blues', interpolation='nearest')
        ax.set_yticks(range(nc), [f'true {n}' for n in names], fontsize=8)
        ax.set_xticks([0, 50, 100, 150, 199], ['0\n(0.000)', '50\n(0.250)', '100\n(0.500)', '150\n(0.750)', '199\n(0.995)'], fontsize=7.5)
        ax.set_xlabel('score range number (and the score where it starts)')
        ax.set_title(f'slice of the table where SAM 3 picked "{names[p]}"', fontsize=10)
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025, label='pixels (log scale)')
    fig.suptitle(f'The count table has {nc} × {nc} × 200 = {nc * nc * 200:,} cells. Two of its {nc} slices:', fontsize=10.5, y=1.03)
    save(fig, out, 'w03_count_table')


def f_histograms(out, H, names, bg, taus, pub, classes):
    fig, axes = plt.subplots(1, len(classes), figsize=(11, 3.4), sharey=False)
    x = (np.arange(NBINS) + 0.5) / NBINS
    for ax, c in zip(axes, classes):
        right = H[c, c, :]
        wrong = H[:, c, :].sum(0) - right
        ax.bar(x, right, width=1 / NBINS, color=AQUA, label='true class is the same (right)')
        ax.bar(x, wrong, width=1 / NBINS, bottom=right, color=RED, label='true class is different (wrong)')
        ax.axvline(pub, color=INK, ls='--', lw=1.2)
        ax.axvline(taus[c], color=BLUE, lw=2)
        ax.text(pub, ax.get_ylim()[1] * 0.95, f' published {pub:g}', fontsize=8)
        ax.text(taus[c], ax.get_ylim()[1] * 0.85, f' fitted {taus[c]:.3f}', fontsize=8, color=BLUE)
        ax.set_title(f'pixels SAM 3 called "{names[c]}"')
        ax.set_xlabel('winning score (200 ranges of 0.005)'); ax.set_xlim(0, 1)
    axes[0].set_ylabel('number of pixels')
    axes[0].legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.22), ncol=2)
    save(fig, out, 'w04_histograms')


def f_tp_fp_fn(out, H, names, bg, c, taus_other, ts):
    """For one class: what a threshold does to its histogram, with counts."""
    x = (np.arange(NBINS) + 0.5) / NBINS
    right = H[c, c, :]; wrong = H[:, c, :].sum(0) - right
    lost_elsewhere = H[c, :, :].sum() - H[c, c, :].sum()          # true c, picked another class
    fig, axes = plt.subplots(1, len(ts), figsize=(11, 3.3), sharey=True)
    rows = []
    for ax, t in zip(axes, ts):
        e = int(np.rint(t * NBINS))
        keep = np.arange(NBINS) >= e
        ax.bar(x[keep], right[keep], 1 / NBINS, color=AQUA)
        ax.bar(x[keep], wrong[keep], 1 / NBINS, bottom=right[keep], color=RED)
        ax.bar(x[~keep], right[~keep] + wrong[~keep], 1 / NBINS, color='#d9d7d0')
        ax.axvline(t, color=BLUE, lw=2)
        tp = int(right[keep].sum()); fp = int(wrong[keep].sum())
        fn = int(right[~keep].sum() + lost_elsewhere)
        iou = 100 * tp / max(tp + fp + fn, 1)
        rows.append((t, tp, fp, fn, iou))
        ax.set_title(f'threshold {t:.3f}:  IoU {iou:.1f}')
        ax.set_xlim(0, 1); ax.set_xlabel('winning score')
        ax.text(0.98, 0.95, f'kept & right (TP) {tp:,}\nkept & wrong (FP) {fp:,}\nmissed (FN) {fn:,}',
                transform=ax.transAxes, ha='right', va='top', fontsize=7.8,
                bbox=dict(fc='white', ec=GREY, lw=0.6))
    axes[0].set_ylabel(f'pixels called "{names[c]}"')
    fig.suptitle(f'"{names[c]}": grey = below the threshold, sent to background. '
                 f'IoU = TP / (TP + FP + FN)', fontsize=10, y=1.03)
    save(fig, out, 'w05_tp_fp_fn')
    return rows, int(lost_elsewhere)


def f_sweeps(out, sweeps, glob_curve, names, bg, taus, log):
    nc = len(names)
    grid = np.arange(NBINS + 1) / NBINS
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5))
    a.plot(grid, glob_curve, color=GREY)
    g = log[0]['tau'][0]
    a.axvline(g, color=INK, ls=':', lw=1.2)
    a.set_title(f'step 0: one threshold for all classes\nbest single value {g:.3f} (start point)')
    a.set_xlabel('the same threshold for every class'); a.set_ylabel('land-cover mean (calibration)')
    cols = [BLUE, AQUA, ORANGE, VIOLET, RED, GREY, INK2, '#008300', '#eda100']
    k = 0
    for c in range(nc):
        if c == bg:
            continue
        cv = sweeps[0][c]
        b.plot(grid, cv, color=cols[k % len(cols)], label=names[c])
        i = int(np.argmax(cv)); b.scatter([grid[i]], [cv[i]], color=cols[k % len(cols)], s=30, zorder=5)
        k += 1
    b.set_title('pass 1: each class swept over its 201 values\n(dot = the value kept)')
    b.set_xlabel("this class's threshold (others held fixed)"); b.legend(fontsize=8)
    save(fig, out, 'w06_sweeps')


def f_ascent(out, log, names, bg):
    nc = len(names)
    fig, ax = plt.subplots(figsize=(11, 0.45 * (len(log) + 2)))
    ax.axis('off')
    cols = ['step', 'class just swept'] + [n for i, n in enumerate(names) if i != bg] + ['land-cover mean']
    xs = np.r_[0.0, 0.2, np.linspace(0.36, 1.0, len(cols) - 1)[:-1]]
    for j, cname in enumerate(cols):
        ax.text(xs[j], 1.0, cname, weight='bold', fontsize=8.0, transform=ax.transAxes)
    prev = None
    for i, e in enumerate(log):
        y = 1.0 - (i + 1) / (len(log) + 1)
        vals = [e['step'], names[e['cls']] if e['cls'] is not None else '-']
        vals += [f"{e['tau'][c]:.3f}" for c in range(nc) if c != bg]
        vals += [f"{e['obj']:.2f}"]
        for j, v in enumerate(vals):
            changed = (prev is not None and 2 <= j < len(vals) - 1 and
                       e['tau'][[c for c in range(nc) if c != bg][j - 2]] !=
                       prev['tau'][[c for c in range(nc) if c != bg][j - 2]])
            ax.text(xs[j], y, v, fontsize=8.5, transform=ax.transAxes,
                    color=BLUE if changed else INK, weight='bold' if changed else 'normal')
        prev = e
    save(fig, out, 'w07_ascent_table')


def f_inside_row(out, H, names, bg, log, sweeps):
    """The first row of pass 1 opened up: one class, all 201 candidate thresholds."""
    nc = len(names)
    grid = np.arange(NBINS + 1) / NBINS
    c = log[1]['cls']
    start = np.array(log[0]['tau'], dtype=float)
    curve = np.asarray(sweeps[0][c])
    best_obj, win = max(zip(curve, grid))
    rows = []
    for i, t in enumerate(grid):
        taus = start.copy(); taus[c] = t
        C = confusion_at(H, taus, bg, NBINS)
        tp = int(C[c, c]); fp = int(C[:, c].sum() - tp); fn = int(C[c, :].sum() - tp)
        mean = obj_miou(C, bg, OBJ)
        assert abs(mean - curve[i]) < 1e-9
        rows.append((float(t), tp, fp, fn, 100 * tp / max(tp + fp + fn, 1), float(mean)))
    g0 = float(start[c])
    pick = sorted({0.0, 0.1, float(win), g0, 0.4, 0.6, 0.8, 1.0})
    shown = [r for r in rows if any(abs(r[0] - q) < 1e-9 for q in pick)]

    fig = plt.figure(figsize=(11.5, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.08)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1]); b.axis('off')
    a.plot(grid, curve, color=BLUE, lw=1.6, zorder=2)
    a.scatter(grid, curve, color=BLUE, s=5, zorder=3)
    a.axvline(g0, color=INK2, ls=':', lw=1.2)
    a.text(g0 + 0.01, a.get_ylim()[0] + 0.05 * np.ptp(a.get_ylim()), f'start {g0:.3f}', fontsize=8, color=INK2)
    for r in shown:
        a.scatter([r[0]], [r[5]], s=26, facecolor='white', edgecolor=INK, zorder=4)
    a.scatter([win], [best_obj], s=70, color=ORANGE, zorder=5)
    iw = int(np.rint(win * NBINS)) + 1
    a.set_xlim(-0.02, 1.02)
    a.set_xlabel(f'{names[c]} threshold tried (other classes held at {g0:.3f})')
    a.set_ylabel('land-cover mean (calibration)')
    a.set_title(f'the 201 tries hidden in the row "pass 1, {names[c]}"\n'
                f'highest: try {iw}, threshold {win:.3f}, mean {best_obj:.2f} (orange dot)', fontsize=10)

    cols = ['try', f'{names[c]}\nthreshold', 'kept and\nright', 'kept and\nwrong', 'missed',
            f'{names[c]}\nIoU', 'land-cover\nmean']
    xs = [0.0, 0.09, 0.27, 0.45, 0.62, 0.78, 0.92]
    for j, h in enumerate(cols):
        b.text(xs[j], 0.97, h, fontsize=8, weight='bold', va='top', transform=b.transAxes)
    n = len(shown)
    for k, r in enumerate(shown):
        y = 0.80 - k * (0.78 / n)
        i = int(np.rint(r[0] * NBINS)) + 1
        is_win = abs(r[0] - win) < 1e-9; is_start = abs(r[0] - g0) < 1e-9
        tag = '  kept' if is_win else ('  start' if is_start else '')
        vals = [f'{i}', f'{r[0]:.3f}{tag}', f'{r[1]:,}', f'{r[2]:,}', f'{r[3]:,}', f'{r[4]:.2f}', f'{r[5]:.2f}']
        for j, v in enumerate(vals):
            b.text(xs[j], y, v, fontsize=8.3, transform=b.transAxes, va='top',
                   color=ORANGE if is_win else (INK2 if is_start else INK),
                   weight='bold' if is_win else 'normal', style='italic' if is_start else 'normal')
    b.text(0.0, 0.0, f'Every try changes only {names[c]}\'s counts; the other {nc - 2} classes keep their '
           f'scores, so the highest mean is\nthe highest {names[c]} IoU. The table of every step of '
           f'lever 1 shows only the kept try.', fontsize=7.8, color=INK2, transform=b.transAxes)
    save(fig, out, 'w15_inside_one_row')
    return dict(cls=names[c], start=g0, winner=float(win), best_obj=float(best_obj),
                n_tries=len(grid), rows=[list(r) for r in shown],
                curve=[round(float(v), 4) for v in curve])


def _fmt_px(v, big):
    return f'{v / 1e6:.2f} M' if big else f'{int(v):,}'


def f_pass1_detail(out, H, names, bg, log, sweeps, pub):
    """Pass 1 of lever 1, opened class by class: one overview and one three-panel figure per step."""
    nc = len(names)
    grid = np.arange(NBINS + 1) / NBINS
    x = (np.arange(NBINS) + 0.5) / NBINS
    cols = colors(names)
    big = H.sum() > 5e6
    unit = 'millions of pixels' if big else 'pixels'
    sc = 1e6 if big else 1.0
    steps = [(i, e) for i, e in enumerate(log) if e['step'] == 'pass 1']
    detail = []
    for k, (i, e) in enumerate(steps, 1):
        c = e['cls']
        before = np.array(log[i - 1]['tau'], dtype=float)
        tp = np.zeros(len(grid)); fp = np.zeros(len(grid)); fn = np.zeros(len(grid))
        iou = np.zeros(len(grid)); mean = np.zeros(len(grid))
        for j, t in enumerate(grid):
            taus = before.copy(); taus[c] = t
            C = confusion_at(H, taus, bg, NBINS)
            tp[j] = C[c, c]; fp[j] = C[:, c].sum() - C[c, c]; fn[j] = C[c, :].sum() - C[c, c]
            iou[j] = 100 * tp[j] / max(tp[j] + fp[j] + fn[j], 1)
            mean[j] = obj_miou(C, bg, OBJ)
        assert np.allclose(mean, sweeps[0][c])
        t0 = float(before[c]); t1 = float(e['tau'][c])
        j0 = int(np.rint(t0 * NBINS)); j1 = int(np.rint(t1 * NBINS))
        floor = H[c, :, :].sum() - H[c, c, :].sum()                # true c, won by another class
        d = dict(cls=names[c], step=k, before=t0, after=t1, n_tries=len(grid),
                 tp=[int(tp[j0]), int(tp[j1])], fp=[int(fp[j0]), int(fp[j1])], fn=[int(fn[j0]), int(fn[j1])],
                 iou=[float(iou[j0]), float(iou[j1])], mean=[float(mean[j0]), float(mean[j1])],
                 lost_to_other_class=int(floor), others=[float(v) for v in before])
        detail.append(d)

        fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw=dict(wspace=0.32))
        right = H[c, c, :] / sc; wrong = (H[:, c, :].sum(0) - H[c, c, :]) / sc
        a = ax[0]
        a.bar(x, right, 1 / NBINS, color=AQUA, label='right (true class is ' + names[c] + ')')
        a.bar(x, wrong, 1 / NBINS, bottom=right, color=RED, label='wrong (true class is another)')
        a.axvline(t0, color=INK2, ls=':', lw=1.5); a.axvline(t1, color=ORANGE, lw=2)
        a.axvspan(min(t0, t1), max(t0, t1), color=ORANGE, alpha=0.12)
        a.set_xlim(0, 1); a.set_xlabel('winning score (200 ranges)'); a.set_ylabel(unit)
        moved = 'down' if t1 < t0 else ('up' if t1 > t0 else 'not at all')
        dr = (tp[j1] - tp[j0]); dw = (fp[j1] - fp[j0])
        f = (lambda v: f'{v / 1e6:+.2f} M') if big else (lambda v: f'{int(v):+,}')
        band = (f'band {"added" if t1 < t0 else "removed"}: right {f(dr)}, wrong {f(dw)}'
                if t1 != t0 else 'no change: the start value was already best')
        a.set_title(f'1. pixels SAM 3 called "{names[c]}"\n{band}', fontsize=9.5)
        a.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)

        b = ax[1]
        b.plot(grid, tp / sc, color=AQUA, label='kept and right')
        b.plot(grid, fp / sc, color=RED, label='kept and wrong')
        b.plot(grid, fn / sc, color=INK2, label='missed')
        b.axhline(floor / sc, color=INK2, ls='--', lw=1, label='missed even at 0 (SAM 3 gave\nthe pixel to another class)')
        b.axvline(t0, color=INK2, ls=':', lw=1.5); b.axvline(t1, color=ORANGE, lw=2)
        b.set_xlim(0, 1); b.set_xlabel(f'{names[c]} threshold tried'); b.set_ylabel(unit)
        b.set_title('2. the three counts at each of the 201 tries', fontsize=10)
        b.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)

        g = ax[2]
        g.plot(grid, iou, color=cols[c] if cols[c] != '#d9d7d0' else INK2, lw=1.6, label=f'{names[c]} IoU (left axis)')
        g.set_ylabel(f'{names[c]} Intersection over Union')
        g.axvline(t0, color=INK2, ls=':', lw=1.5); g.axvline(t1, color=ORANGE, lw=2)
        g.scatter([t0], [iou[j0]], s=30, color='white', edgecolor=INK, zorder=5)
        g.scatter([t1], [iou[j1]], s=55, color=ORANGE, zorder=6)
        g2 = g.twinx(); g2.plot(grid, mean, color=INK, lw=1, ls='--', label='land-cover mean (right axis)')
        g2.set_ylabel('land-cover mean (dashed)', color=INK); g2.grid(False)
        g2.spines['right'].set_visible(True)
        g.set_xlim(0, 1); g.set_xlabel(f'{names[c]} threshold tried')
        g.set_title(f'3. score: {iou[j0]:.2f} → {iou[j1]:.2f}  (mean {mean[j0]:.2f} → {mean[j1]:.2f})', fontsize=10)
        h1, l1 = g.get_legend_handles_labels(); h2, l2 = g2.get_legend_handles_labels()
        g.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
        g.text(0.5, -0.36, f'same shape: the mean is the other classes\' fixed scores\nplus {names[c]}\'s IoU '
               f'divided by {nc - 1}', transform=g.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)
        fig.suptitle(f'Pass 1, step {k} of {len(steps)}: "{names[c]}" — 201 tries, the other classes held fixed. '
                     f'Dotted = value before this step ({t0:.3f}); orange = value kept ({t1:.3f}), moved {moved}.',
                     fontsize=10, y=1.04)
        save(fig, out, f'w17_pass1_step{k}')

    # overview: the staircase of the mean, and every threshold's move
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.3))
    labels = ['start'] + [d['cls'] for d in detail]
    vals = [log[0]['obj']] + [d['mean'][1] for d in detail]
    a.plot(range(len(vals)), vals, color=BLUE, lw=2)
    a.scatter(range(len(vals)), vals, color=[INK2] + [cols[names.index(d['cls'])] for d in detail],
              edgecolor=INK, s=60, zorder=5)
    for k in range(1, len(vals)):
        a.annotate(f'{vals[k] - vals[k - 1]:+.2f}', (k, vals[k]), xytext=(0, 9), textcoords='offset points',
                   ha='center', fontsize=8.5, weight='bold')
    a.set_xticks(range(len(vals)), labels, rotation=20)
    a.set_ylabel('land-cover mean (calibration)')
    a.set_ylim(min(vals) - 0.1 * np.ptp(vals) - 0.05, max(vals) + 0.18 * np.ptp(vals) + 0.05)
    a.set_title(f'the mean after each step of pass 1: {vals[0]:.2f} → {vals[-1]:.2f}', fontsize=10.5)
    for r, d in enumerate(detail):
        c = names.index(d['cls']); y = len(detail) - 1 - r
        col = cols[c] if cols[c] != '#d9d7d0' else INK2
        b.annotate('', (d['after'], y), (d['before'], y),
                   arrowprops=dict(arrowstyle='-|>', color=col, lw=2.2, mutation_scale=14))
        b.scatter([d['before']], [y], color='white', edgecolor=INK, s=34, zorder=5)
        b.text(max(d['before'], d['after']) + 0.03, y, f"{d['before']:.3f} → {d['after']:.3f}  "
               f"(IoU {d['iou'][1] - d['iou'][0]:+.2f})", va='center', fontsize=8.3)
    b.axvline(pub, color=INK, ls='--', lw=1); b.text(pub, len(detail) - 0.45, f' published {pub:g}', fontsize=8)
    b.set_yticks(range(len(detail)), [d['cls'] for d in detail][::-1])
    b.set_xlim(0, 1.25); b.set_ylim(-0.6, len(detail) - 0.2)
    b.set_xlabel('threshold (white dot = before the step, arrow head = kept)')
    b.set_title('where each threshold went (arrow left = lowered, right = raised)', fontsize=10.5)
    save(fig, out, 'w16_pass1_overview')
    return detail


# ------------------------------------------------------------------ figures: lever 2
def f_overview2(out):
    fig, ax = plt.subplots(figsize=(11, 5.0)); ax.axis('off'); ax.set_xlim(0, 11); ax.set_ylim(0, 5.0)
    ax.text(5.5, 4.8, 'Lever 2: the scale search, with lever 1 refitted inside every trial', ha='center',
            fontsize=12, weight='bold')
    box(ax, 0.1, 3.5, 2.2, 0.9, 'FULL cache: every\nclass\'s score at\nevery pixel', '#fde9df')
    box(ax, 2.8, 3.5, 2.2, 0.9, 'start: all scales = 1\n(= the published\npipeline)', '#f1f0ec')
    arrow(ax, 2.3, 3.95, 2.8, 3.95)
    ax.add_patch(FancyBboxPatch((5.4, 0.55), 5.5, 3.95, boxstyle='round,pad=0.04', fc='#f7f6f2', ec=GREY, ls='--'))
    ax.text(8.15, 4.3, 'ONE TRIAL (done 10 times per class per pass)', ha='center', fontsize=9, weight='bold', color=INK2)
    box(ax, 5.6, 3.35, 2.4, 0.75, 'change ONE class\'s scale\nto a candidate value', '#e3eefb')
    box(ax, 8.4, 3.35, 2.3, 0.75, 'new winner at every\npixel: argmax(scale × score)', '#e3eefb')
    arrow(ax, 8.0, 3.72, 8.4, 3.72)
    box(ax, 8.4, 2.3, 2.3, 0.75, 'NEW count table\n(winner changed, so\nthe table changed)', '#dff3ea')
    arrow(ax, 9.55, 3.35, 9.55, 3.05)
    box(ax, 5.6, 2.3, 2.4, 0.75, 'REFIT ALL THRESHOLDS\n= run lever 1 again\n(201 values per class)', '#fde9df', bold=True)
    arrow(ax, 8.4, 2.67, 8.0, 2.67)
    box(ax, 5.6, 1.0, 2.4, 0.9, 'score: land-cover mean\nwith these scales and\nthese new thresholds', '#e3eefb')
    arrow(ax, 6.8, 2.3, 6.8, 1.9)
    box(ax, 8.4, 1.0, 2.3, 0.9, 'better than the best so\nfar? keep it.\notherwise undo it', '#f1f0ec')
    arrow(ax, 8.0, 1.45, 8.4, 1.45)
    box(ax, 0.1, 1.9, 4.9, 1.2, 'for each class in turn:\n  try the 10 other candidate scales\n  (0.40, 0.48, 0.577, 0.693, 0.833, 1.00,\n   1.201, 1.443, 1.733, 2.081, 2.50)', '#e3eefb', fs=8.6)
    arrow(ax, 3.9, 3.5, 3.9, 3.1)
    arrow(ax, 5.0, 2.5, 5.6, 3.6)
    ax.text(5.05, 3.25, 'each\ncandidate', fontsize=8, color=INK2)
    box(ax, 0.1, 0.4, 4.9, 1.1, 'after all classes: divide every scale by\ntheir geometric mean (so it is 1), refit,\nthen another pass (at most 3 passes,\nstop early if nothing changed)', '#dff3ea', fs=8.6)
    arrow(ax, 2.55, 1.9, 2.55, 1.5)
    save(fig, out, 'w08_overview_lever2')


def f_one_pixel(out, tile, names, w, taus2, tiles=()):
    best = None
    for t in [tile] + list(tiles):                      # look for a pixel lever 2 really fixes
        L = t['logits']; gt = t['gt'] - 1
        pred1 = np.argmax(L, 0); predw = np.argmax(L * w[:, None, None], 0)
        conf = np.take_along_axis(L, predw[None], 0)[0]
        ok = (gt >= 0) & (pred1 != gt) & (predw == gt) & (conf >= np.asarray(taus2)[predw])
        if ok.any():
            rc = np.argwhere(ok)
            k = int(np.argmax(conf[ok]))
            best = (t, tuple(rc[k]))
            break
    if best is None:
        L = tile['logits']; gt = tile['gt'] - 1
        d = np.argwhere(np.argmax(L, 0) != np.argmax(L * w[:, None, None], 0))
        best = (tile, tuple(d[0]) if len(d) else (0, 0))
    tile, (r, c) = best
    L = tile['logits']; gt = tile['gt'] - 1
    s = L[:, r, c]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), sharey=True)
    for ax, (vals, ttl) in zip(axes, ((s, 'raw scores (all scales 1)'),
                                       (s * w, 'scores × fitted scales'))):
        bars = ax.bar(names, vals, color=colors(names), edgecolor=GREY)
        win = int(np.argmax(vals))
        for k, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.3f}' + ('\nwins' if k == win else ''),
                    ha='center', fontsize=8, weight='bold' if k == win else 'normal')
        ax.set_title(ttl); ax.tick_params(axis='x', labelsize=8.5)
        if len(names) > 5:
            ax.tick_params(axis='x', labelrotation=30)
        ax.set_ylim(0, max(s.max(), (s * w).max()) * 1.22)
    axes[0].set_ylabel(f'one pixel of this tile\n(true class: {names[gt[r, c]]})')
    nword = {5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}.get(len(names), str(len(names)))
    fig.suptitle(f'The full cache keeps ALL {nword} scores per pixel, so a scale can change the winner. '
                 'The threshold is still read from the RAW score of the new winner.', fontsize=9.5, y=1.05)
    save(fig, out, 'w09_one_pixel')
    return names[gt[r, c]], s, s * w


def f_maps_before_after(out, tile, names, w, taus1, taus2, bg):
    L = tile['logits']; gt = tile['gt'] - 1
    def apply(wv, tv):
        p = np.argmax(L * wv[:, None, None], 0)
        cf = np.take_along_axis(L, p[None], 0)[0]
        return np.where((p == bg) | (cf >= tv[p]), p, bg)
    ones = np.ones(len(names))
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    classmap(axes[0], gt, names, 'true class')
    classmap(axes[1], apply(ones, np.full(len(names), PUB)), names, f'A: one threshold {PUB:g}')
    classmap(axes[2], apply(ones, taus1), names, 'B: + lever 1')
    classmap(axes[3], apply(w, taus2), names, 'C: + lever 2')
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in colors(names)]
    fig.legend(handles, names, loc='lower center', ncol=len(names), bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    save(fig, out, 'w10_maps_A_B_C')


def f_trial_curves(out, trials, names, bg, classes):
    fig, axes = plt.subplots(1, len(classes), figsize=(11, 3.4), sharey=True)
    for ax, c in zip(axes, classes):
        pts = [t for t in trials if t['kind'] == 'trial' and t['r'] == 0 and t['cls'] == c]
        base = [t for t in trials if t['kind'] in ('start', 'trial') and
                (t['kind'] == 'start' or (t['r'] == 0 and t['cls'] < c and t['kept']))]
        cur = base[-1]['obj'] if base else trials[0]['obj']
        xs = [t['cand'] for t in pts] + [float(base[-1]['w'][c]) if base else 1.0]
        ys = [t['obj'] for t in pts] + [cur]
        o = np.argsort(xs); xs = np.array(xs)[o]; ys = np.array(ys)[o]
        ax.plot(xs, ys, 'o-', color=ORANGE, ms=6)
        i = int(np.argmax(ys)); ax.scatter([xs[i]], [ys[i]], s=120, facecolor='none', edgecolor=INK, lw=1.5, zorder=5)
        ax.set_xscale('log'); ax.set_xticks([0.4, 0.577, 1, 1.733, 2.5], ['0.40', '0.577', '1', '1.733', '2.50'])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f'pass 1, class "{names[c]}"'); ax.set_xlabel('candidate scale')
    axes[0].set_ylabel('land-cover mean after\nrefitting every threshold')
    fig.suptitle('Every point is one full trial: new winners, new count table, all thresholds refitted, then scored. '
                 'Circle = kept.', fontsize=9.5, y=1.04)
    save(fig, out, 'w11_trial_curves')


def f_trace(out, trials, names):
    ys = [t['obj'] for t in trials]
    best = np.maximum.accumulate(ys)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(range(len(ys)), ys, '.', color=GREY, ms=4, label='each trial')
    ax.step(range(len(ys)), best, where='post', color=ORANGE, label='best so far')
    for i, t in enumerate(trials):
        if t['kind'] == 'renorm':
            ax.axvline(i, color=INK, ls=':', lw=1)
            ax.text(i, ax.get_ylim()[1], f" end of pass {t['r'] + 1}:\n renormalise", fontsize=7.5, va='top')
    ax.set_xlabel('trial number (each = one scale tried, thresholds refitted)')
    ax.set_ylabel('land-cover mean')
    ax.set_title(f'The whole lever-2 search: {sum(t["kind"] == "trial" for t in trials)} trials, '
                 f'each with a complete lever-1 refit inside')
    ax.legend(fontsize=8.5, loc='lower left', bbox_to_anchor=(0, -0.42), ncol=2)
    save(fig, out, 'w12_trace')


def f_refit_table(out, trials, names, bg, c):
    """Show that the thresholds CHANGE from trial to trial (they are refitted each time)."""
    pts = [t for t in trials if t['kind'] == 'trial' and t['r'] == 0 and t['cls'] == c]
    nc = len(names)
    real = [k for k in range(nc) if k != bg]
    fig, ax = plt.subplots(figsize=(11, 0.42 * (len(pts) + 2))); ax.axis('off')
    cols = [f'scale of\n{names[c]}'] + [f'threshold\n{names[k]}' for k in real] + ['land-cover\nmean', 'kept?']
    xs = np.linspace(0, 1, len(cols) + 1)[:-1]
    for j, h in enumerate(cols):
        ax.text(xs[j], 1.0, h, weight='bold', fontsize=8.2, transform=ax.transAxes, va='bottom')
    for i, t in enumerate(pts):
        y = 1.0 - (i + 1) / (len(pts) + 1)
        vals = [f"{t['cand']:g}"] + [f"{t['taus'][k]:.3f}" for k in real] + [f"{t['obj']:.2f}", 'yes' if t['kept'] else '']
        for j, v in enumerate(vals):
            ax.text(xs[j], y, v, fontsize=8.5, transform=ax.transAxes,
                    color=BLUE if t['kept'] else INK, weight='bold' if t['kept'] else 'normal')
    save(fig, out, 'w13_refit_table')


def f_result(out, names, bg, pub, taus1, w, taus2, evalC):
    nc = len(names); real = [k for k in range(nc) if k != bg]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    y = np.arange(len(real))
    axes[0].barh(y, [taus1[k] for k in real], color=BLUE, height=0.6)
    axes[0].axvline(pub, color=INK, ls='--', lw=1)
    axes[0].set_yticks(y, [names[k] for k in real]); axes[0].set_title('lever 1 thresholds'); axes[0].set_xlim(0, 1)
    for i, k in enumerate(real):
        axes[0].text(taus1[k] + 0.02, i, f'{taus1[k]:.3f}', va='center', fontsize=8)
    axes[1].barh(np.arange(nc), w, color=ORANGE, height=0.6); axes[1].axvline(1, color=INK, ls='--', lw=1)
    axes[1].set_yticks(np.arange(nc), names); axes[1].set_title('lever 2 scales')
    for i in range(nc):
        axes[1].text(w[i] + 0.03, i, f'{w[i]:.3f}', va='center', fontsize=8)
    lab = ['A one\nthreshold', 'B + lever 1', 'C + lever 2']
    bars = axes[2].bar(lab, evalC, color=[GREY, BLUE, ORANGE], width=0.55)
    for b_, v in zip(bars, evalC):
        axes[2].text(b_.get_x() + b_.get_width() / 2, v + 0.3, f'{v:.2f}', ha='center', fontsize=9)
    axes[2].set_ylim(min(evalC) - 8, max(evalC) + 4); axes[2].set_title('held-out tiles, land-cover mean')
    save(fig, out, 'w14_result')


# ------------------------------------------------------------------ main
PUB = 0.3


def _three(fit, pub):
    out = [fit]
    for v in (pub, 0.5, 0.8, 0.3, 0.1):
        if all(abs(v - u) > 0.04 for u in out):
            out.append(v)
        if len(out) == 3:
            break
    return sorted(out)


def main():
    global PUB
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=None)
    ap.add_argument('--tau', type=float, default=0.3)
    ap.add_argument('--calib', type=int, default=200)
    ap.add_argument('--eval', type=int, default=300)
    ap.add_argument('--px', type=int, default=10000, help='pixels per tile for the lever-2 search (real cache)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(HERE / 'walk_figs'))
    a = ap.parse_args()
    PUB = a.tau
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    if a.cache:
        cal, ev, names, bg = real_cache(os.path.expanduser(a.cache), a.calib, a.eval, a.seed)
        nsub = a.px
    else:
        cal, names, bg = synthetic(a.calib, a.seed)
        ev, _, _ = synthetic(a.eval, a.seed + 1)
        nsub = 0
    nc = len(names)

    # ---- lever 1: count table at scale 1, exact
    H = table(cal, np.ones(nc), nc)
    n_cal_px = int(H.sum())
    taus1, log, sweeps, glob_curve = fit_tau_logged(H, bg, NBINS)
    ref = tau_fit(H, bg, NBINS, rounds=6, objective=OBJ)
    assert np.allclose(ref, taus1), (ref, taus1)

    # ---- lever 2: search on a subsample (all pixels for the synthetic set)
    Ss, Gs = flatten(cal, nsub, rng)
    w, taus2, trials, passes = fit_scale_logged(Ss, Gs, bg, nc, NBINS, W_GRID)
    w_ref, t_ref = fit_scale(Ss, Gs, bg, nc, NBINS, W_GRID, OBJ, 3, 3, verbose=False)
    assert np.allclose(w_ref, w) and np.allclose(t_ref, taus2), (w_ref, w)

    # ---- held-out evaluation, exact
    He1 = table(ev, np.ones(nc), nc)
    He2 = table(ev, w, nc)
    real = lambda C: obj_miou(C, bg, OBJ)                                        # noqa: E731
    evalC = [real(confusion_at(He1, np.full(nc, PUB), bg, NBINS)),
             real(confusion_at(He1, taus1, bg, NBINS)), real(confusion_at(He2, taus2, bg, NBINS))]

    # ---- figures
    def _ent(t):
        g = load(t)['gt']
        f = np.bincount(g.ravel(), minlength=nc + 1)[1:] / g.size
        f = f[f > 0]
        return float(-(f * np.log(f)).sum())
    tile = load(max(cal[:60], key=_ent))
    real_cls = [k for k in range(nc) if k != bg]
    shown = sorted(real_cls, key=lambda k: taus1[k])
    hist_cls = [shown[0], shown[-1]] if len(shown) > 1 else shown
    f_overview1(out)
    f_one_tile(out, tile, names, bg)
    f_count_table(out, H, names, bg, show=hist_cls)
    f_histograms(out, H, names, bg, taus1, PUB, hist_cls)
    tp_rows, lost = f_tp_fp_fn(out, H, names, bg, shown[0], taus1, _three(float(taus1[shown[0]]), PUB))
    f_sweeps(out, sweeps, glob_curve, names, bg, taus1, log)
    f_ascent(out, log, names, bg)
    inside = f_inside_row(out, H, names, bg, log, sweeps)
    pass1 = f_pass1_detail(out, H, names, bg, log, sweeps, PUB)
    f_overview2(out)
    pix = f_one_pixel(out, tile, names, w, taus2, (load(t) for t in cal[:40]))
    f_maps_before_after(out, tile, names, w, taus1, taus2, bg)
    def p1(c):
        return [t for t in trials if t['kind'] == 'trial' and t['r'] == 0 and t['cls'] == c]
    spread = {c: np.ptp([t['obj'] for t in p1(c)]) for c in real_cls}
    curve_cls = sorted(sorted(real_cls, key=lambda c: -spread[c])[:2])
    varied = {c: len({tuple(t['taus']) for t in p1(c)}) for c in real_cls}
    table_cls = max(real_cls, key=lambda c: (varied[c], spread[c]))
    f_trial_curves(out, trials, names, bg, curve_cls)
    f_trace(out, trials, names)
    f_refit_table(out, trials, names, bg, table_cls)
    f_result(out, names, bg, PUB, taus1, w, taus2, evalC)

    summary = dict(curve_cls=[names[c] for c in curve_cls], table_cls=names[table_cls], source=a.cache or 'synthetic', names=names, bg=bg, published_tau=PUB,
                   n_cal=len(cal), n_eval=len(ev), cal_pixels=n_cal_px, search_pixels=int(len(Gs)),
                   table_cells=int(H.size), global_best=float(log[0]['tau'][0]),
                   global_best_obj=float(log[0]['obj']), taus1=[float(x) for x in taus1],
                   n_ascent_steps=len(log), passes1=max(int(e['step'].split()[-1]) for e in log[1:]) if len(log) > 1 else 0,
                   w=[float(x) for x in w], taus2=[float(x) for x in taus2],
                   n_trials=sum(t['kind'] == 'trial' for t in trials), n_passes2=len(passes),
                   passes2=[dict(before=[float(x) for x in p['before']], after=[float(x) for x in p['after']],
                                 obj=float(p['obj'])) for p in passes],
                   start_obj2=float(trials[0]['obj']), eval=dict(A=evalC[0], B=evalC[1], C=evalC[2]),
                   tp_rows=[[float(t), tp, fp, fn, float(i)] for t, tp, fp, fn, i in tp_rows],
                   tp_class=names[shown[0]], lost_elsewhere=lost,
                   inside_row=inside, pass1_detail=pass1,
                   pixel=dict(true=pix[0], raw=[float(x) for x in pix[1]], scaled=[float(x) for x in pix[2]]))
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
    print(json.dumps({k: summary[k] for k in ('taus1', 'w', 'taus2', 'eval', 'n_trials', 'passes1')}, indent=1))


if __name__ == '__main__':
    main()
