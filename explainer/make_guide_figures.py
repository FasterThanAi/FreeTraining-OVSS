"""Charts for explainer/guide_meeting.tex (the beginner-level progress report).

Every number is copied from a results file in this repository; the source is named beside each
block. No number is computed from a cache here (the caches live on the workstation), so this
script runs anywhere:  python explainer/make_guide_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import matplotlib.ticker                                            # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle            # noqa: E402
import numpy as np                                                  # noqa: E402

OUT = Path(__file__).resolve().parent / 'guide_figs'
OUT.mkdir(exist_ok=True)

# reference palette (dataviz skill), light mode; first three slots validate all-pairs
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
VIOLET, RED, YELLOW = '#6250d6', '#e34948', '#eda100'
GREY, INK, INK2, GRID = '#9a9893', '#0b0b0b', '#52514e', '#e4e3df'

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'lines.linewidth': 2,
})


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=160)
    plt.close(fig)


def bar_labels(ax, bars, vals, fmt='{:+.2f}', dy=0.0, inside=False):
    for b, v in zip(bars, vals):
        y = b.get_height() if v >= 0 else b.get_y()
        va = 'bottom' if v >= 0 else 'top'
        ax.text(b.get_x() + b.get_width() / 2, y + (dy if v >= 0 else -dy), fmt.format(v),
                ha='center', va=va, fontsize=8, color=INK)


# ------------------------------------------------------------------ 1. the pipeline
def pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    boxes = [
        (0.1, 'Aerial image\n+ list of class\nnames', '#f1f0ec'),
        (2.1, 'SAM 3 gives every\npixel one score per\nclass (0 to 1)', '#e3eefb'),
        (4.1, 'Presence gate:\nmultiply by "is this\nclass in the image?"', '#e3eefb'),
        (6.1, 'Choose the class\nwith the highest\nscore (argmax)', '#fde9df'),
        (8.1, 'If that score is\nbelow the threshold,\nlabel "background"', '#fde9df'),
    ]
    for x, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.9), 1.75, 1.5, boxstyle='round,pad=0.05', fc=c, ec=GREY))
        ax.text(x + 0.875, 1.65, t, ha='center', va='center', fontsize=9, color=INK)
    for x in (1.9, 3.9, 5.9, 7.9):
        ax.annotate('', xy=(x + 0.18, 1.65), xytext=(x - 0.02, 1.65),
                    arrowprops=dict(arrowstyle='->', color=INK2, lw=1.5))
    ax.text(6.98, 0.55, 'Lever 2 acts here', ha='center', color=ORANGE, fontsize=9, weight='bold')
    ax.text(8.98, 0.55, 'Lever 1 acts here', ha='center', color=BLUE, fontsize=9, weight='bold')
    ax.text(3.0, 0.55, 'Student fusion adds a second\nopinion here (Part C)', ha='center',
            color=AQUA, fontsize=9, weight='bold')
    ax.text(5, 2.85, 'The baseline pipeline, SegEarth-OV3, one pixel at a time', ha='center',
            fontsize=11, weight='bold', color=INK)
    save(fig, 'g01_pipeline')


# ------------------------------------------------------------------ 2. intersection over union
def iou_example():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.set_xlim(0, 11); ax.set_ylim(0.5, 6.4); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Rectangle((1, 1), 6, 4, fc=BLUE, alpha=0.25, ec=BLUE, lw=2))
    ax.add_patch(Rectangle((4, 1), 6, 4, fc=ORANGE, alpha=0.25, ec=ORANGE, lw=2, ls='--'))
    ax.text(2.5, 3.0, 'true water\n(6 × 4 = 24\npixels)', color=BLUE, fontsize=9, ha='center')
    ax.text(8.5, 3.0, 'predicted water\n(6 × 4 = 24\npixels)', color=ORANGE, fontsize=9, ha='center')
    ax.text(5.5, 3.0, 'overlap\n3 × 4 = 12', ha='center', fontsize=10, weight='bold', color=INK)
    ax.text(5.5, 5.9, 'Intersection over Union = overlap / union = 12 / (24 + 24 − 12) = 0.33',
            ha='center', fontsize=9.5, color=INK)
    save(fig, 'g02_iou')


# ------------------------------------------------------------------ 3. the motivation (WEEK1 §7.2)
def global_threshold():
    tau = [0.5, 0.3, 0.1]
    miou = [47.37, 46.64, 41.83]
    disc = [29.68, 20.55, 10.88]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    a.plot(tau, disc, 'o-', color=ORANGE, ms=8)
    for t, d in zip(tau, disc):
        a.annotate(f'{d:.2f}%', (t, d), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
    a.set_xlabel('one global threshold for every class'); a.set_ylabel('real land-cover pixels\nsent to background (%)')
    a.set_title('Lowering the threshold rescues pixels ...'); a.invert_xaxis(); a.set_ylim(0, 35)
    b.plot(tau, miou, 'o-', color=BLUE, ms=8)
    for t, m in zip(tau, miou):
        b.annotate(f'{m:.2f}', (t, m), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
    b.set_xlabel('one global threshold for every class'); b.set_ylabel('mean Intersection over Union')
    b.set_title('... but the score falls'); b.invert_xaxis(); b.set_ylim(40, 49)
    fig.suptitle('LoveDA validation, 1669 tiles: the trivial fix costs 5.54 points', fontsize=11)
    save(fig, 'g03_global_threshold')


def precision_recall():
    # WEEK1 §5, LoveDA baseline at the published threshold 0.5
    cls = ['building', 'road', 'water', 'agricultural', 'background', 'barren', 'forest']
    P = [77.2, 69.6, 89.5, 66.9, 56.9, 51.5, 57.9]
    R = [78.6, 70.5, 54.7, 62.0, 69.4, 53.9, 44.8]
    x = np.arange(len(cls)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 3.4))
    b1 = ax.bar(x - w / 2 - 0.01, P, w, color=BLUE, label='precision: when it says the class, how often right')
    b2 = ax.bar(x + w / 2 + 0.01, R, w, color=ORANGE, label='recall: of all true pixels, how many found')
    bar_labels(ax, b1, P, '{:.1f}', 0.5); bar_labels(ax, b2, R, '{:.1f}', 0.5)
    ax.set_xticks(x, cls); ax.set_ylim(0, 100); ax.set_ylabel('%')
    ax.legend(loc='upper center', ncol=2, bbox_to_anchor=(0.5, -0.14), fontsize=9)
    ax.set_title('LoveDA baseline: water is right 9 times in 10 when it fires, but finds only half the water')
    save(fig, 'g04_precision_recall')


# ------------------------------------------------------------------ 4. lever 1
def fitted_thresholds():
    # docs/fig10_tau_curves (WEEK3 §9c deployment fit on 200 tiles, verified by eval.py)
    cls = ['water', 'building', 'barren', 'forest', 'agricultural', 'road']
    t = [0.175, 0.190, 0.375, 0.410, 0.565, 0.675]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y = np.arange(len(cls))
    cols = [BLUE if v < 0.5 else ORANGE for v in t]
    ax.barh(y, t, color=cols, height=0.6)
    ax.axvline(0.5, color=INK, ls='--', lw=1.2)
    ax.text(0.51, -0.45, 'the single published threshold 0.5', fontsize=8.5, color=INK)
    for i, v in enumerate(t):
        ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=8.5, color=INK)
    ax.set_yticks(y, cls); ax.set_xlim(0, 0.8); ax.set_xlabel('fitted threshold')
    ax.set_title('Lever 1 on LoveDA: four classes want a LOWER bar, two a HIGHER one')
    save(fig, 'g05_fitted_thresholds')


def lever_results():
    # lever 1: WEEK3 §9b, POTSDAM via ARGMAX_SCALING (B−A), UAVID §12, DLRSD §7, VAIHINGEN §6,
    #          CONINFER §7.1a, ARGMAX_SCALING ConInfer-Potsdam
    # lever 2: ARGMAX_SCALING (LoveDA, Potsdam, ConInfer x2), UAVID §16, DLRSD §8, VAIHINGEN §6
    names = ['LoveDA', 'Potsdam', 'UAVid', 'DLRSD', 'Vaihingen', 'LoveDA\n(CLIP pipeline)', 'Potsdam\n(CLIP pipeline)']
    l1 = [1.18, 0.59, 1.34, 2.37, 2.02, 2.51, 1.99]
    s1 = [0.45, 0.50, 0.39, 0.63, 0.89, 0.34, 0.17]
    l2 = [1.16, 4.86, 5.89, 5.84, 0.60, -0.10, 1.77]
    s2 = [0.19, 0.35, 1.51, 1.03, 0.42, 0.14, 0.12]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    b1 = ax.bar(x - w / 2 - 0.01, l1, w, yerr=s1, color=BLUE, capsize=3, ecolor=INK2,
                label='lever 1: one threshold per class')
    b2 = ax.bar(x + w / 2 + 0.01, l2, w, yerr=s2, color=ORANGE, capsize=3, ecolor=INK2,
                label='lever 2: one scale per class (on top of lever 1)')
    for b, v, s in list(zip(b1, l1, s1)) + list(zip(b2, l2, s2)):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + s + 0.12, f'{v:+.2f}', ha='center', fontsize=7.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, names, fontsize=8.5); ax.set_ylabel('gain in mean Intersection\nover Union (points)')
    ax.set_title('Five-fold cross-validated gain of each lever (bar = mean, line = one standard deviation)')
    ax.legend(loc='upper right', fontsize=9)
    save(fig, 'g06_lever_results')


def learning_curve():
    # WEEK3 §9b (lever 1 alone, mean and worst draw) and ARGMAX_SCALING (both levers)
    n = [10, 50, 100, 200, 400]
    m = [-2.14, 0.08, 0.54, 0.79, 1.21]
    worst = [-5.59, -0.99, -0.57, 0.43, 1.04]
    n2 = [100, 200, 400, 800]
    both = [1.05, 1.60, 2.13, 2.38]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(n, m, 'o-', color=BLUE, ms=7, label='lever 1, average of draws')
    ax.plot(n, worst, 'o--', color=BLUE, ms=5, alpha=0.6, lw=1.5, label='lever 1, worst draw')
    ax.plot(n2, both, 's-', color=ORANGE, ms=7, label='levers 1 + 2, average of draws')
    ax.axhline(0, color=INK, lw=1)
    ax.axvline(200, color=GREY, ls=':', lw=1.5)
    ax.text(210, -1.9, 'from 200 tiles\nevery draw\nis positive', fontsize=8.5, color=INK2)
    ax.set_xscale('log'); ax.set_xticks(n + [800], [str(v) for v in n + [800]])
    ax.set_xlabel('labelled calibration tiles (log scale)'); ax.set_ylabel('gain over published\nthreshold (points)')
    ax.set_title('LoveDA: how many labelled tiles the calibration needs')
    ax.legend(fontsize=8.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    save(fig, 'g07_learning_curve')


# ------------------------------------------------------------------ 5. lever 2
def lever2_concept():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
    s = {'grass': 0.62, 'tree': 0.48}
    w = {'grass': 0.57, 'tree': 1.70}
    for ax, scaled in zip(axes, (False, True)):
        vals = [s[k] * (w[k] if scaled else 1) for k in s]
        bars = ax.bar(list(s), vals, color=[AQUA, BLUE], width=0.5)
        win = int(np.argmax(vals))
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.2f}' + ('  wins' if i == win else ''),
                    ha='center', fontsize=9, weight='bold' if i == win else 'normal')
        ax.set_ylim(0, 1.0)
        ax.set_title('raw scores: grass wins (wrong)' if not scaled else
                     'scores × scale (grass 0.57, tree 1.70): tree wins')
    axes[0].set_ylabel('score for one pixel\nthat is really a tree')
    fig.suptitle('Illustrative pixel: lever 2 changes WHICH class wins', fontsize=10.5, y=1.04)
    save(fig, 'g08_lever2_concept')


def scale_grid():
    grid = np.round(np.exp(np.linspace(np.log(0.40), np.log(2.50), 11)), 3)
    wide = np.round(np.exp(np.linspace(np.log(0.10), np.log(10.0), 27)), 3)
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.scatter(wide, np.full_like(wide, 0.0), s=22, color=GREY, label='wide range 0.10 to 10 (27 values, the ablation)')
    ax.scatter(grid, np.full_like(grid, 0.6), s=40, color=ORANGE, label='method range 0.40 to 2.50 (11 values)')
    for g in grid:
        ax.text(g, 0.85, f'{g:g}', ha='center', fontsize=7.5, rotation=60)
    # fitted scales: LoveDA (ARGMAX_SCALING), Potsdam wide (ARGMAX_SCALING §range)
    love = {'background': 0.41, 'building': 0.59, 'water': 2.55, 'forest': 1.54}
    pots = {'tree (Potsdam)': 6.17, 'car (Potsdam)': 0.15}
    for k, v in love.items():
        ax.scatter([v], [1.6], marker='v', color=BLUE, s=50)
        ax.text(v, 1.75, k, ha='center', fontsize=7.5, color=BLUE, rotation=60)
    for k, v in pots.items():
        ax.scatter([v], [1.6], marker='v', color=AQUA, s=50)
        ax.text(v, 1.75, k, ha='center', fontsize=7.5, color=AQUA, rotation=60)
    ax.axvline(1.0, color=INK, lw=1, ls=':')
    ax.set_xscale('log'); ax.set_ylim(-0.4, 2.9); ax.set_yticks([])
    ax.set_xticks([0.1, 0.25, 0.4, 1, 2.5, 4, 10], ['0.1', '0.25', '0.4', '1', '2.5', '4', '10'])
    ax.set_xlabel('class scale (log axis: equal steps mean equal multiplication factors)')
    ax.scatter([], [], marker='v', color=BLUE, label='fitted on LoveDA')
    ax.scatter([], [], marker='v', color=AQUA, label='fitted on Potsdam (wide range)')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.35), ncol=2, fontsize=8.5)
    ax.set_title('Where the scale search looks, and where fitted classes landed')
    save(fig, 'g09_scale_grid')


def range_ablation():
    # ARGMAX_SCALING_RESULTS "FOUR DATASETS ON BOTH RANGES"
    d = ['DLRSD', 'Potsdam', 'LoveDA', 'UAVid']
    m1 = [5.84, 4.86, 1.16, 5.89]; s1 = [1.03, 0.35, 0.19, 1.51]
    m2 = [6.88, 5.52, 0.97, 5.65]; s2 = [0.92, 0.41, 0.75, 1.77]
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.4))
    b1 = ax.bar(x - w / 2 - 0.01, m1, w, yerr=s1, capsize=3, color=ORANGE, ecolor=INK2, label='0.40 to 2.50 (the method)')
    b2 = ax.bar(x + w / 2 + 0.01, m2, w, yerr=s2, capsize=3, color=GREY, ecolor=INK2, label='0.10 to 10 (wider)')
    for b, v, s in list(zip(b1, m1, s1)) + list(zip(b2, m2, s2)):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.15, f'{v:+.2f}', ha='center', fontsize=8)
    ax.set_xticks(x, ['DLRSD\nwider wins, but costs\n2.13 points of pixel accuracy', 'Potsdam\nwider wins',
                      'LoveDA\nwider loses, and fails\nthe stability test', 'UAVid\nwider loses'], fontsize=8)
    ax.set_ylabel('lever 2 gain (points)'); ax.set_ylim(0, 9.5)
    ax.legend(fontsize=8.5, loc='upper right')
    ax.set_title('Why the range stays 0.40 to 2.50: widening wins on two datasets and loses on two')
    save(fig, 'g10_range_ablation')


def uavid_vectors():
    # UAVID_RESULTS §18, deployed configuration fitted on the train split
    cls = ['background', 'building', 'road', 'car', 'tree', 'vegetation', 'human']
    w = [1.212, 1.788, 0.383, 0.495, 2.522, 0.383, 2.522]
    t = [0.300, 0.160, 0.405, 0.005, 0.115, 0.180, 0.005]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    y = np.arange(len(cls))
    a.barh(y, t, color=BLUE, height=0.6); a.axvline(0.3, color=INK, ls='--', lw=1)
    a.text(0.305, 6.45, 'published 0.3', fontsize=8)
    for i, v in enumerate(t):
        a.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=8)
    a.set_yticks(y, cls); a.set_xlim(0, 0.55); a.set_title('threshold per class (lever 1)')
    b.barh(y, w, color=ORANGE, height=0.6); b.axvline(1.0, color=INK, ls='--', lw=1)
    for i, v in enumerate(w):
        b.text(v + 0.03, i, f'{v:.3f}', va='center', fontsize=8)
    b.set_yticks(y, cls); b.set_xlim(0, 3.0); b.set_title('scale per class (lever 2)')
    b.text(1.02, 6.45, 'no change = 1', fontsize=8)
    fig.suptitle('UAVid: the full fitted rule, 14 numbers in total, fitted on 200 train frames', fontsize=10.5, y=1.04)
    save(fig, 'g11_uavid_vectors')


def vaihingen_potsdam():
    # VAIHINGEN_RESULTS §6 / §11
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    x = np.arange(2); w = 0.36
    p = [0.59, 4.86]; v = [2.02, 0.60]
    a.bar(x - w / 2, p, w, color=BLUE, label='Potsdam (normal colour camera, 5 cm)')
    a.bar(x + w / 2, v, w, color=AQUA, label='Vaihingen (infrared camera, 9 cm)')
    for i in range(2):
        a.text(i - w / 2, p[i] + 0.1, f'{p[i]:+.2f}', ha='center', fontsize=8)
        a.text(i + w / 2, v[i] + 0.1, f'{v[i]:+.2f}', ha='center', fontsize=8)
    a.set_xticks(x, ['lever 1 (threshold)', 'lever 2 (scale)']); a.set_ylabel('gain (points)')
    a.legend(fontsize=8, loc='upper left'); a.set_title('identical class words, opposite lever wins')
    a.set_ylim(0, 6.2)
    # where the starved class loses its missing pixels
    thr = [2.9, 15.7]; arg = [58.4, 27.2]
    b.barh([1, 0], thr, color=BLUE, height=0.5, label='lost to the threshold (lever 1 can reach)')
    b.barh([1, 0], arg, left=thr, color=ORANGE, height=0.5, label='lost at the argmax (only lever 2 can reach)')
    b.set_yticks([1, 0], ['Potsdam\ntree', 'Vaihingen\nlow\nvegetation'])
    b.set_xlabel('% of the class pixels the baseline gets wrong'); b.set_xlim(0, 70)
    b.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.22)); b.set_title('where the weakest class loses its pixels')
    save(fig, 'g12_vaihingen_potsdam')


# ------------------------------------------------------------------ 6. recovery and pixel accuracy
def recovery():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4))
    # WEEK1 §8.2 (36.6%), DISCARD_AFTER (79.2% five-fold), predict_student_analysis outcome (71.9 / 90.3)
    lab = ['lower the global\nthreshold to 0.1', 'both levers\n(five-fold)', 'both levers\n(1469 tiles)',
           'student fusion\n(1469 tiles)']
    v = [36.6, 79.2, 71.9, 90.3]
    bars = a.bar(lab, v, color=[GREY, BLUE, BLUE, AQUA], width=0.6)
    bar_labels(a, bars, v, '{:.1f}%', 1)
    a.set_ylim(0, 105); a.set_ylabel('of the rescued pixels,\n% that are correct')
    a.set_title('Rescued pixels: how many are right?'); a.tick_params(axis='x', labelsize=8)
    # STUDENT_RESULTS LoveDA discard
    lab2 = ['A published\nthreshold', 'C both\nlevers', 'FS student\nfusion']
    d = [29.23, 21.12, 13.52]
    bars = b.bar(lab2, d, color=[GREY, BLUE, AQUA], width=0.55)
    bar_labels(b, bars, d, '{:.2f}%', 0.5)
    b.set_ylim(0, 35); b.set_ylabel('real pixels still\nsent to background (%)')
    b.set_title('LoveDA: the thrown-away share more than halves')
    save(fig, 'g13_recovery')


def pixel_accuracy():
    # PIXEL_ACCURACY_RESULTS §3, §11, §12; VAIHINGEN §10
    d = ['DLRSD', 'Potsdam', 'UAVid', 'Vaihingen', 'LoveDA', 'LoveDA\nreal classes only']
    a = [59.00, 76.99, 79.24, 81.26, 64.07, 60.89]
    c = [65.79, 80.76, 84.81, 84.08, 63.70, 66.06]
    x = np.arange(len(d)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 3.4))
    b1 = ax.bar(x - w / 2 - 0.01, a, w, color=GREY, label='published pipeline')
    b2 = ax.bar(x + w / 2 + 0.01, c, w, color=BLUE, label='both levers')
    delta = [6.79, 3.77, 5.57, 2.82, -0.37, 5.16]          # as recorded (unrounded inputs)
    for i in range(len(d)):
        ax.text(x[i] + w / 2, c[i] + 0.8, f'{delta[i]:+.2f}', ha='center', fontsize=8.5, weight='bold')
    ax.set_xticks(x, d, fontsize=9); ax.set_ylim(50, 92); ax.set_ylabel('pixel accuracy (%)')
    ax.legend(fontsize=9, loc='upper left', ncol=2)
    ax.set_title('Share of ALL pixels labelled correctly: up on five of six columns')
    save(fig, 'g14_pixel_accuracy')


def e2e_chains():
    # verified by eval.py: WEEK3 §9c / ARGMAX_SCALING (LoveDA), ARGMAX_SCALING (Potsdam),
    # UAVID §18, DLRSD §1
    rungs = ['A  published', 'B  + lever 1', 'C  + lever 2']
    chains = {'Potsdam': [57.60, 58.35, 63.27], 'UAVid': [56.86, 57.92, 63.55],
              'LoveDA': [47.65, 47.68, 49.02], 'DLRSD': [37.27, 39.04, 44.42]}
    cols = [BLUE, ORANGE, AQUA, VIOLET]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for (k, v), c in zip(chains.items(), cols):
        ax.plot(range(3), v, 'o-', color=c, ms=7, label=k)
        ax.text(2.08, v[-1] + {'UAVid': 1.2, 'Potsdam': -1.2}.get(k, 0), f'{k} {v[0]:.2f} → {v[-1]:.2f}',
                va='center', fontsize=8.5, color=INK)
    ax.set_xticks(range(3), rungs); ax.set_xlim(-0.2, 3.3)
    ax.set_ylabel('mean Intersection over Union\n(official evaluation program)')
    ax.set_title('Verified end to end on held-out tiles, one rung at a time')
    save(fig, 'g15_e2e_chains')


# ------------------------------------------------------------------ 7. the student
def student_scene_disjoint():
    # STUDENT_RESULTS leak-check table (ResNet-18, scene-disjoint)
    d = ['Potsdam', 'Vaihingen', 'LoveDA']
    arms = {'PL fused (no new labels)': [5.02, 2.90, 1.45], 'student alone': [6.09, 4.26, 9.17],
            'student fused with SAM 3': [8.84, 7.00, 10.89]}
    x = np.arange(3); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, ((k, v), c) in enumerate(zip(arms.items(), [GREY, ORANGE, AQUA])):
        bars = ax.bar(x + (i - 1) * (w + 0.01), v, w, color=c, label=k)
        bar_labels(ax, bars, v, '{:+.2f}', 0.15)
    ax.set_xticks(x, d); ax.set_ylabel('gain over calibrated\nSAM 3 (points)')
    ax.set_title('ResNet-18 student, 200 labelled tiles, scenes held out (land-cover classes)')
    ax.legend(fontsize=8.5, loc='upper left'); ax.set_ylim(0, 13)
    save(fig, 'g16_student_resnet')


def breakeven():
    # STUDENT_RESULTS break-even table and DLRSD table
    n = [25, 50, 100, 200]
    data = {'Potsdam': ([0.59, -0.35, 3.05, 6.09], [6.25, 6.10, 7.83, 8.84]),
            'Vaihingen': ([-2.35, -0.98, 1.81, 4.26], [2.89, 4.51, 5.66, 7.00]),
            'LoveDA': ([-21.28, -10.50, -6.31, 9.17], [0.00, 3.60, 3.59, 10.89])}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, (k, (ss, fs)) in zip(axes, data.items()):
        ax.plot(n, ss, 'o-', color=ORANGE, label='student alone')
        ax.plot(n, fs, 's-', color=AQUA, label='student fused with SAM 3')
        ax.axhline(0, color=INK, lw=1); ax.set_xscale('log'); ax.set_xticks(n, [str(v) for v in n])
        ax.set_title(k); ax.set_xlabel('labelled tiles')
    nd = [25, 50, 100, 200, 400]
    axes[3].plot(nd, [-8.63, 5.26, 15.50, 20.01, 21.42], 'o-', color=ORANGE)
    axes[3].plot(nd, [0.00, 7.81, 12.66, 21.53, 22.63], 's-', color=AQUA)
    axes[3].axhline(0, color=INK, lw=1); axes[3].set_xscale('log')
    axes[3].set_xticks(nd, [str(v) for v in nd]); axes[3].set_title('DLRSD'); axes[3].set_xlabel('labelled tiles')
    axes[0].set_ylabel('gain over calibrated SAM 3\nat the same label budget')
    for ax in axes:
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9)
    fig.suptitle('Break-even: the fused line never goes below zero; the student alone needs about 50 to 200 tiles',
                 fontsize=10.5, y=1.04)
    save(fig, 'g17_breakeven')


def segformer():
    # STUDENT_RESULTS SegFormer table
    d = ['Potsdam', 'Vaihingen', 'LoveDA']
    ssr, sss = [6.09, 4.26, 9.17], [7.12, 5.94, 10.78]
    fsr, fss = [8.84, 7.00, 10.89], [9.18, 7.80, 11.59]
    x = np.arange(3); w = 0.2
    fig, ax = plt.subplots(figsize=(9, 3.4))
    specs = [(ssr, 'student alone, ResNet-18', '#f6b79b'), (sss, 'student alone, SegFormer-B2', ORANGE),
             (fsr, 'fused, ResNet-18', '#8fd6bc'), (fss, 'fused, SegFormer-B2', AQUA)]
    for i, (v, lab, c) in enumerate(specs):
        bars = ax.bar(x + (i - 1.5) * (w + 0.01), v, w, color=c, label=lab)
        bar_labels(ax, bars, v, '{:.1f}', 0.12)
    ax.set_xticks(x, d); ax.set_ylabel('gain over calibrated\nSAM 3 (points)'); ax.set_ylim(0, 14)
    ax.legend(fontsize=8, ncol=2, loc='upper left')
    ax.set_title('A stronger student helps, and fusion still adds on top')
    save(fig, 'g18_segformer')


def student_e2e():
    # STUDENT_RESULTS end-to-end (full mIoU, eval.py)
    d = ['Potsdam', 'Vaihingen', 'LoveDA']
    A = [57.88, 60.76, 47.58]; C = [62.30, 62.36, 48.73]; F = [69.61, 72.49, 60.60]
    x = np.arange(3); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, (v, lab, c) in enumerate([(A, 'A published pipeline', GREY), (C, 'C both levers', BLUE),
                                     (F, 'FS + SegFormer-B2 student', AQUA)]):
        bars = ax.bar(x + (i - 1) * (w + 0.01), v, w, color=c, label=lab)
        bar_labels(ax, bars, v, '{:.2f}', 0.3)
    ax.set_xticks(x, d); ax.set_ylim(40, 78); ax.set_ylabel('mean Intersection over Union')
    ax.legend(fontsize=8.5, loc='upper left', ncol=3)
    ax.set_title('Verified by the official evaluation program (every rung within 0.03 of prediction)')
    save(fig, 'g19_student_e2e')


def multidraw():
    # predict_student_analysis outcome, draw-to-draw table
    d = ['Potsdam', 'Vaihingen', 'LoveDA', 'DLRSD']
    fs, fss = [8.85, 7.38, 11.77, 24.20], [0.35, 0.40, 0.83, 1.68]
    ss, sss = [7.03, 5.56, 10.93, 24.72], [0.63, 0.31, 0.71, 1.30]
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 3.4))
    b1 = ax.bar(x - w / 2 - 0.01, ss, w, yerr=sss, capsize=3, color=ORANGE, ecolor=INK2, label='student alone')
    b2 = ax.bar(x + w / 2 + 0.01, fs, w, yerr=fss, capsize=3, color=AQUA, ecolor=INK2, label='student fused with SAM 3')
    for b, v, s in list(zip(b1, ss, sss)) + list(zip(b2, fs, fss)):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.3, f'{v:+.2f}', ha='center', fontsize=8)
    ax.set_xticks(x, d); ax.set_ylabel('gain over calibrated\nSAM 3 (points)'); ax.set_ylim(0, 30)
    ax.legend(fontsize=8.5, loc='upper left')
    ax.set_title('3 different calibration draws × 2 training seeds = 6 runs per dataset; 24 of 24 positive')
    save(fig, 'g20_multidraw')


def adaptive_ceiling():
    # predict_student_analysis outcome, adaptive-fusion ceiling (land cover)
    d = ['LoveDA', 'Potsdam', 'Vaihingen', 'DLRSD']
    best = [max(61.68, 60.87, 61.90), max(81.12, 79.06, 81.12), max(81.53, 79.67, 81.78), max(67.24, 69.63, 69.20)]
    fs = [61.68, 81.12, 81.53, 67.24]; ss = [60.87, 79.06, 79.67, 69.63]
    tile = [61.05, 83.49, 82.82, 75.56]; pix = [74.35, 88.23, 88.49, 80.83]
    x = np.arange(4); w = 0.19
    fig, ax = plt.subplots(figsize=(10, 3.6))
    specs = [(fs, 'FS: one fusion weight (deployed)', AQUA), (ss, 'student alone', ORANGE),
             (tile, 'tile oracle (peeks at labels)', VIOLET), (pix, 'pixel oracle (peeks at labels)', GREY)]
    for i, (v, lab, c) in enumerate(specs):
        bars = ax.bar(x + (i - 1.5) * (w + 0.01), v, w, color=c, label=lab)
        bar_labels(ax, bars, v, '{:.1f}', 0.3)
    room = [-0.85, 2.37, 1.03, 5.93]                       # as recorded
    for i in range(4):
        ax.text(x[i], 92.5, f'room per tile: {room[i]:+.2f}', ha='center', fontsize=8.5, weight='bold')
    ax.set_xticks(x, d); ax.set_ylim(50, 96); ax.set_ylabel('land-cover mean\nIntersection over Union')
    ax.legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    ax.set_title('How much a perfect per-tile choice of fusion weight could add (an upper bound, not a method)')
    save(fig, 'g21_adaptive_ceiling')


def audit():
    # AUDIT_CONINFER_RESULTS "audit after four pairs"
    pairs = ['ProC-SAM3 vs\nSegEarth-OV3\nLoveDA', 'ProC-SAM3 vs\nSegEarth-OV3\nPotsdam',
             'ConInfer vs\nSegEarth-OV\nPotsdam', 'ConInfer vs\nSegEarth-OV\nLoveDA']
    pub = [-0.58, 0.56, -0.08, 0.95]; cal = [-0.42, -0.27, -1.92, -3.41]
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 3.4))
    b1 = ax.bar(x - w / 2 - 0.01, pub, w, color=GREY, label='at each method\'s published setting')
    b2 = ax.bar(x + w / 2 + 0.01, cal, w, color=BLUE, label='after both get the same 200-tile calibration')
    bar_labels(ax, b1, pub, '{:+.2f}', 0.1); bar_labels(ax, b2, cal, '{:+.2f}', 0.1)
    ax.axhline(0, color=INK, lw=1); ax.set_xticks(x, pairs, fontsize=8)
    ax.set_ylabel('newer method minus older\n(land-cover points)'); ax.set_ylim(-4.5, 2)
    ax.legend(fontsize=8.5, loc='lower left')
    ax.set_title('The audit: no 2026 method keeps a land-cover lead under equal calibration')
    save(fig, 'g22_audit')


def vocabulary():
    # VOCABULARY_RESULTS, DLRSD §13
    lab = ['UAVid: "vegetation"\n→ "low vegetation"', 'Potsdam: "grass"\n→ "low vegetation"',
           'DLRSD: 3 words\nchanged', 'our whole method\non LoveDA']
    v = [3.53, -2.71, 1.71, 2.32]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    bars = ax.bar(lab, v, color=[AQUA, RED, AQUA, BLUE], width=0.55)
    bar_labels(ax, bars, v, '{:+.2f}', 0.1)
    ax.axhline(0, color=INK, lw=1); ax.set_ylabel('change in mean\nIntersection over Union')
    ax.tick_params(axis='x', labelsize=8.5); ax.set_ylim(-3.6, 4.5)
    ax.set_title('Changing one or two words can move the score more than any method')
    save(fig, 'g23_vocabulary')


def crossfit():
    fig, ax = plt.subplots(figsize=(9.5, 2.9))
    ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=c, ec=GREY))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8.8)
    box(0.1, 1.9, 2.2, 0.8, '200 labelled tiles,\nsplit at random in half', '#f1f0ec')
    box(2.9, 2.2, 1.8, 0.55, 'half A (100)', '#e3eefb'); box(2.9, 1.4, 1.8, 0.55, 'half B (100)', '#fde9df')
    box(5.3, 2.2, 2.0, 0.55, 'student a learns A', '#e3eefb'); box(5.3, 1.4, 2.0, 0.55, 'student b learns B', '#fde9df')
    box(7.8, 2.2, 2.1, 0.55, 'b predicts A tiles', '#fde9df'); box(7.8, 1.4, 2.1, 0.55, 'a predicts B tiles', '#e3eefb')
    for y in (2.47, 1.67):
        for x in (4.7, 7.3):
            ax.annotate('', xy=(x + 0.55 if x == 4.7 else x + 0.5, y), xytext=(x + 0.02, y),
                        arrowprops=dict(arrowstyle='->', color=INK2))
    ax.text(5, 0.75, 'So every calibration prediction comes from a student that NEVER saw that tile, and the fusion\n'
            'weight is fitted on honest predictions. On test tiles the two students\' probabilities are averaged.',
            ha='center', fontsize=9, color=INK)
    save(fig, 'g24_crossfit')


def folds():
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ax.set_xlim(0, 5); ax.set_ylim(-0.9, 5.3); ax.axis('off')
    for r in range(5):
        for c in range(5):
            col = ORANGE if c == r else '#cfe0f7'
            ax.add_patch(Rectangle((c + 0.03, 4.2 - r * 1.0), 0.94, 0.8, fc=col, ec='white'))
        ax.text(-0.05, 4.6 - r, f'fold {r + 1}', ha='right', va='center', fontsize=9)
    ax.text(2.5, -0.55, 'blue = tiles used to FIT the thresholds and scales;  orange = tiles used only to SCORE them.\n'
            'Every tile is scored exactly once, never by a rule that was fitted on it.', ha='center', fontsize=8.8)
    save(fig, 'g25_folds')


def next_steps():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6)
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=c, ec=GREY))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8.6)
    box(0.1, 1.4, 2.0, 0.9, 'Adaptive rule result\n(running now)', '#f1f0ec')
    box(2.9, 2.4, 3.0, 0.95, 'Passes: adds at least a quarter\nof the room on Potsdam AND DLRSD\n→ verify end to end, add to paper',
        '#dff3ea')
    box(2.9, 0.3, 3.0, 0.95, 'Fails: adaptive fusion is closed;\nreport one fusion weight;\nno second rule is tried', '#fde9df')
    box(6.6, 1.4, 3.3, 1.0, 'Either way, next:\n1. UAVid student results\n2. swap the teacher (CLIP pipelines)\n3. write the paper', '#e3eefb')
    for (x0, y0, x1, y1) in ((2.1, 1.95, 2.9, 2.85), (2.1, 1.75, 2.9, 0.8), (5.9, 2.85, 6.6, 2.1), (5.9, 0.8, 6.6, 1.7)):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.4))
    save(fig, 'g26_next')


if __name__ == '__main__':
    for f in (pipeline, iou_example, global_threshold, precision_recall, fitted_thresholds,
              lever_results, learning_curve, lever2_concept, scale_grid, range_ablation,
              uavid_vectors, vaihingen_potsdam, recovery, pixel_accuracy, e2e_chains,
              student_scene_disjoint, breakeven, segformer, student_e2e, multidraw,
              adaptive_ceiling, audit, vocabulary, crossfit, folds, next_steps):
        f()
    print('wrote', len(list(OUT.glob('*.pdf'))), 'figures to', OUT)
