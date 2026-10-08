"""Figures for explainer/student_teacher.pdf (the teacher-student explainer for the guide).

REAL DATA ONLY. Two kinds of input, and nothing else:
  1. `results/explainer/*.npz` -- (gt, pred, score-bin) histograms and pixel samples exported
     from the workstation caches by scripts/export_explainer_data.py (its SELF-CHECKs reproduced
     every recorded deployment). Every curve drawn from them is recomputed here and checked
     against the recorded number before it is plotted.
  2. Measured result tables, typed once below in RESULTS, each with the file it comes from.

The only drawing that is not data is the workflow animation (frames_*): a schematic of the
pipeline whose read-outs are the measured Potsdam numbers.

    python explainer/make_student_figures.py      # -> explainer/figures/st_*.pdf, frames/*.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from tau_oracle import confusion_at, per_class_iou, NBINS        # noqa: E402

FIG = ROOT / 'explainer' / 'figures'
FRM = ROOT / 'explainer' / 'frames'
FIG.mkdir(exist_ok=True)
FRM.mkdir(exist_ok=True)
EXP = ROOT / 'results' / 'explainer'

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight',
    'savefig.dpi': 220,
})
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = '#2a78d6', '#eb6834', '#1b7f3b', '#b3261e', '#7a7a7a', '#7b4fa0'


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    plt.close(fig)
    print(f'  wrote figures/{name}.pdf')


def check(label, got, want, tol):
    ok = abs(got - want) <= tol
    print(f'  CHECK {label}: {got:.2f} vs recorded {want:.2f} {"ok" if ok else "MISMATCH"}')
    if not ok:
        raise SystemExit(f'{label} does not reproduce the recorded value; refusing to plot')


# ------------------------------------------------------------------ measured result tables
# Every number below is copied from the file named beside it. Nothing is estimated.
RESULTS = dict(
    # WEEK1_RESULTS.md §7.2, §7.3 (LoveDA val, 1669 tiles)
    tau_sweep=dict(tau=[0.5, 0.3, 0.1], miou=[47.37, 46.64, 41.83], discard=[29.68, 20.55, 10.88]),
    discard_cls={'forest': (34.60, 19.38, 7.17), 'water': (32.22, 22.45, 14.40),
                 'agricultural': (31.91, 24.19, 14.40), 'barren': (24.98, 9.94, 1.83),
                 'road': (23.16, 16.96, 4.66), 'building': (18.72, 13.00, 4.52)},
    # 5-fold, mean ± sd. WEEK3 §9b, ARGMAX_SCALING_RESULTS, UAVID §12/§16, DLRSD §7/§8,
    # VAIHINGEN §6, CONINFER_RESULTS §7.1a, ARGMAX_SCALING (ConInfer Potsdam)
    levers=[
        ('LoveDA', 'SAM 3', 1.18, 0.45, 1.16, 0.19, True),
        ('Potsdam', 'SAM 3', 0.59, 0.50, 4.86, 0.35, True),
        ('UAVid', 'SAM 3', 1.34, 0.39, 5.89, 1.51, True),
        ('DLRSD', 'SAM 3', 2.37, 0.63, 5.84, 1.03, True),
        ('Vaihingen', 'SAM 3', 2.02, 0.89, 0.60, 0.42, False),
        ('LoveDA', 'CLIP', 2.51, 0.34, -0.10, 0.14, True),
        ('Potsdam', 'CLIP', 1.99, 0.17, 1.77, 0.12, True),
    ],
    # DISCARD_AFTER_RESULTS.md (LoveDA, 5-fold held out) and WEEK1 §8.2
    recovery=[('lower the global τ\n0.5 → 0.1', 36.6), ('lever 1\nper-class τ', 77.7),
              ('levers 1 + 2', 79.2), ('levers 1 + 2\n(Potsdam)', 64.0)],
    # THRESHOLD_LAW_RESULTS.md §12: mIoU lost by a fully label-free threshold (gate 0.5)
    labelfree=dict(
        caches=['DLRSD', 'Potsdam', 'LoveDA', 'UAVid val', 'UAVid train', 'OEM', 'ConInfer'],
        identity=[2.72, 5.24, 1.56, 1.37, 1.41, 3.24, 2.94],
        agree=[7.49, 1.85, 4.37, 3.58, 3.70, 6.35, np.nan],
        agree_all=[7.52, 1.85, 1.53, 3.58, 3.80, 3.80, np.nan],
        mixture=[5.22, 8.66, 0.67, 9.06, 7.88, 5.43, 6.49]),
    # AGREEMENT_RESULTS.md: Δ land cover vs published τ, 5 folds
    agreement=dict(
        targets=['LoveDA\nSAM 3', 'LoveDA\nSegEarth-OV', 'LoveDA\nConInfer',
                 'Potsdam\nSAM 3', 'Potsdam\nSegEarth-OV', 'Potsdam\nConInfer'],
        DS=[-3.13, 1.06, -0.40, -1.46, 1.20, 1.11], CONS=[-1.12, 4.21, 0.30, 0.05, 1.89, 1.62],
        Pstar=[0.85, 4.01, 1.63, 1.19, 2.84, 2.42], M=[1.15, 4.57, 1.96, 1.05, 2.90, 2.52]),
    # AUDIT_PROCSAM3_RESULTS.md, AUDIT_CONINFER_RESULTS.md (land cover, challenger − base)
    audit=[('ProC-SAM3 vs SegEarth-OV3\nLoveDA', -0.58, -0.42, 0.32),
           ('ProC-SAM3 vs SegEarth-OV3\nPotsdam', 0.56, -0.27, 0.44),
           ('ConInfer vs SegEarth-OV\nPotsdam', -0.08, -1.92, 0.66),
           ('ConInfer vs SegEarth-OV\nLoveDA', 0.95, -3.41, 0.93)],
    # STUDENT_RESULTS.md, scene-disjoint, ResNet-18, land cover Δ vs C, mean of 2 seeds
    resnet={'Potsdam': (71.94, 5.02, 8.84, 4.78, 6.09), 'Vaihingen': (73.73, 2.90, 7.00, 0.88, 4.26),
            'LoveDA': (50.08, 1.45, 10.89, -2.00, 9.17)},
    # STUDENT_RESULTS.md, break-even budget (SS, FS) at N = 25, 50, 100, 200
    curve={'Potsdam': ([0.59, -0.35, 3.05, 6.09], [6.25, 6.10, 7.83, 8.84]),
           'Vaihingen': ([-2.35, -0.98, 1.81, 4.26], [2.89, 4.51, 5.66, 7.00]),
           'LoveDA': ([-21.28, -10.50, -6.31, 9.17], [0.00, 3.60, 3.59, 10.89])},
    # prereg/predict_student_segformer.md outcome (SS, FS), ResNet then SegFormer-B2
    segformer={'Potsdam': (6.09, 8.84, 7.12, 9.18), 'Vaihingen': (4.26, 7.00, 5.94, 7.80),
               'LoveDA': (9.17, 10.89, 10.78, 11.59)},
    # prereg/predict_student_e2e.md outcome: eval.py, seed 0 (full, land cover) for A, C, FS
    e2e={'Potsdam': dict(pub=57.8, A=(57.88, 66.00), C=(62.30, 71.92), FS=(69.61, 81.11), n=1728),
         'Vaihingen': dict(pub=60.8, A=(60.76, 71.64), C=(62.36, 73.73), FS=(72.49, 81.74), n=398),
         'LoveDA': dict(pub=47.4, A=(47.58, 47.88), C=(48.73, 50.07), FS=(60.60, 61.43), n=1469)},
    # eval.py per-class FS − C (the e2e SUMMARY)
    perclass={
        'Potsdam': [('road', 6.20), ('building', 5.42), ('grass', 11.05), ('tree', 16.17),
                    ('car', 7.12), ('clutter*', -2.08)],
        'Vaihingen': [('road', 7.69), ('building', 3.31), ('grass', 16.00), ('tree', 7.29),
                      ('car', 5.77), ('clutter*', 20.72)],
        'LoveDA': [('background*', 14.90), ('building', 2.32), ('road', 8.77), ('water', 7.42),
                   ('barren', 15.47), ('forest', 13.12), ('agricultural', 21.07)]},
)
DS3 = ['Potsdam', 'Vaihingen', 'LoveDA']


# ------------------------------------------------------------------ 1. the residual
def fig_residual():
    r = RESULTS['tau_sweep']
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    a = ax[0]
    a.plot(r['tau'], r['miou'], 'o-', color=BLUE, label='mIoU')
    a.set_xlabel('global threshold τ'); a.set_ylabel('mIoU (%)', color=BLUE)
    a.invert_xaxis()
    b = a.twinx(); b.spines['right'].set_visible(True)
    b.plot(r['tau'], r['discard'], 's--', color=ORANGE, label='real-class px discarded')
    b.set_ylabel('real-class pixels discarded (%)', color=ORANGE)
    for t, m, d in zip(r['tau'], r['miou'], r['discard']):
        a.annotate(f'{m:.2f}', (t, m), textcoords='offset points', xytext=(0, 6), ha='center',
                   fontsize=7, color=BLUE)
    a.set_title('LoveDA: lowering the one threshold recovers pixels\nand loses mIoU')
    a = ax[1]
    names = list(RESULTS['discard_cls'])
    vals = np.array([RESULTS['discard_cls'][n] for n in names])
    x = np.arange(len(names)); wd = 0.26
    for k, (t, col) in enumerate(zip((0.5, 0.3, 0.1), (RED, ORANGE, '#e9b44c'))):
        a.bar(x + (k - 1) * wd, vals[:, k], wd, color=col, label=f'τ = {t}')
    a.set_xticks(x, names, rotation=25, ha='right'); a.set_ylabel('% of the class discarded')
    a.set_title('Discard per class: shallow (barren) vs deep (water, agricultural)')
    a.legend(frameon=False)
    fig.tight_layout(); save(fig, 'st_residual')


# ------------------------------------------------------------------ 2. one threshold is the wrong shape
def fig_shape():
    z = np.load(EXP / 'loveda.npz')
    H = z['H_all_w1']; nc = H.shape[0]; bg = 0
    names = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural']
    grid = np.arange(NBINS + 1) / NBINS
    base = float(np.nanmean(per_class_iou(confusion_at(H, np.full(nc, 0.5), bg, NBINS))))
    check('LoveDA published τ = 0.5, full split', base, 47.37, 0.05)
    glob = [float(np.nanmean(per_class_iou(confusion_at(H, np.full(nc, t), bg, NBINS)))) for t in grid]
    curves = np.zeros((nc, len(grid)))
    for k, t in enumerate(grid):
        tv = np.full(nc, 0.5)
        for c in range(1, nc):
            tv[c] = t
        # separability: class c's IoU depends on τ_c only, so one sweep of a shared vector
        # gives every class's own curve at once
        curves[:, k] = per_class_iou(confusion_at(H, np.full(nc, t), bg, NBINS))
    best = np.full(nc, 0.5)
    for c in range(1, nc):
        best[c] = grid[int(np.nanargmax(curves[c]))]
    per_real = float(np.nanmean(per_class_iou(confusion_at(H, best, bg, NBINS))))
    gbest = grid[int(np.argmax(glob))]
    # the recorded oracle (tau_oracle.py) maximises FULL mIoU: coordinate ascent from the best
    # shared τ, which also moves the catch-all's IoU through the discarded pixels
    tv = np.full(nc, gbest); cur = max(glob)
    for _ in range(6):
        moved = False
        for c in range(1, nc):
            for t in grid:
                tr = tv.copy(); tr[c] = t
                v = float(np.nanmean(per_class_iou(confusion_at(H, tr, bg, NBINS))))
                if v > cur + 1e-9:
                    cur, tv, moved = v, tr, True
        if not moved:
            break
    per = cur
    check('LoveDA per-class oracle (full mIoU)', per, 48.83, 0.05)
    print(f'  oracle vector: ' + ', '.join(f'{names[c]} {tv[c]:.3f}' for c in range(1, nc))
          + f'; own-IoU optima give {per_real:.2f}')
    best = tv
    print(f'  LoveDA: best shared τ {gbest:.3f} -> {max(glob):.2f}; per-class own-IoU optima -> {per:.2f}')
    check('LoveDA best global τ', max(glob), 47.41, 0.05)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a = ax[0]
    cols = [GREY, BLUE, ORANGE, '#1f9ec2', '#a0522d', GREEN, PURPLE]
    for c in range(1, nc):
        a.plot(grid, curves[c], color=cols[c], lw=1.3, label=names[c])
        a.plot(best[c], curves[c, int(round(best[c] * NBINS))], 'o', color=cols[c], ms=4)
    a.axvline(0.5, color='k', ls=':', lw=1); a.text(0.505, 3, 'published\nτ = 0.5', fontsize=6.5)
    a.set_xlabel('threshold of that class, τ_c'); a.set_ylabel('IoU of the class (%)')
    a.set_title('Each class peaks at its own threshold (dots)')
    a.legend(frameon=False, ncol=2, fontsize=6.5, loc='lower left')
    a.set_ylim(0, 72)
    a = ax[1]
    a.plot(grid, glob, color=GREY, lw=1.5, label='one shared τ')
    a.axhline(per, color=BLUE, lw=1.4, label=f'one τ per class: {per:.2f}')
    a.plot(gbest, max(glob), 'ko', ms=3.5)
    a.annotate(f'best shared τ = {gbest:.3f}: {max(glob):.2f}\npublished τ = 0.5: {base:.2f}',
               (gbest, max(glob)), xytext=(0.48, 38), fontsize=7,
               arrowprops=dict(arrowstyle='->', lw=0.7))
    a.set_ylim(35, 50); a.set_xlabel('shared threshold τ'); a.set_ylabel('mIoU (%)')
    a.set_title('LoveDA, all 1669 tiles (oracle sweep)')
    a.legend(frameon=False, loc='lower center')
    fig.tight_layout(); save(fig, 'st_shape')
    return dict(base=base, gbest=gbest, glob=max(glob), per=per, best=best, per_real=per_real)


# ------------------------------------------------------------------ 3. the levers on every cell
def fig_levers():
    L = RESULTS['levers']
    lab = [f'{d}\n({b})' for d, b, *_ in L]
    x = np.arange(len(L)); wd = 0.36
    fig, a = plt.subplots(figsize=(7.2, 2.6))
    l1 = [r[2] for r in L]; s1 = [r[3] for r in L]; l2 = [r[4] for r in L]; s2 = [r[5] for r in L]
    a.bar(x - wd / 2, l1, wd, yerr=s1, color=BLUE, capsize=2, label='lever 1: per-class τ (B − A)')
    bars = a.bar(x + wd / 2, l2, wd, yerr=s2, color=ORANGE, capsize=2,
                 label='lever 2: per-class scale (C − B)')
    for b_, r in zip(bars, L):
        if not r[6]:
            b_.set_hatch('////'); b_.set_facecolor('white'); b_.set_edgecolor(ORANGE)
    a.axhline(0, color='k', lw=0.6)
    a.set_xticks(x, lab, fontsize=7); a.set_ylabel('Δ mIoU, 5-fold mean ± sd')
    a.set_title('Lever 1 is the reliable lever; lever 2 is large where one class steals another\'s '
                'pixels (hatched = not readable)')
    a.legend(frameon=False, loc='upper left')
    fig.tight_layout(); save(fig, 'st_levers')


def fig_lever_geometry():
    """Real Potsdam tree/grass pixels: where the argmax boundary sits before and after lever 2."""
    z = np.load(EXP / 'pairs_potsdam.npz', allow_pickle=True)
    S, gt = z['S'], z['gt']; cls = [str(c) for c in z['classes']]
    a_, b_ = int(z['a']), int(z['b'])
    w = np.load(EXP / 'potsdam.npz')['w']
    print(f'  pairs_potsdam: a={cls[a_]} b={cls[b_]}, w ratio {w[a_] / w[b_]:.2f}')
    ia, ib = S[:, a_], S[:, b_]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for k, (a, ratio, ttl) in enumerate(zip(ax, (1.0, w[a_] / w[b_]),
                                          ('baseline: argmax, w = 1', 'lever 2: argmax of w·s'))):
        for g, col, nm in ((b_, '#9acd32', cls[b_]), (a_, '#0b5d2a', cls[a_])):     # gt is 0-based here
            m = gt == g
            a.scatter(ib[m], ia[m], s=2, alpha=0.3, color=col, label=f'true {nm}', rasterized=True)
            if k:
                won = (ia[m] * ratio > ib[m]) == (g == a_)
                a.text(0.97, 0.66 if g == a_ else 0.58, f'{nm}: {100 * won.mean():.0f}% on its side',
                       ha='right', fontsize=6.8, color=col, bbox=dict(fc='white', ec='none', pad=1))
            else:
                won = (ia[m] > ib[m]) == (g == a_)
                a.text(0.97, 0.66 if g == a_ else 0.58, f'{nm}: {100 * won.mean():.0f}% on its side',
                       ha='right', fontsize=6.8, color=col, bbox=dict(fc='white', ec='none', pad=1))
        xs = np.linspace(0, 1, 50)
        a.plot(xs, np.clip(xs / ratio, 0, 1), 'k', lw=1.2)
        a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.set_xlabel(f'score of "{cls[b_]}"')
        a.set_title(ttl + (f'\nw_{cls[a_]} / w_{cls[b_]} = {ratio:.2f}' if k else '\n'), fontsize=8)
        a.text(0.97, 0.03, f'{cls[b_]} wins', ha='right', fontsize=7)
        a.text(0.03, 0.93, f'{cls[a_]} wins', fontsize=7)
    ax[0].set_ylabel(f'score of "{cls[a_]}"')
    ax[0].legend(frameon=False, loc='upper right', markerscale=4, bbox_to_anchor=(1.0, 0.42))
    fig.suptitle('Potsdam held-out pixels (real sample of 6000): lever 2 rotates the decision line',
                 fontsize=9)
    fig.tight_layout(); save(fig, 'st_lever2_geometry')


def fig_recovery():
    r = RESULTS['recovery']
    fig, a = plt.subplots(figsize=(4.6, 2.3))
    names = [n for n, _ in r]; v = [p for _, p in r]
    cols = [RED, BLUE, ORANGE, '#c98a2e']
    a.barh(range(len(r)), v, color=cols)
    for i, p in enumerate(v):
        wr = (100 - p) / p
        a.text(p + 1, i, f'{p:.1f}% correct  ({wr:.2f} wrong per right)', va='center', fontsize=7)
    a.set_yticks(range(len(r)), names); a.invert_yaxis(); a.set_xlim(0, 135)
    a.set_xlabel('share of recovered pixels that are correct (%)')
    a.set_title('Recovering the discarded pixels: the global knob vs the per-class rule')
    fig.tight_layout(); save(fig, 'st_recovery')


# ------------------------------------------------------------------ 4. why label-free fails
def fig_labelfree():
    d = RESULTS['labelfree']
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]; x = np.arange(len(d['caches'])); wd = 0.2
    for k, (key, col, nm) in enumerate((('identity', GREY, 'raw score as precision (null)'),
                                        ('agree', BLUE, 'head agreement'),
                                        ('agree_all', '#7fb2ec', 'head agreement, all px'),
                                        ('mixture', ORANGE, '2-component mixture'))):
        a.bar(x + (k - 1.5) * wd, d[key], wd, color=col, label=nm)
    a.axhline(0.5, color=RED, ls='--', lw=1); a.text(6.6, 0.75, 'gate 0.5', color=RED, fontsize=7,
                                                    ha='right')
    a.set_xticks(x, d['caches'], rotation=25, ha='right'); a.set_ylabel('mIoU lost vs labelled fit')
    a.set_title('Route 1, own scores: 0 of 7 caches within the gate')
    a.legend(frameon=False, fontsize=6.3)
    a = ax[1]; g = RESULTS['agreement']; x = np.arange(len(g['targets'])); wd = 0.2
    for k, (key, col, nm) in enumerate((('DS', RED, 'Dawid–Skene (label-free)'),
                                        ('CONS', GREY, 'consensus (label-free)'),
                                        ('Pstar', PURPLE, 'P*: EM with labelled priors'),
                                        ('M', BLUE, '200 labelled tiles'))):
        a.bar(x + (k - 1.5) * wd, g[key], wd, color=col, label=nm)
    a.axhline(0, color='k', lw=0.6)
    a.set_xticks(x, g['targets'], fontsize=6.0, rotation=30, ha='right'); a.set_ylabel('Δ land cover vs published τ')
    a.set_title('Route 3, cross-model agreement')
    a.legend(frameon=False, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax[0].legend(frameon=False, fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.tight_layout(); save(fig, 'st_labelfree')


def fig_audit():
    r = RESULTS['audit']
    fig, a = plt.subplots(figsize=(6.4, 2.4))
    for i, (nm, pub, aft, sd) in enumerate(r):
        a.plot([pub, aft], [i, i], color=GREY, lw=1)
        a.plot(pub, i, 'o', color=ORANGE, ms=6, label='at each method\'s published τ' if i == 0 else None)
        a.errorbar(aft, i, xerr=sd, fmt='s', color=BLUE, ms=5, capsize=2,
                   label='both given the same 200-tile calibration' if i == 0 else None)
    a.axvline(0, color='k', lw=0.7)
    a.set_yticks(range(len(r)), [n for n, *_ in r], fontsize=7); a.invert_yaxis()
    a.set_xlabel('challenger − base, land-cover mIoU (positive = challenger ahead)')
    a.set_title('Equal calibration absorbs every 2026 challenger\'s land-cover lead')
    a.legend(frameon=False, loc='upper left', fontsize=7)
    fig.tight_layout(); save(fig, 'st_audit')


# ------------------------------------------------------------------ 5. the student
def fig_student_resnet():
    r = RESULTS['resnet']; x = np.arange(3); wd = 0.2
    fig, a = plt.subplots(figsize=(6.2, 2.5))
    for k, (j, col, nm) in enumerate(((3, '#9bbbe0', 'SP: pseudo-label student alone'),
                                      (1, BLUE, 'FP: C fused with SP (label-free beyond C)'),
                                      (4, '#f2b38f', 'SS: supervised student alone'),
                                      (2, ORANGE, 'FS: C fused with SS'))):
        v = [r[d][j] for d in DS3]
        a.bar(x + (k - 1.5) * wd, v, wd, color=col, label=nm)
        for xi, vi in zip(x, v):
            a.text(xi + (k - 1.5) * wd, vi + (0.25 if vi >= 0 else -0.9), f'{vi:+.1f}', ha='center',
                   fontsize=6)
    a.axhline(0, color='k', lw=0.7)
    a.set_xticks(x, [f'{d}\n(C = {r[d][0]:.2f})' for d in DS3])
    a.set_ylabel('Δ land-cover mIoU vs C')
    a.set_title('ResNet-18 students, 200 scene-disjoint labelled tiles, 2 seeds')
    a.legend(frameon=False, fontsize=6.5, loc='upper left')
    fig.tight_layout(); save(fig, 'st_student_resnet')


def fig_breakeven():
    N = [25, 50, 100, 200]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
    for a, d in zip(ax, DS3):
        ss, fs = RESULTS['curve'][d]
        a.axhline(0, color='k', lw=0.8, label='C: calibrated SAM 3 (same N)')
        a.plot(N, ss, 'o--', color=ORANGE, label='student alone (SS)')
        a.plot(N, fs, 's-', color=BLUE, label='fused (FS)')
        a.set_xscale('log'); a.set_xticks(N, [str(n) for n in N]); a.minorticks_off()
        a.set_title(d); a.set_xlabel('labelled tiles N')
        if d == 'LoveDA':
            a.set_ylim(-23, 13)
    ax[0].set_ylabel('Δ land-cover mIoU vs C')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.07))
    fig.suptitle('The break-even budget: the student alone must earn its place; the fused rule '
                 'never falls below C', fontsize=9)
    fig.tight_layout(); save(fig, 'st_breakeven')


def fig_segformer():
    r = RESULTS['segformer']; x = np.arange(3); wd = 0.2
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a = ax[0]
    for k, (j, col, nm) in enumerate(((0, '#f2b38f', 'SS ResNet-18'), (2, ORANGE, 'SS SegFormer-B2'),
                                      (1, '#9bbbe0', 'FS ResNet-18'), (3, BLUE, 'FS SegFormer-B2'))):
        v = [r[d][j] for d in DS3]
        a.bar(x + (k - 1.5) * wd, v, wd, color=col, label=nm)
    a.set_xticks(x, DS3); a.set_ylabel('Δ land-cover mIoU vs C')
    a.set_title('A stronger student is stronger, and fusion stays best')
    a.legend(frameon=False, fontsize=6.5, ncol=2, loc='upper left'); a.set_ylim(0, 14.5)
    a = ax[1]
    rn = [r[d][1] - r[d][0] for d in DS3]; sf = [r[d][3] - r[d][2] for d in DS3]
    a.bar(x - 0.18, rn, 0.36, color='#9bbbe0', label='with ResNet-18')
    a.bar(x + 0.18, sf, 0.36, color=BLUE, label='with SegFormer-B2')
    for xi, u, v in zip(x, rn, sf):
        a.text(xi - 0.18, u + 0.05, f'{u:+.2f}', ha='center', fontsize=6.5)
        a.text(xi + 0.18, v + 0.05, f'{v:+.2f}', ha='center', fontsize=6.5)
    a.set_xticks(x, DS3); a.set_ylabel('FS − SS (what SAM 3 adds)')
    a.set_title('SAM 3\'s share shrinks, never vanishes'); a.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); save(fig, 'st_segformer')


def fig_e2e():
    r = RESULTS['e2e']
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.6))
    x = np.arange(3); wd = 0.26
    for j, (a, met) in enumerate(zip(ax, ('full mIoU', 'land-cover mIoU'))):
        for k, (rung, col, nm) in enumerate((('A', GREY, 'A: published τ'),
                                             ('C', BLUE, 'C: + levers 1 and 2'),
                                             ('FS', ORANGE, 'FS: + SegFormer-B2 student'))):
            v = [r[d][rung][j] for d in DS3]
            a.bar(x + (k - 1) * wd, v, wd, color=col, label=nm)
            for xi, vi in zip(x, v):
                a.text(xi + (k - 1) * wd, vi + 0.6, f'{vi:.1f}', ha='center', fontsize=6)
        if j == 0:
            for xi, d in zip(x, DS3):
                a.plot([xi - 1.5 * wd, xi + 1.5 * wd], [r[d]['pub']] * 2, 'k--', lw=0.9)
            a.plot([], [], 'k--', lw=0.9, label='SegEarth-OV3 published')
        a.set_xticks(x, [f'{d}\n({r[d]["n"]} tiles)' for d in DS3]); a.set_ylim(40, 88)
        a.set_ylabel(met + ' (%)'); a.set_title(f'eval.py, unmodified evaluator: {met}')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, ncol=4, loc='lower center', bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, 'st_e2e')


def fig_perclass():
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[6, 6, 7]))
    for a, d in zip(ax, DS3):
        rows = RESULTS['perclass'][d]
        v = [x for _, x in rows]
        a.barh(range(len(rows)), v, color=[GREY if n.endswith('*') else BLUE for n, _ in rows])
        a.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=7); a.invert_yaxis()
        a.axvline(0, color='k', lw=0.6); a.set_title(d); a.set_xlabel('IoU gain FS − C')
        for i, x in enumerate(v):
            a.text(x + (0.3 if x >= 0 else -0.3), i, f'{x:+.1f}', va='center',
                   ha='left' if x >= 0 else 'right', fontsize=6.5)
        a.set_xlim(min(0, min(v)) - 4, max(v) + 5)
    fig.suptitle('Where the student adds, per class (eval.py, seed 0; * = catch-all)', fontsize=9)
    fig.tight_layout(); save(fig, 'st_perclass')


# ------------------------------------------------------------------ 6. the workflow animation
STAGES = [
    ('input', 'Input tile', 'RGB tile\n+ class names'),
    ('sam3', 'SAM 3 (frozen)', 'one pass per prompt\nscore s_c(x) per class'),
    ('argmax', 'Argmax: lever 2', 'pred = argmax_c w_c s_c(x)\ndecides WHO wins'),
    ('thr', 'Threshold: lever 1', 'keep if s_pred ≥ τ_pred\nelse catch-all'),
    ('student', 'Student', 'SegFormer-B2 trained on\n200 labelled tiles: p_c(x)'),
    ('argmax', 'Fused argmax', 'argmax_c [log w_c s_c\n + α log p_c(x)]'),
    ('out', 'Output map', 'one label per pixel\nscored by eval.py'),
]
CAPTIONS = [
    'Step 1. The image and the class names are the only inputs at inference.',
    'Step 2. SAM 3 scores every pixel for every class, s_c = max(P_sem, P_inst) x S_pres. '
    'Its weights are never changed.',
    'Step 3 (lever 2). Each class score is multiplied by a fitted w_c before the argmax: '
    'this changes WHICH class wins a pixel.',
    'Step 4 (lever 1). The winner is kept only if its RAW score clears its own τ_c: '
    'this changes WHETHER it is kept.',
    'Step 5. A small network trained on the same 200 labelled tiles gives a second opinion p_c(x).',
    'Step 6. The student enters at the argmax, beside lever 2. α is fitted on the 200 tiles; '
    'α = 0 returns calibrated SAM 3 exactly.',
    'Step 7. Potsdam, 1728 held-out tiles, eval.py: published τ 57.88, '
    'levers 62.30, + student 69.61 mIoU.',
]
READOUT = ['', '', '', 'Potsdam, levers 1+2 (C): 62.30 mIoU', '', '',
           'Potsdam, + student (FS): 69.61 mIoU']


def draw_frame(k, path):
    fig, a = plt.subplots(figsize=(8.0, 3.0))
    a.set_xlim(0, 8); a.set_ylim(0, 3); a.axis('off')
    pos = {'input': (0.05, 1.75), 'sam3': (1.62, 1.75), 'argmax': (3.19, 1.75),
           'thr': (4.76, 1.75), 'out': (6.33, 1.75), 'student': (1.62, 0.45)}
    W, H = 1.42, 0.85
    cur = STAGES[k]
    reached = {s[0] for s in STAGES[:k + 1]}
    shown = {}
    for key, title, body in STAGES[:k + 1]:
        shown[key] = (title, body)
    for key, (x, y) in pos.items():
        on = key == cur[0]
        done = key in reached
        title, body = shown.get(key, next((t, b) for kk, t, b in STAGES if kk == key))
        fc = '#fde5d6' if on else ('#e6f0fb' if done else '#f4f4f4')
        ec = ORANGE if on else (BLUE if done else '#c4c4c4')
        a.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.03', fc=fc, ec=ec,
                                   lw=2.0 if on else 1.0))
        a.text(x + W / 2, y + H - 0.2, title, ha='center', va='center', fontsize=8.3,
               weight='bold', color='k' if done else '#a8a8a8')
        a.text(x + W / 2, y + 0.3, body, ha='center', va='center', fontsize=6.3,
               color='#333333' if done else '#b8b8b8')
    order = ['input', 'sam3', 'argmax', 'thr', 'out']
    for s_, t_ in zip(order, order[1:]):
        (x1, y1), (x2, y2) = pos[s_], pos[t_]
        live = t_ in reached
        a.add_patch(FancyArrowPatch((x1 + W + 0.03, y1 + H / 2), (x2 - 0.03, y2 + H / 2),
                                    arrowstyle='-|>', mutation_scale=10, lw=1.1,
                                    color=BLUE if live else '#cccccc'))
    live = 'student' in reached
    xi, yi = pos['input']; xs, ys = pos['student']; xa, ya = pos['argmax']
    a.add_patch(FancyArrowPatch((xi + W / 2, yi - 0.03), (xs - 0.03, ys + H / 2), arrowstyle='-|>',
                                mutation_scale=10, lw=1.1, color=BLUE if live else '#cccccc',
                                connectionstyle='angle,angleA=-90,angleB=180'))
    live = k >= 5
    a.add_patch(FancyArrowPatch((xs + W + 0.03, ys + H / 2), (xa + W / 2, ya - 0.03),
                                arrowstyle='-|>', mutation_scale=10, lw=1.1,
                                color=ORANGE if live else '#cccccc',
                                connectionstyle='angle,angleA=0,angleB=-90'))
    a.text(4.0, 0.02, CAPTIONS[k], ha='center', va='bottom', fontsize=7.2, style='italic')
    if READOUT[k]:
        a.text(7.95, 2.95, READOUT[k], ha='right', va='top', fontsize=8, color=GREEN, weight='bold')
    a.text(0.05, 2.95, f'step {k + 1} of {len(STAGES)}', fontsize=7, color=GREY, va='top')
    fig.savefig(path, dpi=150); plt.close(fig)


def frames():
    for k in range(len(STAGES)):
        draw_frame(k, FRM / f'frame_{k}.png')
    print(f'  wrote frames/frame_0..{len(STAGES) - 1}.png')
    from PIL import Image                       # the same frames as a GIF: plays in any viewer
    ims = [Image.open(FRM / f'frame_{k}.png').convert('RGB') for k in range(len(STAGES))]
    ims[0].save(FRM / 'workflow.gif', save_all=True, append_images=ims[1:], duration=1800, loop=0)
    print('  wrote frames/workflow.gif')


def main():
    fig_residual()
    s = fig_shape()
    fig_levers(); fig_lever_geometry(); fig_recovery()
    fig_labelfree(); fig_audit()
    fig_student_resnet(); fig_breakeven(); fig_segformer(); fig_e2e(); fig_perclass()
    frames()
    with open(ROOT / 'explainer' / 'student_generated.tex', 'w') as f:
        f.write('% written by make_student_figures.py from results/explainer/loveda.npz -- do not edit\n')
        f.write(f'\\newcommand{{\\exBase}}{{{s["base"]:.2f}}}\n')
        f.write(f'\\newcommand{{\\exGlobTau}}{{{s["gbest"]:.3f}}}\n')
        f.write(f'\\newcommand{{\\exGlob}}{{{s["glob"]:.2f}}}\n')
        f.write(f'\\newcommand{{\\exPer}}{{{s["per"]:.2f}}}\n')
        f.write(f'\\newcommand{{\\exPerReal}}{{{s["per_real"]:.2f}}}\n')
        names = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural']
        f.write('\\newcommand{\\exBest}{' + ', '.join(f'\\texttt{{{names[c]}}} {s["best"][c]:.3f}'
                                                     for c in range(1, 7)) + '}\n')
    print('  wrote student_generated.tex')


if __name__ == '__main__':
    main()
