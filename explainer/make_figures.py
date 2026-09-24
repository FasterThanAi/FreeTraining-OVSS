"""Figures for the explainer PDF.

    python explainer/make_figures.py            # concept figures + every dataset exported

Two kinds of figure, kept apart on purpose:

  concept_*   ILLUSTRATIONS drawn from synthetic data, to explain a mechanism.
              Every caption in the PDF says so. No project number comes from them.
  <ds>_*      REAL data, drawn only from results/explainer/<ds>.npz, which
              scripts/export_explainer_data.py writes on the workstation. A dataset
              whose export is missing is skipped, and the PDF prints a placeholder.

Every data figure prints the numbers it plots, so it can be checked against the
results files rather than trusted.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FIG = ROOT / 'figures'
DATA = Path(os.environ.get('EXPLAINER_DATA', REPO / 'results' / 'explainer'))
NB = 200

# reference palette (dataviz skill, light mode): fixed slot order, never cycled
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'text.color': INK, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
    'savefig.dpi': 200, 'savefig.bbox': 'tight', 'font.family': 'serif',
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf')
    plt.close(fig)
    print(f'  wrote figures/{name}.pdf')


# --------------------------------------------------------------------------- #
# histogram arithmetic -- the same rule as scripts/tau_oracle.py:confusion_at
# --------------------------------------------------------------------------- #
def class_curves(H, c):
    """For predicted class c: IoU(t), local precision q(t) per bin, and counts.

    Separability makes this exact: with the argmax fixed, TP_c, FP_c and FN_c
    depend on tau_c alone, so each class has its own one-dimensional curve.
    """
    tp_b = H[c, c, :].astype(float)                 # correct pixels per bin
    n_b = H[:, c, :].sum(0).astype(float)           # all pixels class c won, per bin
    K = float(H[c].sum())                           # every gt-c pixel, any prediction
    TP = np.concatenate([np.cumsum(tp_b[::-1])[::-1], [0.0]])   # bins >= k, k=0..NB
    N = np.concatenate([np.cumsum(n_b[::-1])[::-1], [0.0]])
    iou = np.divide(TP, N + K - TP, out=np.zeros_like(TP), where=(N + K - TP) > 0)
    return iou, tp_b, n_b


def isotonic(y, w):
    """Pool-adjacent-violators: the non-decreasing fit to y with weights w."""
    y, w = list(map(float, y)), list(map(float, w))
    blocks = []
    for yi, wi in zip(y, w):
        blocks.append([yi * wi, wi, 1])
        while len(blocks) > 1 and (blocks[-2][0] / max(blocks[-2][1], 1e-12)
                                   > blocks[-1][0] / max(blocks[-1][1], 1e-12)):
            s, ww, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += ww
            blocks[-1][2] += n
    out = []
    for s, ww, n in blocks:
        out += [s / ww if ww > 0 else 0.0] * n
    return np.array(out)


def confusion(H, taus, bg):
    nc = H.shape[0]
    C = np.zeros((nc, max(nc, bg + 1)), np.int64)
    edges = np.clip(np.rint(np.asarray(taus, float) * NB).astype(int), 0, NB)
    for p in range(nc):
        cs = H[:, p, :].sum(1)
        if p == bg:
            C[:, bg] += cs
            continue
        keep = H[:, p, edges[p]:].sum(1)
        C[:, p] += keep
        C[:, bg] += cs - keep
    return C


def iou_vec(C):
    nc = C.shape[0]
    tp = np.diag(C[:, :nc]).astype(float)
    u = C[:, :nc].sum(0)[:nc] + C.sum(1) - tp
    return np.divide(tp, u, out=np.full(nc, np.nan), where=u > 0) * 100


# --------------------------------------------------------------------------- #
# concept figures (synthetic -- illustrations only)
# --------------------------------------------------------------------------- #
def concept_one_threshold():
    """Two classes whose correct pixels sit at different score levels."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 201)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=False)
    specs = [('"water-like": correct pixels often score low', (0.35, 0.18), (0.12, 0.08)),
             ('"road-like": wrong pixels score high too', (0.78, 0.10), (0.62, 0.11))]
    for ax, (title, (mc, sc), (mw, sw)) in zip(axs, specs):
        ok = np.clip(rng.normal(mc, sc, 60000), 0, 1)
        bad = np.clip(rng.normal(mw, sw, 25000), 0, 1)
        K = ok.size + 8000                                  # + pixels lost elsewhere
        TP = np.array([(ok >= x).sum() for x in t])
        FP = np.array([(bad >= x).sum() for x in t])
        iou = TP / (TP + FP + (K - TP))
        ax.hist(ok, 60, color=BLUE, alpha=.55, density=True, label='correct pixels')
        ax.hist(bad, 60, color=ORANGE, alpha=.55, density=True, label='wrong pixels')
        a2 = ax.twinx()
        a2.plot(t, iou * 100, color=INK, lw=1.6)
        a2.set_ylim(0, 100)
        a2.set_ylabel('IoU if cut here (%)', color=INK2)
        a2.spines['right'].set_visible(True)
        a2.grid(False)
        best = t[np.argmax(iou)]
        ax.axvline(best, color=AQUA, lw=2)
        ax.axvline(0.5, color=INK2, ls=':', lw=1.2)
        ax.text(best, ax.get_ylim()[1] * .92, f' best τ = {best:.2f}', color=INK, fontsize=8)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel('score of the winning class')
        ax.set_yticks([])
    axs[0].legend(loc='upper right', fontsize=7.5)
    fig.tight_layout()
    save(fig, 'concept_one_threshold')


def concept_threshold_law():
    """IoU(t), local precision q(t) and the target IoU/(1+IoU) cross at the peak."""
    rng = np.random.default_rng(1)
    ok = np.clip(rng.beta(3.5, 2.2, 90000), 0, 1)
    bad = np.clip(rng.beta(1.6, 3.8, 70000), 0, 1)
    K = ok.size + 15000
    edges = np.linspace(0, 1, NB + 1)
    tp_b = np.histogram(ok, edges)[0].astype(float)
    n_b = tp_b + np.histogram(bad, edges)[0]
    TP = np.concatenate([np.cumsum(tp_b[::-1])[::-1], [0]])
    N = np.concatenate([np.cumsum(n_b[::-1])[::-1], [0]])
    iou = TP / (N + K - TP)
    q = isotonic(tp_b / np.maximum(n_b, 1), n_b)
    t = edges
    k = int(np.argmax(iou))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(t, iou, color=BLUE, label='IoU(t) — what the search climbs')
    ax.plot(edges[:-1] + .0025, q, color=ORANGE, label='q(t) — local precision at t')
    ax.plot(t, iou / (1 + iou), color=AQUA, ls='--', label='IoU(t)/(1+IoU(t)) — the target')
    ax.axvline(t[k], color=INK2, lw=1)
    ax.annotate(f'peak τ* = {t[k]:.2f}\nq(τ*) = {q[min(k, NB - 1)]:.2f},  '
                f'IoU*/(1+IoU*) = {iou[k] / (1 + iou[k]):.2f}',
                (t[k], iou[k]), (t[k] + .06, .85), fontsize=8,
                arrowprops=dict(arrowstyle='-', color=INK2, lw=.8))
    ax.set_xlabel('threshold t for this class')
    ax.set_ylim(0, 1.02)
    ax.legend(loc='lower left', fontsize=7.5)
    ax.set_title('Illustration (synthetic): the vertical line through the IoU peak passes '
                 'through the crossing of q and the target', fontsize=8.5)
    save(fig, 'concept_threshold_law')


def concept_lever2():
    """In the plane of two competing scores, w rotates the argmax boundary."""
    rng = np.random.default_rng(2)
    n = 700
    tree = np.c_[rng.beta(4, 3, n) * .9 + .05, rng.beta(4, 3, n) * .9]   # (s_tree, s_veg)
    tree[:, 1] = np.clip(tree[:, 1] * 1.05 + .05, 0, 1)
    veg = np.c_[rng.beta(2, 4, n), rng.beta(4, 2, n)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    tau = .3
    gx, gy = np.meshgrid(np.linspace(0, 1, 400), np.linspace(0, 1, 400))
    for ax, (wt, wv, title) in zip(axs, [(1, 1, 'w_tree = w_veg = 1 (baseline)'),
                                         (1.6, 1, 'w_tree / w_veg = 1.6')]):
        # discard region: the WINNER (by scaled score) has RAW score below tau
        tree_wins = gx * wt > gy * wv
        disc = np.where(tree_wins, gx < tau, gy < tau)
        ax.contourf(gx, gy, disc.astype(float), levels=[.5, 1.5], colors=[GRID], zorder=0)
        ax.scatter(veg[:, 0], veg[:, 1], s=5, color=ORANGE, alpha=.55, lw=0, label='true vegetation')
        ax.scatter(tree[:, 0], tree[:, 1], s=5, color=BLUE, alpha=.55, lw=0, label='true tree')
        x = np.linspace(0, 1, 50)
        ax.plot(x, np.clip(x * wt / wv, 0, 1), color=INK, lw=1.6)
        ax.text(.01, .01, 'discarded', fontsize=7, color=INK2)
        ax.text(.70, .06, 'tree wins', fontsize=8)
        ax.text(.03, .93, 'vegetation wins', fontsize=8)
        pt = (tree[:, 0] * wt > tree[:, 1] * wv) & (tree[:, 0] >= tau)
        pv = (veg[:, 1] * wv >= veg[:, 0] * wt) & (veg[:, 1] >= tau)
        ax.set_title(f'{title}\ntree recall {pt.mean() * 100:.0f}%,  '
                     f'vegetation recall {pv.mean() * 100:.0f}%', fontsize=8.5)
        ax.set_xlabel('score of "tree"  $s_{tree}$')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axs[0].set_ylabel('score of "vegetation"  $s_{veg}$')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=2,
               fontsize=7.5, markerscale=3, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, 'concept_lever2')


def concept_gauge():
    """Why only ratios of w matter, and the log-spaced grid."""
    g = np.round(np.exp(np.linspace(np.log(.4), np.log(2.5), 11)), 3)
    fig, ax = plt.subplots(figsize=(6.2, 1.3))
    ax.scatter(g, np.zeros_like(g), s=40, color=BLUE, zorder=3)
    for v in g:
        ax.text(v, .35, f'{v:g}', ha='center', fontsize=7.5)
    ax.scatter([1], [0], s=110, facecolor='none', edgecolor=ORANGE, lw=2, zorder=4)
    ax.text(1, -.6, 'w = 1 is the published rule', ha='center', fontsize=7.5, color=INK2)
    ax.set_xscale('log')
    ax.set_yticks([])
    ax.set_ylim(-1, 1)
    ax.grid(False)
    ax.spines['left'].set_visible(False)
    ax.set_xticks([.4, .6, 1, 1.5, 2.5])
    ax.set_xticklabels(['0.4', '0.6', '1', '1.5', '2.5'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title('The 11 candidate scales: equal steps on a log axis (each is ×1.2 the last)',
                 fontsize=8.5)
    save(fig, 'concept_grid')


# --------------------------------------------------------------------------- #
# dataset figures (real data)
# --------------------------------------------------------------------------- #
def load(name):
    z, j = DATA / f'{name}.npz', DATA / f'{name}.json'
    if not (z.is_file() and j.is_file()):
        return None
    return dict(np.load(z)), json.loads(j.read_text())


def fig_curves(name, d, m):
    """Lever 1 on calibration data: IoU(t), q(t), target, fitted tau."""
    H = d['H_cal_w1']
    names, bg = m['classes'], m['bg']
    real = [c for c in range(len(names)) if c != bg]
    ncol = 4 if len(real) > 6 else 3
    nrow = int(np.ceil(len(real) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 1.95 * nrow), squeeze=False)
    t = np.arange(NB + 1) / NB
    rows = []
    for ax, c in zip(axs.flat, real):
        iou, tp_b, n_b = class_curves(H, c)
        q = isotonic(tp_b / np.maximum(n_b, 1), n_b)
        tb = float(d['tau_B'][c])
        k = int(np.rint(tb * NB))
        ax.plot(t, iou, color=BLUE, lw=1.6)
        ax.plot(t[:-1] + .0025, q, color=ORANGE, lw=1.3)
        ax.plot(t, iou / (1 + iou), color=AQUA, ls='--', lw=1.2)
        ax.axvline(tb, color=INK, lw=1)
        ax.axvline(m['tau'], color=INK2, ls=':', lw=1)
        ax.set_title(f'{names[c]}   τ = {tb:.3f}', fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=7)
        rows.append((names[c], tb, iou[k], q[min(k, NB - 1)], iou[k] / (1 + iou[k]),
                     q[k - 1] if k > 0 else float('nan')))
    for ax in list(axs.flat)[len(real):]:
        ax.axis('off')
    h = [plt.Line2D([], [], color=BLUE), plt.Line2D([], [], color=ORANGE),
         plt.Line2D([], [], color=AQUA, ls='--'), plt.Line2D([], [], color=INK, lw=1),
         plt.Line2D([], [], color=INK2, ls=':', lw=1)]
    fig.legend(h, ['IoU(t)', 'local precision q(t)', 'target IoU/(1+IoU)',
                   'fitted τ', f'published τ = {m["tau"]}'],
               loc='lower center', ncol=5, fontsize=7.5, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, f'{name}_curves')
    print(f'    {name}: class, tau_B, IoU(tau_B), q_below, target, q_at')
    for r in rows:
        print(f'      {r[0]:<16} {r[1]:.3f}  {r[2]:.3f}  {r[5]:.3f}  {r[4]:.3f}  {r[3]:.3f}')
    return rows


def fig_sens(name, d, m):
    """What the scale search sees: objective vs one class's w, others fixed."""
    S = d['sens']
    if S.size == 0:
        return
    names, bg, grid, w = m['classes'], m['bg'], np.array(m['w_grid']), d['w']
    ncol = 4 if len(names) > 6 else 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 1.65 * nrow), squeeze=False, sharey=True)
    for ax, c in zip(axs.flat, range(len(names))):
        ax.plot(grid, S[c], color=BLUE, marker='o', ms=3, lw=1.4)
        ax.axvline(w[c], color=ORANGE, lw=1.4)
        ax.axvline(1, color=INK2, ls=':', lw=1)
        ax.set_xscale('log')
        ax.set_xticks([.4, 1, 2.5])
        ax.set_xticklabels(['0.4', '1', '2.5'], fontsize=7)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=7)
        lbl = names[c] + (' (catch-all)' if c == bg else '')
        ax.set_title(f'{lbl}   w = {w[c]:.2f}', fontsize=7.5)
    for ax in list(axs.flat)[len(names):]:
        ax.axis('off')
    axs[0][0].set_ylabel('objective\n(real-class mIoU)', fontsize=7.5)
    fig.tight_layout()
    save(fig, f'{name}_sens')


def fig_bars(name, d, m):
    """Per-class IoU on the evaluation tiles, three rungs."""
    names, bg, nc = m['classes'], m['bg'], len(m['classes'])
    A = iou_vec(confusion(d['H_held_w1'], np.full(nc, m['tau']), bg))
    B = iou_vec(confusion(d['H_held_w1'], d['tau_B'], bg))
    C = iou_vec(confusion(d['H_held_w'], d['tau_C'], bg))
    order = np.argsort(-(C - A))
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * nc + 1.1))
    y = np.arange(nc)
    for off, v, col, lab in [(-.27, A, INK2, 'A  baseline'), (0, B, BLUE, 'B  + per-class τ'),
                             (.27, C, ORANGE, 'C  + per-class scale')]:
        ax.barh(y + off, v[order], height=.25, color=col, label=lab, edgecolor='white', lw=.5)
    ax.set_yticks(y)
    ax.set_yticklabels([names[i] + (' *' if i == bg else '') for i in order], fontsize=7.5)
    ax.invert_yaxis()
    for yi, i in enumerate(order):
        ax.text(max(A[i], B[i], C[i]) + 1, yi, f'{C[i] - A[i]:+.1f}', va='center', fontsize=7)
    ax.set_xlabel('IoU (%) on the evaluation tiles   (number = C − A)')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12 if nc > 9 else -.2), ncol=3, fontsize=7.5)
    m_ = [np.nanmean(v) for v in (A, B, C)]
    ax.set_title(f'mIoU  A {m_[0]:.2f}  →  B {m_[1]:.2f}  →  C {m_[2]:.2f}'
                 + ('   (* = catch-all)' if bg < nc else ''), fontsize=8.5)
    save(fig, f'{name}_bars')
    return A, B, C


def fig_flow(name, d, m):
    """Where the pixels of each true class go, A vs C: row-normalised confusion."""
    names, bg, nc = m['classes'], m['bg'], len(m['classes'])
    CA = confusion(d['H_held_w1'], np.full(nc, m['tau']), bg).astype(float)
    CC = confusion(d['H_held_w'], d['tau_C'], bg).astype(float)
    ra = CA / np.maximum(CA.sum(1, keepdims=True), 1) * 100
    rc = CC / np.maximum(CC.sum(1, keepdims=True), 1) * 100
    D = rc - ra
    cols = names + (['discarded'] if CA.shape[1] > nc else [])
    lim = max(5, np.nanmax(np.abs(D)))
    big = nc > 9
    fig, ax = plt.subplots(figsize=(7.4, 6.6) if big else (0.42 * len(cols) + 2.2, 0.38 * nc + 1.3))
    fs = 5.8 if big else 6.5
    im = ax.imshow(D, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    for i in range(nc):
        for j in range(len(cols)):
            if abs(D[i, j]) >= .5:
                ax.text(j, i, f'{D[i, j]:+.0f}', ha='center', va='center', fontsize=fs,
                        color='white' if abs(D[i, j]) > lim * .6 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha='right', fontsize=7)
    ax.set_yticks(range(nc))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel('predicted as')
    ax.set_ylabel('true class')
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=.04)
    cb.set_label('C − A, percentage points of the row', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    save(fig, f'{name}_flow')


def fig_global(name, d, m):
    """One shared τ swept across its whole range vs the per-class rules."""
    names, bg, nc = m['classes'], m['bg'], len(m['classes'])
    H = d['H_held_w1']
    t = np.arange(NB + 1) / NB
    g = [np.nanmean(iou_vec(confusion(H, np.full(nc, x), bg))) for x in t]
    B = np.nanmean(iou_vec(confusion(H, d['tau_B'], bg)))
    C = np.nanmean(iou_vec(confusion(d['H_held_w'], d['tau_C'], bg)))
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.plot(t, g, color=INK2, label='one shared τ for every class')
    ax.axhline(B, color=BLUE, label=f'per-class τ (lever 1): {B:.2f}')
    ax.axhline(C, color=ORANGE, label=f'+ per-class scale (both levers): {C:.2f}')
    k = int(np.argmax(g))
    ax.scatter([t[k]], [g[k]], color=INK, s=18, zorder=4)
    ax.text(.98, .06, f'best shared τ = {t[k]:.3f} gives {g[k]:.2f}\n'
            f'published τ = {m["tau"]} gives {g[int(np.rint(m["tau"] * NB))]:.2f}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5,
            bbox=dict(fc='white', ec=GRID))
    ax.axvline(m['tau'], color=INK2, ls=':', lw=1)
    ax.set_xlabel('shared threshold τ')
    ax.set_ylabel('mIoU (%)')
    ax.set_ylim(max(min(g), g[k] - 25), max(C, g[k]) + 2)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.25), ncol=3, fontsize=7)
    save(fig, f'{name}_global')
    return t[k], g[k], g[int(np.rint(m['tau'] * NB))]


def dataset(name):
    got = load(name)
    if got is None:
        print(f'  {name}: no export at results/explainer/{name}.npz -- skipped')
        return None
    d, m = got
    print(f'  {name}:')
    rows = fig_curves(name, d, m)
    fig_sens(name, d, m)
    A, B, C = fig_bars(name, d, m)
    fig_flow(name, d, m)
    gbest = fig_global(name, d, m)
    return dict(meta=m, rows=rows, A=A, B=B, C=C, gbest=gbest, d=d)


def tex_numbers(results):
    """explainer/generated.tex: every data number the PDF prints, from the exports."""
    L = ['% GENERATED by explainer/make_figures.py from results/explainer/*.npz',
         '% do not edit by hand']
    for name, r in results.items():
        key = ''.join(ch for ch in name.title() if ch.isalpha())
        if r is None:
            L.append(f'\\newcommand{{\\have{key}}}{{0}}')
            continue
        m = r['meta']
        L.append(f'\\newcommand{{\\have{key}}}{{1}}')
        mA, mB, mC = (np.nanmean(v) for v in (r['A'], r['B'], r['C']))
        L += [f'\\newcommand{{\\{key}mA}}{{{mA:.2f}}}',
              f'\\newcommand{{\\{key}mB}}{{{mB:.2f}}}',
              f'\\newcommand{{\\{key}mC}}{{{mC:.2f}}}',
              f'\\newcommand{{\\{key}gbestT}}{{{r["gbest"][0]:.3f}}}',
              f'\\newcommand{{\\{key}gbestM}}{{{r["gbest"][1]:.2f}}}',
              f'\\newcommand{{\\{key}gpubM}}{{{r["gbest"][2]:.2f}}}']
        rowsx = []
        for i, n in enumerate(m['classes']):
            cat = ' (catch-all)' if i == m['bg'] else ''
            tb = '---' if i == m['bg'] else f'{m["tau_B"][i]:.3f}'
            tc = '---' if i == m['bg'] else f'{m["tau_C"][i]:.3f}'
            rowsx.append(f'\\texttt{{{n}}}{cat} & {tb} & {m["w"][i]:.3f} & {tc} & '
                         f'{r["A"][i]:.2f} & {r["B"][i]:.2f} & {r["C"][i]:.2f} & '
                         f'{r["C"][i] - r["A"][i]:+.2f} \\\\')
        L.append(f'\\newcommand{{\\{key}Table}}{{' + '\n'.join(rowsx) + '}')
        def qb(v):
            return '---' if v != v else f'{v:.3f}'
        def ok(q, tg, qbl, iu):
            if iu == 0:
                return 'class never correct'
            if qbl != qbl:
                return 'floor: $q>$ target all the way down'
            return 'yes' if qbl <= tg + 0.02 and q >= tg - 0.02 else 'no'
        lawx = [f'\\texttt{{{n}}} & {tb:.3f} & {iu * 100:.1f} & {qb(qbl)} & {tg:.3f} & {q:.3f} & {ok(q, tg, qbl, iu)} \\\\'
                for n, tb, iu, q, tg, qbl in r['rows']]
        L.append(f'\\newcommand{{\\{key}Law}}{{' + '\n'.join(lawx) + '}')
    (ROOT / 'generated.tex').write_text('\n'.join(L) + '\n')
    print('  wrote generated.tex')


def main():
    print('concept figures:')
    concept_one_threshold()
    concept_threshold_law()
    concept_lever2()
    concept_gauge()
    print('dataset figures:')
    names = sys.argv[1:] or ['loveda', 'potsdam', 'dlrsd', 'uavid', 'uavid_lowveg']
    tex_numbers({n: dataset(n) for n in names})


if __name__ == '__main__':
    main()
