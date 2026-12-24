"""Figures for the levers + context paper. Every number is transcribed from a results file in the repo
import matplotlib as _m; _m.rcParams['pdf.fonttype'] = 42  # TrueType, not Type 3 (IEEE)
(source noted per block) and verified end to end by eval.py unless marked 'cache'.

    python make_figs.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.5})

# ---- Fig. chain: full mIoU on held-out tiles, A published / B + per-class tau / C + per-class scale.
# LoveDA ARGMAX_SCALING_RESULTS (1469 held out); Potsdam ARGMAX_SCALING_RESULTS (1816); Vaihingen
# VAIHINGEN_RESULTS s.10 (train->val, 398; B is the cache value 62.74, C eval.py 63.02); UAVid
# UAVID_RESULTS s.18 (train->val, 70 frames); DLRSD DLRSD_RESULTS s.1 (1701 held out).
CHAIN = [('LoveDA', 47.65, 47.68, 49.02), ('Potsdam', 57.60, 58.35, 63.27),
         ('Vaihingen', 60.76, 62.74, 63.02), ('UAVid', 56.86, 57.92, 63.55), ('DLRSD', 37.27, 39.04, 44.42)]
COL = {'a': '#9a9a9a', 'A': '#9a9a9a', 'B': '#eb6834', 'C': '#1baf7a', 'f': '#c9c9c9', 'e': '#e8b5a0', 'c': '#2a78d6',
       'cl': '#6250d6'}

fig, ax = plt.subplots(figsize=(3.35, 1.75))
w = 0.26
for i, (n, a, b, c) in enumerate(CHAIN):
    for j, (k, v) in enumerate((('A', a), ('B', b), ('C', c))):
        ax.bar(i + (j - 1) * w, v - 30, w * 0.92, bottom=30, color=COL[k], edgecolor='white', lw=0.4,
               label={'A': 'A published $\\tau$', 'B': 'B + per-class $\\tau$', 'C': 'C + per-class scale'}[k]
               if i == 0 else None, zorder=3)
    ax.text(i + w, c + 0.6, '%+.1f' % (c - a), ha='center', va='bottom', fontsize=6, color='#1a7a55')
ax.set_xticks(range(len(CHAIN))); ax.set_xticklabels([n for n, *_ in CHAIN])
ax.set_ylim(30, 70); ax.set_ylabel('mIoU (held-out, eval.py)')
ax.grid(axis='y', color='#e4e3dd', lw=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.tick_params(length=2, width=0.4, colors='#444')
ax.legend(frameon=False, ncol=3, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.2), handlelength=1.2)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, 'fig_chain.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(HERE, 'fig_chain.png'), dpi=200, bbox_inches='tight')

# ---- Fig. context: CONTEXT_PADDING_RESULTS s.7 (arms a, f, e, c on all tiles, cache = eval.py within
# 0.04) and s.9 / s.9b (context + both levers, eval.py: Potsdam held out 65.79 vs tile 63.27;
# Vaihingen train->val 64.90 vs tile 63.02).
CTX = {'Potsdam': dict(a=57.87, f=57.64, e=59.35, c=62.07, tileC=63.27, ctxC=65.79),
       'Vaihingen': dict(a=60.75, f=60.15, e=60.67, c=63.54, tileC=63.02, ctxC=64.90)}
fig, axs = plt.subplots(1, 2, figsize=(3.35, 2.0), sharey=False)
names = [('a', 'tile only'), ('f', 'flat border'), ('e', 'wrong context'), ('c', 'true context')]
for ax, (ds, v) in zip(axs, CTX.items()):
    for i, (k, lab) in enumerate(names):
        ax.bar(i, v[k], 0.7, color=COL[k], zorder=3)
        ax.text(i, v[k] + 0.15, '%.1f' % v[k], ha='center', va='bottom', fontsize=5.5)
    ax.bar(4.3, v['tileC'], 0.7, color=COL['C'], zorder=3)
    ax.bar(5.1, v['ctxC'], 0.7, color=COL['cl'], zorder=3)
    ax.text(4.3, v['tileC'] + 0.15, '%.1f' % v['tileC'], ha='center', va='bottom', fontsize=5.5)
    ax.text(5.1, v['ctxC'] + 0.15, '%.1f' % v['ctxC'], ha='center', va='bottom', fontsize=5.5)
    ax.set_xticks([0, 1, 2, 3, 4.3, 5.1])
    ax.set_xticklabels([l for _, l in names] + ['tile + levers', 'context + levers'], fontsize=5.5, rotation=40, ha='right', rotation_mode='anchor')
    lo = min(v.values()) - 2.5
    ax.set_ylim(lo, max(v.values()) + 1.5)
    ax.set_title(ds, fontsize=7)
    ax.grid(axis='y', color='#e4e3dd', lw=0.4); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.4, colors='#444', labelsize=5.5)
axs[0].set_ylabel('mIoU', fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(os.path.join(HERE, 'fig_context.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(HERE, 'fig_context.png'), dpi=200, bbox_inches='tight')
print('written fig_chain, fig_context')
