"""Block diagram of the proposed map-level architecture (proposal, not yet built)."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / 'progress_figs'
INK, INK2, GREY = '#0b0b0b', '#52514e', '#9a9893'
FROZEN, TRAIN, DATA, OUTC = '#e3eefb', '#fde9df', '#f1f0ec', '#e2f4ec'

fig, ax = plt.subplots(figsize=(13, 6.2)); ax.axis('off'); ax.set_xlim(0, 13); ax.set_ylim(0, 6.2)

def box(x, y, w, h, t, c, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=c, ec=GREY, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK,
            weight='bold' if bold else 'normal')

def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.3))

# input: map of tiles
for i in range(3):
    for j in range(3):
        ax.add_patch(Rectangle((0.2 + i * 0.5, 3.3 + j * 0.5), 0.48, 0.48,
                               fc='#cfe5c8' if (i, j) != (1, 1) else '#9fd08f', ec='white', lw=1.5))
ax.add_patch(Rectangle((0.7, 3.8), 0.48, 0.48, fill=False, ec='#e34948', lw=2))
ax.text(0.95, 3.05, 'orthophoto as a graph of tiles\n(target tile in red)', ha='center', fontsize=8.2, color=INK2)
box(0.15, 1.0, 1.6, 1.3, 'class names\n(any vocabulary)', DATA)

# frozen stage
box(2.3, 3.0, 2.2, 2.0, 'Frozen SAM 3,\nevery tile at native scale\n\nper-class score maps\nper-class presence\nimage features', FROZEN)
box(2.3, 0.9, 2.2, 1.4, 'Frozen text encoder\nclass embeddings', FROZEN)
arrow(1.75, 4.0, 2.3, 4.0); arrow(1.75, 1.65, 2.3, 1.65)

# trainable modules
box(5.1, 3.9, 2.6, 1.6, 'M1  Cross-tile context encoder\nattention from target-tile patches\nto patches of neighbouring tiles\n(graph over the map)', TRAIN)
box(5.1, 1.9, 2.6, 1.6, 'M2  Local presence field\nreplaces the single presence\nscore per image with a\nspatial, context-aware map', TRAIN)
box(8.2, 2.9, 2.5, 1.9, 'M3  Class-agnostic refinement\ndecoder, shared over classes,\nconditioned on each class\'s\ntext embedding (open vocabulary)', TRAIN)
box(8.2, 0.6, 2.5, 1.6, 'M4  IoU-aware decision head\nper-class local precision\nvs IoU/(1+IoU)\n(replaces argmax + one threshold)', TRAIN)
box(11.2, 2.6, 1.6, 1.6, 'segmentation\nof the target\ntile', OUTC, bold=True)

arrow(4.5, 4.4, 5.1, 4.6); arrow(4.5, 3.4, 5.1, 2.9)
arrow(7.7, 4.6, 8.2, 4.1); arrow(7.7, 2.7, 8.2, 3.3)
ax.plot([4.5, 7.95, 7.95], [1.65, 1.65, 3.15], color=INK2, lw=1.3)
arrow(7.95, 3.15, 8.2, 3.15)
arrow(9.45, 2.9, 9.45, 2.2)
arrow(10.7, 1.4, 11.2, 3.0)

# training box
ax.add_patch(FancyBboxPatch((5.1, 0.15), 2.6, 1.25, boxstyle='round,pad=0.04', fc='white', ec='#eb6834', lw=1.2, ls='--'))
ax.text(6.4, 0.78, 'Training (25-200 labelled tiles):\nsegmentation loss + counterfactual\ncontext loss (wrong neighbours\nmust not change the target tile)\n+ neighbour dropout', ha='center', va='center', fontsize=7.8, color=INK)

ax.add_patch(Rectangle((2.3, 5.55), 0.3, 0.25, fc=FROZEN, ec=GREY)); ax.text(2.7, 5.67, 'frozen', va='center', fontsize=8)
ax.add_patch(Rectangle((3.5, 5.55), 0.3, 0.25, fc=TRAIN, ec=GREY)); ax.text(3.9, 5.67, 'trainable (< 2 M parameters, proposed)', va='center', fontsize=8)
fig.savefig(OUT / 'arch_proposal.pdf', bbox_inches='tight'); fig.savefig(OUT / 'arch_proposal.png', dpi=170, bbox_inches='tight')
