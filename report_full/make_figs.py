#!/usr/bin/env python3
"""Figures for report_full/, generated from the result JSON files (no number typed by hand).

  python report_full/make_figs.py     # writes report_full/figs/r01_label_curve.pdf
Sources: results/sam3ft/sam3ft.json (P_A, P_C, L_B, FS, FT per budget), sam3ft_fuse.json (FTS at 25),
sam3ft_f200.json (FTS at 200). Land-cover mIoU, mean of three draws.
"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, 'results', p)))  # noqa: E731
DS = [('loveda', 'LoveDA'), ('potsdam', 'Potsdam'), ('vaihingen', 'Vaihingen'), ('uavid', 'UAVid'), ('dlrsd', 'DLRSD')]
NS = ['5', '25', '50', '100', '200']
ARMS = [('P_C', 'thresholds + scale', '#8a8780', 'o'), ('L_B', 'learned prompts', '#c98a2b', 's'),
        ('FS', 'network fused with published SAM 3', '#2a78d6', '^'), ('FT', 'fine-tuned SAM 3', '#b3261e', 'D')]


def main():
    F = R('sam3ft/sam3ft.json')['per']
    A1 = R('sam3ft/sam3ft_fuse.json')['per']
    B = R('sam3ft/sam3ft_f200.json')['per']
    os.makedirs(os.path.join(ROOT, 'report_full', 'figs'), exist_ok=True)
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.4), sharex=True)
    for ax, (ds, name) in zip(axs, DS):
        cur = F[ds]['curve']
        x = [int(n) for n in NS]
        ax.axhline(cur['25']['land']['P_A'], color='#52514e', ls='--', lw=1, label='published SAM 3 (no labels)')
        for k, lab, c, m in ARMS:
            pts = [(int(n), cur[n]['land'][k]) for n in NS if cur[n]['land'].get(k) is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=m, ms=4, lw=1.4, label=lab)
        ax.plot([25, 200], [A1[ds]['land']['FTS'], B[ds]['land']['FTS']], color='#1b7f3b', marker='*', ms=9, lw=0,
                label='fine-tuned SAM 3 fused with the network')
        ax.set_xscale('log'); ax.set_xticks(x); ax.set_xticklabels(NS)
        ax.set_title(name, fontsize=10); ax.set_xlabel('labelled tiles', fontsize=9)
        ax.grid(alpha=0.25); ax.tick_params(labelsize=8)
    axs[0].set_ylabel('land-cover mIoU', fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = os.path.join(ROOT, 'report_full', 'figs', 'r01_label_curve.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()
