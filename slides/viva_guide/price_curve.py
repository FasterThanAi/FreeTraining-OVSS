"""Real price curve for the deep-dive guide: SCLIP (published setting) with per-class thresholds fitted on n
labelled LoveDA tiles, against GEM at its published setting. Reads results/calib_draws/loveda.json (ten draws x 20
subsets, the price list's source; prereg/predict_calibration_draws.md). Prints every plotted number.
Run: ~/miniforge3/envs/segov3/bin/python -I slides/viva_guide/price_curve.py <repo root> <out.png>
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]
d = json.load(open(f'{root}/results/calib_draws/loveda.json'))
ns = d['ns']
old = d['methods']['SCLIP-pub']['curve']
new = d['methods']['GEM-pub']['curve']
cell = [c for c in d['cells'] if c.get('older') == 'SCLIP-pub' and c.get('newer') == 'GEM-pub'][0]
target = new[0]
print('n', ns)
print('SCLIP curve', [round(v, 2) for v in old])
print('GEM curve', [round(v, 2) for v in new])
print('target (GEM published)', round(target, 2), 'price', round(cell['lev'], 2),
      'nested 95%', [round(v, 2) for v in cell['lev_ci_nested']],
      'per draw', [round(v, 1) for v in cell['lev_per_draw']])

x = list(range(len(ns)))  # evenly spaced grid positions, labelled with n
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
ax.plot(x, old, 'o-', color='#1f6f6f', label='SCLIP + per-class thresholds on $n$ tiles')
ax.plot(x, new, 's--', color='#b05a1a', alpha=0.8, label='GEM + per-class thresholds on $n$ tiles')
ax.axhline(target, color='#b05a1a', lw=0.9, ls=':')
ax.text(5.9, target - 0.45, f'GEM as published: {target:.2f}', ha='right', va='top', fontsize=8, color='#b05a1a')
# price position on the [0, 5] interval (linear there), drawn on the grid's x scale
px = cell['lev'] / 5.0
ax.plot([px], [target], 'o', color='black')
ax.annotate(f'price = {cell["lev"]:.1f} tiles', (px, target), (px + 0.35, target - 2.2), fontsize=8,
            arrowprops=dict(arrowstyle='->', lw=0.7))
for xi, v in zip(x, old):
    ax.text(xi, v + 0.35, f'{v:.2f}', ha='center', fontsize=7, color='#1f6f6f')
ax.set_xticks(x)
ax.set_xticklabels([str(n) for n in ns])
ax.set_xlabel('labelled LoveDA tiles $n$ (grid points; not to scale)')
ax.set_ylabel('land-cover mIoU')
ax.set_ylim(30, 40.5)
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5, loc='lower right')
fig.tight_layout()
fig.savefig(out)
print('wrote', out)
