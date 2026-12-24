"""Figure for the GSD section of paper_audit (prereg/predict_gsd.md): SAM 3's land-cover lead over
SegEarth-OV against ground sampling distance, at the published thresholds (rung A, scene-jackknife 95%
band) and under equal calibration (rung C, both levers on 200 tiles, mean of 3 draws).
Reads results/gsd/gsd.json only; prints every plotted number.

  python scripts/fig_gsd.py --json results/gsd/gsd.json --out docs/fig14_gsd
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

PUB, CAL = '#0072B2', '#D55E00'      # Okabe-Ito blue / vermillion; line style differs too
NAMES = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='results/gsd/gsd.json')
    ap.add_argument('--out', default='docs/fig14_gsd')
    a = ap.parse_args()
    an = json.load(open(a.json))['analysis']
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), constrained_layout=True)
    for ax, ds in zip(axs, ('loveda', 'potsdam', 'vaihingen')):
        rows = an[ds]['rows']
        x = [r['gsd_m'] for r in rows]
        e = [r['gapA_SegEarth-OV'][0] for r in rows]
        lo = [r['gapA_SegEarth-OV'][1] for r in rows]
        hi = [r['gapA_SegEarth-OV'][2] for r in rows]
        c = [r['gapC_SegEarth-OV'] for r in rows]
        print(ds, 'GSD', x, '| gap A', [round(v, 2) for v in e], '| gap C', [round(v, 2) for v in c])
        ax.fill_between(x, lo, hi, color=PUB, alpha=0.15, linewidth=0)
        ax.plot(x, e, color=PUB, ls='--', lw=2, marker='o', ms=4, label='published thresholds')
        ax.plot(x, c, color=CAL, ls='-', lw=2, marker='s', ms=4, label='equal calibration')
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_xscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{v:g}' for v in x])
        ax.minorticks_off()
        ax.set_title(NAMES[ds], fontsize=9)
        ax.set_xlabel('ground sampling distance (m)')
        ax.grid(axis='y', color='0.9', lw=0.6)
        if ds == 'loveda':
            ax.set_ylabel('SAM 3 − SegEarth-OV\nland-cover mIoU')
            ax.plot([4.0], [42.2 - 46.3], marker='x', color='0.3', ms=6, ls='none')
            ax.annotate('GID, published\n(other scenes)', (4.0, -4.1), xytext=(0.5, -4.6),
                        fontsize=7, color='0.3', va='center')
            ax.set_ylim(-7, 12)
        ax.set_xlim(x[0] / 1.4, x[-1] * 1.4)
    axs[2].legend(frameon=False, fontsize=7, loc='lower right')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=200)
    print('wrote', a.out + '.{pdf,png}')


if __name__ == '__main__':
    main()
