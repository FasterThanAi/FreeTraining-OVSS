"""The price list figure: what each published step and each unreported choice is worth in labelled tiles.

    python scripts/fig_price_list.py --out docs/fig_price_list      # writes .png and .pdf

Reads results/label_value/{loveda,potsdam,vaihingen,uavid,dlrsd}.json (those present) and results/price_list/{P-ctx,V-ctx,U-word}.json and prints
every plotted number beside its source, so the figure cannot drift from the results.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                            # noqa: E402
import matplotlib.ticker                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DS = {'loveda': 'LoveDA', 'potsdam': 'Potsdam', 'dlrsd': 'DLRSD', 'vaihingen': 'Vaihingen', 'uavid': 'UAVid'}
FREE = {'P-ctx': 'real neighbourhood', 'V-ctx': 'real neighbourhood', 'U-word': 'one word ("low vegetation")'}
COL = {'step': '#2B6CB0', 'control': '#7A7A7A', 'free': '#C05621'}
OVER = 420                                                                 # where "> 200" is drawn


def num(x):
    return math.inf if x in ('inf', 'Infinity') else float(x)


def short(m):
    return m.replace('-pub', '')


def rows():
    steps, ctrl, free = [], [], []
    for ds in ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd'):
        f = ROOT / 'results/label_value' / f'{ds}.json'
        if not f.is_file():                                              # v2 datasets appear once run
            continue
        r = json.loads(f.read_text())
        b = ROOT / 'results/b50_trainsplit' / f'lev_{ds}_b50.json'   # ConInfer at its published batch (50)
        if b.is_file():
            nb = {(c['older'], c['newer']): c for c in json.loads(b.read_text())['cells'] if c['newer'] == 'ConInfer'}
            r['cells'] = [nb.get((c['older'], c['newer']), c) for c in r['cells']]
        for c in r['cells']:
            v = num(c['lev'])
            lab = f'{DS[ds]} · {short(c["older"])} → {short(c["newer"])}  (+{c["step_A"]:.2f})'
            if c['kind'] == 'step' and c['step_A'] > 0:
                steps.append((lab, v))
            elif c['kind'] == 'control':
                ctrl.append((f'{DS[ds]} · SegEarth-OV → SegEarth-OV3  (+{c["step_A"]:.2f})', v))
    for it in ('P-ctx', 'V-ctx', 'U-word'):
        r = json.loads((ROOT / 'results/price_list' / f'{it}.json').read_text())
        free.append((f'{DS[r["dataset"]]} · {FREE[it]}  (+{r["gain_free"]:.2f}, no labels)', num(r['price'])))
    steps.sort(key=lambda t: t[1])
    return steps, ctrl, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'fig_price_list'))
    a = ap.parse_args()
    steps, ctrl, free = rows()
    groups = [('Published method steps (older method + n labelled tiles = newer method)', steps, 'step'),
              ('Backbone change (control)', ctrl, 'control'),
              ('Unreported choices, no labels', free, 'free')]
    y, ys, labels, cols, vals = 0, [], [], [], []
    heads = []
    for title, rs, k in groups:
        heads.append((y, title))
        y += 1
        for lab, v in rs:
            ys.append(y), labels.append(lab), cols.append(COL[k]), vals.append(v)
            y += 1
        y += 0.6
    fig, ax = plt.subplots(figsize=(8.6, 0.30 * y + 1.0))
    for yy, v, c in zip(ys, vals, cols):
        x = max(v, 1) if v != math.inf else OVER
        ax.plot([1, x], [yy, yy], color=c, lw=2, alpha=0.35, solid_capstyle='round')
        ax.plot(x, yy, marker='>' if v == math.inf else 'o', ms=8, color=c, mec='white', mew=1.5, zorder=3)
        txt = '> 200' if v == math.inf else ('< 1' if v < 1 else f'{v:.0f}')
        ax.text(x * 1.12, yy, txt, va='center', fontsize=8, color='#222222')
        print(f'  {labels[ys.index(yy)]:70s} {txt}')
    for yy, t in heads:
        ax.text(1, yy, t, fontsize=9, fontweight='bold', va='center', color='#222222',
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5), zorder=4)
    reach = sorted(v for v in (num(v) for _, v in steps) if v <= 200)
    med = (reach[len(reach) // 2] + reach[(len(reach) - 1) // 2]) / 2
    ax.axvline(med, color=COL['step'], ls=':', lw=1)
    ax.text(med, -0.9, f'median of the steps ≤ 200: {med:.0f} tiles', color=COL['step'], fontsize=8, ha='center')
    ax.axvline(200, color='#999999', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlim(0.8, OVER * 2.2)
    ax.set_xticks([1, 5, 10, 25, 50, 100, 200, OVER])
    ax.set_xticklabels(['1', '5', '10', '25', '50', '100', '200', '> 200'])
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(y - 0.4, -1.4)
    ax.set_xlabel('labelled tiles of per-class threshold calibration that buy the same land-cover mIoU')
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e5e5e5', lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(out.with_suffix('.' + ext), dpi=200)
    print(f'wrote {out}.png / .pdf; median {med:.1f}')


if __name__ == '__main__':
    main()
