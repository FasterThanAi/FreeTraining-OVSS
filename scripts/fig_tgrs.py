#!/usr/bin/env python
"""Figures for the final-review results (equal-label paper). Every plotted value is read from a results file.
  python scripts/fig_tgrs.py            # writes paper_equal/fig_seed25.pdf, fig_tradeoff.pdf, fig_geo.pdf
  python scripts/fig_tgrs.py selftest   # plotted values equal the records
Palette: the paper's colours, LoRA's purple re-stepped to pass the chroma floor (dataviz validator, light mode,
adjacent pairs pass; blue/purple fail all-pairs under deutan, so every arm also has its own marker and an axis label).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'paper_equal')
DS = [('loveda', 'LoveDA'), ('potsdam', 'Potsdam'), ('vaihingen', 'Vaihingen'), ('uavid', 'UAVid'), ('dlrsd', 'DLRSD')]
COL = dict(FT='#A40000', LR='#7B3FA0', FTS='#CC5200', FTES='#3465A4', FS='#3465A4', P_C='#4E9A06')
MRK = dict(FT='o', LR='D', FTS='s', FTES='^', FS='^', P_C='v')
NAME = dict(FT='fine-tune', LR='LoRA', FTS='fine-tune + network', FTES='deep fine-tune + network', FS='frozen fusion',
            P_C='tuned rule')
INK, GRID = '#222222', '#d9d9d9'


def load(rel):
    return json.load(open(os.path.join(ROOT, rel)))


def style(plt):
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.edgecolor': '#888888', 'axes.linewidth': 0.6,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})


def seed_data():
    s = load('results/seeds3/seeds3.json')['per']
    return {ds: {arm: s[ds]['each_FS'][arm][:3] for arm in ('FT', 'LR', 'FTS', 'FTES')} for ds, _ in DS}


def fig_seed(plt):
    d = seed_data()
    arms = ['FT', 'LR', 'FTS', 'FTES']
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    y, ticks, labels = 0, [], []
    for ds, nm in DS:
        for arm in arms:
            m, lo, hi = d[ds][arm]
            ax.plot([lo, hi], [y, y], color=COL[arm], lw=1.6, solid_capstyle='round')
            ax.plot([m], [y], MRK[arm], color=COL[arm], ms=4.5, mec='white', mew=0.6)
            y -= 1
        ticks.append(y + 2.5)
        labels.append(nm)
        y -= 0.8
    ax.axvline(0, color='#555555', lw=0.8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('gain over frozen fusion (points of land-cover mIoU)')
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    h = [plt.Line2D([], [], color=COL[a], marker=MRK[a], lw=1.6, ms=4.5, label=NAME[a]) for a in arms]
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.45, 1.13), ncol=2, frameon=False, fontsize=6.3,
              handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_seed25.pdf'))
    plt.close(fig)


def tradeoff_data():
    h = load('results/held/held.json')['per']
    out = {}
    for ds, _ in DS:
        for pt in ('0', '1', '2'):
            m = h[ds][pt]['mean']
            P = m['FT_P']
            for arm in ('FT', 'LR'):
                X, DX = m[arm + '_X'], m[arm + '_DX']
                out[(ds, pt, arm)] = dict(x=X['Lab'] - P['Lab'], y=X['U'] - P['U'], dx=DX['Lab'] - P['Lab'], dy=DX['U'] - P['U'])
    return out


def fig_tradeoff(plt):
    d = tradeoff_data()
    fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.75), sharey=True)
    for ax, (ds, nm) in zip(axs, DS):
        ax.axhline(0, color='#555555', lw=0.7)
        ax.axvline(0, color='#555555', lw=0.7)
        for arm in ('FT', 'LR'):
            for pt in ('0', '1', '2'):
                v = d[(ds, pt, arm)]
                ax.annotate('', xy=(v['dx'], v['dy']), xytext=(v['x'], v['y']),
                            arrowprops=dict(arrowstyle='-|>', color=COL[arm], lw=0.6, alpha=0.55, mutation_scale=5))
                ax.plot([v['x']], [v['y']], MRK[arm], color=COL[arm], ms=4, mec='white', mew=0.5)
                ax.plot([v['dx']], [v['dy']], MRK[arm], mfc='white', mec=COL[arm], ms=4, mew=0.9)
        ax.set_title(nm, fontsize=7, pad=3)
        ax.grid(color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel('unlabelled classes (points)')
    fig.text(0.5, 0.015, 'labelled classes (points), change against the zero-label model', ha='center', fontsize=7)
    h = [plt.Line2D([], [], color=COL['FT'], marker='o', lw=0, ms=4, label='fine-tune'),
         plt.Line2D([], [], color=COL['LR'], marker='D', lw=0, ms=4, label='LoRA'),
         plt.Line2D([], [], color='#555555', marker='o', mfc='white', lw=0, ms=4, label='with deferral (open)')]
    fig.legend(handles=h, loc='upper right', ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.99, 1.02))
    fig.tight_layout(pad=0.3, rect=(0, 0.06, 1, 0.92))
    fig.savefig(os.path.join(OUT, 'fig_tradeoff.pdf'))
    plt.close(fig)


def geo_data():
    g = load('results/geo/geo.json')['per']
    return {arm: dict(conc=g[arm]['conc'], disp=g[arm]['disp'], delta=g[arm]['delta']) for arm in ('P_C', 'FS', 'FT', 'LR')}, g['P_A']


def fig_geo(plt):
    d, pa = geo_data()
    arms = ['P_C', 'FS', 'FT', 'LR']
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    for i, arm in enumerate(arms):
        yc, yd = i + 0.17, i - 0.17
        c, s = list(d[arm]['conc'].values()), list(d[arm]['disp'].values())
        ax.plot(c, [yc] * len(c), MRK[arm], mfc='white', mec=COL[arm], ms=4.5, mew=0.9)
        ax.plot(s, [yd] * len(s), MRK[arm], color=COL[arm], ms=4.5, mec='white', mew=0.5)
        ax.plot([sum(c) / len(c)] * 2, [yc - 0.12, yc + 0.12], color=COL[arm], lw=1.4)
        ax.plot([sum(s) / len(s)] * 2, [yd - 0.12, yd + 0.12], color=COL[arm], lw=1.4)
    ax.axvline(pa, color='#555555', lw=0.8, ls='--')
    ax.text(pa, -0.62, ' zero labels', fontsize=6, va='bottom', color='#555555')
    ax.set_ylim(-0.7, len(arms) - 0.5)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([NAME[a] for a in arms])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('land-cover mIoU (Vaihingen, held-out areas)')
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    h = [plt.Line2D([], [], color='#555555', marker='o', mfc='white', lw=0, ms=4.5, label='one area (open)'),
         plt.Line2D([], [], color='#555555', marker='o', lw=0, ms=4.5, label='spread over areas (filled)')]
    ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=6.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_geo.pdf'))
    plt.close(fig)


def selftest():
    ok = []

    def chk(c, m):
        ok.append(bool(c))
        print(('  ✅ ' if c else '  ⛔ ') + m)
    sd = seed_data()
    card = open(os.path.join(ROOT, 'results/seeds3/SCORECARD.md')).read()
    chk('| potsdam | +1.21 [+0.40, +2.10] / ' in card and '%+.2f' % sd['potsdam']['FT'][0] == '+1.21'
        and '%+.2f' % sd['potsdam']['FT'][1] == '+0.40', 'seed figure: Potsdam FT − FS and lower end equal the card')
    chk(all(lo <= m <= hi for ds in sd for (m, lo, hi) in sd[ds].values()), 'seed figure: every point inside its interval')
    td = tradeoff_data()
    hc = open(os.path.join(ROOT, 'results/held/SCORECARD.md')).read()
    chk('| loveda | 0 | [1, 4] | -15.87' in hc and '%.2f' % td[('loveda', '0', 'FT')]['y'] == '-15.87',
        'trade-off figure: LoveDA partition 0 FT − P on U equals the card')
    chk(len(td) == 30, 'trade-off figure: 5 datasets × 3 partitions × 2 arms')
    gd, pa = geo_data()
    gc = open(os.path.join(ROOT, 'results/geo/SCORECARD.md')).read()
    chk('%.2f' % gd['FT']['conc']['conc_area13'] == '74.67' and '| FT | +2.50' in gc and '%.2f' % pa == '71.77',
        'geo figure: FT area 13, effect and reference equal the card')
    chk(all(len(v['conc']) == 4 and len(v['disp']) == 4 for v in gd.values()), 'geo figure: four selections per group')
    print('FIG-TGRS-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        sys.exit(0 if selftest() else 1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    fig_seed(plt)
    fig_tradeoff(plt)
    fig_geo(plt)
    print('wrote fig_seed25.pdf, fig_tradeoff.pdf, fig_geo.pdf')
