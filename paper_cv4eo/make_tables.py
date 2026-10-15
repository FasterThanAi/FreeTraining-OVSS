"""Generate every number, table and figure of the CV4EO paper from results/fair/*.json.

No number in paper_cv4eo/main.tex is typed by hand: they come from tables.tex / numbers.tex,
which this script writes. Re-run after any change to results/fair.

    python paper_cv4eo/make_tables.py
"""
import glob
import json
import os
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results', 'fair')
DS = ['loveda', 'potsdam', 'vaihingen', 'dlrsd', 'uavid']
DSN = {'loveda': 'LoveDA', 'potsdam': 'Potsdam', 'vaihingen': 'Vaihingen', 'dlrsd': 'DLRSD', 'uavid': 'UAVid'}
CLIP = ['vanilla', 'MaskCLIP', 'SCLIP', 'GEM', 'ClearCLIP', 'NACLIP', 'SegEarth-OV']
PUB = ['vanilla-pub', 'MaskCLIP-pub', 'SCLIP-pub', 'GEM-pub', 'ClearCLIP', 'SegEarth-OV']
ROWS = ['SegEarth-OV3', 'ProC-SAM3', 'ConInfer', 'SegEarth-OV', 'NACLIP', 'ClearCLIP', 'GEM', 'SCLIP',
        'MaskCLIP', 'vanilla', 'GEM-pub', 'SCLIP-pub', 'MaskCLIP-pub', 'vanilla-pub']
SUP = {'loveda': (60.84, 61.68), 'potsdam': (79.20, 81.02), 'vaihingen': (79.62, 81.44),
       'dlrsd': (68.53, 68.01), 'uavid': (66.58, 69.09)}


def load():
    R = {}
    for f in glob.glob(os.path.join(RES, '*.json')):
        d = json.load(open(f))
        s = d['seeds']
        R[(d['dataset'], d['name'])] = dict(
            A=np.mean([x['A_land'] for x in s]), B=np.mean([x['B_land'] for x in s]),
            C=np.mean([x['C_land'] for x in s]), Af=np.mean([x['A_full'] for x in s]),
            Cf=np.mean([x['C_full'] for x in s]), gate=d['gate_ok'], n=len(s),
            gt=[x['gt_digest'] for x in s],
            As=[x['A_land'] for x in s], Cs=[x['C_land'] for x in s])
    return R


def kendall(a, b):
    n = c = 0
    for i, j in combinations(range(len(a)), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        c += s
        n += 1
    return c / n


def family(R, ds, fam):
    m = [x for x in fam if (ds, x) in R]
    if len(m) < len(fam):
        return None
    A = [R[(ds, x)]['A'] for x in m]
    C = [R[(ds, x)]['C'] for x in m]
    core = [x for x in m if not x.startswith('vanilla')]
    sa = max(R[(ds, x)]['A'] for x in core) - min(R[(ds, x)]['A'] for x in core)
    sc = max(R[(ds, x)]['C'] for x in core) - min(R[(ds, x)]['C'] for x in core)
    # pre-registered statistic (fair_compare.py): Kendall per calibration draw, then averaged
    nd = min(len(R[(ds, x)]['As']) for x in m)
    tau = np.mean([kendall([R[(ds, x)]['As'][k] for x in m], [R[(ds, x)]['Cs'][k] for x in m])
                   for k in range(nd)])
    return dict(tau=tau, sA=sa, sC=sc, ratio=sc / sa)


def main():
    R = load()
    for k, v in R.items():
        assert v['gate'], k
    for ds in DS:   # the same ground truth for every method of a dataset
        g = {tuple(v['gt']) for (d, _), v in R.items() if d == ds}
        assert len(g) == 1, (ds, 'gt digests differ')
    out = []
    # ---- Table 2: land cover A -> C per method and dataset
    out.append(r'\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2.7pt}')
    out.append(r'\caption{\textbf{Land-cover mIoU (catch-all excluded) at the published setting (A) and after the '
               r'same 200-tile calibration (C)}, mean of three calibration draws. Rank within the dataset in '
               r'parentheses. $\dagger$: SegEarth-OV\,\cite{segearthov}\textquotesingle s reimplementation with the '
               r'last-block residual removed; \emph{-pub}: the same with the residual kept, which reproduces the '
               r'published table (Sec.~\ref{sec:residual}). --: not run.}')
    out.append(r'\label{tab:main}')
    out.append(r'\begin{tabular}{l' + 'rr' * len(DS) + '}\\toprule')
    out.append(' & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % DSN[d] for d in DS) + r'\\')
    out.append(''.join(r'\cmidrule(lr){%d-%d}' % (2 + 2 * i, 3 + 2 * i) for i in range(len(DS))))
    out.append('Method & ' + ' & '.join(['A', 'C'] * len(DS)) + r'\\\midrule')
    ranks = {}
    for ds in DS:
        ms = [m for m in ROWS if (ds, m) in R]
        for key in 'AC':
            order = sorted(ms, key=lambda m: -R[(ds, m)][key])
            for i, m in enumerate(order):
                ranks[(ds, m, key)] = i + 1
    nice = {'SegEarth-OV3': 'SegEarth-OV3 (SAM\\,3)', 'ProC-SAM3': 'ProC-SAM3 (SAM\\,3)',
            'ConInfer': 'ConInfer (+DINOv3)'}
    for m in ROWS:
        if m == 'SegEarth-OV':
            out.append(r'\midrule')
        if m == 'GEM-pub':
            out.append(r'\midrule')
        name = nice.get(m, m.replace('-pub', '-pub'))
        if m in ('vanilla', 'MaskCLIP', 'SCLIP', 'GEM', 'NACLIP'):
            name += r'$^\dagger$'
        cells = []
        for ds in DS:
            if (ds, m) in R:
                r = R[(ds, m)]
                cells += ['%.1f\\,{\\scriptsize(%d)}' % (r['A'], ranks[(ds, m, 'A')]),
                          '%.1f\\,{\\scriptsize(%d)}' % (r['C'], ranks[(ds, m, 'C')])]
            else:
                cells += ['--', '--']
        out.append(name + ' & ' + ' & '.join(cells) + r'\\')
    out.append(r'\midrule')
    out.append(r'\emph{SegFormer-B2 on the same 200 tiles} & ' +
               ' & '.join(r'\multicolumn{2}{c}{\emph{%.1f}}' % SUP[d][0] for d in DS) + r'\\')
    out.append(r'\bottomrule\end{tabular}\end{table*}')
    open(os.path.join(HERE, 'table_main.tex'), 'w').write('\n'.join(out) + '\n')

    # ---- Table 3: ranking statistics
    t = [r'\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}',
         r'\caption{\textbf{Does equal calibration reorder or compress the CLIP lineage?} Kendall $\tau$ '
         r'between the ranking at A and at C, and the best-minus-worst spread (vanilla excluded) at A and C. '
         r'Pre-registered bars: $\tau\le0.5$ (reorder) and ratio $\le0.5$ (compress).}',
         r'\label{tab:rank}', r'\begin{tabular}{lrrrr|rr}\toprule',
         r' & \multicolumn{4}{c|}{reimplementations$^\dagger$} & \multicolumn{2}{c}{as published}\\',
         r'Dataset & $\tau$ & spread A & spread C & ratio & $\tau$ & ratio\\\midrule']
    stats = {}
    for ds in DS:
        f1, f2 = family(R, ds, CLIP), family(R, ds, PUB)
        stats[ds] = (f1, f2)
        p = ('%+.2f & ' % f2['tau'] + ('\\textbf{%.2f}' if f2['ratio'] <= 0.5 else '%.2f') % f2['ratio']) if f2 else '-- & --'
        t.append('%s & %+.2f & %.2f & %.2f & %s & %s\\\\' % (
            DSN[ds], f1['tau'], f1['sA'], f1['sC'],
            ('\\textbf{%.2f}' if f1['ratio'] <= 0.5 else '%.2f') % f1['ratio'], p))
    t.append(r'\bottomrule\end{tabular}\end{table}')
    open(os.path.join(HERE, 'table_rank.tex'), 'w').write('\n'.join(t) + '\n')

    # ---- numbers.tex: every scalar quoted in the prose
    N = {}
    gains = [R[(d, m)]['C'] - R[(d, m)]['A'] for d in DS for m in CLIP if (d, m) in R]
    N['clipGainMin'], N['clipGainMax'] = min(gains), max(gains)
    taus = [stats[d][0]['tau'] for d in DS]
    N['tauMin'], N['tauMax'] = min(taus), max(taus)
    N['nMethods'] = len({m for (_, m) in R})
    N['nRuns'] = len(R)
    for d in DS:
        N['ratio' + DSN[d]] = stats[d][0]['ratio']
    N['uavSegOVgain'] = R[('uavid', 'SegEarth-OV')]['C'] - R[('uavid', 'SegEarth-OV')]['A']
    N['vaiSegOVgain'] = R[('vaihingen', 'SegEarth-OV')]['C'] - R[('vaihingen', 'SegEarth-OV')]['A']
    for d in ('loveda', 'potsdam'):
        N['proc' + DSN[d] + 'A'] = R[(d, 'ProC-SAM3')]['A'] - R[(d, 'SegEarth-OV3')]['A']
        N['proc' + DSN[d] + 'C'] = R[(d, 'ProC-SAM3')]['C'] - R[(d, 'SegEarth-OV3')]['C']
        N['coninf' + DSN[d] + 'A'] = R[(d, 'ConInfer')]['A'] - R[(d, 'SegEarth-OV')]['A']
        N['coninf' + DSN[d] + 'C'] = R[(d, 'ConInfer')]['C'] - R[(d, 'SegEarth-OV')]['C']
    N['sclipCloveda'] = R[('loveda', 'SCLIP')]['C']
    N['segovAloveda'] = R[('loveda', 'SegEarth-OV')]['A']
    N['ciAloveda'] = R[('loveda', 'ConInfer')]['A']
    N['sclipCpotsdam'] = R[('potsdam', 'SCLIP')]['C']
    N['segovApotsdam'] = R[('potsdam', 'SegEarth-OV')]['A']
    best_tf = {d: max(R[(d, m)]['C'] for m in ROWS if (d, m) in R) for d in DS}
    allm = {}
    for d in DS:
        ms = [m for m in ROWS if (d, m) in R]
        nd = min(len(R[(d, m)]['As']) for m in ms)
        allm[d] = np.mean([kendall([R[(d, m)]['As'][k] for m in ms], [R[(d, m)]['Cs'][k] for m in ms])
                           for k in range(nd)])
    ga = [R[k]['C'] - R[k]['A'] for k in R]
    N['allGainMin'], N['allGainMax'] = min(ga), max(ga)
    N['tauAllMin'], N['tauAllMax'] = min(allm.values()), max(allm.values())
    N['segovThreeLeadMin'] = min(R[(d, 'SegEarth-OV3')]['C'] - max(R[(d, m)]['C'] for m in CLIP) for d in DS)
    N['supMarginMin'] = min(SUP[d][0] - best_tf[d] for d in DS)
    N['supMarginMax'] = max(SUP[d][0] - best_tf[d] for d in DS)
    with open(os.path.join(HERE, 'numbers.tex'), 'w') as fh:
        fh.write('% generated by make_tables.py from results/fair -- do not edit\n')
        for k, v in N.items():
            fh.write('\\newcommand{\\%s}{%s}\n' % (k, ('%d' % v) if isinstance(v, int) else
                     ('\\ensuremath{%+.2f}' % v if ('gain' in k.lower() or k.startswith(('proc', 'coninf'))) else '%.2f' % v)))
    for k, v in N.items():
        print(f'{k:16s} {v}')

    # ---- Figure 2: slope chart A -> C, CLIP reimplementations, one panel per dataset
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.5})
    col = dict(zip(CLIP, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6']))
    mk = dict(zip(CLIP, ['o', 's', '^', 'D', 'v', 'P', '*']))
    fig, ax = plt.subplots(1, 5, figsize=(6.9, 1.9), sharey=False)
    for a, ds in zip(ax, DS):
        for m in CLIP:
            r = R[(ds, m)]
            a.plot([0, 1], [r['A'], r['C']], color=col[m], lw=1.2, marker=mk[m], ms=3.2,
                   markeredgecolor='white', markeredgewidth=0.4, zorder=3)
        a.set_xticks([0, 1]); a.set_xticklabels(['A', 'C']); a.set_xlim(-0.25, 1.25)
        st = stats[ds][0]
        a.set_title('%s\n' % DSN[ds] + r'$\tau$=%+.2f, ratio %.2f' % (st['tau'], st['ratio']), fontsize=7)
        a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
        a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%d'))
        a.grid(axis='y', color='#e4e3dd', lw=0.4); a.set_axisbelow(True)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        a.tick_params(length=2, width=0.4, colors='#555')
    ax[0].set_ylabel('land-cover mIoU')
    h = [plt.Line2D([], [], color=col[m], marker=mk[m], lw=1.2, ms=3.5, label=m) for m in CLIP]
    fig.legend(handles=h, loc='upper center', ncol=7, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(HERE, 'fig_slopes.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(HERE, 'fig_slopes.png'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
