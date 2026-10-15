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

import student_data as SD

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results', 'fair')
DS = ['loveda', 'potsdam', 'vaihingen', 'dlrsd', 'uavid']
DSN = {'loveda': 'LoveDA', 'potsdam': 'Potsdam', 'vaihingen': 'Vaihingen', 'dlrsd': 'DLRSD', 'uavid': 'UAVid'}
CLIP = ['vanilla', 'MaskCLIP', 'SCLIP', 'GEM', 'ClearCLIP', 'NACLIP', 'SegEarth-OV']
PUB = ['vanilla-pub', 'MaskCLIP-pub', 'SCLIP-pub', 'GEM-pub', 'ClearCLIP', 'SegEarth-OV']
ROWS = ['SegEarth-OV3', 'ProC-SAM3', 'ConInfer', 'SegEarth-OV', 'NACLIP', 'ClearCLIP', 'GEM', 'SCLIP',
        'MaskCLIP', 'vanilla', 'GEM-pub', 'SCLIP-pub', 'MaskCLIP-pub', 'vanilla-pub']


def load():
    R = {}
    for f in glob.glob(os.path.join(RES, '*.json')):
        d = json.load(open(f))
        s = d['seeds']
        R[(d['dataset'], d['name'])] = dict(
            A=np.mean([x['A_land'] for x in s]), B=np.mean([x['B_land'] for x in s]),
            C=np.mean([x['C_land'] for x in s]), Af=np.mean([x['A_full'] for x in s]),
            Cf=np.mean([x['C_full'] for x in s]), gate=d['gate_ok'], n=len(s),
            gt=[x['gt_digest'] for x in s], sdA=np.std([x['A_land'] for x in s], ddof=1),
            sdC=np.std([x['C_land'] for x in s], ddof=1),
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
    best_clip = {(ds, key): max((m for m in CLIP if (ds, m) in R), key=lambda m: R[(ds, m)][key])
                 for ds in DS for key in 'AC'}
    sds = [v[k] for v in R.values() for k in ('sdA', 'sdC') if v['n'] > 1]
    # ---- Table 2: land cover A -> C per method and dataset
    out.append(r'\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2.7pt}')
    out.append(r'\caption{\textbf{Land-cover mIoU (catch-all excluded) at the published setting (A) and after the '
               r'same 200-tile calibration (C)}, mean of three calibration draws. Rank within the dataset in '
               r'parentheses. $\dagger$: SegEarth-OV\,\cite{segearthov}\textquotesingle s reimplementation with the '
               r'last-block residual removed; \emph{-pub}: the same with the residual kept, which reproduces the '
               r'published table (Sec.~\ref{sec:residual}). \textbf{Bold}: best in the column; \underline{underlined}: '
               r'best CLIP-family method. Standard deviation over draws: median %.2f, at most %.2f. --: not run.}'
               % (np.median(sds), max(sds)))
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
                for key in 'AC':
                    v = '%.1f' % r[key]
                    if ranks[(ds, m, key)] == 1:
                        v = r'\textbf{%s}' % v
                    elif m == best_clip[(ds, key)]:
                        v = r'\underline{%s}' % v
                    cells.append(v + '\\,{\\scriptsize(%d)}' % ranks[(ds, m, key)])
            else:
                cells += ['--', '--']
        out.append(name + ' & ' + ' & '.join(cells) + r'\\')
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
    sal = dict(SD.MAIN, uavid=SD.UAVID)
    ss = [sal[d][2] - sal[d][1] for d in DS]
    fs = [sal[d][3] - sal[d][1] for d in DS]
    N['studentGainMin'], N['studentGainMax'] = min(ss), max(ss)
    N['saltGainMin'], N['saltGainMax'] = min(fs), max(fs)
    N['saltOverStudentMin'] = min(sal[d][3] - sal[d][2] for d in ('potsdam', 'vaihingen', 'loveda', 'uavid'))
    N['saltOverStudentMax'] = max(sal[d][3] - sal[d][2] for d in ('potsdam', 'vaihingen', 'loveda', 'uavid'))
    for d in ('potsdam', 'vaihingen', 'loveda'):
        a, c, f = SD.E2E[d]
        N['eA' + DSN[d]], N['eC' + DSN[d]], N['eS' + DSN[d]] = a, c, f
    N['discA'], N['discC'], N['discS'] = SD.LOVEDA_DISCARD['A'], SD.LOVEDA_DISCARD['C'], SD.LOVEDA_DISCARD['FS']
    N['recS'], N['recSok'] = SD.LOVEDA_DISCARD['rec_FS'], SD.LOVEDA_DISCARD['rec_FS_ok']
    N['recC'], N['recCok'] = SD.LOVEDA_DISCARD['rec_C'], SD.LOVEDA_DISCARD['rec_C_ok']
    draws = []
    for d in DS:
        ms = [m for m in CLIP if (d, m) in R]
        draws += [kendall([R[(d, m)]['As'][k] for m in ms], [R[(d, m)]['Cs'][k] for m in ms]) for k in range(3)]
    N['tauDrawMin'] = min(draws)
    with open(os.path.join(HERE, 'numbers.tex'), 'w') as fh:
        fh.write('% generated by make_tables.py from results/fair -- do not edit\n')
        for k, v in N.items():
            fh.write('\\newcommand{\\%s}{%s}\n' % (k, ('%d' % v) if isinstance(v, int) else
                     ('\\ensuremath{%+.2f}' % v if ('gain' in k.lower() or 'Over' in k or k.startswith(('proc', 'coninf')))
                      else '%.1f' % v if k.startswith(('e', 'disc', 'rec')) else '%.2f' % v)))
    for k, v in N.items():
        print(f'{k:16s} {v}')

    # ---- Table 4: SALT
    t = [r'\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.6pt}',
         r'\caption{\textbf{SALT: the same 200 labelled tiles, spent on a student and fused with calibrated SAM\,3.} '
         r'Land-cover mIoU, SegFormer-B2 student, mean of 3 draws $\times$ 2 seeds (UAVid: 1 draw, 70 val frames, '
         r'corrected vocabulary). A, C: SegEarth-OV3 published and calibrated; \emph{student}: the network alone.}',
         r'\label{tab:salt}', r'\begin{tabular}{lrrrrr}\toprule',
         r'Dataset & A & C & student & SALT & SALT$-$C\\\midrule']
    for d in DS:
        a, c, st, f, sd = sal[d]
        best = max(st, f)
        cell = lambda v: (r'\textbf{%.1f}' % v) if v == best else '%.1f' % v
        t.append('%s & %s & %.1f & %s & %s & $%+.2f$%s\\\\' % (
            DSN[d], '--' if a is None else '%.1f' % a, c, cell(st), cell(f), f - c,
            '' if sd is None else r'\,{\scriptsize$\pm$%.2f}' % sd))
    t.append(r'\bottomrule\end{tabular}\end{table}')
    open(os.path.join(HERE, 'table_salt.tex'), 'w').write('\n'.join(t) + '\n')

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

    # ---- Figure 3: label-budget curve, Delta vs calibrated SAM 3 at the same budget
    dcol = dict(zip(DS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6']))
    dmk = dict(zip(DS, ['o', 's', '^', 'D', 'v']))
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.85), sharey=True)
    for a, j, ttl in ((ax[0], 0, 'student alone'), (ax[1], 1, 'SALT (fused)')):
        a.axhline(0, color='#333', lw=0.8, zorder=1)
        for d in DS:
            a.plot(SD.BUDGET_N, SD.BUDGET[d][j], color=dcol[d], marker=dmk[d], lw=1.2, ms=3.2,
                   markeredgecolor='white', markeredgewidth=0.4, label=DSN[d], zorder=3)
        a.set_xscale('log'); a.set_xticks(SD.BUDGET_N); a.set_xticklabels([str(n) for n in SD.BUDGET_N])
        a.minorticks_off(); a.set_title(ttl, fontsize=7.5); a.set_xlabel('labelled tiles', fontsize=7)
        a.grid(axis='y', color='#e4e3dd', lw=0.4); a.set_axisbelow(True)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        a.tick_params(length=2, width=0.4, colors='#555', labelsize=6.5)
    ax[0].set_ylabel(r'$\Delta$ vs calibrated SAM 3', fontsize=7)
    ax[1].text(200, -1.2, 'calibrated SAM 3', ha='right', va='top', fontsize=5.5, color='#333')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.1),
               handlelength=1.5, columnspacing=0.8)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    fig.savefig(os.path.join(HERE, 'fig_budget.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(HERE, 'fig_budget.png'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
