"""Generate paper_audit/supp_tables.tex: every table of the supplementary material, read from the result files
(no number is typed by hand). Re-run after any result changes.

    python scripts/make_supp_tables.py            # writes paper_audit/supp_tables.tex
"""
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper_audit' / 'supp_tables.tex'
REIMPORT = '30a6fc9'   # this branch's root: the repository re-imported on 18 Oct 2026
ORDER = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')
DSN = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')

PREREG = [   # (section of the main paper, file); every file the reported results rest on
    ('Price', ['predict_label_value', 'predict_label_value_v2', 'predict_price_list', 'predict_price_robustness',
               'predict_coninfer_b50_loveda_trainsplit', 'predict_loveda_blocks', 'predict_calibration_draws']),
    ('Threshold, equal calibration', ['predict_realistic_eval', 'predict_residual_check', 'predict_procsam3_absorption',
                                      'predict_procsam3_potsdam', 'predict_procsam3_potsdam_objall',
                                      'predict_coninfer_absorption', 'predict_audit_wave2', 'predict_uavid_lever2',
                                      'predict_dlrsd', 'predict_vaihingen', 'predict_potsdam', 'predict_dlrsd_wide_grid']),
    ('Threshold law, label-free bound', ['predict_threshold_law', 'predict_isotonic_threshold',
                                         'predict_threshold_reconstruct', 'predict_labelfree_curve', 'predict_label_shift',
                                         'predict_agreement', 'predict_click_calibration']),
    ('Students', ['predict_student', 'predict_student_groups', 'predict_student_curve', 'predict_student_segformer',
                  'predict_student_e2e', 'predict_student_dlrsd', 'predict_adaptive_fusion', 'predict_crossdata_student']),
    ('Vocabulary, label space', ['predict_uavid_vocabulary', 'predict_potsdam_vocabulary', 'predict_dlrsd_vocabulary',
                                 'predict_prompt_ensemble', 'predict_vocabulary_calibration', 'predict_vocab_labelfree',
                                 'predict_vocab_pairwise', 'predict_uavid_palette']),
    ('Crop', ['predict_context_padding', 'predict_context_controls', 'predict_context_levers',
              'predict_context_levers_vaihingen', 'predict_presence_swap', 'predict_context_spillover',
              'predict_spillover_vaihingen', 'predict_spillover_clip', 'predict_context_family',
              'predict_context_family_vaihingen', 'predict_clip_rescale', 'predict_coninfer_rescale',
              'predict_context_loveda']),
    ('Statistical unit', ['predict_resolvability', 'predict_resolvability_phase2', 'predict_geo_disparity',
                          'predict_certified_maps']),
    ('GSD', ['predict_gsd', 'predict_gid']),
]


def esc(s):
    return s.replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')


def n2(x, sign=False, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '---'
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return s.replace('-', '$-$', 1) if s.startswith('-') else s


def lev(x):
    x = math.inf if x in ('inf', 'Infinity') or (isinstance(x, (int, float)) and x >= 1e8) else float(x)
    return r'\(>\)200' if x > 200 else ('0' if x == 0 else (r'\(<\)1' if x < 1 else f'{x:.0f}'))


def table(caption, label, cols, head, rows, size=r'\footnotesize', long=False):
    L = [r'\begin{table*}[!tp]\centering' if long else r'\begin{table}[!tbp]\centering',
         rf'\caption{{{caption}}}', rf'\label{{{label}}}', size, r'\setlength{\tabcolsep}{3pt}',
         rf'\begin{{tabular}}{{{cols}}}', r'\toprule', head + r' \\', r'\midrule']
    L += [r + r' \\' if not r.startswith('\\midrule') else r for r in rows]
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}' if long else r'\end{table}', '']
    return '\n'.join(L)


def prereg_index():
    rows = []
    for sec, files in PREREG:
        for f in files:
            p = ROOT / 'prereg' / f'{f}.md'
            if not p.is_file():
                continue
            out = subprocess.run(['git', 'log', '--all', '--diff-filter=A', '--format=%h %ad', '--date=short', '--',
                                  str(p.relative_to(ROOT))], cwd=ROOT, capture_output=True, text=True).stdout.split('\n')
            first = [x for x in out if x.strip()]
            h, d = first[-1].split() if first else ('---', '---')
            mark = '\\(^\\dagger\\)' if h == REIMPORT else ''
            rows.append(f'{sec} & \\texttt{{{esc(f)}.md}} & \\texttt{{{h}}}{mark} & {d}')
            sec = ''
    return table('Pre-registrations behind the reported results: the commit that first added each file and its '
                 'date. Each file holds the predictions, bars and branch table, committed before the first run of '
                 "its experiment; amendments are appended to the same file and dated. \\(^\\dagger\\)First committed in "
                 "\\texttt{30a6fc9}, the commit that re-imported the repository on 18 Oct 2026 and whose message records "
                 "this pre-registration; its results were committed later. Commits before the re-import are kept on the "
                 "branch \\texttt{history/pre-reimport-oct18}.", 'tab:s_prereg', 'llll',
                 'section & file & first commit & date', rows, long=True)


def lev_tables():
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    from price_cells import load      # ten draws, nested intervals (prereg/predict_calibration_draws.md)
    P = load(ROOT)
    out = []
    for ds in ORDER:
        r = P[ds]
        ns = r['ns']
        rows = []
        for c in r['cells']:
            if c['kind'] == 'lineage' or '_curve' not in c:
                continue
            nm = f"{esc(c['older'])} \\(\\to\\) {esc(c['newer'])}" + ('\\(^\\ast\\)' if c['kind'] == 'control' else '')
            pd = [x for x in c['lev_per_draw']]
            ci = c.get('lev_ci')
            rows.append(f"{nm} & {n2(c['_target'])} & " + ' & '.join(n2(v) for v in c['_curve'])
                        + f" & {lev(c['lev'])}" + ('' if c['nested'] else '\\(^\\ddagger\\)')
                        + (f" [{lev(ci[0])}, {lev(ci[1])}]" if ci else '')
                        + f" & {lev(min(pd))}--{lev(max(pd))} ({len(pd)})")
        out.append(table(f'{DSN[ds]}: the older method\'s land-cover mIoU with lever~1 fitted on \\(n\\) labelled '
                         f'tiles (mean over {r["draws"]} calibration draws and 20 subsets of each), the newer method\'s '
                         'target at its published setting, the price with its 95\\% interval (nested bootstrap over '
                         'draws and evaluation scenes), and the range of the price over the draws (number of draws). '
                         '\\(^\\ast\\)control (backbone change).'
                         + (' ConInfer at its published batch of 50.' if ds in ('loveda', 'potsdam') else '')
                         + (' \\(^\\ddagger\\)three recorded draws, interval over evaluation scenes only.'
                            if any(not c['nested'] for c in r['cells']) and r['nested'] else ''),
                         f'tab:s_lev_{ds}', 'lr' + 'r' * len(ns) + 'rl',
                         'older \\(\\to\\) newer & target & ' + ' & '.join(f'\\(n={n}\\)' for n in ns)
                         + ' & LEV [95\\%] & over draws', rows, size=r'\scriptsize', long=True))
    return '\n'.join(out)


def redraw_table():
    """LoveDA re-drawn over spatial blocks and over whole regions (prereg/predict_calibration_draws.md S1, S2)."""
    N = {(c['older'], c['newer']): c for c in json.loads((ROOT / 'results/calib_draws/loveda.json').read_text())['cells']}
    rows = []
    for key, lab in (('loveda_sblock', 'spatial blocks'), ('loveda_scomp', 'whole regions')):
        r = json.loads((ROOT / 'results/calib_draws' / f'{key}.json').read_text())
        ev = [d['n_ev'] for d in r['draws']]
        first = True
        for c in r['cells']:
            if c['kind'] != 'step' or c['step_A'] <= 0:
                continue
            ci, n = c['lev_ci_nested'], N.get((c['older'], c['newer']))
            rows.append(f"{lab + f' ({min(ev)}--{max(ev)})' if first else ''} & {esc(c['older'])} \\(\\to\\) "
                        f"{esc(c['newer'])} & {n2(c['step_A'], True)} & {lev(c['lev'])} [{lev(ci[0])}, {lev(ci[1])}] & "
                        f"{lev(n['lev']) if n else '---'}")
            first = False
        rows.append(r'\midrule')
    return table('LoveDA calibration re-drawn ten times with calibration and evaluation separated by the spatial '
                 '\\(4\\times4\\) blocks of the reassembled layout, or by whole reassembled regions (evaluation '
                 'tiles per draw in brackets): positive CLIP-lineage steps, their price with its nested 95\\% '
                 'interval, and the price under the tile-random draws (pre-registered, '
                 '\\texttt{predict\\_calibration\\_draws.md}; S2, region-disjoint, failed).', 'tab:s_redraw', 'llrrr',
                 'separated by & older \\(\\to\\) newer & step & LEV [95\\%] & tile-random', rows[:-1], long=True)


def eqcal_table():
    rows = []
    for ds in ORDER:
        recs = {}
        for f in sorted((ROOT / 'results/fair').glob(f'{ds}_*.json')):
            r = json.loads(f.read_text())
            recs[r['name']] = r
        f = ROOT / 'results/fair_b50' / f'{ds}_ConInfer-b50.json'
        if f.is_file():
            r = json.loads(f.read_text())
            recs[r['name']] = r
        first = True
        for m, r in sorted(recs.items(), key=lambda kv: kv[0].lower()):
            S = r['seeds']
            mean = {k: float(np.mean([s[k] for s in S])) for k in ('A_land', 'B_land', 'C_land', 'A_full', 'C_full')}
            rows.append(f"{DSN[ds] if first else ''} & {esc(m)} & {n2(r['full_A_all_tiles'])} & {n2(mean['A_land'])} & "
                        f"{n2(mean['B_land'])} & {n2(mean['C_land'])} & {n2(mean['A_full'])} & {n2(mean['C_full'])}")
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    return table('Equal calibration, every recorded method: full mIoU at the published setting on all tiles (the '
                 'reproduction gate), then the mean over the three draws on their evaluation tiles of land-cover mIoU '
                 'at rungs A (published), B (+ per-class threshold) and C (+ per-class scale), and full mIoU at A '
                 'and C. ``-pub'': the residual setting of the original method (Sec.~V-C of the main paper).',
                 'tab:s_eqcal', 'llrrrrrr', 'dataset & method & full, all & A & B & C & full A & full C', rows,
                 size=r'\scriptsize', long=True)


def resolve_table():
    rows = []
    sp0 = ROOT / 'results/calib_draws/resolve_loveda_block4.json'
    nsp = json.loads(sp0.read_text())['result']['scenes'] if sp0.is_file() else '?'
    for ds in ORDER:
        f = ROOT / 'results/resolve_phase2' / f'{ds}.json'
        sp = ROOT / 'results/calib_draws/resolve_loveda_block4.json'
        if ds == 'loveda' and sp.is_file():   # prereg/predict_calibration_draws.md S3/S4: spatial blocks replace id blocks
            f = sp
        if not f.is_file():
            continue
        r = json.loads(f.read_text())
        xb = ROOT / 'results/calib_draws/resolve_loveda_block4_coninfer_b8.json'
        if f == sp and xb.is_file():   # the batch-8 ConInfer step, from the stored eqcal runs (gate exact)
            x = json.loads(xb.read_text())
            new = dict(kind='step', older=x['older'], newer='ConInfer (b8)', **{k: x['spatial'][k] for k in
                       ('delta', 'ci_tile', 'ci_scene', 'resolved_tile', 'resolved_scene', 'mde_scene')})
            i = next((k for k, c in enumerate(r['cells']) if c['kind'] != 'step'), len(r['cells']))
            r['cells'] = r['cells'][:i] + [new] + r['cells'][i:]
        first = True
        for c in r['cells']:
            t, sc = c['ci_tile'], c['ci_scene']
            mark = ('' if c['resolved_tile'] == c['resolved_scene'] else '\\(^\\dagger\\)')
            rows.append(f"{DSN[ds] if first else ''} & {esc(c['older'])} \\(\\to\\) {esc(c['newer'])}{mark} & "
                        f"{c['kind']} & {n2(c['delta'], True)} & [{n2(t[0], True)}, {n2(t[1], True)}] & "
                        f"[{n2(sc[0], True)}, {n2(sc[1], True)}] & {n2(c['mde_scene'])}")
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    return table('Every step and cross-generation cell of the statistical-unit analysis: land-cover change at the '
                 'published setting with 95\\% jackknife intervals at the tile and the scene unit, and the scene-unit '
                 'minimum detectable effect. \\(^\\dagger\\)significant at one unit and not the other. LoveDA uses '
                 f'the {nsp} spatial \\(4\\times4\\) blocks of the reassembled layout (Sec.~\\ref{{sec:s_blocks}}); its '
                 'batch-8 ConInfer step is re-scored from the stored per-tile runs (its cache is gone; the id-block '
                 'result is reproduced exactly).', 'tab:s_resolve', 'lllrrrr',
                 'dataset & older \\(\\to\\) newer & kind & \\(\\Delta\\) & tile 95\\% & scene 95\\% & MDE', rows,
                 size=r'\scriptsize', long=True)


def gsd_table():
    G = json.loads((ROOT / 'results/gsd/gsd.json').read_text())['analysis']
    rows = []
    for ds in ('loveda', 'potsdam', 'vaihingen'):
        first = True
        for r in G[ds]['rows']:
            v = [r[m][k] for m in ('SegEarth-OV3', 'SegEarth-OV', 'ConInfer') for k in ('A_land', 'C_land')]
            g = r['gapA_SegEarth-OV']
            rows.append(f"{DSN[ds] if first else ''} & {r['k']} & {n2(r['gsd_m'])} & " + ' & '.join(n2(x) for x in v)
                        + f" & {n2(g[0], True)} [{n2(g[1], True)}, {n2(g[2], True)}] & {n2(r['gapC_SegEarth-OV'], True)}")
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    return table('Simulated GSD: land-cover mIoU at the published threshold (A) and after equal calibration (C) for each '
                 'pipeline at each coarsening factor \\(k\\), and SAM~3 minus SegEarth-OV at A (scene-jackknife 95\\%) '
                 'and at C. OV: SegEarth-OV; CI: ConInfer; m: GSD in metres.', 'tab:s_gsd', 'lrrrrrrrrrr',
                 'dataset & \\(k\\) & m & SAM~3 A & SAM~3 C & OV A & OV C & CI A & CI C & gap A & gap C', rows, size=r'\scriptsize', long=True)


def gid_table():
    S = json.loads((ROOT / 'results/gid/runs/gid_SegEarth-OV3.json').read_text())
    C = json.loads((ROOT / 'results/gid/runs/gid_SegEarth-OV.json').read_text())
    M = json.loads((ROOT / 'results/gid/manifest_test.json').read_text())
    share = dict(zip(M['classes'], M['share']))
    rows = []
    for i, c in enumerate(S['classes']):
        v = [float(np.mean([s[k][i] for s in R['seeds']])) for R in (S, C) for k in ('A', 'C')]
        sh = share.get(c, share.get('unlabeled' if c == 'background' else c))
        rows.append(f"{esc(c)} & {n2(100 * sh) if sh is not None else '---'} & " + ' & '.join(n2(x) for x in v)
                    + f" & {n2(v[0] - v[2], True)} & {n2(v[1] - v[3], True)}")
    return table('GID per class (IoU, mean of three draws, 1680 test tiles): SAM~3 (SegEarth-OV3) and SegEarth-OV at '
                 'the published threshold (A) and after equal calibration (C), and SAM~3 minus SegEarth-OV. Share: '
                 'percent of test pixels. S3: SAM~3; OV: SegEarth-OV.', 'tab:s_gid', 'lrrrrrrr',
                 'class & share & S3 A & S3 C & OV A & OV C & \\(\\Delta\\) A & \\(\\Delta\\) C', rows)


def blocks_table():
    B = json.loads((ROOT / 'results/loveda_blocks/check.json').read_text())
    rows = [f"adjacent pairs in one id block & {n2(100 * B['within'], d=1)}\\% & "
            f"{n2(100 * B['null_mean'], d=1)}\\% (max {n2(100 * B['null_max'], d=1)}\\%)",
            f"block share in its largest region & {n2(float(np.median(B['block_comp_share'])))} & ---"]
    for d in B['draws']:
        rows.append(f"eval.\\ tiles next to calibration, draw {d['seed']} & {n2(100 * d['border'], d=1)}\\% & "
                    f"{n2(100 * B['random_border_mean'], d=1)}\\%")
    return table('LoveDA identifier blocks against the reassembled layout (pre-registered, '
                 '\\texttt{predict\\_loveda\\_blocks.md}): measured, and the same statistic for random blocks or a '
                 'random 200-tile split.', 'tab:s_blocks', 'lrr', 'statistic & measured & random', rows)


def stat_tables():
    """Monte Carlo error of the price intervals and Holm-adjusted families (scripts/stat_checks.py)."""
    f = ROOT / 'results/stat_checks/checks.json'
    if not f.is_file():
        return '% results/stat_checks/checks.json absent: run scripts/stat_checks.py'
    S = json.loads(f.read_text())
    DN = {'loveda': 'LoveDA', 'potsdam': 'Potsdam', 'vaihingen': 'Vaihingen', 'uavid': 'UAVid', 'dlrsd': 'DLRSD'}
    mc = S['mc']
    r = mc['cells'][0]['ranks']
    rows = [f"{DN[c['dataset']]} & {esc(c['older'])} \\(\\to\\) {esc(c['newer'])} & {lev(c['lev'])} & "
            f"[{lev(c['ci'][0])}, {lev(c['ci'][1])}] & {lev(c['lo_range'][0])}--{lev(c['lo_range'][1])} & "
            f"{lev(c['hi_range'][0])}--{lev(c['hi_range'][1])}" for c in mc['cells']]
    t1 = table(f"Monte Carlo error of the nested-bootstrap price intervals ({mc['B'] + 1} resamples). Each endpoint is "
               f"an order statistic; the last two columns span the order statistics within a 95\\% binomial interval "
               f"for the rank of the 2.5th and 97.5th percentiles (ranks {r['lo'][0]}--{r['lo'][1]} and "
               f"{r['hi'][0]}--{r['hi'][1]}). Pooled median's 97.5th percentile: {mc['pooled_median_975']:.0f}, "
               f"range {mc['pooled_median_975_range'][0]:.0f}--{mc['pooled_median_975_range'][1]:.0f}.",
               'tab:s_mc', 'llrrrr', r'dataset & step & LEV & 95\% & lower could be & upper could be', rows, long=True)
    H = S['holm']
    TO = r' \(\to\) '
    pf = lambda v: r'\(<\)0.0001' if v < 1e-4 else f'{v:.4f}'  # noqa: E731
    rows = []
    for k, lab in (('P', 'equal budget'), ('X', 'context'), ('C', 'challenger')):
        for x in H[k]['rows']:
            tst = esc(x['test']).replace('->', TO)
            rows.append(f"{lab} & {tst} & {x['est']:+.2f} & "
                        f"[{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] & {pf(x['p'])} & {pf(x['p_holm'])}")
        rows.append('\\midrule')
    rows = rows[:-1]
    t2 = table('Holm-adjusted families. Equal budget: newer minus older at \\(n=200\\), normal approximation from the '
               'nested interval. Context: \\(c-a\\) on Potsdam, jackknife \\(t\\) over 14 source images. Challenger: '
               'challenger minus baseline after equal calibration, scene-unit interval.',
               'tab:s_holm', 'llrrrr', r'family & comparison & estimate & 95\% & \(p\) & Holm \(p\)', rows, long=True)
    return t1 + '\n' + t2


def main():
    parts = ['% GENERATED by scripts/make_supp_tables.py from results/ — do not edit by hand.', '',
             r'\newcommand{\suppPrereg}{' + '\n' + prereg_index() + '}',
             r'\newcommand{\suppLev}{' + '\n' + lev_tables() + '}',
             r'\newcommand{\suppEqcal}{' + '\n' + eqcal_table() + '}',
             r'\newcommand{\suppResolve}{' + '\n' + resolve_table() + '}',
             r'\newcommand{\suppGsd}{' + '\n' + gsd_table() + '}',
             r'\newcommand{\suppGid}{' + '\n' + gid_table() + '}',
             r'\newcommand{\suppBlocks}{' + '\n' + blocks_table() + '}',
             r'\newcommand{\suppRedraw}{' + '\n' + redraw_table() + '}',
             r'\newcommand{\suppStat}{' + '\n' + stat_tables() + '}']
    OUT.write_text('\n'.join(parts) + '\n')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
