"""Score prereg/predict_calibration_draws.md (N1-N4, S1-S4, and A1's P1) from results/calib_draws/.

    python scripts/calib_draws_score.py --dir results/calib_draws --ref-resolve results/resolve_phase2/loveda.json \
        --md results/calib_draws/SCORECARD.md
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ORDER = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')


def num(x):
    return math.inf if x in ('inf', 'Infinity') or (isinstance(x, (int, float)) and x >= 1e8) else float(x)


def f(x):
    x = num(x)
    return '>200' if x > 200 else ('0' if x == 0 else ('<1' if x < 1 else f'{x:.0f}'))


def pos_steps(r):
    return [c for c in r['cells'] if c['kind'] == 'step' and c['step_A'] > 0]


def pooled(cells, key, B):
    return [float(np.median([num(c[key][b]) for c in cells])) for b in range(1, B)]


def mark(ok):
    return '✅' if ok else '⛔'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--ref-resolve', required=True, help='the id-block resolvability result for LoveDA (S4)')
    ap.add_argument('--md', required=True)
    a = ap.parse_args()
    D = Path(a.dir)
    N = {ds: json.loads((D / f'{ds}.json').read_text()) for ds in ORDER if (D / f'{ds}.json').is_file()}
    L = ['# Prices with calibration-draw uncertainty; LoveDA with spatial units — scorecard',
         '(prereg/predict_calibration_draws.md)', '',
         f'Arm N datasets: {", ".join(N)}; draws per dataset: '
         + ', '.join(f'{ds} {len(r["draws"])} ({sum(d["recorded"] for d in r["draws"])} recorded)' for ds, r in N.items()), '',
         '## Arm N — 10 draws, nested bootstrap', '',
         '| dataset | older → newer | step | LEV | conditional 95% | nested 95% | gap @200 nested 95% |', '|---|---|---|---|---|---|---|']
    pos = []
    for ds, r in N.items():
        for c in pos_steps(r):
            pos.append(c)
            (lo, hi), (nlo, nhi) = c['lev_ci'], c['lev_ci_nested']
            g, (glo, ghi) = c['gap'][-1], c['gap_ci_nested'][-1]
            L.append(f'| {ds} | {c["older"]} → {c["newer"]} | {c["step_A"]:+.2f} | **{f(c["lev"])}** | [{f(lo)}, {f(hi)}] '
                     f'| [{f(nlo)}, {f(nhi)}] | {g:+.2f} [{glo:+.2f}, {ghi:+.2f}] |')
    preds, br = [], []
    if pos and len(N) == len(ORDER):
        B = min(len(c['lev_boot_nested']) for c in pos)
        med = float(np.median([num(c['lev']) for c in pos]))
        reach = [num(c['lev']) for c in pos if num(c['lev']) <= 200]
        hi = float(np.percentile(np.minimum(pooled(pos, 'lev_boot_nested', B), 1e9), 97.5))
        n1 = med <= 15 and hi <= 50
        n2 = len(reach) >= 15
        w = [(c['lev_ci_nested'][1] - c['lev_ci_nested'][0]) / (c['lev_ci'][1] - c['lev_ci'][0]) for c in pos
             if num(c['lev_ci_nested'][1]) <= 200 and num(c['lev_ci'][1]) <= 200 and c['lev_ci'][1] > c['lev_ci'][0]]
        wr = float(np.median(w)) if w else math.nan
        n3 = wr >= 1.2
        ahead = [c for c in pos if c['gap'][-1] > 0 and c['gap_ci_nested'][-1][0] > 0]
        n4 = len(ahead) >= 15
        preds += [('N1 ⭐', 'pooled median over all positive steps: point ≤ 15 and nested 97.5th ≤ 50',
                   f'point {f(med)}, nested 97.5th {f(hi)} ({len(pos)} steps; median of the ≤ 200: '
                   f'{f(np.median(reach)) if reach else "—"})', n1),
                  ('N2', 'steps ≤ 200 tiles', f'{len(reach)} of {len(pos)} (bar 15)', n2),
                  ('N3', 'median width ratio nested / conditional ≥ 1.2', f'{wr:.2f} over {len(w)} finite intervals', n3),
                  ('N4', 'newer ahead at n = 200, nested interval > 0', f'{len(ahead)} of {len(pos)} (bar 15)', n4)]
        br.append('N1 ✅ → nested intervals replace the conditional ones; headline wording stands' if n1 else
                  'N1 ⛔ → the headline is restated as conditional on the draws, nested numbers beside it')
    nL = N.get('loveda')
    nmed = float(np.median([num(c['lev']) for c in pos_steps(nL) if num(c['lev']) <= 200])) if nL else math.nan
    for arm, key, bar in (('S1 ⭐', 'loveda_sblock', 4), ('S2', 'loveda_scomp', 3)):
        p = D / f'{key}.json'
        if not p.is_file():
            preds.append((arm, f'{key}: not run', '—', None))
            continue
        r = json.loads(p.read_text())
        ps = pos_steps(r)
        L += ['', f'## {key} ({len(r["draws"])} new draws, '
              f'evaluation tiles per draw {", ".join(str(d["n_ev"]) for d in r["draws"])})', '',
              '| older → newer | step | LEV | nested 95% | arm N LEV |', '|---|---|---|---|---|']
        ref = {(c['older'], c['newer']): c for c in pos_steps(nL)} if nL else {}
        for c in ps:
            rc = ref.get((c['older'], c['newer']))
            L.append(f'| {c["older"]} → {c["newer"]} | {c["step_A"]:+.2f} | **{f(c["lev"])}** | '
                     f'[{f(c["lev_ci_nested"][0])}, {f(c["lev_ci_nested"][1])}] | {f(rc["lev"]) if rc else "—"} |')
        rr = [num(c['lev']) for c in ps if num(c['lev']) <= 200]
        smed = float(np.median(rr)) if rr else math.inf
        ok = len(rr) >= bar and (arm != 'S1 ⭐' or smed <= 2 * nmed)
        preds.append((arm, f'{key}: LoveDA positive steps ≤ 200 ≥ {bar}' + (' and median ≤ 2 × arm N' if arm == 'S1 ⭐' else ''),
                      f'{len(rr)} of {len(ps)}, median {f(smed)} (arm N {f(nmed)})', ok))
        if arm == 'S1 ⭐':
            br.append('S1 ✅ → LoveDA prices stand; the split is described as tile-random with S-block as the spatial check'
                      if ok else 'S1 ⛔ → LoveDA prices are replaced by S-block prices; the leak is reported as a finding')
    p = D / 'resolve_loveda_block4.json'
    if p.is_file():
        R = json.loads(p.read_text())
        ref = json.loads(Path(a.ref_resolve).read_text())
        deff = R['result']['per_method']['SegEarth-OV3']['l']['deff']
        flip = [c for c in R['cells'] if c['kind'] == 'step' and c['resolved_tile'] and not c['resolved_scene']]
        xb = D / 'resolve_loveda_block4_coninfer_b8.json'   # amendment A2: the step whose cache was gone, from eqcal runs
        if xb.is_file():
            x = json.loads(xb.read_text())
            if x['gate']['ok'] and x['spatial']['resolved_tile'] and not x['spatial']['resolved_scene']:
                flip.append(x['spatial'])
        flip0 = [c for c in ref['cells'] if c['kind'] == 'step' and c['resolved_tile'] and not c['resolved_scene']]
        preds += [('S3', 'LoveDA DEFF of SegEarth-OV3 over spatial 4×4 blocks ≥ 2',
                   f'{deff:.2f} (id blocks {ref["result"]["per_method"]["SegEarth-OV3"]["l"]["deff"]:.2f}; '
                   f'{R["result"]["scenes"]} blocks)', deff >= 2),
                  ('S4', 'LoveDA steps tile- but not scene-significant: |spatial − id-block| ≤ 2',
                   f'{len(flip)} spatial vs {len(flip0)} id-block', abs(len(flip) - len(flip0)) <= 2)]
        br.append('S3/S4 → LoveDA DEFF and resolvability numbers are replaced by the spatial-block ones')
    else:
        preds.append(('S3/S4', 'resolve_loveda_block4: not run', '—', None))
    pp = D / 'pairs_loveda' / 'SCORECARD.md'
    if pp.is_file():
        preds.append(('P1 (A1)', 'LoveDA pair verdicts unchanged under spatial units',
                      'see pairs_loveda/SCORECARD.md: 4 of 4', '✅ 4 of 4' in pp.read_text() or None))
    L += ['', '## Predictions', '', '| | prediction | measured | |', '|---|---|---|---|']
    L += [f'| {k} | {t} | {m} | {"—" if ok is None else mark(ok)} |' for k, t, m, ok in preds]
    L += ['', '**Branches:** ' + ('; '.join(br) if br else 'incomplete') + '.', '']
    Path(a.md).write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
