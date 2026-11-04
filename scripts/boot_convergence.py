"""Score amendment A3 of prereg/predict_calibration_draws.md: arm N at 2000 resamples against the recorded 400.

    python scripts/boot_convergence.py --ref results/calib_draws --new results/calib_draws_b2000 \
        --md results/calib_draws_b2000/SCORECARD.md
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDER = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')


def num(x):
    return math.inf if x in ('inf', 'Infinity') or (isinstance(x, (int, float)) and x >= 1e8) else float(x)


def cap(x):
    return min(num(x), 201.0)      # everything above the budget is one value for comparisons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--checks', default=str(ROOT / 'results/stat_checks/checks.json'))
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    mc = {(c['dataset'], c['older'], c['newer']): c for c in json.loads(Path(a.checks).read_text())['mc']['cells']}
    rows, same, inside, n_end, ahead, boots = [], 0, 0, 0, 0, []
    for ds in ORDER:
        fr, fn = Path(a.ref) / f'{ds}.json', Path(a.new) / f'{ds}.json'
        if not (fr.is_file() and fn.is_file()):
            print(f'   {ds}: missing ({fr.is_file()=}, {fn.is_file()=})')
            continue
        R = {(c['older'], c['newer']): c for c in json.loads(fr.read_text())['cells']}
        N = json.loads(fn.read_text())
        for c in N['cells']:
            if c['kind'] != 'step' or c['step_A'] <= 0:
                continue
            k = (c['older'], c['newer'])
            r = R.get(k)
            if r is None:
                continue
            eq = abs(cap(c['lev']) - cap(r['lev'])) < 1e-9
            same += eq
            lo, hi = map(cap, c['lev_ci_nested'])
            m = mc.get((ds,) + k)
            ins = []
            if m:
                ins = [cap(m['lo_range'][0]) <= lo <= cap(m['lo_range'][1]), cap(m['hi_range'][0]) <= hi <= cap(m['hi_range'][1])]
                inside += sum(ins)
                n_end += 2
            g, (glo, ghi) = c['gap'][-1], c['gap_ci_nested'][-1]
            ahead += g > 0 and glo > 0
            boots.append(c['lev_boot_nested'])
            rows.append(f"| {ds} {k[0]} → {k[1]} | {cap(r['lev']):.0f} / {cap(c['lev']):.0f} | "
                        f"[{cap(r['lev_ci_nested'][0]):.0f}, {cap(r['lev_ci_nested'][1]):.0f}] | [{lo:.0f}, {hi:.0f}] | "
                        f"{'/'.join('✅' if x else '⛔' for x in ins) or 'n/a'} |")
    B = min(len(b) for b in boots)
    meds = [float(np.median([min(num(b[i]), 1e9) for b in boots])) for i in range(1, B)]
    p975 = float(np.percentile(meds, 97.5))
    n = len(rows)
    preds = [('B1', 'every point price identical to arm N at 400', same == n, f'{same} of {n}'),
             ('B2', 'endpoints inside the 400-resample Monte Carlo range', inside >= n_end - 4, f'{inside} of {n_end}'),
             ('B3', 'pooled-median 97.5th ≤ 50 and 19 of 22 ahead', p975 <= 50 and ahead >= 19, f'{p975:.0f}; {ahead} of {n}')]
    L = ['# Arm N at 2000 resamples — convergence (prereg/predict_calibration_draws.md A3)', '',
         f'{B} resamples per cell (row 0 the identity). 200+ printed as 201.', '',
         '| step | LEV 400 / 2000 | 95% at 400 | 95% at 2000 | inside MC range (lo/hi) |', '|---|---|---|---|---|'] + rows
    L += ['', '| | prediction | measured | |', '|---|---|---|---|'] + [f'| {k} | {t} | {m} | {"✅" if ok else "⛔"} |'
                                                                       for k, t, ok, m in preds]
    br = ('B1–B3 ✅ → intervals stay at 400; the 2000-resample check is reported beside them'
          if all(ok for _, _, ok, _ in preds) else 'B2 or B3 ⛔ → the 2000-resample intervals replace the 400 ones')
    L += ['', f'**Branch: {br}.**']
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(n=n, same=same, inside=inside, n_end=n_end, pool_hi=p975, ahead=ahead,
                                                predictions=[dict(k=k, ok=ok, measured=m) for k, _, ok, m in preds],
                                                branch=br), indent=1))


if __name__ == '__main__':
    main()
