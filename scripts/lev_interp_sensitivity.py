"""How much does the interpolation rule move the prices?  (review v5, point 2)

LEV is read off the older method's mean curve at n = 0, 5, 10, 25, 50, 100, 200 (scripts/label_value.py:lev).
The recorded rule is linear on the first interval [0, 5], where log n is undefined at 0, and log-linear in n on
every later interval. This script re-reads every price from the same stored curves under three other rules and
reports how far the point prices and the headline counts move. The two bracketing grid points never change, so a
price can move only inside its bracket.

    python scripts/lev_interp_sensitivity.py --md results/price_interp/sensitivity.md --json results/price_interp/sensitivity.json \
        --tex paper_audit/numbers_interp.tex
CPU, seconds. Reads results/ through scripts/price_cells.py (the cells every table uses).
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_value import lev as lev_recorded   # noqa: E402
from price_cells import load, ORDER            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def lev_rule(curve, target, ns, rule):
    if curve[0] >= target:
        return 0.0
    for i in range(1, len(ns)):
        if curve[i] >= target:
            a, b, va, vb = ns[i - 1], ns[i], curve[i - 1], curve[i]
            f = (target - va) / (vb - va) if vb > va else 1.0
            if rule == 'linear':                       # linear in n on every interval
                return a + f * (b - a)
            if rule == 'log1p':                        # linear in log(1 + n) on every interval
                return math.expm1(math.log1p(a) + f * (math.log1p(b) - math.log1p(a)))
            if rule == 'upper':                        # no interpolation: the upper bracket (what was measured)
                return float(b)
            raise ValueError(rule)
    return math.inf


def med(v):
    v = sorted(v)
    return (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2 if v else math.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    ap.add_argument('--tex', default=None)
    a = ap.parse_args()
    P = load(ROOT)
    rules = ['recorded', 'linear', 'log1p', 'upper']
    rows, prices = [], {r: [] for r in rules}
    for ds in ORDER:
        if ds not in P:
            continue
        ns = P[ds]['ns']
        for c in P[ds]['cells']:
            if c['kind'] != 'step' or c['step_A'] <= 0 or '_curve' not in c:
                continue
            cur, tgt = c['_curve'], c['_target']
            rec = lev_recorded(cur, tgt, ns)
            stored = c['lev'] if isinstance(c['lev'], (int, float)) else math.inf
            if not (math.isinf(rec) and math.isinf(stored)) and abs(rec - stored) > 0.02:
                sys.exit(f'GATE: {ds} {c["older"]}->{c["newer"]} recomputed {rec} != stored {stored}')
            v = {'recorded': rec, **{r: lev_rule(cur, tgt, ns, r) for r in rules[1:]}}
            for r in rules:
                prices[r].append(v[r])
            rows.append(dict(ds=ds, step=f'{c["older"]} -> {c["newer"]}', **v))
    summ = {}
    for r in rules:
        reach = [x for x in prices[r] if x <= 200]
        summ[r] = dict(n=len(prices[r]), reach=len(reach), median_reach=med(reach),
                       below5=sum(1 for x in reach if x < 5), below1=sum(1 for x in reach if x < 1))
    first = [x for x in rows if 0 < x['recorded'] < 5]
    maxd = {r: max((abs(x[r] - x['recorded']) for x in rows if x['recorded'] <= 200), default=0) for r in rules[1:]}
    out = dict(rows=rows, summary=summ, first_interval=len(first), max_abs_change=maxd)
    L = ['# Price interpolation sensitivity (review v5, point 2)', '',
         'Gate: every recorded price recomputed from its stored curve with `label_value.lev` (exact).', '',
         '| rule | positive steps | <= 200 | median of reachable | in [0, 5) | below 1 |', '|---|---|---|---|---|---|']
    name = {'recorded': 'recorded: linear on [0, 5], log-linear after', 'linear': 'linear in n everywhere',
            'log1p': 'linear in log(1 + n) everywhere', 'upper': 'no interpolation (upper bracket)'}
    for r in rules:
        s = summ[r]
        L.append(f'| {name[r]} | {s["n"]} | {s["reach"]} | {s["median_reach"]:.1f} | {s["below5"]} | {s["below1"]} |')
    L += ['', f'Prices in the first interval [0, 5): {len(first)}. Largest change of a reachable price: ' +
          ', '.join(f'{name[r]} {maxd[r]:.1f}' for r in rules[1:]) + ' tiles.', '',
          '| dataset | step | recorded | linear | log(1+n) | upper bracket |', '|---|---|---|---|---|---|']
    f = lambda x: '>200' if math.isinf(x) else f'{x:.1f}'   # noqa: E731
    for x in rows:
        L.append(f'| {x["ds"]} | {x["step"]} | {f(x["recorded"])} | {f(x["linear"])} | {f(x["log1p"])} | {f(x["upper"])} |')
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1, default=lambda o: None if o == math.inf else o))
    if a.tex:
        T = ['% GENERATED by scripts/lev_interp_sensitivity.py -- do not edit. Source: results/price_interp/sensitivity.json']
        t = lambda k, v: T.append(f'\\newcommand{{\\ip{k}}}{{{v}}}')   # noqa: E731
        t('First', str(len(first)))
        for r, k in (('recorded', 'Rec'), ('linear', 'Lin'), ('log1p', 'Log'), ('upper', 'Up')):
            t(f'Med{k}', f'{summ[r]["median_reach"]:.1f}')
            t(f'Reach{k}', str(summ[r]['reach']))
        t('MaxLin', f'{maxd["linear"]:.1f}')
        t('MaxLog', f'{maxd["log1p"]:.1f}')
        Path(a.tex).write_text('\n'.join(T) + '\n')


if __name__ == '__main__':
    main()
