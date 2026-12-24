"""Score prereg/predict_price_robustness.md (B1-B5) from results/price_robust/.

    python scripts/price_robust_score.py --dir results/price_robust --md results/price_robust/SCORECARD.md
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

GSD = {'loveda': 0.3, 'potsdam': 0.05, 'vaihingen': 0.09, 'dlrsd': 0.3}        # m per pixel; UAVid oblique: none
ORDER = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')
SAM3 = ('SegEarth-OV3', 'ProC-SAM3')


def num(x):
    return math.inf if x in ('inf', 'Infinity') or (isinstance(x, float) and x >= 1e8) else float(x)


def f(x):
    x = num(x)
    return '>200' if x > 200 else ('<1' if 0 < x < 1 else f'{x:.0f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--md', required=True)
    a = ap.parse_args()
    D = Path(a.dir)
    lv = {ds: json.loads((D / f'{ds}.json').read_text()) for ds in ORDER if (D / f'{ds}.json').is_file()}
    items = {p.stem: json.loads(p.read_text()) for p in sorted((D / 'items').glob('*.json'))}
    L = ['# Price robustness — scorecard (prereg/predict_price_robustness.md)', '',
         f'Datasets: {", ".join(lv)}; items: {", ".join(items)}. Intervals: 95% scene bootstrap of the evaluation '
         'tiles, given the three recorded calibration draws.', '']
    pos, B = [], None
    L += ['## Steps', '', '| dataset | older → newer | step | LEV | 95% | bracket | gap @200 [95%] | px / cal tile |',
          '|---|---|---|---|---|---|---|---|']
    for ds, r in lv.items():
        for c in r['cells']:
            if c['kind'] == 'lineage':
                continue
            lo, hi = c['lev_ci']
            g, (glo, ghi) = c['gap'][-1], c['gap_ci'][-1]
            px = r['px_per_cal_tile'][c['older']]
            L.append(f'| {ds} | {c["older"]} → {c["newer"]} ({c["kind"]}) | {c["step_A"]:+.2f} | **{f(c["lev"])}** | '
                     f'[{f(lo)}, {f(hi)}] | {c["bracket"][0]}–{f(c["bracket"][1])} | {g:+.2f} [{glo:+.2f}, {ghi:+.2f}] | '
                     f'{px / 1e6:.2f} M |')
            if c['kind'] == 'step' and c['step_A'] > 0:
                pos.append((ds, c))
                B = len(c['lev_boot']) if B is None else min(B, len(c['lev_boot']))
    # B1: pooled median over the positive steps, per bootstrap draw (datasets independent, so draws are paired by index)
    meds = [float(np.median([num(c['lev_boot'][b]) for _, c in pos])) for b in range(1, B)] if pos else []
    med_pt = float(np.median([num(c['lev']) for _, c in pos])) if pos else math.nan
    reach = [num(c['lev']) for _, c in pos if num(c['lev']) <= 200]
    b1v = float(np.percentile(np.minimum(meds, 1e9), 97.5)) if meds else math.nan
    b1 = b1v <= 50
    # B2: median upper bracket over steps priced <= 200
    ub = sorted(float(c['bracket'][1]) for _, c in pos if num(c['lev']) <= 200)
    b2v = float(np.median(ub)) if ub else math.nan
    b2 = b2v <= 25
    # B3: newer still ahead at n = 200 with the interval above 0
    ahead = [(ds, c) for ds, c in pos if c['gap'][-1] > 0 and c['gap_ci'][-1][0] > 0]
    b3 = len(ahead) >= len(pos) / 2
    # B4: free choices, 2.5th percentile price > 200
    b4c = {k: (v['robust']['price_ci'][0] > 200) for k, v in items.items() if v.get('robust')}
    b4 = bool(b4c) and all(b4c.values())
    # B5: published threshold fires on < 1% for every CLIP-family method on Vaihingen and Potsdam
    fire = {(ds, m): v for ds in ('vaihingen', 'potsdam') if ds in lv for m, v in lv[ds]['fire'].items() if m not in SAM3}
    b5 = bool(fire) and all(v < 0.01 for v in fire.values())
    L += ['', '## Free choices', '', '| item | dataset | gain | price | 95% | bracket | gain 95% |', '|---|---|---|---|---|---|---|']
    for k, v in items.items():
        rb = v.get('robust') or {}
        L.append(f'| {k} | {v["dataset"]} | {v["gain_free"]:+.2f} | **{f(v["price"])}** | '
                 f'[{f(rb.get("price_ci", [math.nan] * 2)[0])}, {f(rb.get("price_ci", [math.nan] * 2)[1])}] | '
                 f'{v["bracket"][0]}–{f(v["bracket"][1])} | [{rb.get("gain_ci", [math.nan] * 2)[0]:+.2f}, '
                 f'{rb.get("gain_ci", [math.nan] * 2)[1]:+.2f}] |')
    L += ['', '## Does the published threshold fire? (share of evaluation pixels it sends to the catch-all)', '',
          '| dataset | ' + ' | '.join(sorted({m for r in lv.values() for m in r['fire']})) + ' |',
          '|---|' + '---|' * len({m for r in lv.values() for m in r['fire']})]
    ms = sorted({m for r in lv.values() for m in r['fire']})
    for ds, r in lv.items():
        L.append(f'| {ds} | ' + ' | '.join(f'{100 * r["fire"][m]:.2f}%' if m in r['fire'] else '—' for m in ms) + ' |')
    L += ['', '## Units', '', '| dataset | labelled px per calibration tile | ground area per tile |', '|---|---|---|']
    for ds, r in lv.items():
        px = float(np.median(list(r['px_per_cal_tile'].values())))
        ar = f'{px * GSD[ds] ** 2 / 1e4:.3f} ha' if ds in GSD else '— (oblique)'
        L.append(f'| {ds} | {px / 1e6:.3f} M | {ar} |')
    pxs = [num(c['lev']) * lv[ds]['px_per_cal_tile'][c['older']] for ds, c in pos if num(c['lev']) <= 200]
    L += ['', f'Median price of the steps ≤ 200 in labelled pixels: **{np.median(pxs) / 1e6:.2f} M px** '
          f'(in tiles: {np.median(reach):.1f}).' if pxs else '']
    L += ['', '## Predictions', '', '| | prediction | measured | |', '|---|---|---|---|',
          f'| B1 ⭐ | 97.5th pct of the pooled median LEV (21 positive steps, inf counted as > 200) ≤ 50 | point '
          f'{med_pt:.1f}, 97.5th {f(b1v)} (median of the ≤ 200 steps: {np.median(reach):.1f}) | {"✅" if b1 else "⛔"} |',
          f'| B2 | median upper grid bracket of steps ≤ 200 is ≤ 25 | {b2v:.0f} | {"✅" if b2 else "⛔"} |',
          f'| B3 ⭐ | newer ahead at n = 200 (interval > 0) on ≥ half of positive steps | {len(ahead)} of {len(pos)} | '
          f'{"✅" if b3 else "⛔"} |',
          f'| B4 | every free choice: 2.5th pct price > 200 | ' + ', '.join(f'{k} {"✅" if v else "⛔"}' for k, v in b4c.items())
          + f' | {"✅" if b4 else "⛔"} |',
          f'| B5 | Vaihingen/Potsdam CLIP-family thresholds fire on < 1% | max {100 * max(fire.values()):.2f}% | '
          f'{"✅" if b5 else "⛔"} |' if fire else '| B5 | | not measured | — |']
    br = []
    if b1 and b3:
        br.append('B1 and B3 hold: headline unchanged; every price printed with its interval and the equal-budget gap')
    if not b1:
        br.append('B1 fails: state the median with its interval; drop "handful" from title and text')
    if not b3:
        br.append('B3 fails: most cheap steps do not survive equal calibration; reframe the price as the step size')
    for k, v in b4c.items():
        if not v:
            br.append(f'B4 fails for {k}: report it as "about 200 or more", not "> 200"')
    if b5:
        br.append('B5 holds: mark the Vaihingen/Potsdam CLIP prices (published threshold inert)')
    L += ['', '**Branches:** ' + '; '.join(br) + '.']
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L[-9:]))


if __name__ == '__main__':
    main()
