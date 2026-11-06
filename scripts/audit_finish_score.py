"""Score prereg/predict_audit_finish.md from results/logit_adjust/*.json and results/cost/*.json.
Writes results/logit_adjust/SCORECARD.md. The verdict table is generated from the prediction list.

    python scripts/audit_finish_score.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PRIMARY = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']


def load(d):
    return {f.stem: json.loads(f.read_text()) for f in sorted((ROOT / d).glob('*.json'))
            if not f.stem.startswith('_')}


def main():
    R = {k: v for k, v in load('results/logit_adjust').items() if 'mean' in v}
    lines = ['# Audit finish: scorecard (prereg/predict_audit_finish.md)', '']
    lines += ['## Part A: logit adjustment against the per-class scale (land-cover mIoU, mean of 3 draws)', '',
              '| cell | G1 | A | B | C | LA1 | LAt (t per draw) | LAp (t) | C − B | C − LAt | LAt − B | LA1 − B | '
              'C ahead of LAt | CPU fit B / C / LAt (s) |',
              '|' + '---|' * 14]
    prim = {}
    for name, r in sorted(R.items()):
        m = r['mean']
        s = r['seeds']
        ahead = sum(x['C_land'] > x['LAt_land'] for x in s)
        cpu = {k: np.mean([x['cpu_s'][k] for x in s]) for k in ('B', 'C', 'LAt')}
        lines.append(f"| {name} | {'✅' if r['gate_ok'] else '⛔'} | {m['A_land']:.2f} | {m['B_land']:.2f} | "
                     f"{m['C_land']:.2f} | {m['LA1_land']:.2f} | {m['LAt_land']:.2f} "
                     f"({', '.join(str(x['t']['LAt']) for x in s)}) | {m['LAp_land']:.2f} "
                     f"({', '.join(str(x['t']['LAp']) for x in s)}) | {m['C_land'] - m['B_land']:+.2f} | "
                     f"{m['C_land'] - m['LAt_land']:+.2f} | {m['LAt_land'] - m['B_land']:+.2f} | "
                     f"{m['LA1_land'] - m['B_land']:+.2f} | {ahead}/{len(s)} | "
                     f"{cpu['B']:.1f} / {cpu['C']:.0f} / {cpu['LAt']:.0f} |")
        if name.endswith('_SegEarth-OV3') and r['gate_ok']:
            prim[name.split('_')[0]] = (m, ahead, len(s))
    lines.append('')
    have = [d for d in PRIMARY if d in prim]
    lines.append(f'Primary cells with a passing gate: {len(have)} of 5 ({", ".join(have) or "none"}).')
    lines.append('')
    if len(have) == 5:
        la1 = [d for d in have if prim[d][0]['C_land'] - prim[d][0]['LAt_land'] >= 0.5 and prim[d][1] == prim[d][2]]
        la2 = [d for d in have if prim[d][0]['LAt_land'] - prim[d][0]['B_land'] < 0.5]
        ratio = {d: ((prim[d][0]['LAt_land'] - prim[d][0]['B_land']) / (prim[d][0]['C_land'] - prim[d][0]['B_land'])
                     if prim[d][0]['C_land'] - prim[d][0]['B_land'] > 0 else float('nan')) for d in have}
        top = max((d for d in have if np.isfinite(ratio[d])), key=lambda d: ratio[d], default=None)
        la4 = [d for d in have if prim[d][0]['LA1_land'] - prim[d][0]['B_land'] < 0]
        V = [('LA1', 'C − LAt ≥ +0.5, C ahead in every draw, on ≥ 3 of 5', f'{len(la1)} of 5: {", ".join(la1)}', len(la1) >= 3),
             ('LA2', 'LAt − B < +0.5 on ≥ 4 of 5', f'{len(la2)} of 5: {", ".join(la2)}', len(la2) >= 4),
             ('LA3', '(LAt − B)/(C − B) largest on LoveDA',
              'largest: ' + (f'{top} ' if top else '') + '(' + ', '.join(f'{d} {ratio[d]:.2f}' for d in have) + ')',
              top == 'loveda'),
             ('LA4', 'LA1 − B < 0 on ≥ 3 of 5', f'{len(la4)} of 5: {", ".join(la4)}', len(la4) >= 3)]
        lines += ['| | prediction | measured | |', '|---|---|---|---|']
        lines += [f'| {k} | {p} | {mm} | {"✅" if ok else "⛔"} |' for k, p, mm, ok in V]
        br = ('LA1 ✅: logit adjustment is a baseline row; the scale is mostly not prior correction; prices and verdicts unchanged.'
              if V[0][3] else
              'LA1 ⛔: the scale is largely prior correction; list the equal-calibration verdicts to re-check under a new pre-registration.')
        lines += ['', f'**Branch:** {br}' + ('' if V[1][3] else ' LA2 ⛔: logit adjustment is a cheaper partial substitute.')]
    else:
        lines.append('⏳ Not scored: the primary predictions need all five SegEarth-OV3 cells.')
    C = load('results/cost')
    if C:
        lines += ['', '## Part B: cost of the context window (SegEarth-OV3)', '',
                  '| dataset | tiles | s/tile a | s/tile c | c / a (paired median) | peak MB a | peak MB c | encoder passes a / c | prompt passes | GPU |',
                  '|' + '---|' * 10]
        for k, c in sorted(C.items()):
            lines.append(f"| {k} | {c['tiles_timed']} | {c['s_per_tile']['a']:.3f} | {c['s_per_tile']['c']:.3f} | "
                         f"{c['ratio_c_over_a']:.2f} ({c['ratio_paired_median']:.2f}) | {c['peak_mem_mb']['a']:.0f} | "
                         f"{c['peak_mem_mb']['c']:.0f} | 1 / 1 | {c['prompt_passes_per_tile']} | {c['gpu']} {c.get('nvidia_smi', '')} |")
    out = ROOT / 'results/logit_adjust/SCORECARD.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
