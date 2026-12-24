"""Score prereg/predict_resolvability.md from results/resolve/<dataset>.json (primary runs only).
Bars are copied verbatim from the pre-registration; the verdict table is generated from this list.

    python scripts/resolve_score.py results/resolve/{loveda,potsdam,vaihingen,uavid,dlrsd}.json \
        --md results/resolve/SCORECARD.md
"""
import argparse
import json
from pathlib import Path

GROUPED = ['loveda', 'potsdam', 'vaihingen', 'uavid']
REF = 'SegEarth-OV3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jsons', nargs='+')
    ap.add_argument('--md', required=True)
    ap.add_argument('--phase', type=int, default=1, help='2 adds P8 (prereg/predict_resolvability_phase2.md)')
    a = ap.parse_args()
    R = {}
    for p in a.jsons:
        if Path(p).is_file():
            d = json.loads(Path(p).read_text())
            R[d['dataset']] = d
    deff = {}
    for ds in GROUPED:
        if ds in R and REF in R[ds]['result']['per_method']:
            deff[ds] = R[ds]['result']['per_method'][REF]['l']['deff']
    cells = [dict(ds=ds, **c) for ds, d in R.items() for c in d['cells']]
    steps = [c for c in cells if c['kind'] == 'step']
    cross = [c for c in cells if c['kind'] == 'cross']
    preds = []
    n2 = sum(v >= 2.0 for v in deff.values())
    preds.append(('P1', f'DEFF of {REF} land-cover mIoU ≥ 2 on ≥ 2 of the 4 grouped datasets',
                  f'{n2} of {len(deff)} ({", ".join(f"{k} {v:.2f}" for k, v in deff.items())})', n2 >= 2, len(deff) >= 2))
    unres = [c for c in steps if not c['resolved_scene']]
    ok2 = len(steps) >= 3 and len(unres) * 3 >= len(steps)
    preds.append(('P2', '≥ 1/3 of measured published STEPS unresolved at the scene unit (needs ≥ 3 steps)',
                  f'{len(unres)} of {len(steps)} unresolved', ok2, len(steps) >= 3))
    flip = [c for c in cells if c['resolved_tile'] and not c['resolved_scene']]
    preds.append(('P3', '≥ 1 step or cross cell resolved at the tile unit but not the scene unit',
                  f'{len(flip)}' + (f' ({"; ".join(c["ds"] + " " + c["older"] + "→" + c["newer"] for c in flip)})' if flip else ''),
                  len(flip) >= 1, bool(cells)))
    uv = [c for c in cells if c['ds'] == 'uavid']
    preds.append(('P4', 'every measured UAVid cell has scene-unit MDE > 2.0 mIoU',
                  (f'{sum(c["mde_scene"] > 2.0 for c in uv)} of {len(uv)}; min MDE {min(c["mde_scene"] for c in uv):.2f}'
                   if uv else 'no UAVid cell'), bool(uv) and all(c['mde_scene'] > 2.0 for c in uv), bool(uv)))
    preds.append(('P5', 'every measured CROSS (backbone-generation) gap resolved at the scene unit',
                  f'{sum(c["resolved_scene"] for c in cross)} of {len(cross)}',
                  bool(cross) and all(c['resolved_scene'] for c in cross), bool(cross)))
    big = [ds for ds, d in R.items() if len(d['result']['methods']) >= 5]
    unstable = [ds for ds in big if any(x['p_keep'] < 0.80 for x in R[ds]['result']['ranking']['adjacent'])]
    preds.append(('P6', 'every dataset with ≥ 5 methods has an adjacent rank pair kept in < 80% of scene-bootstrap draws',
                  f'{len(unstable)} of {len(big)}', bool(big) and len(unstable) == len(big), bool(big)))
    if a.phase == 2:
        # P2b: the headline on NEW evidence only -- the step cells phase 1 could not measure
        seen = {('loveda', 'SegEarth-OV3', 'ProC-SAM3'), ('potsdam', 'SegEarth-OV3', 'ProC-SAM3'),
                ('potsdam', 'SegEarth-OV', 'ConInfer')}
        new = [c for c in steps if (c['ds'], c['older'], c['newer']) not in seen]
        un = [c for c in new if not c['resolved_scene']]
        preds.append(('P2b', '≥ 1/3 of the step cells phase 1 did not measure are unresolved at the scene unit (needs ≥ 6)',
                      f'{len(un)} of {len(new)} unresolved', len(new) >= 6 and len(un) * 3 >= len(new), len(new) >= 6))
        # P8: steps inside the CLIP lineage change only the attention of one shared ViT-B/16, so
        # pairing should cancel most scene variance. Scored on the datasets with TRUE scene units.
        lineage = {('MaskCLIP', 'SCLIP'), ('SCLIP', 'GEM'), ('GEM', 'ClearCLIP'), ('ClearCLIP', 'NACLIP')}
        hits, have = [], []
        for ds in ('potsdam', 'vaihingen', 'uavid'):
            if ds not in R:
                continue
            v = sorted((c['se_scene'] / c['se_tile']) ** 2 for c in R[ds]['cells']
                       if c['kind'] == 'step' and (c['older'].removesuffix('-pub'), c['newer'].removesuffix('-pub')) in lineage
                       and c['se_tile'] > 0)
            if len(v) >= 3:
                med = v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
                have.append(f'{ds} {med:.2f}')
                hits.append(med <= 3.0)
        preds.append(('P8', 'median paired DEFF of CLIP-lineage attention steps ≤ 3 on ≥ 2 of Potsdam/Vaihingen/UAVid',
                      f'{sum(hits)} of {len(hits)} ({", ".join(have)})', sum(hits) >= 2, len(hits) >= 2))
    kill = (len(deff) >= 2 and all(v < 1.5 for v in deff.values())
            and bool(steps) and all(c['resolved_scene'] for c in steps))
    preds.append(('K', 'KILL: DEFF < 1.5 on every grouped dataset AND every measured step resolved',
                  'fired' if kill else 'not fired', not kill, True))

    f = lambda x, p=2: f'{x:.{p}f}'  # noqa: E731
    L = ['# Benchmark resolvability — scorecard', '',
         'Generated by `scripts/resolve_score.py` from `prereg/predict_resolvability.md`. Land cover, rung A.', '',
         '| dataset | methods on disk | absent | scenes | DEFF (SegEarth-OV3) | step cells | unresolved (scene) |',
         '|---|---|---|---|---|---|---|']
    for ds, d in sorted(R.items()):
        r = d['result']
        st = [c for c in d['cells'] if c['kind'] == 'step']
        dv = r['per_method'].get(REF, {}).get('l', {}).get('deff')
        L.append(f'| {ds} | {len(r["methods"])} | {len(d["absent"])} | {r["scenes"]} | '
                 f'{f(dv) if dv is not None else "—"} | {len(st)} | {sum(not c["resolved_scene"] for c in st)} |')
    L += ['', '| cell | Δ | CI tile | CI scene | MDE scene | scenes for 1 pt |', '|---|---|---|---|---|---|']
    for c in cells:
        L.append(f'| {c["ds"]} {c["kind"]} {c["older"]} → {c["newer"]} | {f(c["delta"])} | '
                 f'[{f(c["ci_tile"][0])}, {f(c["ci_tile"][1])}] | [{f(c["ci_scene"][0])}, {f(c["ci_scene"][1])}] | '
                 f'{f(c["mde_scene"])} | {f(c["scenes_for_1pt"], 0)} |')
    L += ['', '| | prediction | measured | |', '|---|---|---|---|']
    for k, txt, m, ok, scorable in preds:
        L.append(f'| **{k}** | {txt} | {m} | {("✅" if ok else "⛔") if scorable else "— unscorable"} |')
    L += ['', '## Branch (fixed in advance)', '']
    p1 = preds[0][3] and preds[0][4]
    p2 = preds[1][3] and preds[1][4]
    pk = {k: (ok, sc) for k, _, _, ok, sc in preds}
    if a.phase == 2 and not kill:
        # prereg/predict_resolvability_phase2.md §4: P2b is the headline; P2 is reported, not quoted
        ok2b, sc2b = pk['P2b']
        if not sc2b:
            L.append('⚠️ **P2b unscorable** (< 6 new step cells after G4). Report what exists; no headline.')
        elif ok2b:
            L.append('⭐ **P2b holds.** A third or more of the CLIP lineage\'s published steps are not resolved for '
                     'new scenes. Write direction B up: per-benchmark MDE, scenes needed, a reporting protocol.')
        elif p1:
            L.append('⚠️ **P2b fails, P1 holds.** The lineage\'s steps are mostly large enough to resolve despite '
                     'DEFF 3–8. Direction B narrows to a reporting recommendation (single-method intervals, '
                     'UAVid\'s width).')
        else:
            L.append('⚠️ Neither P2b nor P1: partial. Report per dataset.')
        ok8, sc8 = pk['P8']
        if sc8:
            L.append('')
            L.append(f'P8 {"✅" if ok8 else "⛔"}: pairing ' + ('does' if ok8 else 'does NOT') + ' cancel most scene '
                     'variance between methods that share one CLIP ViT-B/16 and differ only in attention.')
        L.append('')
        L.append('*P2 (phase-1 headline) is printed above but, per the phase-2 pre-registration, is not quoted as '
                 'the headline: three of its cells were already known.*')
    elif kill:
        L.append('⛔ **KILL fired.** Tiles behave as independent and every published step is resolved: the '
                 'benchmarks are adequate for the comparisons made on them. Direction B closes as a negative.')
    elif not preds[1][4]:
        L.append('⚠️ **Too few published steps on disk to score P2.** Most CLIP caches were deleted after the fair '
                 'evaluation. Report DEFF and the cells that exist; regenerating the CLIP family needs its own '
                 'pre-registration (instrument and disk plan) before the headline can be scored.')
    elif p1 and p2:
        L.append('⭐ **P1 and P2 hold.** Scene dependence inflates benchmark uncertainty and a third or more of published '
                 'steps are not resolved for new scenes. Proceed to the paper: MDE tables, scenes-needed, a reporting '
                 'protocol — each extension pre-registered.')
    elif p1:
        L.append('⚠️ **P1 holds, P2 does not.** Dependence is real but published steps are large enough to resolve; '
                 'the contribution narrows to a reporting recommendation.')
    elif p2:
        L.append('⚠️ **P2 holds, P1 does not.** Steps are unresolved even though tiles are nearly independent: the '
                 'steps are simply small. Report as such; the scene unit is not the story.')
    else:
        L.append('⚠️ Neither P1 nor P2, and no kill: partial. Report per dataset.')
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
