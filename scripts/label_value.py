"""
The label value of a published step (prereg/predict_label_value.md fixes every definition and bar).

LEV(old -> new) = the smallest number of labelled calibration tiles n such that `old`, with its
per-class threshold fitted on n tiles (lever 1, the fair-eval fit), reaches `new`'s land-cover mIoU
at `new`'s published setting, on the same evaluation tiles. 0 if `old` is already there; >200 if the
whole fair-eval budget does not get it there; otherwise log-linear between bracketing grid points.

    python scripts/label_value.py run --dataset potsdam --fair-json 'results/fair/potsdam_*.json' \\
        --alt-root ~/outputs/resolve_hist --json results/label_value/potsdam.json
    python scripts/label_value.py score --dir results/label_value --md results/label_value/SCORECARD.md

CPU only. Reads each method's recorded fair-eval cache (full or histogram-only) on its recorded grid,
reproduces the recorded draws (digests checked), and gates n = 0 / n = 200 against the recorded
A_land / B_land of every draw.
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NS = [0, 5, 10, 25, 50, 100, 200]
REPS = 20
BUDGET = 200
STEPS = [('MaskCLIP', 'SCLIP'), ('SCLIP', 'GEM'), ('GEM', 'ClearCLIP'), ('ClearCLIP', 'NACLIP'),
         ('NACLIP', 'SegEarth-OV'), ('SegEarth-OV', 'ConInfer'), ('SegEarth-OV3', 'ProC-SAM3')]
CONTROL = ('SegEarth-OV', 'SegEarth-OV3')
LINEAGE = ('MaskCLIP', 'SegEarth-OV')
DATASETS = ('loveda', 'potsdam', 'dlrsd')
DATASETS2 = ('vaihingen', 'uavid')          # prereg/predict_label_value_v2.md


def pick(m, have):
    return m + '-pub' if m + '-pub' in have else (m if m in have else None)


def lev(curve, target, ns=NS):
    """Smallest n with curve(n) >= target; log-linear between the bracketing grid points
    (linear between 0 and the first positive n). 0 if already there, inf if never."""
    if curve[0] >= target:
        return 0.0
    for i in range(1, len(ns)):
        if curve[i] >= target:
            a, b, va, vb = ns[i - 1], ns[i], curve[i - 1], curve[i]
            f = (target - va) / (vb - va) if vb > va else 1.0
            if a == 0:
                return a + f * (b - a)
            return float(math.exp(math.log(a) + f * (math.log(b) - math.log(a))))
    return math.inf


# ----------------------------------------------------------------------------- loading
def load_hists(rec, alt_root, dataset, which='cache'):
    """Per-tile (gt, pred, bin) histograms at w = 1 on the recorded grid, and per-tile gt digests.
    which='cal_cache' reads the separate calibration split (re-cache: <alt>/<dataset>_<method>_train/cache)."""
    import labels
    from fair_eval import cache_stride, load_tile, stems_of
    from resolve_test import tile_hist
    cache = Path(rec[which]).expanduser()
    recached = False
    if not cache.is_dir() and alt_root:
        alt = Path(alt_root).expanduser() / (f'{dataset}_{rec["name"]}' + ('_train' if which == 'cal_cache' else '')) / 'cache'
        if alt.is_dir():
            cache, recached = alt, True
    if not cache.is_dir():
        return None
    meta_p = cache / '_meta.json'
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    LB = labels.from_cache(str(cache))
    nc, bg = LB.n, LB.bg - 1
    if bg != rec['bg']:
        raise SystemExit(f'⛔ {rec["name"]}: catch-all {bg} in the cache, {rec["bg"]} in the record')
    files = stems_of(str(cache), rec['split'].get('exclude_re'))
    stems = sorted(files)
    H = np.zeros((len(stems), nc, nc, 200), np.int32)
    gh = []
    if meta.get('hist_only'):
        if int(meta.get('stride', 1)) != int(rec['grid_stride']):
            raise SystemExit(f'⛔ {rec["name"]}: hist cache stride {meta.get("stride")} != grid {rec["grid_stride"]}')
        for i, s in enumerate(stems):
            z = np.load(files[s])
            H[i] = z['hist']
            gh.append(str(z['gt_digest']))
    else:
        cs = cache_stride(str(cache))
        if rec['grid_stride'] % cs:
            raise SystemExit(f'⛔ {rec["name"]}: grid {rec["grid_stride"]} not a multiple of stride {cs}')
        k = rec['grid_stride'] // cs
        for i, s in enumerate(stems):
            L, gt = load_tile(files[s], k)
            h, d = tile_hist(L, gt)
            H[i] = h
            gh.append(d)
            if (i + 1) % 500 == 0:
                print(f'    {rec["name"]}: {i + 1}/{len(stems)}', flush=True)
    return dict(stems=stems, H=H, gt=gh, nc=nc, bg=bg, recached=recached, cache=str(cache))


def land(H, taus, bg, real):
    from tau_oracle import confusion_at, per_class_iou
    return float(np.nanmean(per_class_iou(confusion_at(H.astype(np.int64), taus, bg, 200))[real]))


def curve_of(rec, d, draws, reps, ns, rounds=3):
    """Mean land mIoU of rec's method at each n, per draw, and the gate values (n=0, n=200)."""
    from tau_cv import fit as fit_tau
    nc, bg = d['nc'], d['bg']
    real = [c for c in range(nc) if c != bg]
    idx = {s: i for i, s in enumerate(d['stems'])}
    tau_pub = np.full(nc, rec['tau'])
    out = []
    for dr in draws:
        ev = [idx[s] for s in dr['ev']]
        cal = np.array([idx[s] for s in dr['cal']])
        Hev = d['H'][ev].sum(0, dtype=np.int64)
        Hcal_t = d['H'][cal].astype(np.int64)
        vals = []
        for n in ns:
            if n == 0:
                vals.append(land(Hev, tau_pub, bg, real))
                continue
            k = 1 if n >= len(cal) else reps
            acc = []
            for r in range(k):
                rs = np.random.default_rng([dr['seed'], n, r])          # same subsets for every method
                sel = np.arange(len(cal)) if n >= len(cal) else rs.choice(len(cal), n, replace=False)
                t = fit_tau(Hcal_t[sel].sum(0), bg, 200, rounds=rounds, objective=rec['objective'])
                acc.append(land(Hev, t, bg, real))
            vals.append(float(np.mean(acc)))
        out.append(dict(seed=dr['seed'], vals=vals))
    return out


# ----------------------------------------------------------------------------- run
def run(a):
    from fair_eval import digest, draw_split
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(a.fair_json))]
    recs = {r['name']: r for r in recs if r.get('dataset') == a.dataset}
    if not recs:
        raise SystemExit(f'no fair_eval records for {a.dataset}')
    names = set(recs)
    want = set()
    for o, n in STEPS + [CONTROL, LINEAGE]:
        for m in (pick(o, names), pick(n, names)):
            if m:
                want.add(m)
    ns = a.ns
    t0 = time.time()
    loaded, absent, gates = {}, [], {}
    ref_draws = None
    for m in sorted(want):
        rec = recs[m]
        sep = bool(rec['split'].get('separate_cal'))
        d = load_hists(rec, a.alt_root, a.dataset)
        dc = load_hists(rec, a.alt_root, a.dataset, 'cal_cache') if (sep and d is not None) else None
        if d is None or (sep and dc is None):
            absent.append(m + ('' if d is None else ' (calibration split)'))
            print(f'  absent: {m}' + ('' if d is None else ' (calibration split)'))
            continue
        ev_files = {s: None for s in d['stems']}
        cal_files = {s: None for s in dc['stems']} if sep else ev_files
        if sep:
            if set(ev_files) & set(cal_files):
                raise SystemExit(f'⛔ {m}: tile names occur in both the evaluation and calibration caches')
            d = dict(d, stems=d['stems'] + dc['stems'], H=np.concatenate([d['H'], dc['H']]), gt=d['gt'] + dc['gt'],
                     recached=d['recached'] or dc['recached'])
        sp = SimpleNamespace(calib=rec['calib'], **{k: rec['split'].get(k) for k in
                                                   ('stratify_re', 'group_re', 'group_block')})
        sp.group_block = sp.group_block or 0
        draws = []
        for srec in rec['seeds']:
            cal, ev, _ = draw_split(cal_files, ev_files, not sep, sp, srec['seed'])
            ok = digest(cal) == srec['cal_digest'] and digest(ev) == srec['ev_digest']
            if not ok:
                raise SystemExit(f'⛔ V0: {m} seed {srec["seed"]} does not reproduce the recorded draw')
            draws.append(dict(seed=srec['seed'], cal=cal, ev=ev))
        if ref_draws is None:
            ref_draws, ref_gt, ref_name = draws, dict(zip(d['stems'], d['gt'])), m
        else:
            if [x['ev'] for x in draws] != [x['ev'] for x in ref_draws]:
                raise SystemExit(f'⛔ V2: {m} evaluation tiles differ from {ref_name}')
            g = dict(zip(d['stems'], d['gt']))
            if [x['cal'] for x in draws] != [x['cal'] for x in ref_draws]:
                raise SystemExit(f'⛔ V2: {m} calibration tiles differ from {ref_name}')
            bad = sum(g.get(s) != ref_gt.get(s) for x in draws for s in x['ev'] + x['cal'])
            if bad:
                raise SystemExit(f'⛔ V2: {m} ground truth differs from {ref_name} on {bad} tiles')
        cv = curve_of(rec, d, draws, a.reps, ns)
        g0 = max(abs(c['vals'][0] - s['A_land']) for c, s in zip(cv, rec['seeds']))
        g2 = max(abs(c['vals'][ns.index(BUDGET)] - s['B_land']) for c, s in zip(cv, rec['seeds'])) \
            if BUDGET in ns else 0.0
        ok = g0 <= 0.05 and g2 <= 0.05
        gates[m] = dict(A=round(g0, 3), B=round(g2, 3), ok=ok, recached=d['recached'])
        print(f'  {m}: V1 max|n=0 - A_land| {g0:.3f}, max|n={BUDGET} - B_land| {g2:.3f} '
              f'{"ok" if ok else "FAIL"}  ({time.time() - t0:.0f}s)', flush=True)
        if not ok:
            raise SystemExit(f'⛔ V1 failed for {m}: this path does not reproduce fair_eval')
        loaded[m] = dict(per_draw=cv, curve=list(np.mean([c['vals'] for c in cv], 0)),
                         A=float(np.mean([c['vals'][0] for c in cv])))
        del d
    have = set(loaded)
    cells = []
    for kind, lst in (('step', STEPS), ('control', [CONTROL]), ('lineage', [LINEAGE])):
        for o, n in lst:
            po, pn = pick(o, have), pick(n, have)
            if not (po and pn):
                continue
            L = loaded[po]
            v = lev(L['curve'], loaded[pn]['A'], ns)
            per = [lev(c['vals'], t['vals'][0], ns) for c, t in zip(L['per_draw'], loaded[pn]['per_draw'])]
            cells.append(dict(kind=kind, older=po, newer=pn, step_A=loaded[pn]['A'] - L['A'],
                              lever1_200=L['curve'][-1] - L['A'], lev=v, lev_per_draw=per))
    out = dict(dataset=a.dataset, ns=ns, reps=a.reps, methods=loaded, cells=cells, absent=absent, gates=gates)
    p = Path(a.json).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    for c in cells:
        print(f'LEV | {a.dataset} | {c["kind"]:7s} | {c["older"]} -> {c["newer"]} | step at A {c["step_A"]:+.2f} '
              f'| lever 1 @200 {c["lever1_200"]:+.2f} | LEV {fmt_lev(c["lev"])} '
              f'(draws {", ".join(fmt_lev(x) for x in c["lev_per_draw"])})')
    print(f'LABEL_VALUE {a.dataset}: {len(loaded)} methods, {len(cells)} cells, {len(absent)} absent | wrote {p}')


def fmt_lev(x):
    x = math.inf if x == 'inf' else x
    return '>200' if x == math.inf else ('0' if x == 0 else ('<1' if x < 1 else f'{x:.0f}'))


def num(x):
    return math.inf if x == 'inf' else float(x)


# ----------------------------------------------------------------------------- score
def score(a):
    allres = {}
    for ds in DATASETS + DATASETS2:
        p = Path(a.dir) / f'{ds}.json'
        if p.is_file():
            allres[ds] = json.loads(p.read_text())
    res = {ds: r for ds, r in allres.items() if ds in DATASETS}
    if not allres:
        raise SystemExit('no results')
    L = ['# The label value of a published step — scorecard (prereg/predict_label_value.md)', '',
         'LEV = labelled calibration tiles (lever 1) the older method needs to reach the newer one\'s published '
         'land-cover mIoU on the same evaluation tiles. Mean curve over 3 fair-eval draws × 20 subsamples.', '']
    for ds, r in allres.items():
        L += [f'## {ds}', '', '| kind | older → newer | step at A | lever 1 @200 (older) | LEV | per draw |',
              '|---|---|---|---|---|---|']
        for c in r['cells']:
            L.append(f'| {c["kind"]} | {c["older"]} → {c["newer"]} | {c["step_A"]:+.2f} | {c["lever1_200"]:+.2f} | '
                     f'**{fmt_lev(c["lev"])}** | {", ".join(fmt_lev(x) for x in c["lev_per_draw"])} |')
        if r['absent']:
            L.append(f'\nabsent: {", ".join(r["absent"])}')
        L.append('')
    steps = [c for r in res.values() for c in r['cells'] if c['kind'] == 'step' and c['step_A'] > 0]
    reach = [num(c['lev']) for c in steps if num(c['lev']) <= BUDGET]
    full = len(res) == len(DATASETS)
    def mark(ok, partial=False):
        return '⏳ partial' if partial else ('✅' if ok else '⛔')
    l1 = len(steps) > 0 and len(reach) >= len(steps) / 2
    med = float(np.median(reach)) if reach else math.inf
    ctrl = [c for r in res.values() for c in r['cells'] if c['kind'] == 'control']
    lin = [c for r in res.values() for c in r['cells'] if c['kind'] == 'lineage']
    l3 = len(ctrl) == len(DATASETS) and all(num(c['lev']) > BUDGET for c in ctrl)
    l4 = len(lin) == len(DATASETS) and all(num(c['lev']) > BUDGET for c in lin)
    L += ['## Predictions', '', '| | prediction | measured | |', '|---|---|---|---|',
          f'| L1 ⭐ | ≥ half of positive steps have LEV ≤ 200 | {len(reach)} of {len(steps)} | {mark(l1, not full)} |',
          f'| L2 | median LEV of those ≤ 50 | {fmt_lev(med)} | {mark(med <= 50, not full)} |',
          f'| L3 | backbone gap LEV > 200 on all 3 | {sum(num(c["lev"]) > BUDGET for c in ctrl)} of {len(ctrl)} | '
          f'{mark(l3, len(ctrl) < len(DATASETS))} |',
          f'| L4 | lineage MaskCLIP → SegEarth-OV LEV > 200 on all 3 | {sum(num(c["lev"]) > BUDGET for c in lin)} of '
          f'{len(lin)} | {mark(l4, len(lin) < len(DATASETS))} |', '']
    if full:
        if not l3:
            br = 'L3 fails → the measure does not separate a backbone change from a method step; LEV is not a headline.'
        elif l1 and med <= 50:
            br = 'L1, L2, L3 hold → half of the published steps are worth fewer labelled tiles than the fair-eval budget.'
        elif l1:
            br = 'L1 and L3 hold, L2 fails → half the steps are worth ≤ 200 tiles, but not few.'
        else:
            br = 'L1 fails, L3 holds → most published steps are worth more than 200 calibration tiles.'
        L += [f'**Branch:** {br}', '']
    r2 = {ds: r for ds, r in allres.items() if ds in DATASETS2}
    if r2:
        full2 = len(r2) == len(DATASETS2)
        st2 = [c for r in r2.values() for c in r['cells'] if c['kind'] == 'step' and c['step_A'] > 0]
        re2 = [num(c['lev']) for c in st2 if num(c['lev']) <= BUDGET]
        med2 = float(np.median(re2)) if re2 else math.inf
        ct2 = [c for r in r2.values() for c in r['cells'] if c['kind'] == 'control']
        stA = steps + st2
        reA = reach + re2
        medA = float(np.median(reA)) if reA else math.inf
        l5 = bool(st2) and len(re2) >= len(st2) / 2
        l7 = len(ct2) == len(DATASETS2) and all(num(c['lev']) > BUDGET for c in ct2)
        l8 = len(reA) >= len(stA) / 2 and medA <= 50
        L += ['## v2 predictions — Vaihingen and UAVid (prereg/predict_label_value_v2.md)', '',
              '| | prediction | measured | |', '|---|---|---|---|',
              f'| L5 | ≥ half of positive V+U steps have LEV ≤ 200 | {len(re2)} of {len(st2)} | {mark(l5, not full2)} |',
              f'| L6 ⭐ | median LEV of those ≤ 50 | {fmt_lev(med2)} | {mark(med2 <= 50, not full2)} |',
              f'| L7 | backbone gap > 200 on both | {sum(num(c["lev"]) > BUDGET for c in ct2)} of {len(ct2)} | '
              f'{mark(l7, len(ct2) < len(DATASETS2))} |',
              f'| L8 ⭐ | pooled over 5 datasets: ≥ half ≤ 200 AND median ≤ 50 | {len(reA)} of {len(stA)}, median '
              f'{fmt_lev(medA)} | {mark(l8, not (full and full2))} |', '']
    md = '\n'.join(L)
    Path(a.md).write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--dataset', required=True)
    r.add_argument('--fair-json', required=True)
    r.add_argument('--alt-root', default=None)
    r.add_argument('--reps', type=int, default=REPS)
    r.add_argument('--ns', type=int, nargs='+', default=NS)
    r.add_argument('--json', required=True)
    s = sub.add_parser('score')
    s.add_argument('--dir', required=True)
    s.add_argument('--md', required=True)
    a = ap.parse_args()
    if a.cmd == 'run':
        if a.ns[0] != 0 or BUDGET not in a.ns:
            raise SystemExit('--ns must start at 0 and contain 200')
        run(a)
    else:
        score(a)


if __name__ == '__main__':
    main()
