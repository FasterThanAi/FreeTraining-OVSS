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
    if not cache.is_dir() and alt_root:     # alt_root may list several roots, ':'-separated, searched in order
        for root in str(alt_root).split(':'):
            alt = Path(root).expanduser() / (f'{dataset}_{rec["name"]}' + ('_train' if which == 'cal_cache' else '')) / 'cache'
            if alt.is_dir():
                cache, recached = alt, True
                break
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
        import hashlib
        cs = cache_stride(str(cache))
        if rec['grid_stride'] % cs:
            raise SystemExit(f'⛔ {rec["name"]}: grid {rec["grid_stride"]} not a multiple of stride {cs}')
        k = rec['grid_stride'] // cs
        for i, s in enumerate(stems):
            z = np.load(files[s])
            if 'logits' not in z.files and {'conf', 'pred'} <= set(z.files):
                # a (conf, pred) cache: the same histogram hist_at builds from logits (raw top score, its bin)
                g = z['gt'][::k, ::k].astype(np.int32)
                pr = z['pred'][::k, ::k].astype(np.int64)
                cf = z['conf'][::k, ::k].astype(np.float32)
                mk = g > 0
                b = np.clip((cf[mk] * 200).astype(np.int32), 0, 199)
                h = np.bincount((g[mk] - 1) * nc * 200 + pr[mk] * 200 + b, minlength=nc * nc * 200).reshape(nc, nc, 200)
                d = hashlib.sha1(g.tobytes()).hexdigest()[:12]
            else:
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


def suffix_sums(Hb, nbins=200):
    """S[..., k] = number of pixels in bins >= k (k = 0..nbins), for a batch of histograms (B, nc, nc, nbins)."""
    S = np.zeros(Hb.shape[:-1] + (nbins + 1,), np.float64)
    S[..., :nbins] = np.cumsum(Hb[..., ::-1], axis=-1)[..., ::-1]
    return S


def land_batch(S, taus, bg, real, nbins=200):
    """land() for every histogram of a batch at once (same rule as tau_oracle.confusion_at). S from suffix_sums."""
    B, nc = S.shape[0], S.shape[1]
    edges = np.clip(np.rint(np.asarray(taus, float) * nbins).astype(int), 0, nbins)
    total = S[..., 0]                                           # (B, gt, pred)
    kept = S[:, :, np.arange(nc), edges]                        # (B, gt, pred): conf >= tau_pred
    if bg < nc:
        kept[:, :, bg] = total[:, :, bg]                        # predicted catch-all stays there
    C = np.zeros((B, nc, max(nc, bg + 1)))
    C[:, :, :nc] = kept
    C[:, :, bg] += (total - kept).sum(2)
    tp = C[:, np.arange(nc), np.arange(nc)]
    den = C.sum(2) + C.sum(1)[:, :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(den > 0, 100.0 * tp / den, np.nan)
    return np.nanmean(iou[:, real], axis=1)


def scene_weights(ev, seed, B, scene_re=None, scene_block=0, scene_map=None):
    """(B, len(ev)) bootstrap weights: evaluation SCENES resampled with replacement; row 0 is the identity.
    scene_map: {stem: scene} (prereg/predict_calibration_draws.md, LoveDA's reassembled 4x4 blocks)."""
    import re
    if scene_map is not None:
        miss = [s for s in ev if s not in scene_map]
        if miss:
            raise SystemExit(f'⛔ --scene-map has no scene for {len(miss)} tiles, e.g. {miss[0]!r}')
        keys = [scene_map[s] for s in ev]
    elif scene_block:
        keys = [str(int(re.sub(r'\D', '', s)) // scene_block) for s in ev]
    elif scene_re:
        rx = re.compile(scene_re)
        keys = []
        for s in ev:
            m = rx.search(s)
            if m is None:
                raise SystemExit(f'⛔ scene rule {scene_re!r} matched nothing on {s!r}')
            keys.append(m.group(1) if m.groups() else m.group(0))
    else:
        keys = list(ev)                                         # every tile is its own scene (DLRSD: one image)
    uniq = sorted(set(keys))
    g = np.array([uniq.index(k) for k in keys])
    rs = np.random.default_rng([seed, 1234])
    W = np.ones((B, len(ev)))
    for b in range(1, B):
        c = np.bincount(rs.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        W[b] = c[g]
    return W, len(uniq)


def boot_S(H_ev, W, chunk=20000):
    """Suffix sums of the W-weighted sums of per-tile histograms H_ev (n, nc, nc, nbins)."""
    n = H_ev.shape[0]
    F = H_ev.reshape(n, -1)
    Hb = np.empty((W.shape[0], F.shape[1]))
    for j in range(0, F.shape[1], chunk):
        Hb[:, j:j + chunk] = W @ F[:, j:j + chunk].astype(np.float64)
    return suffix_sums(Hb.reshape((W.shape[0],) + H_ev.shape[1:]))


def draw_index(D, B, seed=77):
    """(B, D) calibration-draw resampling for the nested bootstrap; row 0 is the identity. One matrix for every
    method of a dataset, so old and new are resampled together (prereg/predict_calibration_draws.md)."""
    rs = np.random.default_rng([seed, D])
    J = rs.integers(0, D, (B, D))
    J[0] = np.arange(D)
    return J


def curve_of(rec, d, draws, reps, ns, rounds=3, boot=None):
    """Mean land mIoU of rec's method at each n, per draw, and the gate values (n=0, n=200).
    boot: {seed: W} bootstrap weights over each draw's evaluation tiles (scene_weights); adds 'boot' (B, len(ns))
    per draw, computed with the SAME fitted thresholds, and checks that the identity row reproduces 'vals'."""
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
        S = boot_S(d['H'][ev], boot[dr['seed']]) if boot is not None else None
        bvals = []
        vals = []
        for n in ns:
            if n == 0:
                vals.append(land(Hev, tau_pub, bg, real))
                if S is not None:
                    bvals.append(land_batch(S, tau_pub, bg, real))
                continue
            k = 1 if n >= len(cal) else reps
            acc, bacc = [], []
            for r in range(k):
                rs = np.random.default_rng([dr['seed'], n, r])          # same subsets for every method
                sel = np.arange(len(cal)) if n >= len(cal) else rs.choice(len(cal), n, replace=False)
                t = fit_tau(Hcal_t[sel].sum(0), bg, 200, rounds=rounds, objective=rec['objective'])
                acc.append(land(Hev, t, bg, real))
                if S is not None:
                    bacc.append(land_batch(S, t, bg, real))
            vals.append(float(np.mean(acc)))
            if S is not None:
                bvals.append(np.mean(bacc, 0))
        row = dict(seed=dr['seed'], vals=vals)
        if S is not None:
            bv = np.stack(bvals, 1)                             # (B, len(ns))
            r0 = float(np.max(np.abs(bv[0] - np.array(vals))))
            if r0 > 1e-6:
                raise SystemExit(f'⛔ R0: identity resample differs from the curve by {r0:.2e} ({rec["name"]})')
            row['boot'] = bv
        out.append(row)
    return out


# ----------------------------------------------------------------------------- run
def run(a):
    from fair_eval import digest, draw_split
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(a.fair_json))]
    recs = {r['name']: r for r in recs if r.get('dataset') == a.dataset}
    if not recs:
        raise SystemExit(f'no fair_eval records for {a.dataset}')
    names = set(recs)
    # --steps 'old:new,...' prices only these pairs (prereg/predict_rskt_price.md); default: the recorded STEPS
    step_list = [tuple(x.split(':')) for x in a.steps.split(',')] if getattr(a, 'steps', None) else None
    if step_list and any(len(x) != 2 for x in step_list):
        raise SystemExit(f'--steps must be old:new pairs, got {a.steps!r}')
    want = set()
    for o, n in (step_list if step_list else STEPS + [CONTROL, LINEAGE]):
        for m in (pick(o, names), pick(n, names)):
            if m:
                want.add(m)
    ns = a.ns
    t0 = time.time()
    loaded, absent, gates = {}, [], {}
    ref_draws = None
    boot, extra, tgate = None, {}, {}
    gmap = json.loads(Path(a.group_map).expanduser().read_text())['map'] if a.group_map else None
    smap = json.loads(Path(a.scene_map).expanduser().read_text())['map'] if a.scene_map else None
    if a.nested and not a.boot:
        raise SystemExit('--nested needs --boot')
    for m in sorted(want):
        rec = recs[m]
        if a.cal_split:   # prereg/predict_loveda_trainsplit.md: calibration from another split, evaluation on all tiles
            rec = dict(rec, cal_cache=a.cal_split.replace('{name}', m),
                       split=dict(rec['split'], separate_cal=True, group_re=None, group_block=0, stratify_re=None))
        sep = bool(rec['split'].get('separate_cal'))
        d = load_hists(rec, a.alt_root, a.dataset)
        dc = load_hists(rec, None if a.cal_split else a.alt_root, a.dataset, 'cal_cache') if (sep and d is not None) else None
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
        if gmap is not None:      # prereg/predict_calibration_draws.md arms S-block / S-comp: new spatial draws
            if sep:
                raise SystemExit('--group-map needs calibration and evaluation in one cache')
            sp.group_map, sp.group_re, sp.group_block, sp.stratify_re = gmap, None, 0, None
        rec_seeds = [srec['seed'] for srec in rec['seeds']]
        seeds = rec_seeds + [x for x in range(max(rec_seeds) + 1, 10 ** 6)][:max(0, a.draws - len(rec_seeds))]
        fresh = bool(a.cal_split) or gmap is not None
        draws = []
        if a.cal_split:   # gate T0: the evaluation cache reproduces the record's all-tile full mIoU at the published tau
            from tau_oracle import confusion_at, per_class_iou
            Hv = d['H'][:len(ev_files)].sum(0, dtype=np.int64)
            fv = float(np.nanmean(per_class_iou(confusion_at(Hv, np.full(d['nc'], rec['tau']), d['bg'], 200))))
            if abs(fv - rec['full_A_all_tiles']) > 0.02:
                raise SystemExit(f'⛔ T0: {m} evaluation cache gives {fv:.2f}, record {rec["full_A_all_tiles"]:.2f}')
            tgate[m] = round(fv - rec['full_A_all_tiles'], 4)
        for sd in seeds:
            cal, ev, _ = draw_split(cal_files, ev_files, not sep, sp, sd)
            if fresh or sd not in rec_seeds:
                draws.append(dict(seed=sd, cal=cal, ev=ev, recorded=False))
                continue
            srec = rec['seeds'][rec_seeds.index(sd)]
            ok = digest(cal) == srec['cal_digest'] and digest(ev) == srec['ev_digest']
            if not ok:
                raise SystemExit(f'⛔ V0: {m} seed {sd} does not reproduce the recorded draw')
            draws.append(dict(seed=sd, cal=cal, ev=ev, recorded=True))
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
        if a.boot and boot is None:
            boot, nsc = {}, []
            for dr in draws:
                boot[dr['seed']], ng = scene_weights(dr['ev'], dr['seed'], a.boot, a.scene_re, a.scene_block, smap)
                nsc.append(ng)
            J = draw_index(len(draws), a.boot)
            print(f'  bootstrap: {a.boot} resamples of {nsc} evaluation scenes per draw'
                  + (f'; nested over {len(draws)} calibration draws' if a.nested else ''), flush=True)
        cv = curve_of(rec, d, draws, a.reps, ns, boot=boot)
        if a.boot:   # prereg/predict_price_robustness.md items 4-5: does the published threshold fire; units
            idx = {s: i for i, s in enumerate(d['stems'])}
            nc_, bg_ = d['nc'], d['bg']
            He = d['H'][[idx[s] for s in draws[0]['ev']]].sum(0, dtype=np.int64)
            e = int(np.clip(np.rint(rec['tau'] * 200), 0, 200))
            moved = sum(He[:, p, :e].sum() for p in range(nc_) if p != bg_)
            cal0 = [idx[s] for s in draws[0]['cal']]
            extra[m] = dict(fire=float(moved / max(He.sum(), 1)),
                            px_per_cal_tile=float(d['H'][cal0].sum(dtype=np.int64) / len(cal0)
                                                  * int(rec['grid_stride']) ** 2),
                            boot=np.mean([c['boot'] for c in cv], 0))
            if a.nested:      # each resample: calibration draws with replacement, scenes resampled within each
                Bd = np.stack([c['boot'] for c in cv])                  # (D, B, len(ns))
                extra[m]['boot_nested'] = Bd[J, np.arange(a.boot)[:, None]].mean(1)
            for c in cv:
                del c['boot']
            print(f'  {m}: published tau fires on {100 * extra[m]["fire"]:.2f}% of evaluation pixels; '
                  f'{extra[m]["px_per_cal_tile"]:.0f} labelled px per calibration tile', flush=True)
        g0 = max(abs(c['vals'][0] - s['A_land']) for c, s in zip(cv, rec['seeds']))
        g2 = max(abs(c['vals'][ns.index(BUDGET)] - s['B_land']) for c, s in zip(cv, rec['seeds'])) \
            if BUDGET in ns else 0.0
        if fresh:   # new draws: V1 does not apply (T0 above gates the evaluation cache instead)
            g0 = g2 = 0.0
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
    kinds = (('step', step_list),) if step_list else (('step', STEPS), ('control', [CONTROL]), ('lineage', [LINEAGE]))
    for kind, lst in kinds:
        for o, n in lst:
            po, pn = pick(o, have), pick(n, have)
            if not (po and pn):
                continue
            L = loaded[po]
            v = lev(L['curve'], loaded[pn]['A'], ns)
            per = [lev(c['vals'], t['vals'][0], ns) for c, t in zip(L['per_draw'], loaded[pn]['per_draw'])]
            cell = dict(kind=kind, older=po, newer=pn, step_A=loaded[pn]['A'] - L['A'],
                        lever1_200=L['curve'][-1] - L['A'], lev=v, lev_per_draw=per)
            if a.boot:
                cell.update(robust_cell(L['curve'], loaded[pn]['curve'], loaded[pn]['A'],
                                        extra[po]['boot'], extra[pn]['boot'], ns))
            if a.boot and a.nested:
                rn = robust_cell(L['curve'], loaded[pn]['curve'], loaded[pn]['A'],
                                 extra[po]['boot_nested'], extra[pn]['boot_nested'], ns)
                cell.update({k + '_nested': rn[k] for k in ('lev_boot', 'lev_ci', 'gap_ci')})
            cells.append(cell)
    out = dict(dataset=a.dataset, ns=ns, reps=a.reps, methods=loaded, cells=cells, absent=absent, gates=gates)
    if a.cal_split:
        out.update(cal_split=a.cal_split, T0=tgate)
    out.update(draws=[dict(seed=x['seed'], recorded=x['recorded'], cal_digest=digest(x['cal']),
                           ev_digest=digest(x['ev']), n_cal=len(x['cal']), n_ev=len(x['ev'])) for x in ref_draws],
               group_map=a.group_map, scene_map=a.scene_map, nested=bool(a.nested))
    if a.boot:
        out.update(boot=a.boot, scene_re=a.scene_re, scene_block=a.scene_block,
                   fire={m: v['fire'] for m, v in extra.items()},
                   px_per_cal_tile={m: v['px_per_cal_tile'] for m, v in extra.items()})
    p = Path(a.json).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    for c in cells:
        print(f'LEV | {a.dataset} | {c["kind"]:7s} | {c["older"]} -> {c["newer"]} | step at A {c["step_A"]:+.2f} '
              f'| lever 1 @200 {c["lever1_200"]:+.2f} | LEV {fmt_lev(c["lev"])} '
              f'(draws {", ".join(fmt_lev(x) for x in c["lev_per_draw"])})')
    print(f'LABEL_VALUE {a.dataset}: {len(loaded)} methods, {len(cells)} cells, {len(absent)} absent | wrote {p}')


def bracket(curve, target, ns=NS):
    """The two grid points LEV is interpolated between: (0, 0) if already there, (200, inf) if never."""
    if curve[0] >= target:
        return (0, 0)
    for i in range(1, len(ns)):
        if curve[i] >= target:
            return (ns[i - 1], ns[i])
    return (ns[-1], math.inf)


def pct(x, q):
    x = np.asarray(x, float)
    return float(np.percentile(np.where(np.isinf(x), 1e9, x), q)) if len(x) else math.nan


def robust_cell(old_curve, new_curve, new_A, old_boot, new_boot, ns):
    """prereg/predict_price_robustness.md items 1-3 for one step: scene-bootstrap LEV, grid bracket, equal-budget gap.
    old_boot/new_boot: (B, len(ns)) draw-averaged bootstrap curves; row 0 is the identity resample."""
    lb = [lev(list(old_boot[b]), float(new_boot[b, 0]), ns) for b in range(old_boot.shape[0])]
    gap = np.asarray(new_curve) - np.asarray(old_curve)
    gb = new_boot - old_boot
    return dict(lev_boot=[(1e9 if math.isinf(v) else v) for v in lb],
                lev_ci=[pct(lb[1:], 2.5), pct(lb[1:], 97.5)],
                bracket=list(bracket(old_curve, new_A, ns)),
                gap=list(map(float, gap)),
                gap_ci=[[pct(gb[1:, j], 2.5), pct(gb[1:, j], 97.5)] for j in range(len(ns))])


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
    r.add_argument('--cal-split', default=None,
                   help="calibrate on another split: a cache path with '{name}' for the method, e.g. "
                        "'~/outputs/loveda_train_hist/{name}/cache'; evaluation = every tile of the recorded cache")
    r.add_argument('--boot', type=int, default=0, help='prereg/predict_price_robustness.md: scene-bootstrap resamples')
    r.add_argument('--scene-re', default=None)
    r.add_argument('--scene-block', type=int, default=0)
    r.add_argument('--scene-map', default=None, help='JSON {"map": {stem: scene}}: bootstrap scenes from a file')
    r.add_argument('--group-map', default=None,
                   help='JSON {"map": {stem: group}}: NEW group-disjoint calibration draws over these groups')
    r.add_argument('--draws', type=int, default=0,
                   help='number of calibration draws (recorded seeds first, then new seeds); default: recorded')
    r.add_argument('--steps', default=None,
                   help="price only these pairs, 'old:new,old:new' (default: the recorded method steps)")
    r.add_argument('--nested', action='store_true',
                   help='prereg/predict_calibration_draws.md: also resample the calibration draws in the bootstrap')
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
