#!/usr/bin/env python
"""Revision GPU runs (prereg/predict_revision_gpu.md): label curve 5-200 with the full-pool network (G1), LoveDA
regions (G3), textual-inversion support draws (G2, scored here; trained by heo_audit.py --support-seed).

  python scripts/label_curve.py selftest                                         # CPU
  python scripts/label_curve.py levers --out O [--only ds ...]                  # CPU: tuned arm at 10 and 15 (G-lev)
  python scripts/label_curve.py students --unit curve|region --dataset ds --budgets 10,15 --img-cal DIR --out O \
      --student-weights W
  python scripts/label_curve.py score --unit curve|region --dataset ds --budgets 10,15 --img-ev DIR --img-cal DIR --out O
  python scripts/label_curve.py card --dir O --md results/label_curve/SCORECARD.md --json results/label_curve/label_curve.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_ceiling as pc    # noqa: E402
import prompt_stageb as sb     # noqa: E402
import prompt_stagec as sc     # noqa: E402

REPO = HERE.parent
PB = Path('~/outputs/promptb').expanduser()
PCD = Path('~/outputs/promptc').expanduser()
HEO = Path('~/fable_outputs/heo').expanduser()
ALT = '~/outputs/resolve_hist'
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
DRAWS = [0, 1, 2]
CURVE = [5, 10, 15, 25, 50, 100, 200]
EXT = [5, 25, 200, 10, 15, 50, 100]        # seed index order: Stage C's three budgets keep their seeds
REGION = [25, 200]
REG_BASE = 5000
XDRAWS = [3, 4, 5, 6, 7, 8, 9]              # prereg/predict_revision_gpu2.md part D: the audit's ten-draw rule
DRW_BASE = 6000
REP_TOL = 1.0
TI_SEEDS = [0, 1, 2]
LAYOUT = REPO / 'results' / 'context_check' / 'loveda_map.json'


def seed_of(d, n, part, base=0):
    return base + 100 * d + 10 * EXT.index(n) + {'a': 0, 'b': 1, 'f': 2}[part]


# ============================================================================ tile sets
def components(keep):
    """Connected regions of the reassembled LoveDA layout, counted on the tiles in `keep` (the validation cache)."""
    m = json.loads(LAYOUT.read_text())
    comp = {(k[:-4] if k.endswith('.png') else k): v['component'] for k, v in m.items()}
    comp = {k: c for k, c in comp.items() if k in keep}
    sizes = {}
    for c in comp.values():
        sizes[c] = sizes.get(c, 0) + 1
    order = sorted(sizes, key=lambda c: (-sizes[c], c))
    return comp, order, sizes


def region_sel(d):
    """G3: labelled pool from the (d+1)-th largest LoveDA region, evaluation from all placed tiles outside it."""
    S = dict(pc.selection('loveda', draw=0))
    comp, order, sizes = components(set(S['files_ev']))
    big = order[d]
    pool = sorted(t for t, c in comp.items() if c == big and t in S['files_ev'])
    others = sorted(t for t, c in comp.items() if c != big and t in S['files_ev'])
    cal = sorted(str(x) for x in np.random.default_rng([0, d, 4040]).choice(pool, 200, replace=False))
    ev = sorted(str(x) for x in np.random.default_rng([0, d, 4041]).choice(others, 300, replace=False))
    if set(ev) & set(pool):
        raise SystemExit('⛔ G-reg: an evaluation tile lies in the labelled region')
    S.update(cal=cal, ev300=ev, draw=d, region=int(big), region_size=int(sizes[big]))
    return S


def sel_extra(ds, d):
    """Draw d >= 3 of the audit's ten calibration draws (results/calib_draws), rebuilt with fair_eval's rule and
    checked against the recorded digests; evaluation tiles: pc.selection's rule (300 of the draw's evaluation tiles)."""
    from types import SimpleNamespace
    from fair_eval import digest, draw_split
    S = dict(pc.selection(ds, draw=0))
    rec = S['rec']
    cd = json.loads((REPO / 'results' / 'calib_draws' / ('%s.json' % ds)).read_text())['draws'][d]
    if cd['seed'] != d:
        raise SystemExit('⛔ G-draw: %s draw %d not recorded' % (ds, d))
    sp = SimpleNamespace(calib=rec['calib'], **{k: rec['split'].get(k) for k in ('stratify_re', 'group_re', 'group_block')})
    sp.group_block = sp.group_block or 0
    cal, ev, _ = draw_split({s: None for s in S['files_cal']}, {s: None for s in S['files_ev']}, not S['sep'], sp, d)
    if digest(cal) != cd['cal_digest'] or digest(ev) != cd['ev_digest']:
        raise SystemExit('⛔ G-draw: %s draw %d does not reproduce the recorded split' % (ds, d))
    perm = [str(x) for x in np.random.default_rng([pc.SEED, d]).permutation(sorted(ev))]
    S.update(cal=list(cal), ev=list(ev), ev300=sorted(perm[:pc.N_EV]), draw=d)
    return S


def sel(unit, ds, d):
    if unit == 'region':
        return region_sel(d)
    if unit == 'draws':
        return sel_extra(ds, d)
    return pc.selection(ds, draw=d)


def subset(unit, S, n):
    if unit == 'region':
        perm = [str(x) for x in np.random.default_rng([0, S['draw'], 4043]).permutation(sorted(S['cal']))]
        return sorted(perm[:n])
    return sb.cal_subset(S, n)


def tag_of(unit):
    return {'region': 'R', 'draws': 'D', 'curve': 'G'}[unit]


# ============================================================================ tuned arm (CPU)
def fit_levers(S, cal_lists, sub_seed, sub=None):
    """Stage B's lever fit (scale on a 40000-pixel subsample per tile, then thresholds) for each labelled list.
    sub: a given subsample (the recorded one, for the gate); else one is drawn with sub_seed."""
    from argmax_reorder import fit_scale, hist_at
    from fair_eval import load_tile, cache_stride
    nc, bg = S['nc'], S['bg']
    kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
    if sub is None:
        rng = np.random.default_rng(sub_seed)
        sub = {}
        for s in sorted(set().union(*cal_lists.values())):
            L, gt = load_tile(S['files_cal'][s], kc)
            m = gt > 0
            if not m.any():
                continue
            flat, g = L[:, m].T, gt[m]
            sel_ = rng.choice(len(g), sb.SUBSAMPLE, replace=len(g) < sb.SUBSAMPLE)
            sub[s] = (flat[sel_], g[sel_])
    grid = np.exp(np.linspace(np.log(sb.W_MIN), np.log(sb.W_MAX), sb.W_STEPS))
    out = {}
    for n, cn in cal_lists.items():
        Sx = np.concatenate([sub[s][0] for s in cn if s in sub])
        Gx = np.concatenate([sub[s][1] for s in cn if s in sub])
        w, _ = fit_scale(Sx, Gx, bg, nc, sb.NB, grid, 'real', sb.ROUNDS, sb.ROUNDS, verbose=False)
        tc = pc.fit(hist_at(Sx, Gx, w, nc, sb.NB), bg)
        out[n] = dict(w=list(map(float, w)), tau_c=list(map(float, tc)), cal=list(cn))
    return out


def cmd_levers(a):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    old = sb.BUDGETS
    sb.BUDGETS = CURVE
    try:
        for ds in (a.only if 'curve' in a.units else []):
            for d in DRAWS:
                f = out / ('lev_%s_d%d.npz' % (ds, d))
                if f.exists():
                    print('  %s draw %d: levers done before' % (ds, d))
                    continue
                arrs, meta = sb.published_draw(ds, d, pc.FAIR, ALT)       # raises unless n = 200 equals the record
                z = np.load(PB / ('pub_%s_d%d.npz' % (ds, d)))
                bad = [n for n in (5, 25, 50, 100, 200) if not np.array_equal(arrs['P_C_%d' % n], z['P_C_%d' % n])]
                if bad or not np.array_equal(arrs['P_A'], z['P_A']) or list(arrs['ev']) != [str(e) for e in z['ev']]:
                    raise SystemExit('⛔ G-lev: %s draw %d: tuned arm differs from Stage B at %s' % (ds, d, bad))
                np.savez_compressed(f, meta=json.dumps(meta), **{k: (np.array(v) if k == 'ev' else v)
                                                                 for k, v in arrs.items()})
                print('  %s draw %d: G-lev ✅ (tuned at 5/25/50/100/200 equal Stage B)' % (ds, d), flush=True)
        if 'region' in a.units:
            for d in DRAWS:
                f = out / ('levR_loveda_d%d.json' % d)
                if f.exists():
                    continue
                S = region_sel(d)
                par = fit_levers(S, {n: subset('region', S, n) for n in REGION}, [0, d, 4042])
                f.write_text(json.dumps(dict(region=S['region'], region_size=S['region_size'], cal=S['cal'],
                                             ev=S['ev300'], params={str(n): v for n, v in par.items()})))
                print('  loveda region draw %d (region %d, %d tiles): levers fitted' % (d, S['region'], S['region_size']))
        if 'draws' in a.units:
            for ds in a.only:
                g = out / ('levD_gate_%s.json' % ds)
                if not g.exists():                 # G-fit: this fit, on the recorded subsample, reproduces draw 0's record
                    S0 = pc.selection(ds, draw=0)
                    par = fit_levers(S0, {200: list(S0['cal'])}, None, sub=sb.subsamples(S0, S0['rec']))[200]
                    ok = bool(np.allclose(par['w'], S0['s0']['w']) and np.allclose(par['tau_c'], S0['s0']['tau_c']))
                    if not ok:
                        raise SystemExit('⛔ G-fit: %s: the lever fit does not reproduce the record' % ds)
                    g.write_text(json.dumps(dict(ok=ok)))
                    print('  %s: G-fit ✅ (lever fit reproduces draw 0 at 200 tiles)' % ds, flush=True)
                for d in XDRAWS:
                    f = out / ('levD_%s_d%d.json' % (ds, d))
                    if f.exists():
                        continue
                    S = sel_extra(ds, d)
                    par = fit_levers(S, {25: subset('draws', S, 25)}, [0, d, 4044])
                    f.write_text(json.dumps(dict(cal=S['cal'], ev=S['ev300'], params={str(n): v for n, v in par.items()})))
                    print('  %s draw %d: G-draw ✅, levers fitted at 25' % (ds, d), flush=True)
    finally:
        sb.BUDGETS = old
    print('LEVERS DONE')


# ============================================================================ students (GPU)
def cmd_students(a):
    import torch
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    T = tag_of(a.unit)
    logf = open(out / ('students_%s_%s.txt' % (T, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    base = {'region': REG_BASE, 'draws': DRW_BASE}.get(a.unit, 0)
    for d in [int(x) for x in a.draws.split(',')]:
        S = sel(a.unit, a.dataset, d)
        for n in [int(x) for x in a.budgets.split(',')]:
            if (out / ('%s_%s_d%d_n%d.npz' % (T, a.dataset, d, n))).exists() and not a.limit_iters:
                continue
            cn = subset(a.unit, S, n)
            ha, hb = sc.halves(cn, d, n)
            for part, tiles in (('a', ha), ('b', hb), ('f', cn)):
                ck = out / ('stu_%s_%s_d%d_n%d_%s.pt' % (T, a.dataset, d, n, part))
                if ck.exists() and not a.limit_iters:
                    continue
                items = [(sb.img_of(s, a.img_cal), (lambda f: lambda: sc.gt_label(f))(S['files_cal'][s])) for s in tiles]
                args = sc.student_args(a.student_weights, iters=a.limit_iters or None)
                seed = seed_of(d, n, part, base)
                log('  %s %s draw %d n%d network %s: %d tiles, %d iters, seed %d' % (
                    a.unit, a.dataset, d, n, part, len(tiles), args.iters, seed))
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                model, bs = sc.train_one(items, S['nc'], seed, args, log)
                info = dict(seconds=time.time() - t0, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, batch=bs,
                            tiles=tiles, iters=args.iters, seed=seed)
                log('    %.0f s, peak %.0f MB' % (info['seconds'], info['peak_mb']))
                if a.limit_iters:
                    return
                torch.save(model.state_dict(), ck)
                (out / (ck.stem + '.json')).write_text(json.dumps(info))
                del model
                torch.cuda.empty_cache()
    log('STUDENTS %s %s DONE' % (a.unit, a.dataset))


# ============================================================================ score (GPU for the networks)
def cmd_score(a):
    import torch
    import fusion_ext as fe
    from fair_eval import load_tile
    from student_distill import predict_logp
    out = Path(a.out).expanduser()
    T = tag_of(a.unit)
    logf = open(out / ('score_%s_%s.txt' % (T, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    for d in [int(x) for x in a.draws.split(',')]:
        S = sel(a.unit, a.dataset, d)
        nc, bg, real = S['nc'], S['bg'], S['real']
        ev = list(S['ev300'])
        if a.unit == 'curve':
            lev = np.load(out / ('lev_%s_d%d.npz' % (a.dataset, d)))
            lmeta = json.loads(str(lev['meta']))
            pub = np.load(PB / ('pub_%s_d%d.npz' % (a.dataset, d)))
            if [str(e) for e in pub['ev']] != ev or [str(e) for e in lev['ev']] != ev:
                raise SystemExit('⛔ G-sub: evaluation tiles differ from Stage B')
        else:
            lf_ = ('levR_loveda_d%d.json' % d) if a.unit == 'region' else ('levD_%s_d%d.json' % (a.dataset, d))
            lmeta = json.loads((out / lf_).read_text())
            if lmeta['ev'] != ev or lmeta['cal'] != S['cal']:
                raise SystemExit('⛔ G-sub: tiles differ from the lever fit (%s)' % lf_)
        for n in [int(x) for x in a.budgets.split(',')]:
            f = out / ('%s_%s_d%d_n%d.npz' % (T, a.dataset, d, n))
            if f.exists() and not a.limit:
                log('  %s draw %d n%d: done before' % (a.dataset, d, n))
                continue
            cn = subset(a.unit, S, n)
            par = lmeta['params'][str(n)]
            if sorted(par['cal']) != sorted(cn):
                raise SystemExit('⛔ G-sub: labelled tiles differ from the lever fit (%s d%d n%d)' % (a.dataset, d, n))
            ha, hb = sc.halves(cn, d, n)
            stu = {p: sc.load_student(out / ('stu_%s_%s_d%d_n%d_%s.pt' % (T, a.dataset, d, n, p)), nc, torch)
                   for p in ('a', 'b', 'f')}
            P3, _, Lp, Gs = fe.cal_pixels(S, None, cn, ha, stu, a.img_cal, d, n, torch, a.limit)
            t0 = time.time()
            opts, best = sc.fit_fusion(P3, Lp, Gs, bg, nc)
            fit_s = time.time() - t0
            log('  %s %s draw %d n%d fit: alpha %s, objective %s' % (
                a.unit, a.dataset, d, n, opts[best][0], ' '.join('%.2f' % x[3] for x in opts)))
            w, tc = np.array(par['w'], float), np.array(par['tau_c'], float)
            ic = None                                # amendment A2: G-rep' scores this fit at Stage C's recorded alpha
            if a.unit == 'curve' and n in (5, 25, 200):
                zc_alpha = json.loads(str(np.load(PCD / ('C_%s_d%d_n%d.npz' % (a.dataset, d, n)))['meta']))['alphas']['FS']
                ic = [o_[0] for o_ in opts].index(zc_alpha)
            acc, pix_ok, sec = {}, True, []
            for s in (ev[:a.limit] if a.limit else ev):
                A, gt = load_tile(S['files_ev'][s], S['k'])
                m = gt > 0
                g1 = gt[m].astype(np.int64)
                full = np.load(S['files_ev'][s])['gt'].shape
                t1 = time.time()
                lps = {p: predict_logp(stu[p], sb.img_of(s, a.img_ev), torch, full)[:, ::S['k'], ::S['k']]
                       for p in ('a', 'b', 'f')}
                sec.append(time.time() - t1)
                if any(x.shape[1:] != gt.shape for x in lps.values()):
                    raise SystemExit('⛔ G-gt: %s' % s)
                lpx = np.log(np.maximum((np.exp(lps['a'][:, m].T) + np.exp(lps['b'][:, m].T)) / 2, 1e-12)).astype(np.float32)
                lpf = lps['f'][:, m].T.astype(np.float32)
                A16 = A.astype(np.float16).astype(np.float32)[:, m].T
                o = dict(P_A=sb.conf_of(pc.hist_of(A, gt), np.full(nc, S['tau']), bg),
                         P_C=sb.conf_of(pc.hist_of(A, gt, w), tc, bg),
                         SS=sc.conf_labels(g1, np.argmax(lpf, 1), nc, sc.ncp_of(nc, bg)),
                         FS=sc.fused_conf(A16, lpx, g1, opts[best], bg, nc),
                         FD=sc.fused_conf(A16, lpf, g1, opts[best], bg, nc))
                if ic is not None:
                    o['FSc'] = o['FS'] if ic == best else sc.fused_conf(A16, lpx, g1, opts[ic], bg, nc)
                pix_ok &= bool(np.array_equal(fe.conf_px(A16, lpx, g1, opts[best], bg, nc), o['FS']))
                for k_, v in o.items():
                    acc.setdefault(k_, []).append(v)
            arr = {k_: np.stack(v) for k_, v in acc.items()}
            nev = len(arr['P_A'])
            if not pix_ok:
                raise SystemExit('⛔ G-pix: the per-pixel fused decision differs from the histogram path')
            info = dict(unit=a.unit, n=n, real=real, bg=bg, nc=nc, alpha=opts[best][0],
                        objectives=[o_[3] for o_ in opts], fit_s=fit_s, s_per_tile=float(np.mean(sec)),
                        halves=[ha, hb], students={p: json.loads((out / ('stu_%s_%s_d%d_n%d_%s.json' % (
                            T, a.dataset, d, n, p))).read_text()) for p in ('a', 'b', 'f')})
            if a.unit == 'curve':
                if not np.array_equal(arr['P_A'], pub['P_A'][:nev]):
                    raise SystemExit('⛔ G-A: published SAM 3 does not reproduce Stage B (%s d%d)' % (a.dataset, d))
                if not np.array_equal(arr['P_C'], lev['P_C_%d' % n][:nev]):
                    raise SystemExit('⛔ G-lev: tuned arm differs from the lever fit (%s d%d n%d)' % (a.dataset, d, n))
                if n in (5, 25, 200):
                    z = np.load(PCD / ('C_%s_d%d_n%d.npz' % (a.dataset, d, n)))
                    now, was = sb.land_of(arr['FS'].sum(0), real), sb.land_of(z['FS'][:nev].sum(0), real)
                    ss_now, ss_was = sb.land_of(arr['SS'].sum(0), real), sb.land_of(z['SS'][:nev].sum(0), real)
                    now_c = sb.land_of(arr['FSc'].sum(0), real)
                    info['rep'] = dict(FS=[now, was], SS=[ss_now, ss_was], FSc=[now_c, was],
                                       alpha=[opts[best][0], opts[ic][0]])
                    log('  %s d%d n%d G-rep: fused %.2f (Stage C %.2f); network alone %.2f (Stage C %.2f)' % (
                        a.dataset, d, n, now, was, ss_now, ss_was))
                    log('  %s d%d n%d G-rep\': fused at Stage C\'s alpha %s: %.2f (Stage C %.2f); this run\'s alpha %s' % (
                        a.dataset, d, n, opts[ic][0], now_c, was, opts[best][0]))
                    if abs(now_c - was) > REP_TOL and not a.limit:
                        raise SystemExit('⛔ G-rep\': retrained networks at Stage C\'s alpha do not reproduce Stage C '
                                         'within %.1f' % REP_TOL)
            elif a.unit == 'region':
                info.update(region=S['region'], region_size=S['region_size'])
            log('    land-cover: no labels %.2f  tuned %.2f  network %.2f  fused %.2f  full-pool fused %.2f' % tuple(
                sb.land_of(arr[k_].sum(0), real) for k_ in ('P_A', 'P_C', 'SS', 'FS', 'FD')))
            if a.limit:
                log('  smoke (%d tiles) ok' % nev)
                return
            np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(info), **arr)
            for p in ('a', 'b', 'f'):
                ck = out / ('stu_%s_%s_d%d_n%d_%s.pt' % (T, a.dataset, d, n, p))
                if ck.exists():
                    ck.unlink()
            del stu
            torch.cuda.empty_cache()
    log('SCORE %s %s DONE' % (a.unit, a.dataset))


# ============================================================================ card
def units_curve(d_out, ds):
    """Per draw: the curve arms on Stage B's tiles, with Stage C's recorded arms where not rerun."""
    U = []
    for d in DRAWS:
        pub = np.load(PB / ('pub_%s_d%d.npz' % (ds, d)))
        meta = json.loads(str(pub['meta']))
        u = dict(ev=[str(e) for e in pub['ev']], real=list(meta['real']), bg=int(meta['bg']), draw=d, A={'P_A': pub['P_A']},
                 alpha={}, cost={})
        lf = d_out / ('lev_%s_d%d.npz' % (ds, d))
        lev = np.load(lf) if lf.is_file() else None
        for n in CURVE:
            g = d_out / ('G_%s_d%d_n%d.npz' % (ds, d, n))
            if lev is not None and ('P_C_%d' % n) in lev.files:
                u['A']['P_C_%d' % n] = lev['P_C_%d' % n]
            elif ('P_C_%d' % n) in pub.files:
                u['A']['P_C_%d' % n] = pub['P_C_%d' % n]
            if g.is_file():
                z = np.load(g)
                mt = json.loads(str(z['meta']))
                for k in ('SS', 'FS', 'FD'):
                    u['A']['%s_%d' % (k, n)] = z[k]
                u['alpha'][n] = mt['alpha']
                u['cost'][n] = dict(minutes=[mt['students'][p]['seconds'] / 60 for p in 'abf'],
                                    peak_mb=max(mt['students'][p]['peak_mb'] for p in 'abf'), s_per_tile=mt['s_per_tile'])
                if 'rep' in mt:
                    u.setdefault('rep', {})[n] = mt['rep']
            elif n in (5, 25, 200):
                c = np.load(PCD / ('C_%s_d%d_n%d.npz' % (ds, d, n)))
                u['A']['SS_%d' % n] = c['SS']
                u['A']['FS_%d' % n] = c['FS']
        U.append(u)
    return U


def units_region(d_out):
    U = []
    for d in DRAWS:
        u = None
        for n in REGION:
            g = d_out / ('R_loveda_d%d_n%d.npz' % (d, n))
            if not g.is_file():
                return None
            z = np.load(g)
            mt = json.loads(str(z['meta']))
            if u is None:
                u = dict(ev=[str(e) for e in z['ev']], real=mt['real'], bg=mt['bg'], draw=d, A={'P_A': z['P_A']},
                         region=mt['region'])
            for k in ('P_C', 'SS', 'FS', 'FD'):
                u['A']['%s_%d' % (k, n)] = z[k]
        U.append(u)
    return U


def units_draws(d_out, ds):
    """Ten annotation draws at 25 tiles: draws 0-2 as recorded by Stage B/C, draws 3-9 from this run."""
    U = []
    for d in DRAWS:
        pub = np.load(PB / ('pub_%s_d%d.npz' % (ds, d)))
        meta = json.loads(str(pub['meta']))
        c = np.load(PCD / ('C_%s_d%d_n25.npz' % (ds, d)))
        U.append(dict(ev=[str(e) for e in pub['ev']], real=list(meta['real']), draw=d,
                      A={'P_A': pub['P_A'], 'P_C': pub['P_C_25'], 'SS': c['SS'], 'FS': c['FS']}))
    for d in XDRAWS:
        g = d_out / ('D_%s_d%d_n25.npz' % (ds, d))
        if not g.is_file():
            return None
        z = np.load(g)
        mt = json.loads(str(z['meta']))
        U.append(dict(ev=[str(e) for e in z['ev']], real=mt['real'], draw=d, A={k: z[k] for k in ('P_A', 'P_C', 'SS', 'FS')}))
    return U


def ti_file(d_out_heo, ds, d, k=5, s_=0, off=False, chunk=0):
    tag = ('d%d_n25' % d + ('_s%d' % s_ if s_ else '') + ('_k%d' % k if k != 5 else '') + ('_off' if off and k == 5 else '')
           + ('_c%d' % chunk if chunk and k == 5 else ''))
    return d_out_heo / ds / ('ti_%s_ev.npz' % tag)


def ti_conf(d_out_heo, ds, d, ev, k=5, s_=0, off=False, chunk=0):
    import revision_cpu as rc
    plan = json.loads((d_out_heo / 'plan.json').read_text())[ds]
    f = ti_file(d_out_heo, ds, d, k, s_, off, chunk)
    if not f.is_file():
        return None
    t = np.load(f)
    tpos = {str(x): i for i, x in enumerate(t['keys'])}
    if not set(ev) <= set(tpos):
        raise SystemExit('⛔ G-ti: %s was not scored on Stage B\'s tiles' % f.name)
    return rc.conf_tiles(t['H'][[tpos[x] for x in ev]], np.full(len(plan['classes']), float(plan['tau'])), int(plan['bg']))


def cmd_tigate(a):
    """G-off (prereg/predict_revision_gpu2.md): five support tiles with --offload reproduce the record within 0.5."""
    import revision_cpu as rc
    bad = []
    for ds in ('loveda', 'potsdam', 'vaihingen'):
        pub = np.load(PB / ('pub_%s_d0.npz' % ds))
        ev, real = [str(e) for e in pub['ev']], list(json.loads(str(pub['meta']))['real'])
        rec, off = ti_conf(HEO, ds, 0, ev), ti_conf(HEO, ds, 0, ev, off=True)
        if off is None:
            raise SystemExit('⛔ G-off: %s has no offloaded run' % ds)
        lr, lo = float(rc.land(rec.sum(0), real)), float(rc.land(off.sum(0), real))
        print('  %s: textual inversion, five support tiles: recorded %.2f, offloaded %.2f' % (ds, lr, lo))
        if abs(lr - lo) > 0.5:
            bad.append(ds)
    if bad:
        raise SystemExit('⛔ G-off: offloading changes the result on %s' % bad)
    print('G-OFF PASS')


def units_ti(ds, d_out_heo):
    """Textual inversion with three support draws on Stage B's 300 tiles, plus the fused arm at 25."""
    import revision_cpu as rc
    plan = json.loads((d_out_heo / 'plan.json').read_text())[ds]
    zs = np.load(d_out_heo / ds / 'zs_ev.npz')
    zpos = {str(k): i for i, k in enumerate(zs['keys'])}
    U = []
    for d in DRAWS:
        pub = np.load(PB / ('pub_%s_d%d.npz' % (ds, d)))
        ev = [str(e) for e in pub['ev']]
        c = np.load(PCD / ('C_%s_d%d_n25.npz' % (ds, d)))
        u = dict(ev=ev, real=list(plan['real']), bg=int(plan['bg']), draw=d,
                 A={'P_A': pub['P_A'], 'FS_25': c['FS']})
        pubt = np.full(len(plan['classes']), float(plan['tau']))
        u['A']['Z_A'] = rc.conf_tiles(zs['H'][[zpos[s] for s in ev]], pubt, u['bg'])
        for s_ in TI_SEEDS:
            f = d_out_heo / ds / ('ti_d%d_n25%s_ev.npz' % (d, '_s%d' % s_ if s_ else ''))
            if not f.is_file():
                return None
            t = np.load(f)
            tpos = {str(k): i for i, k in enumerate(t['keys'])}
            if not set(ev) <= set(tpos):
                raise SystemExit('⛔ G-ti: %s d%d seed %d was not scored on Stage B\'s tiles' % (ds, d, s_))
            u['A']['H_A_s%d' % s_] = rc.conf_tiles(t['H'][[tpos[s] for s in ev]], pubt, u['bg'])
        U.append(u)
    return U


def cmd_card(a):
    import revision_cpu as rc
    d_out = Path(a.dir).expanduser()
    R, P = {}, []
    ci = lambda ds, U, terms: rc.boot_terms(ds, U, terms, rc.M_LAND)                         # noqa: E731
    fmt = lambda r: 'n/a' if r is None else '%+.2f [%+.2f, %+.2f]' % (r['est'], r['lo'], r['hi'])  # noqa: E731
    for ds in DATASETS:
        U = units_curve(d_out, ds)
        r = dict(cells={}, land={}, alpha={}, cost={}, rep={})
        for n in CURVE:
            for name, terms in (('fused - tuned', [(1, 'FS_%d' % n), (-1, 'P_C_%d' % n)]),
                                ('fused - network', [(1, 'FS_%d' % n), (-1, 'SS_%d' % n)]),
                                ('full-pool - fused', [(1, 'FD_%d' % n), (-1, 'FS_%d' % n)]),
                                ('tuned', [(1, 'P_C_%d' % n), (-1, 'P_A')]), ('network alone', [(1, 'SS_%d' % n), (-1, 'P_A')]),
                                ('fused', [(1, 'FS_%d' % n), (-1, 'P_A')]), ('full-pool fused', [(1, 'FD_%d' % n), (-1, 'P_A')])):
                x = ci(ds, U, terms)
                r['cells']['%s|%d' % (name, n)] = rc.strip(x)
            for k in ('P_C', 'SS', 'FS', 'FD'):
                key = '%s_%d' % (k, n)
                if all(key in u['A'] for u in U):
                    r['land'][key] = float(np.mean([rc.land(u['A'][key].sum(0), u['real']) for u in U]))
            r['alpha'][n] = [u['alpha'].get(n) for u in U]
            r['cost'][n] = [u['cost'].get(n) for u in U]
            r['rep'][n] = [u.get('rep', {}).get(n) for u in U]
        r['land']['P_A'] = float(np.mean([rc.land(u['A']['P_A'].sum(0), u['real']) for u in U]))
        R[ds] = r
    have = lambda key: all(R[ds]['cells'].get(key) for ds in DATASETS)                     # noqa: E731
    for n in (50, 100):
        k = 'fused - tuned|%d' % n
        ok = sum(R[ds]['cells'][k]['lo'] > 0 for ds in DATASETS) >= 4 if have(k) else None
        P.append(('L1 ⭐ (%d)' % n, 'FS − P_C interval > 0 on ≥ 4 of 5 at %d' % n,
                  '; '.join('%s %s' % (ds[:4], fmt(R[ds]['cells'].get(k))) for ds in DATASETS), ok))
    k = 'fused - tuned|15'
    P.append(('L2', 'FS − P_C interval > 0 on ≥ 4 of 5 at 15',
              '; '.join('%s %s' % (ds[:4], fmt(R[ds]['cells'].get(k))) for ds in DATASETS),
              (sum(R[ds]['cells'][k]['lo'] > 0 for ds in DATASETS) >= 4) if have(k) else None))
    txt, ok3 = [], True
    for n in (10, 15, 50, 100):
        if not all(('FS_%d' % n) in R[ds]['land'] for ds in DATASETS):
            ok3 = None
            continue
        cnt = sum(R[ds]['land']['FS_%d' % n] >= max(R[ds]['land']['P_C_%d' % n], R[ds]['land']['SS_%d' % n]) - 2.0
                  for ds in DATASETS)
        txt.append('n%d %d of 5' % (n, cnt))
        ok3 = ok3 and cnt >= 4 if ok3 is not None else None
    P.append(('L3', 'FS within 2.0 of max(tuned, network) at 10/15/50/100, ≥ 4 of 5 each', '; '.join(txt), ok3))
    k = 'full-pool - fused|200'
    P.append(('L4 ⭐', 'FD − FS interval > 0 at 200 on ≥ 3 of 5', '; '.join('%s %s' % (ds[:4], fmt(R[ds]['cells'].get(k)))
                                                                         for ds in DATASETS),
              (sum(R[ds]['cells'][k]['lo'] > 0 for ds in DATASETS) >= 3) if have(k) else None))
    k = 'full-pool - fused|25'
    P.append(('L5', 'FD − FS ≥ −0.5 at 25 on ≥ 4 of 5', '; '.join('%s %s' % (ds[:4], fmt(R[ds]['cells'].get(k)))
                                                              for ds in DATASETS),
              (sum(R[ds]['cells'][k]['est'] >= -0.5 for ds in DATASETS) >= 4) if have(k) else None))
    if all(all(('FS_%d' % n) in R[ds]['land'] for n in CURVE) for ds in DATASETS):
        mono = [all(R[ds]['land']['FS_%d' % b] - R[ds]['land']['FS_%d' % a_] >= -0.5 for a_, b in zip(CURVE, CURVE[1:]))
                for ds in DATASETS]
        P.append(('L6', 'FS(n) − FS(previous) ≥ −0.5 at every step, ≥ 4 of 5', '%d of 5' % sum(mono), sum(mono) >= 4))
    else:
        P.append(('L6', 'FS(n) − FS(previous) ≥ −0.5 at every step, ≥ 4 of 5', 'not all budgets scored', None))
    UR = units_region(d_out)
    if UR:
        x1 = ci('loveda', UR, [(1, 'FS_25'), (-1, 'P_C_25')])
        x2 = [ci('loveda', UR, [(1, 'FS_%d' % n), (-1, 'P_A')]) for n in REGION]
        R['region'] = dict(cells={'%s|%d' % (nm, n): rc.strip(ci('loveda', UR, t)) for n in REGION for nm, t in (
            ('tuned', [(1, 'P_C_%d' % n), (-1, 'P_A')]), ('network alone', [(1, 'SS_%d' % n), (-1, 'P_A')]),
            ('fused', [(1, 'FS_%d' % n), (-1, 'P_A')]), ('full-pool fused', [(1, 'FD_%d' % n), (-1, 'P_A')]),
            ('fused - tuned', [(1, 'FS_%d' % n), (-1, 'P_C_%d' % n)]), ('fused - network', [(1, 'FS_%d' % n), (-1, 'SS_%d' % n)]))},
            regions=[u['region'] for u in UR])
        P.append(('X1 ⭐', 'regions, 25: FS − P_C ≥ +1.0, interval > 0', fmt(x1), x1['est'] >= 1.0 and x1['lo'] > 0))
        P.append(('X2', 'regions: FS − P_A interval > 0 at 25 and 200', '; '.join(fmt(x) for x in x2),
                  all(x['lo'] > 0 for x in x2)))
        rec = json.loads((REPO / 'results' / 'revision_cpu' / 'revision_cpu.json').read_text())
        rnd = rec['results']['loveda']['table']['fused|25']['land']['est']       # Stage C's recorded random-split value
        P.append(('X3', 'regions, 25: FS − P_A below the random-split value', '%s vs %+.2f' % (fmt(x2[0]), rnd),
                  x2[0]['est'] < rnd))
    else:
        P += [(k_, 'regions', 'not run', None) for k_ in ('X1 ⭐', 'X2', 'X3')]
    R['draws'] = {}
    old_draws = rc.DRAWS
    try:
        rc.DRAWS = DRAWS + XDRAWS                       # boot_weights is seeded per draw index
        for ds in DATASETS:
            UD = units_draws(d_out, ds)
            if not UD:
                continue
            r_ = rc.boot_terms(ds, UD, [(1, 'FS'), (-1, 'P_C')], rc.M_LAND)
            lo, hi = rc.hier(r_['boots'])
            R['draws'][ds] = dict(est=r_['est'], lo=r_['lo'], hi=r_['hi'], hlo=lo, hhi=hi, sd=r_['sd'],
                                  per_draw=r_['per_draw'], three=R[ds]['cells'].get('fused - tuned|25'))
    finally:
        rc.DRAWS = old_draws
    if len(R['draws']) == len(DATASETS):
        Dd = R['draws']
        P.append(('D1 ⭐', '10 draws, 25 tiles: two-level interval of FS − P_C > 0 on ≥ 4 of 5',
                  '; '.join('%s %+.2f [%+.2f, %+.2f]' % (ds[:4], v['est'], v['hlo'], v['hhi']) for ds, v in Dd.items()),
                  sum(v['hlo'] > 0 for v in Dd.values()) >= 4))
        pos = sum(x > 0 for v in Dd.values() for x in v['per_draw'])
        P.append(('D2', 'FS > P_C on ≥ 45 of 50 dataset-draws', '%d of %d' % (pos, sum(len(v['per_draw']) for v in Dd.values())),
                  pos >= 45))
        rec3 = json.loads((REPO / 'results' / 'revision_cpu' / 'revision_cpu.json').read_text())['results']
        inside = [rec3[ds]['table']['fused - tuned|25']['land']['lo'] <= v['est'] <= rec3[ds]['table']['fused - tuned|25']['land']['hi']
                  for ds, v in Dd.items()]
        P.append(('D3', 'the 10-draw mean lies inside the 3-draw scene interval on ≥ 4 of 5', '%d of 5' % sum(inside),
                  sum(inside) >= 4))
    else:
        P += [(k_, 'extra draws', 'not run', None) for k_ in ('D1 ⭐', 'D2', 'D3')]
    t1, t2, R['ti'] = [], [], {}
    for ds in ('loveda', 'potsdam', 'vaihingen'):
        UT = units_ti(ds, HEO)
        if not UT:
            continue
        g = {s_: ci(ds, UT, [(1, 'H_A_s%d' % s_), (-1, 'Z_A')]) for s_ in TI_SEEDS}
        avg = ci(ds, UT, [(1.0 / 3, 'H_A_s%d' % s_) for s_ in TI_SEEDS] + [(-1, 'Z_A')])
        d2 = ci(ds, UT, [(1, 'FS_25'), (-1, 'P_A'), (1, 'Z_A')] + [(-1.0 / 3, 'H_A_s%d' % s_) for s_ in TI_SEEDS])
        R['ti'][ds] = dict(per_seed={s_: rc.strip(v) for s_, v in g.items()}, avg=rc.strip(avg), d1=rc.strip(d2))
        t1.append((ds, avg['est'] - g[0]['est']))
        t2.append((ds, d2))
    t3, t4, t5 = [], [], []
    for ds in ('loveda', 'potsdam', 'vaihingen'):
        UT = []
        for d in DRAWS:
            pub = np.load(PB / ('pub_%s_d%d.npz' % (ds, d)))
            ev = [str(e) for e in pub['ev']]
            arms = {('H10_s%d' % s_): ti_conf(HEO, ds, d, ev, 10, s_) for s_ in TI_SEEDS}
            arms['H5'] = ti_conf(HEO, ds, d, ev)
            if any(v is None for v in arms.values()):
                UT = None
                break
            plan = json.loads((HEO / 'plan.json').read_text())[ds]
            zs = np.load(HEO / ds / 'zs_ev.npz')
            zpos = {str(k): i for i, k in enumerate(zs['keys'])}
            arms['Z_A'] = rc.conf_tiles(zs['H'][[zpos[x] for x in ev]], np.full(len(plan['classes']), float(plan['tau'])),
                                        int(plan['bg']))
            arms['P_A'] = pub['P_A']
            arms['FS_25'] = np.load(PCD / ('C_%s_d%d_n25.npz' % (ds, d)))['FS']
            UT.append(dict(ev=ev, real=list(plan['real']), draw=d, A=arms))
        if not UT:
            continue
        g10 = ci(ds, UT, [(1, 'H10_s0'), (-1, 'H5')])
        d4 = ci(ds, UT, [(1, 'FS_25'), (-1, 'P_A'), (1, 'Z_A')] + [(-1.0 / 3, 'H10_s%d' % s_) for s_ in TI_SEEDS])
        rec3 = json.loads((REPO / 'results' / 'revision_cpu' / 'revision_cpu.json').read_text())['results']
        r5 = rec3[ds]['table']['fused gain - TI gain|25']['land']['est']
        R['ti'].setdefault(ds, {}).update(k10_minus_k5=rc.strip(g10), d1_k10=rc.strip(d4), d1_k5_rec=r5)
        t3.append((ds, g10))
        t4.append((ds, d4))
        t5.append((ds, d4['est'], r5))
    if len(t3) == 3:
        P.append(('T3', 'TI with 10 support tiles − 5 (seed 0) > 0 on ≥ 2 of 3', '; '.join('%s %s' % (ds[:4], fmt(v)) for ds, v in t3),
                  sum(v['est'] > 0 for _, v in t3) >= 2))
        P.append(('T4 ⭐', 'fused gain − TI10 gain (3 support seeds), interval > 0 on ≥ 2 of 3',
                  '; '.join('%s %s' % (ds[:4], fmt(v)) for ds, v in t4), sum(v['lo'] > 0 for _, v in t4) >= 2))
        P.append(('T5', 'the margin is smaller with 10 support tiles than with 5, ≥ 2 of 3',
                  '; '.join('%s %+.2f vs %+.2f' % (ds[:4], a_, b_) for ds, a_, b_ in t5), sum(a_ < b_ for _, a_, b_ in t5) >= 2))
    else:
        P += [(k_, 'textual inversion, ten support tiles', 'not run', None) for k_ in ('T3', 'T4 ⭐', 'T5')]
    if len(t1) == 3:
        P.append(('T1', 'TI gain, mean of 3 support draws, within 1.0 of the recorded draw, ≥ 2 of 3',
                  '; '.join('%s %+.2f' % (ds[:4], v) for ds, v in t1), sum(abs(v) <= 1.0 for _, v in t1) >= 2))
        P.append(('T2', '(FS − P_A) − (H_A − Z_A), 3 support draws, interval > 0, ≥ 2 of 3',
                  '; '.join('%s %s' % (ds[:4], fmt(v)) for ds, v in t2), sum(v['lo'] > 0 for _, v in t2) >= 2))
    else:
        P += [('T1', 'textual inversion support draws', 'not run', None), ('T2', '', 'not run', None)]
    mark = lambda v: '—' if v is None else ('✅' if v else '⛔')                               # noqa: E731
    L = ['# Revision GPU runs — scorecard (generated)', '', 'Pre-registration: `prereg/predict_revision_gpu.md`. '
         'Land-cover mIoU, mean of three draws, 95% scene intervals. "—": not scored yet.', '',
         '| | prediction | measured | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k_, t, m, mark(v)) for k_, t, m, v in P]
    L += ['', '## Label curve (gain over zero labels)', '', '| dataset | n | tuned | network alone | fused | full-pool fused |'
          ' fused − tuned | fused − network | full-pool − fused | alpha per draw |', '|---|---|---|---|---|---|---|---|---|---|']
    for ds in DATASETS:
        c = R[ds]['cells']
        for n in CURVE:
            L.append('| %s | %d | %s |' % (ds, n, ' | '.join(fmt(c.get('%s|%d' % (nm, n))) for nm in (
                'tuned', 'network alone', 'fused', 'full-pool fused', 'fused - tuned', 'fused - network', 'full-pool - fused')))
                     + ' %s |' % R[ds]['alpha'][n])
    L += ['', '## Reproduction of Stage C (G-rep, per draw: fused now / recorded; network alone now / recorded)', '']
    for ds in DATASETS:
        for n in (5, 25, 200):
            reps = R[ds]['rep'][n]
            if any(reps):
                L.append('- %s n%d: %s' % (ds, n, '; '.join('%.2f / %.2f, %.2f / %.2f' % (x['FS'][0], x['FS'][1], x['SS'][0],
                                                                                            x['SS'][1]) for x in reps if x)))
    if 'region' in R:
        L += ['', '## LoveDA regions (labels from one region, evaluation on the others; regions %s)' % R['region']['regions'],
              '', '| cell | estimate |', '|---|---|']
        L += ['| %s | %s |' % (k_.replace('|', ' at '), fmt(v)) for k_, v in R['region']['cells'].items()]
    if R['ti']:
        L += ['', '## Textual inversion, three support draws at 25 tiles', '',
              '| dataset | seed 0 (recorded) | seed 1 | seed 2 | mean | fused gain − TI gain |', '|---|---|---|---|---|---|']
        for ds, v in R['ti'].items():
            L.append('| %s | %s | %s | %s | %s | %s |' % (ds, *[fmt(v['per_seed'][s_]) for s_ in TI_SEEDS], fmt(v['avg']),
                                                          fmt(v['d1'])))
    if R['draws']:
        L += ['', '## Ten annotation draws at 25 tiles (fused − tuned)', '',
              '| dataset | mean of 10 | scene interval | two-level interval | sd over draws | per draw |', '|---|---|---|---|---|---|']
        for ds, v in R['draws'].items():
            L.append('| %s | %+.2f | [%+.2f, %+.2f] | [%+.2f, %+.2f] | %.2f | %s |' % (
                ds, v['est'], v['lo'], v['hi'], v['hlo'], v['hhi'], v['sd'], ' '.join('%+.1f' % x for x in v['per_draw'])))
    L += ['', '## Cost per budget (minutes per network a / b / f, peak MB, s per tile for three networks)', '']
    for ds in DATASETS:
        for n in CURVE:
            cs = [x for x in R[ds]['cost'][n] if x]
            if cs:
                L.append('- %s n%d: %s min; peak %.0f MB; %.2f s/tile' % (
                    ds, n, ' / '.join('%.1f' % np.mean([x['minutes'][i] for x in cs]) for i in range(3)),
                    max(x['peak_mb'] for x in cs), np.mean([x['s_per_tile'] for x in cs])))
    md = Path(a.md)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(predictions=[dict(id=k_, text=t, measured=m, ok=v) for k_, t, m, v in P],
                                            results=R), indent=1, default=str))
    for k_, t, m, v in P:
        print('| %s | %s | %s |' % (k_, m, mark(v)))


# ============================================================================ self-test
def selftest(_a):
    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg)
        if not c:
            raise SystemExit('LABEL-CURVE-SELFTEST FAIL')
    check(all(seed_of(d, n, p) == sc.student_seed(d, n, p) for d in DRAWS for n in sc.BUDGETS for p in 'abf'),
          'Stage C budgets keep Stage C\'s network seeds')
    seeds = {seed_of(d, n, p, b) for d in DRAWS for n in CURVE for p in 'abf' for b in (0, REG_BASE)}
    check(len(seeds) == 2 * 3 * 7 * 3, 'every network has its own seed (%d)' % len(seeds))
    S = dict(cal=['t%03d' % i for i in range(200)], draw=1)
    old = sb.SEED
    sub = {n: sb.cal_subset(S, n) for n in CURVE}
    check(all(set(sub[a_]) <= set(sub[b]) for a_, b in zip(CURVE, CURVE[1:])) and sb.SEED == old,
          'budgets are nested (5 ⊂ 10 ⊂ 15 ⊂ 25 ⊂ 50 ⊂ 100 ⊂ 200)')
    sr = dict(S, draw=1)
    r25, r200 = subset('region', sr, 25), subset('region', sr, 200)
    check(set(r25) <= set(r200) and len(r200) == 200, 'region budgets are nested')
    keep = set(json.loads((REPO / 'results' / 'loveda_blocks' / 'scene_map_component.json').read_text())['map'])
    comp, order, sizes = components(keep)
    check([sizes[c] for c in order[:4]] == sorted([sizes[c] for c in order[:4]], reverse=True) and sizes[order[2]] >= 200,
          'region order by size on validation tiles; the third largest holds ≥ 200 (%s)' % [sizes[c] for c in order[:4]])
    ha, hb = sc.halves(r25, 1, 25)
    check(sorted(ha + hb) == sorted(r25) and not set(ha) & set(hb), 'halves partition the labelled tiles')
    print('LABEL-CURVE-SELFTEST PASS')


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    v = sp.add_parser('levers')
    v.add_argument('--out', required=True)
    v.add_argument('--only', nargs='+', default=DATASETS)
    v.add_argument('--units', nargs='+', default=['curve', 'region', 'draws'])
    for name in ('students', 'score'):
        q = sp.add_parser(name)
        q.add_argument('--unit', choices=['curve', 'region', 'draws'], required=True)
        q.add_argument('--dataset', required=True)
        q.add_argument('--budgets', required=True)
        q.add_argument('--draws', default='0,1,2')
        q.add_argument('--img-cal', required=True)
        q.add_argument('--out', required=True)
        if name == 'students':
            q.add_argument('--student-weights', required=True)
            q.add_argument('--limit-iters', type=int, default=0)
        else:
            q.add_argument('--img-ev', required=True)
            q.add_argument('--limit', type=int, default=0)
    sp.add_parser('tigate')
    c = sp.add_parser('card')
    c.add_argument('--dir', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', required=True)
    a = p.parse_args()
    {'selftest': selftest, 'levers': cmd_levers, 'students': cmd_students, 'score': cmd_score, 'card': cmd_card,
     'tigate': cmd_tigate}[a.cmd](a)


if __name__ == '__main__':
    main()
