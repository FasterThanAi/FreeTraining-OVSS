"""Anchor + scope at 25 labelled tiles, phase 2 (prereg/predict_sam3ft_anchor25.md, amendment A1).

Unit U25: the recorded FT(25) tiles of each draw (sb.cal_subset(S, 25), Stage B's n25 order and seed), 250 steps, the
same fixed third of the real classes never labelled (sb.unseen_classes). Trained arms (one change each, phase 1's code):
  FT  never-labelled pixels ignored, never-labelled words skipped (sam3_finetune.train_ft)
  N   never-labelled pixels are negatives for the labelled words (sam3ft_neg.train_ft_neg)
  A   on never-labelled pixels the labelled words are trained towards the published score (sam3ft_anchor, mode 'A')
  R   reproduction (amendment A1, G-rep'): the ignore set empty = the recorded FT(25) unit, draw 0 only
Each trained arm X is scored as X, SX (scope: published rows for never-labelled words), DX (deferral on SX), OX (bound:
true never-labelled pixels decided as P). On FT also phase 0's label-free remedies E and CSf (B, fixed per dataset).
P = published weights, tau by the unit's rule on the unit's 25 tiles (A1); PA = published tau (G-zero, exact).

    python scripts/sam3ft_anchor25.py selftest                                                       # CPU
    python scripts/sam3ft_anchor25.py filecheck                                                      # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_anchor25.py run --arm FT --dataset loveda \\
        --config configs/cfg_loveda.py --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft_anchor25    # GPU
    python scripts/sam3ft_anchor25.py room --dir ~/fable_outputs/sam3ft_anchor25                      # CPU, G-room
    python scripts/sam3ft_anchor25.py card --dir ~/fable_outputs/sam3ft_anchor25 \\
        --md results/sam3ft/SCORECARD_anchor25.md --json results/sam3ft/sam3ft_anchor25.json           # CPU
"""
import argparse
import contextlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc          # noqa: E402
import prompt_stageb as sb           # noqa: E402
import sam3_finetune as ft           # noqa: E402
import sam3ft_anchor as an           # noqa: E402
import sam3ft_neg as neg             # noqa: E402
import sam3ft_scope as zs            # noqa: E402
from sam3ft_unseen_flow import flow  # noqa: E402

UNIT = 'U25'
ARMS = ('FT', 'N', 'A')
REC = Path('~/fable_outputs/sam3ft').expanduser()          # recorded FT(25): F_<ds>_d<d>_n25.npz
REC200 = ft.REPO / 'results' / 'sam3ft' / 'sam3ft_anchor.json'
B_FIXED = dict(loveda='CSf', potsdam='D', vaihingen='CSf', uavid='E', dlrsd='E')   # the 200-tile record's B
B_KEY = dict(CSf='CSf', D='DFT', E='E')                    # where each B lives in this run's FT unit
LOSE = -0.5                          # G-room: FT_U25 - P on U below this = losing
ROOM = 2.0                           # G-room: O - FT_U25 on H
BAR1 = 1.0                           # Q1
KEPT3 = 0.9                          # Q3
Q4_FT = -0.5                         # Q4
REP_TOL = 1.0                        # G-rep' (amendment A1): land-cover vs the recorded FT(25), draw 0
TEACH_TOL = 0.02                     # G-teacher
TEACH_TILES = 5
DATASETS = ft.DATASETS
KEYS = zs.KEYS


# ============================================================================ the arms (one dispatcher)
def train_arm(arm, G, tiles, img_dir, raw_gt, spec, seed, U, skip, teacher=None, log=None, steps=None):
    """R: the recorded FT(25) call (nothing ignored); FT / N / A: the never-labelled unit with phase 0 / N / phase 1's
    loss. raw_gt returns the cache labels (0 no data, c + 1 class c)."""
    U, skip = list(U), list(skip)
    if arm == 'R':
        return ft.train_ft(G, tiles, img_dir, raw_gt, spec, seed=seed, ignore=[], skip=[], log=log, steps=steps)
    if not U:
        raise SystemExit('⛔ G-unit: arm %s with an empty never-labelled set' % arm)
    if arm == 'FT':
        return ft.train_ft(G, tiles, img_dir, raw_gt, spec, seed=seed, ignore=U, skip=skip, log=log, steps=steps)
    if arm == 'N':
        return neg.train_ft_neg(G, tiles, img_dir, raw_gt, spec, seed=seed, ignore=U, skip=skip, log=log, steps=steps)
    if arm == 'A':
        return an.train_ft_anchor(G, tiles, img_dir, lambda s: an.anc_gt(raw_gt(s), U), spec, seed=seed, ignore=(),
                                  skip=skip, log=log, steps=steps, teacher=teacher, mode='A', never=U)
    raise SystemExit('⛔ unknown arm %s' % arm)


def check_unit(cn, spec, seed, rec_meta, d):
    """G-unit (A1): tiles in order, seed and recipe equal the recorded FT(25) unit; only the ignored classes differ."""
    rs = dict(rec_meta['spec'])
    same = (list(cn) == list(rec_meta['cal']) and seed == ft.sb_seed(d, 'n25')
            and all(spec[k] == rs[k] for k in ('n', 'steps', 'lr', 'top', 'sb_unit')) and spec['unseen'] and not rs['unseen'])
    return bool(same)


# ============================================================================ GPU
def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rec_dir = Path(a.rec_dir).expanduser()
    logf = open(out / ('a25_%s_%s.txt' % (a.arm, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    if a.arm not in ARMS + ('R',):
        raise SystemExit('⛔ unknown arm %s' % a.arm)
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    draws = [0] if a.arm == 'R' else [int(x) for x in a.draws.split(',')]
    first = True
    for d in draws:
        f = out / (('R_%s_d%d.npz' % (a.dataset, d)) if a.arm == 'R' else ('Y_%s_%s_d%d.npz' % (a.arm, a.dataset, d)))
        if f.exists() and not a.limit:
            log('  %s %s draw %d: done before' % (a.arm, a.dataset, d))
            continue
        t_unit = time.time()
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        G.check_cls(S)
        nc, bg, real = S['nc'], S['bg'], S['real']
        ncp = max(nc, bg + 1)
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        U = sb.unseen_classes(real)
        seen = [c for c in real if c not in U]
        skip = [q for q in range(len(G.words)) if int(G.qidx[q]) in U]
        qs = [q for q in range(len(G.words)) if q not in skip]
        spec = ft.unit_spec(UNIT)
        seed = ft.sb_seed(d, spec['sb_unit']) + ft.SEED_OFFSET     # offset 0 = the recorded seed (held partitions vary it)
        cn = sb.cal_subset(S, spec['n'])
        zr = np.load(rec_dir / ('F_%s_d%d_n25.npz' % (a.dataset, d)))
        mr = json.loads(str(zr['meta']))
        pub = np.load(ft.PBD / ('pub_%s_d%d.npz' % (a.dataset, d)))
        if not check_unit(cn, spec, seed - ft.SEED_OFFSET, mr, d):     # G-unit on the recorded base seed
            raise SystemExit('⛔ G-unit: tiles / seed / recipe differ from the recorded FT(25) (%s draw %d)' % (a.dataset, d))
        if not (list(zr['ev']) == list(pub['ev']) == list(S['ev300'])):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from FT(25) / Stage B (%s draw %d)' % (a.dataset, d))
        if first:
            ft.gate_init(G, S, img_ev, log, 'G-init')
            first = False
        Hp = np.zeros((nc, nc, pc.NB), np.int64)
        for s in cn:
            Hp += pc.hist_of(*load_tile(S['files_cal'][s], kc))
        tau_P = zs.fit_u(Hp, U, bg, S['tau'])
        tau_A = np.full(nc, S['tau'])
        cal = cn[:a.limit] if a.limit else cn
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        log('  %s %s draw %d: never labelled %s (partition %d); %d calibration tiles (= FT(25)\'s), %d evaluation tiles; '
            'seed offset %d; G-unit ✅' % (a.arm, a.dataset, d, [S['rec']['classes'][c] for c in U], sb.UNSEEN_PART, len(cal),
                                          len(ev), ft.SEED_OFFSET))
        _, trained = ft.param_groups(G.sam, 0)
        snap_pub = ft.snapshot(trained)
        Tm, tmb, tmin, tmax = None, 0.0, None, None
        if a.arm == 'A':
            t_t = time.time()
            Tm = an.teacher_maps(G, cal, lambda s: sb.img_of(s, img_cal), qs)
            tv = list(Tm.values())
            tmin, tmax = min(float(v.float().min()) for v in tv), max(float(v.float().max()) for v in tv)
            if not all(bool(torch.isfinite(v.float()).all()) for v in tv) or tmin < 0 or tmax > 1.0 + 1e-3:
                raise SystemExit('⛔ G-teacher: teacher maps not finite in [0, 1] (%.4f .. %.4f)' % (tmin, tmax))
            tmb = sum(v.numel() * 2 for v in tv) / 2 ** 20
            log('    teacher: %d maps, %.0f MB, %.0f s; range %.4f .. %.4f' % (len(Tm), tmb, time.time() - t_t, tmin, tmax))
        torch.cuda.reset_peak_memory_stats()
        _, info = train_arm(a.arm, G, cal, lambda s: sb.img_of(s, img_cal), lambda s: load_tile(S['files_cal'][s], 1)[1],
                            spec, seed, U, skip, teacher=Tm, log=log, steps=3 if a.limit else None)
        info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
        info['teacher_mb'] = tmb
        lo = info['loss']
        if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
            ft.restore(trained, snap_pub)
            raise SystemExit('⛔ G-loss: the training loss did not fall (%s)' % lo)

        def stop(msg):
            ft.restore(trained, snap_pub)
            raise SystemExit(msg)
        # ---- calibration pass on the unit's tiles
        Hc = {}
        for s in cal:
            Lf, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
            Lp, gt = load_tile(S['files_cal'][s], kc)
            if Lf.shape != Lp.shape:
                stop('⛔ G-gt: calibration tile %s scores %s, cache %s' % (s, Lf.shape, Lp.shape))
            parts = {'X': Lf} if a.arm == 'R' else {'X': Lf, 'SX': zs.mix_rows(Lf, Lp, U)}
            if a.arm == 'FT':
                parts['E'] = zs.geo_ens(Lf, Lp, U)
            for k, L in parts.items():
                Hc[k] = Hc.get(k, 0) + pc.hist_of(L, gt)
        if a.arm == 'R':
            tau = dict(X=pc.fit(Hc['X'], bg))                      # the recorded FT(25) rule (nothing ignored)
        else:
            tau = {k: zs.fit_u(v, U, bg, S['tau']) for k, v in Hc.items()}
        # ---- evaluation pass
        keys = ['X'] if a.arm == 'R' else ['P', 'PA', 'X', 'SX', 'DX', 'OX'] + (['E'] if a.arm == 'FT' else [])
        conf = {k: [] for k in keys}
        csT = np.zeros((len(ev), len(zs.GAMMAS), nc, ncp), np.int64) if a.arm == 'FT' else None
        nU_p, nU_cs, n_all, sec = 0, np.zeros(len(zs.GAMMAS)), 0, []
        for i, s in enumerate(ev):
            Lf, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
            sec.append(dt)
            Lp, gt = load_tile(S['files_ev'][s], S['k'])
            if Lf.shape != Lp.shape or Lp.shape[1:] != gt.shape:
                stop('⛔ G-gt: %s scores %s, cache %s, gt %s' % (s, Lf.shape, Lp.shape, gt.shape))
            m, g = zs.labelled(gt)
            dX = zs.decide_grid(Lf, tau['X'], bg)[m]
            cX = zs.conf_from(g, dX, nc, ncp)
            if not np.array_equal(cX, sb.conf_of(pc.hist_of(Lf, gt), tau['X'], bg)):
                stop('⛔ G-px: %s tile %s: per-pixel decisions differ from the histogram route' % (a.dataset, s))
            conf['X'].append(cX)
            if a.arm == 'R':
                continue
            cPA = zs.conf_from(g, zs.decide_grid(Lp, tau_A, bg)[m], nc, ncp)
            if not np.array_equal(cPA, pub['P_A'][i]):
                stop('⛔ G-zero: %s tile %s: published decisions differ from the recorded P_A' % (a.dataset, s))
            aP = zs.decide_grid(Lp, tau_P, bg)
            dP = aP[m]
            Ls = zs.mix_rows(Lf, Lp, U)
            if not np.array_equal(Ls[U], Lp[U]):
                stop('⛔ G-scope: %s tile %s: never-labelled rows differ from the published scores' % (a.dataset, s))
            dS = zs.decide_grid(Ls, tau['SX'], bg)[m]
            cS = zs.conf_from(g, dS, nc, ncp)
            if not np.array_equal(cS, sb.conf_of(pc.hist_of(Ls, gt), tau['SX'], bg)):
                stop('⛔ G-px: %s tile %s: scope decisions differ from the histogram route' % (a.dataset, s))
            conf['P'].append(zs.conf_from(g, dP, nc, ncp))
            conf['PA'].append(cPA)
            conf['SX'].append(cS)
            conf['DX'].append(zs.conf_from(g, np.where(np.isin(dP, U), dP, dS), nc, ncp))
            conf['OX'].append(zs.conf_from(g, np.where(np.isin(g, U), dP, dS), nc, ncp))
            if a.arm == 'FT':
                conf['E'].append(zs.conf_from(g, zs.decide_grid(zs.geo_ens(Lf, Lp, U), tau['E'], bg)[m], nc, ncp))
                nU_p += int(np.isin(aP, U).sum())
                n_all += aP.size
                Rs = zs.rows16(Ls)
                for j, gm in enumerate(zs.GAMMAS):
                    aC = zs.decide_rows(Rs, tau['SX'], bg, zs.w_vec(nc, U, gm))
                    csT[i, j] = zs.conf_from(g, aC[m], nc, ncp)
                    nU_cs[j] += int(np.isin(aC, U).sum())
                if not np.array_equal(csT[i, 0], cS):
                    stop('⛔ G-px: %s tile %s: calibrated stacking at gamma 0 differs from scope' % (a.dataset, s))
        # ---- restore, G-restore, G-teacher
        if not ft.restore(trained, snap_pub):
            raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
        ft.gate_init(G, S, img_ev, log, 'G-restore')
        dmax = None
        if a.arm == 'A':
            T2 = an.teacher_maps(G, cal[:TEACH_TILES], lambda s: sb.img_of(s, img_cal), qs)
            dmax = max(float((T2[k].float() - Tm[k].float()).abs().max()) for k in T2)
            log('    G-teacher: recomputed on %d tiles, max |Δ| %.4f (limit %.2f) %s' % (
                len(cal[:TEACH_TILES]), dmax, TEACH_TOL, '✅' if dmax <= TEACH_TOL else '⛔'))
            if dmax > TEACH_TOL:
                raise SystemExit('⛔ G-teacher: the stored teacher is not the published model (max |Δ| %.4f)' % dmax)
            del Tm, T2
        if a.arm == 'R':
            land = sb.land_of(np.sum(conf['X'], 0), real)
            land_rec = sb.land_of(zr['FT_B'][:len(ev)].sum(0), real)
            ok = abs(land - land_rec) <= REP_TOL
            log("    G-rep' %s draw %d: the U25 code path with nothing ignored %.2f vs recorded FT(25) %.2f (%+.2f, limit %.1f) %s"
                % (a.dataset, d, land, land_rec, land - land_rec, REP_TOL, '✅' if ok else '⛔'))
            if a.limit:
                log('  smoke ok')
                return
            if not ok:
                raise SystemExit("⛔ G-rep': the reproduction is %+.2f from the recorded FT(25)" % (land - land_rec))
            info.update(exact_s_per_tile=float(np.mean(sec)))
            np.savez_compressed(f, ev=np.array(ev), X=np.stack(conf['X']), meta=json.dumps(dict(
                info=info, land=float(land), land_rec=float(land_rec), tau=list(map(float, tau['X'])), cal=cal)))
            continue
        extra = {}
        if a.arm == 'FT':
            share_p = nU_p / max(n_all, 1)
            shares = nU_cs / max(n_all, 1)
            jf = zs.pick_gamma(share_p, shares)
            conf['CSf'] = list(csT[:, jf])
            extra = dict(gamma_free=float(zs.GAMMAS[jf]), share_p=float(share_p), shares=list(map(float, shares)))
        mm = {k: zs.metrics(np.sum(v, 0), U, seen, real) for k, v in conf.items()}
        log('    %s %s draw %d (U / Lab / H): %s; %.0f min' % (
            a.arm, a.dataset, d, ', '.join('%s %.2f/%.2f/%.2f' % (k, v['U'], v['Lab'], v['H']) for k, v in mm.items()),
            (time.time() - t_unit) / 60))
        if a.limit:
            log('  smoke ok')
            return
        info.update(exact_s_per_tile=float(np.mean(sec)), teacher_check=dmax, teacher_range=[tmin, tmax])
        np.savez_compressed(f, ev=np.array(ev), **{k: np.stack(v) for k, v in conf.items()},
                            meta=json.dumps(dict(arm=a.arm, info=info, unit=UNIT, seed=seed,
                                                 tau={k: list(map(float, v)) for k, v in dict(tau, P=tau_P).items()},
                                                 U=U, seen=seen, real=real, bg=bg, nc=nc, classes=S['rec']['classes'],
                                                 cal=cal, words=G.words, spec=spec, **extra)))
    log('ANCHOR25 %s %s DONE' % (a.arm, a.dataset))


# ============================================================================ file check (CPU)
def cmd_filecheck(a):
    rec_dir = Path(a.rec_dir).expanduser()
    for ds in a.datasets.split(','):
        for d in ft.DRAWS:
            fr, fp = rec_dir / ('F_%s_d%d_n25.npz' % (ds, d)), ft.PBD / ('pub_%s_d%d.npz' % (ds, d))
            for p in (fr, fp):
                if not p.is_file():
                    raise SystemExit('⛔ missing %s' % p)
            r, p = np.load(fr), np.load(fp)
            mr = json.loads(str(r['meta']))
            S = pc.selection(ds, draw=d)
            spec = ft.unit_spec(UNIT)
            if not check_unit(sb.cal_subset(S, spec['n']), spec, ft.sb_seed(d, spec['sb_unit']), mr, d):
                raise SystemExit('⛔ G-unit: %s draw %d: the U25 unit differs from the recorded FT(25)' % (ds, d))
            if not (list(r['ev']) == list(p['ev']) == list(S['ev300'])):
                raise SystemExit('⛔ G-sub: %s draw %d: FT(25) / Stage B evaluation tiles differ' % (ds, d))
            print('  %s draw %d: U25 = recorded FT(25) tiles (in order), seed %d, %d steps; never labelled %s'
                  % (ds, d, ft.sb_seed(d, 'n25'), spec['steps'], [S['rec']['classes'][c] for c in sb.unseen_classes(S['real'])]))
    print('ANCHOR25-FILECHECK PASS')


# ============================================================================ scorecard (CPU)
def load_ds(d_out, ds, rec_dir=REC):
    """Per draw: P, PA, FT (+ SFT, DFT, OFT = O, E, CSf), N (+ SN, DN, ON), A (+ SA, DA, OA), F25 (recorded FT(25))."""
    draws = []
    for d in ft.DRAWS:
        fy = Path(d_out).expanduser() / ('Y_FT_%s_d%d.npz' % (ds, d))
        if not fy.is_file():
            return None
        y = dict(np.load(fy))
        meta = json.loads(str(y['meta']))
        u = dict(ev=y['ev'], meta=meta, P=y['P'], PA=y['PA'], FT=y['X'], SFT=y['SX'], DFT=y['DX'], OFT=y['OX'],
                 E=y['E'], CSf=y['CSf'], info_FT=meta['info'], gamma=meta.get('gamma_free'))
        fr = Path(rec_dir).expanduser() / ('F_%s_d%d_n25.npz' % (ds, d))
        if fr.is_file():
            r = np.load(fr)
            if list(r['ev'][:len(y['ev'])]) != list(y['ev']):
                raise SystemExit('⛔ G-sub: %s draw %d: FT(25) tiles differ' % (ds, d))
            u['F25'] = r['FT_B'][:len(y['ev'])]
        for arm in ('N', 'A'):
            fa = Path(d_out).expanduser() / ('Y_%s_%s_d%d.npz' % (arm, ds, d))
            if not fa.is_file():
                continue
            z = dict(np.load(fa))
            mz = json.loads(str(z['meta']))
            if list(z['ev']) != list(y['ev']) or mz['U'] != meta['U'] or list(mz['cal']) != list(meta['cal']):
                raise SystemExit('⛔ G-same: %s %s draw %d differs from FT_U25 (tiles or classes)' % (arm, ds, d))
            if not (np.array_equal(z['P'], y['P']) and np.array_equal(z['PA'], y['PA'])):
                raise SystemExit('⛔ G-pub: %s %s draw %d: P differs between arms' % (arm, ds, d))
            for k, v in (('X', arm), ('SX', 'S' + arm), ('DX', 'D' + arm), ('OX', 'O' + arm)):
                u[v] = z[k]
            u['info_' + arm] = mz['info']
        draws.append(u)
    return draws


def score_ds(ds, draws):
    m0 = draws[0]['meta']
    U, seen, real = m0['U'], m0['seen'], m0['real']
    order = ('P', 'PA', 'F25', 'FT', 'SFT', 'DFT', 'OFT', 'E', 'CSf', 'N', 'SN', 'DN', 'ON', 'A', 'SA', 'DA', 'OA')
    arms = [k for k in order if all(k in z for z in draws)]
    per = {A: [zs.metrics(z[A].sum(0), U, seen, real) for z in draws] for A in arms}
    mean = {A: {k: float(np.mean([x[k] for x in v])) for k in KEYS} for A, v in per.items()}
    gain = mean['FT']['Lab'] - mean['P']['Lab']
    kept = {A: ((mean[A]['Lab'] - mean['P']['Lab']) / gain if gain > 0 else None) for A in mean}
    Bn = B_FIXED.get(ds, 'CSf')
    Bk = B_KEY[Bn]
    ci = {}
    pairs = [('FT', 'P', 'U'), ('OFT', 'FT', 'H'), ('SA', 'FT', 'H'), ('SA', 'P', 'H'), ('SA', 'N', 'H'),
             (('SA', Bk, 'H')), ('SA', 'FT', 'U'), ('SA', 'FT', 'Lab'), ('A', 'FT', 'H'), ('A', 'N', 'H'),
             ('SN', 'FT', 'H'), ('N', 'FT', 'H'), ('SFT', 'FT', 'H'), ('FT', 'F25', 'Lab')]
    for a_, b_, k in pairs:
        if a_ in arms and b_ in arms:
            ci['%s|%s|%s' % (a_, b_, k)] = zs.diff_m(ds, draws, a_, b_, k)
    best = None
    if 'N' in arms and Bk in arms:
        best = 'N' if mean['N']['H'] >= mean[Bk]['H'] else Bk     # max(N, B) by mean H (amendment A1)
        if 'SA' in arms:
            ci['SA|maxNB|H'] = zs.diff_m(ds, draws, 'SA', best, 'H')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per_class = {A: [float(x) if np.isfinite(x) else None for x in
                         np.nanmean([sb.iou_batch(z[A].sum(0)[None].astype(float))[0] for z in draws], 0)]
                     for A in arms}
    pooled = {A: sum(z[A].sum(0).astype(float) for z in draws) for A in arms}
    fl = {A: flow(pooled[A], U, real, m0['bg']) for A in arms if A in ('P', 'FT', 'N', 'A', 'SA', 'SN', 'SFT')}
    cost = {}
    for arm in ARMS:
        if all(('info_' + arm) in z for z in draws):
            inf = [z['info_' + arm] for z in draws]
            cost[arm] = dict(s_per_step=float(np.mean([x['s_per_step'] for x in inf])),
                             exact=float(np.mean([x['exact_s_per_tile'] for x in inf])),
                             peak_mb=float(np.max([x['peak_mb'] for x in inf])),
                             teacher_mb=float(np.max([x.get('teacher_mb') or 0.0 for x in inf])),
                             loss=[x['loss'] for x in inf])
    return dict(classes=m0['classes'], U=U, seen=seen, real=real, arms=arms, mean=mean, per_draw=per, gain=gain,
                kept=kept, B=Bn, Bkey=Bk, maxNB=best, ci=ci, per_class=per_class, flow=fl, cost=cost,
                gamma=[z.get('gamma') for z in draws])


def room(res):
    """G-room (hard stop, ceiling first): losing = FT_U25 - P on U < LOSE; O - FT_U25 on H >= ROOM on >= 2 of them."""
    lose = [d for d in DATASETS if d in res and res[d]['mean']['FT']['U'] - res[d]['mean']['P']['U'] < LOSE]
    rich = [d for d in lose if res[d]['mean']['OFT']['H'] - res[d]['mean']['FT']['H'] >= ROOM]
    ok = len(res) == len(DATASETS) and len(lose) >= 2 and len(rich) >= 2
    return dict(ok=bool(ok), L=lose, rich=rich, complete=len(res) == len(DATASETS),
                line={d: dict(FT_P_U=res[d]['mean']['FT']['U'] - res[d]['mean']['P']['U'],
                              O_FT_H=res[d]['mean']['OFT']['H'] - res[d]['mean']['FT']['H']) for d in res})


def signs200(path=REC200):
    r = json.loads(Path(path).read_text())['per']
    return {d: float(np.sign(r[d]['mean']['SA']['H'] - r[d]['mean']['N']['H'])) for d in r}


def predictions(res, rm, s200):
    L = rm['L']
    need = math.ceil(0.75 * len(L)) if L else 0
    have = all(d in res and all(k in res[d]['arms'] for k in ('SA', 'N')) for d in DATASETS)
    ci = lambda x: '%+.2f [%+.2f, %+.2f]' % x  # noqa: E731
    f2 = lambda x: 'n/a' if x is None else '%.2f' % x  # noqa: E731
    if not rm['ok']:
        return [(k, s_, '(not run: G-room stopped the run)', '—', None)
                for k, s_ in (('Q1', '⭐'), ('Q2', '⭐'), ('Q3', ''), ('Q4', ''), ('Q5', ''))]
    if not have:
        return [(k, s_, '(arms N and A not complete on all five datasets)', '—', None)
                for k, s_ in (('Q1', '⭐'), ('Q2', '⭐'), ('Q3', ''), ('Q4', ''), ('Q5', ''))]
    P = []
    q1 = {d: res[d]['ci']['SA|FT|H'] for d in L}
    P.append(('Q1', '⭐', 'anchor + scope repairs the damage: SA − FT_U25 on H ≥ +%.1f, interval above 0, on ≥ %d of the '
              '%d losing datasets (⌈¾·|L|⌉)' % (BAR1, need, len(L)), ', '.join('%s %s' % (d, ci(x)) for d, x in q1.items()),
              sum(x[0] >= BAR1 and x[1] > 0 for x in q1.values()) >= need))
    q2 = {d: res[d]['ci']['SA|maxNB|H'] for d in L}
    P.append(('Q2', '⭐', 'and beats the known remedies: SA − max(N_U25, B) on H > 0, interval above 0, on ≥ %d of %d'
              % (need, len(L)), ', '.join('%s %s (max = %s)' % (d, ci(x), res[d]['maxNB'] if res[d]['maxNB'] == 'N'
                                                              else 'B ' + res[d]['B']) for d, x in q2.items()),
              sum(x[0] > 0 and x[1] > 0 for x in q2.values()) >= need))
    P.append(('Q3', '', 'it keeps the labelled gain: kept(SA) ≥ %.1f on ≥ 4 of 5 (undefined = not kept)' % KEPT3,
              ', '.join('%s %s' % (d, f2(res[d]['kept']['SA'])) for d in DATASETS),
              sum(res[d]['kept']['SA'] is not None and res[d]['kept']['SA'] >= KEPT3 for d in DATASETS) >= 4))
    q4 = {d: (res[d]['mean']['SA']['H'] - res[d]['mean']['FT']['H'], res[d]['mean']['SA']['H'] - res[d]['mean']['P']['H'])
          for d in DATASETS}
    P.append(('Q4', '', 'it never hurts: SA − FT_U25 on H ≥ %.1f and SA − P on H ≥ 0 on 5 of 5' % Q4_FT,
              ', '.join('%s %+.2f / %+.2f' % (d, x, y) for d, (x, y) in q4.items()),
              all(x >= Q4_FT and y >= 0 for x, y in q4.values())))
    q5 = {d: float(np.sign(res[d]['mean']['SA']['H'] - res[d]['mean']['N']['H'])) for d in DATASETS}
    P.append(('Q5', '', '25 behaves like 200: sign of SA − N on H equals the 200-tile sign on ≥ 4 of 5',
              ', '.join('%s %+.2f (200: %s)' % (d, res[d]['mean']['SA']['H'] - res[d]['mean']['N']['H'],
                                                 '+' if s200[d] > 0 else '−') for d in DATASETS),
              sum(q5[d] == s200[d] for d in DATASETS) >= 4))
    return P


def branch(P, rm):
    ok = {k: o for k, _, _, _, o in P}
    if not rm['complete']:
        return ['Pending: FT_U25 is not scored on all five datasets.']
    if not rm['ok']:
        return ['G-room stops the run: at 25 tiles fine-tuning does not damage never-labelled classes enough to need a '
                'remedy (losing %s; room ≥ +%.1f on %s). The anchor stays a 200-tile result.'
                % (rm['L'] or 'none', ROOM, rm['rich'] or 'none')]
    if ok['Q1'] is None:
        return ['Pending: arms N and A are not scored on all five datasets.']
    q2 = 'Q2 ✅' if ok['Q2'] else 'Q2 ⛔'
    if ok['Q1'] and ok['Q4']:
        return ['Q1 ✅ Q4 ✅ (%s): "fine-tune on the labelled words, anchor the rest, scope at inference" is the recipe at '
                '25 tiles; the method sentence names ZiRa / DitHub / MiB / TEST as the parts it combines and claims only '
                '"anchor restricted to never-labelled pixels + scope, measured at 25 and 200 tiles".' % q2]
    if ok['Q1']:
        return ['Q1 ✅ Q4 ⛔ (%s): reported per dataset; no general recipe.' % q2]
    return ['Q1 ⛔: the anchor does not carry to 25 tiles; both budgets are reported.']


def collect(d_out, rec_dir=REC):
    res = {}
    for ds in DATASETS:
        dr = load_ds(d_out, ds, rec_dir)
        if dr is not None:
            res[ds] = score_ds(ds, dr)
    return res


def cmd_room(a):
    res = collect(a.dir, a.rec_dir)
    rm = room(res)
    for d, v in rm['line'].items():
        print('  %s: FT_U25 − P on U %+.2f%s; O − FT_U25 on H %+.2f' % (
            d, v['FT_P_U'], ' (losing)' if d in rm['L'] else '', v['O_FT_H']))
    print('ANCHOR25-ROOM', 'PASS' if rm['ok'] else ('STOP' if rm['complete'] else 'INCOMPLETE'),
          'L=%s rich=%s' % (','.join(rm['L']) or '-', ','.join(rm['rich']) or '-'))


def cmd_card(a):
    res = collect(a.dir, a.rec_dir)
    rm = room(res)
    P = predictions(res, rm, signs200())
    mk = lambda o: '⏳ pending' if o is None else ('✅' if o else '⛔')  # noqa: E731
    ci = lambda x: '%+.2f [%+.2f, %+.2f]' % x  # noqa: E731
    f2 = lambda x: '—' if x is None else '%.2f' % x  # noqa: E731
    Lm = ['# Anchor + scope at 25 labelled tiles (phase 2): scorecard (prereg/predict_sam3ft_anchor25.md, amendment A1)',
          '', 'Generated by `scripts/sam3ft_anchor25.py card`. Unit U25: the recorded FT(25) tiles, order and seed, 250 '
          'steps, a fixed third of the real classes never labelled. EV300 tiles (UAVid 70 frames); mean of three draws; '
          'intervals: 95% scene bootstrap, draw-paired. U = never-labelled mIoU, Lab = labelled land-cover mIoU, H = '
          'their harmonic mean. Arms: P published (tau by the unit\'s rule on the 25 tiles), PA published tau, F25 the '
          'recorded FT(25) (nothing ignored, descriptive), FT fine-tuned with the never-labelled classes ignored, '
          'S·/D·/O· scope / deferral / bound (peeking) on that arm, E and CSf phase 0\'s label-free remedies on FT, N '
          'negatives, A anchor, SA anchor + scope (the method, fixed in advance). B = the 200-tile record\'s best '
          'label-free arm per dataset.', '',
          '**G-room (hard stop, ceiling first):** %s; losing (FT_U25 − P on U < %.1f): %s; O − FT_U25 on H ≥ +%.1f: %s.'
          % ('✅ pass' if rm['ok'] else ('⛔ STOP' if rm['complete'] else '⏳'), LOSE, ', '.join(rm['L']) or 'none', ROOM,
             ', '.join(rm['rich']) or 'none'), '',
          '| dataset | FT_U25 − P on U | O − FT_U25 on H |', '|---|---|---|']
    Lm += ['| %s | %+.2f | %+.2f |' % (d, v['FT_P_U'], v['O_FT_H']) for d, v in rm['line'].items()]
    Lm += ['', '| | | prediction | measured | |', '|---|---|---|---|---|']
    Lm += ['| %s | %s | %s | %s | %s |' % (k, s_, p, m, mk(o)) for k, s_, p, m, o in P]
    Lm += ['', '**Branch:**', ''] + ['- ' + b for b in branch(P, rm)]
    for ds, r in res.items():
        Lm += ['', '## %s (never labelled: %s; B = %s; CSf γ per draw %s)' % (
            ds, ', '.join(r['classes'][c] for c in r['U']), r['B'], ' / '.join(f2(g) for g in r['gamma'])), '',
            '| arm | U | Lab | H | land | full | kept |', '|---|---|---|---|---|---|---|']
        for A in r['arms']:
            mm = r['mean'][A]
            Lm.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s |' % (
                A, mm['U'], mm['Lab'], mm['H'], mm['land'], mm['full'], f2(r['kept'][A])))
        Lm.append('')
        for k, x in r['ci'].items():
            a_, b_, m_ = k.split('|')
            Lm.append('- %s − %s on %s: %s' % (a_, 'max(N, B) = ' + str(r['maxNB']) if b_ == 'maxNB' else b_, m_, ci(x)))
        Lm.append('- never-labelled pixels (%, pooled): ' + '; '.join(
            '%s kept %.1f / to labelled %.1f / discarded %.1f' % (A, f['kept'], f['to_labelled'], f['discarded'])
            for A, f in r['flow'].items()))
        cols = [A for A in ('P', 'F25', 'FT', 'SFT', 'OFT', r['Bkey'], 'N', 'A', 'SA', 'DA') if A in r['arms']]
        cols = list(dict.fromkeys(cols))
        Lm += ['', '| class | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]
        for i in r['real']:
            Lm.append('| %s%s | %s |' % (r['classes'][i], ' (never labelled)' if i in r['U'] else '',
                                         ' | '.join(f2(r['per_class'][A][i]) for A in cols)))
        for arm, co in r['cost'].items():
            Lm.append('')
            Lm.append('Cost %s: %.2f s per training step, %.2f s per tile scored, peak %.0f MB GPU, teacher %.0f MB RAM; '
                      'loss first → last per draw: %s.' % (arm, co['s_per_step'], co['exact'], co['peak_mb'],
                                                           co['teacher_mb'], ', '.join('%.4f → %.4f' % (lo[0], lo[-1])
                                                                                       for lo in co['loss'])))
    md = '\n'.join(Lm) + '\n'
    print(md)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(md)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, room=rm, predictions=[
            dict(id=k, star=s_, prediction=p, measured=m, ok=o) for k, s_, p, m, o in P]), indent=1, default=float))


# ============================================================================ self-test (CPU)
def selftest(_a):
    import copy
    import torch
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    # 1 the unit
    sp, s25 = ft.unit_spec(UNIT), ft.unit_spec('n25')
    check(sp == dict(n=25, steps=s25['steps'], lr=1.0, top=0, unseen=True, sb_unit='n25') and s25['steps'] == 250
          and ft.sb_seed(1, sp['sb_unit']) == ft.sb_seed(1, 'n25') != ft.sb_seed(1, 'U'),
          'U25 = FT(25)\'s tiles, steps, recipe and seed, with the never-labelled third')
    rm_ = dict(cal=['b', 'a', 'c'], spec=dict(s25))
    check(check_unit(['b', 'a', 'c'], sp, ft.sb_seed(2, 'n25'), rm_, 2)
          and not check_unit(['a', 'b', 'c'], sp, ft.sb_seed(2, 'n25'), rm_, 2)
          and not check_unit(['b', 'a', 'c'], sp, ft.sb_seed(2, 'U'), rm_, 2)
          and not check_unit(['b', 'a', 'c'], dict(sp, steps=1000), ft.sb_seed(2, 'n25'), rm_, 2),
          'G-unit: tile order, seed and steps must equal the recorded FT(25)')
    # 2 training equivalences on phase 1's toy SAM
    Toy, G, imgs, gts, saved = an._toy_setup()
    try:
        tiles = sorted(imgs)
        spec = dict(top=0, steps=4, lr=1.0)
        idir = lambda s: s  # noqa: E731
        raw = lambda s: gts[s]  # noqa: E731
        U, skip = [2], [2]
        torch.manual_seed(11)
        base = Toy().eval()

        def run(fn, *args, **kw):
            G.sam = copy.deepcopy(base)
            fn(*args, **kw)
            return {n: p.detach().clone() for n, p in G.sam.named_parameters()}

        def same(x, y):
            return all(torch.equal(x[k], y[k]) for k in x)
        wR = run(train_arm, 'R', G, tiles, idir, raw, spec, 5, U, skip)
        w0 = run(ft.train_ft, G, tiles, idir, raw, spec, 5, ignore=[], skip=[], log=None)
        check(same(wR, w0) and any(not torch.equal(wR[k], base.state_dict()[k]) for k in wR),
              'ignore set empty: the U25 call = train_ft of the recorded n25 unit, bit for bit (weights moved)')
        wF = run(train_arm, 'FT', G, tiles, idir, raw, spec, 5, U, skip)
        wF0 = run(an.train_ft_anchor, G, tiles, idir, raw, spec, 5, ignore=U, skip=skip, log=None)
        check(same(wF, wF0) and not same(wF, wR), 'anchor off: A\'s loop = FT_U25 bit for bit (and FT_U25 ≠ R)')
        G.sam = copy.deepcopy(base)
        Tm = an.teacher_maps(G, tiles, idir, [0, 1, 3])
        Tz = {k: torch.zeros_like(v) for k, v in Tm.items()}
        wN = run(train_arm, 'N', G, tiles, idir, raw, spec, 5, U, skip)
        wAz = run(train_arm, 'A', G, tiles, idir, raw, spec, 5, U, skip, teacher=Tz)
        wA = run(train_arm, 'A', G, tiles, idir, raw, spec, 5, U, skip, teacher=Tm)
        check(same(wN, wAz) and not same(wN, wF), 'zero teacher: A = N bit for bit (and N ≠ FT_U25)')
        check(not same(wA, wN), 'a real teacher changes training (A ≠ N)')
        stops = []
        for arm, kw in (('FT', dict(U=[], skip=[])), ('A', dict(U=U, skip=[]))):
            try:
                run(train_arm, arm, G, tiles, idir, raw, spec, 5, teacher=Tm, **kw)
                stops.append(False)
            except SystemExit:
                stops.append(True)
        check(all(stops), 'an empty never-labelled set, or a never-labelled word in training, stops the run')
        # amendment A3: a first tile with only never-labelled pixels is a no-op step, not a G-grad stop
        s0 = tiles[ft.tile_seq(len(tiles), spec['steps'], 5)[0]]
        g2 = dict(gts)
        g2[s0] = np.where(gts[s0] > 0, U[0] + 1, 0)
        G.sam = copy.deepcopy(base)
        _, inf2 = train_arm('FT', G, tiles, idir, lambda s: g2[s], spec, 5, U, skip)
        G.sam = copy.deepcopy(base)
        try:      # one step on the empty tile: it stops (no labelled step at all), after a step that must change nothing
            train_arm('FT', G, tiles, idir, lambda s: g2[s], spec, 5, U, skip, steps=1)
        except SystemExit:
            pass
        noop = all(torch.equal(p.detach(), base.state_dict()[n]) for n, p in G.sam.named_parameters())
        check(inf2['empty_steps'] >= 1 and inf2['first_grad'] is not None and noop,
              'A3: an empty first tile is a no-op step (weights unchanged), G-grad checks the first labelled step')
        try:
            G.sam = copy.deepcopy(base)
            train_arm('FT', G, tiles, idir, lambda s: np.where(gts[s] > 0, U[0] + 1, 0), spec, 5, U, skip)
            check(False, 'A3: no labelled pixel in any step must stop at G-grad')
        except SystemExit as e:
            check('G-grad' in str(e), 'A3: no labelled pixel in any step stops at G-grad')
    finally:
        pc.load_image, pc.surrogate = saved
    # 3 scorecard logic on fake units
    rng = np.random.default_rng(1)

    def conf(bu, bl):
        C = rng.integers(50, 100, (12, 4, 4)).astype(np.int64)
        for c in range(4):
            C[:, c, c] += 300 + (bu if c == 2 else bl)
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    old = sb.SCENE.get('selftest')
    sb.SCENE['selftest'] = dict(scene_re=r'^(\d+)_')
    meta = dict(U=[2], seen=[1, 3], real=[1, 2, 3], bg=0, nc=4, classes=['bg', 'a', 'b', 'c'], cal=['t'])
    info = dict(s_per_step=1.0, exact_s_per_tile=1.0, peak_mb=1.0, teacher_mb=1.0, loss=[1.0, 0.5])

    def world(ft_u, sa=(200, 200), n=(150, 60), b=(150, 150), o=(250, 200), p=(200, 0)):
        rng.bit_generator.state = np.random.default_rng(1).bit_generator.state
        out = []
        for _ in ft.DRAWS:
            out.append(dict(ev=ev, meta=meta, P=conf(*p), PA=conf(*p), F25=conf(0, 210), FT=conf(ft_u, 200),
                            SFT=conf(190, 195), DFT=conf(*b), OFT=conf(*o), E=conf(*b), CSf=conf(*b), N=conf(*n),
                            SN=conf(*n), DN=conf(*n), ON=conf(*n), A=conf(*sa), SA=conf(*sa), DA=conf(*sa), OA=conf(*sa),
                            info_FT=info, info_N=info, info_A=info, gamma=0.5))
        return out
    s200 = dict(loveda=-1.0, potsdam=-1.0, vaihingen=-1.0, uavid=1.0, dlrsd=1.0)
    r_good = score_ds('selftest', world(0))
    check(r_good['Bkey'] in ('CSf', 'DFT', 'E') and r_good['maxNB'] in ('N', r_good['Bkey'])
          and abs(r_good['kept']['SA'] - (r_good['mean']['SA']['Lab'] - r_good['mean']['P']['Lab'])
                  / (r_good['mean']['FT']['Lab'] - r_good['mean']['P']['Lab'])) < 1e-12
          and r_good['ci']['SA|FT|H'][0] > 1.0 and r_good['ci']['SA|FT|H'][1] > 0,
          'kept, max(N, B) and the SA − FT interval on fake units')
    check([B_KEY[B_FIXED[d]] for d in DATASETS] == ['CSf', 'DFT', 'CSf', 'E', 'E'],
          'B per dataset: LoveDA/Vaihingen CSf, Potsdam deferral, UAVid/DLRSD E')
    allgood = {d: dict(r_good) for d in DATASETS}
    rm = room(allgood)
    check(rm['ok'] and rm['L'] == DATASETS, 'G-room passes where FT loses never-labelled classes and O has room')
    Pq = predictions(allgood, rm, dict(s200, loveda=1.0, potsdam=1.0, vaihingen=1.0))
    okd = {k: o for k, _, _, _, o in Pq}
    check(okd == dict(Q1=True, Q2=True, Q3=True, Q4=True, Q5=True) and 'is the recipe' in branch(Pq, rm)[0],
          'predictions and branch where the recipe works')
    r_safe = score_ds('selftest', world(200))          # FT keeps never-labelled classes: nothing to protect
    rm2 = room({d: dict(r_safe) for d in DATASETS})
    check(not rm2['ok'] and rm2['complete'] and rm2['L'] == [] and 'G-room stops' in branch(
        predictions({d: r_safe for d in DATASETS}, rm2, s200), rm2)[0], 'G-room stops where FT does not lose')
    mix = {d: dict(r_good if d in ('loveda', 'potsdam', 'vaihingen') else r_safe) for d in DATASETS}
    rm3 = room(mix)
    bad_sa = score_ds('selftest', world(0, sa=(0, 200)))       # SA does not repair on one losing dataset
    mix2 = dict(mix, vaihingen=bad_sa)
    P3 = predictions(mix2, room(mix2), s200)
    check(rm3['L'] == ['loveda', 'potsdam', 'vaihingen'] and {k: o for k, _, _, _, o in P3}['Q1'] is False,
          'Q1 needs ⌈¾·3⌉ = 3 of 3 losing datasets (2 of 3 fails)')
    check({k: o for k, _, _, _, o in predictions(allgood, rm, s200)}['Q5'] is False,
          'Q5 compares the sign of SA − N with the 200-tile sign')
    hurt = score_ds('selftest', world(0, sa=(100, 0)))       # SA below FT and P on H, kept low
    P5 = predictions(dict(allgood, uavid=hurt), room(dict(allgood, uavid=hurt)), s200)
    check({k: o for k, _, _, _, o in P5}['Q4'] is False and {k: o for k, _, _, _, o in P5}['Q3'] is True,
          'Q4 fails if SA is below FT on one dataset; Q3 needs 4 of 5')
    below_p = score_ds('selftest', world(0, sa=(0, 200), p=(400, 150)))   # SA = FT, but P better than both on H
    P6 = predictions(dict(allgood, uavid=below_p), room(dict(allgood, uavid=below_p)), s200)
    d6 = below_p['mean']
    check(d6['SA']['H'] - d6['FT']['H'] >= Q4_FT and d6['SA']['H'] < d6['P']['H']
          and {k: o for k, _, _, _, o in P6}['Q4'] is False, 'Q4 fails if SA is below P alone (SA − FT ≥ %.1f)' % Q4_FT)
    part = {d: dict(r_good, arms=[x for x in r_good['arms'] if x not in ('A', 'SA', 'DA', 'OA')]) for d in DATASETS}
    check(all(o is None for *_, o in predictions(part, room(part), s200)) and 'Pending' in branch(
        predictions(part, room(part), s200), room(part))[0], 'arms N/A missing: predictions pending')
    four = {d: r_good for d in DATASETS[:4]}
    check(not room(four)['complete'] and 'Pending' in branch(predictions(four, room(four), s200), room(four))[0],
          'fewer than five datasets: G-room pending')
    if old is None:
        sb.SCENE.pop('selftest')
    print('SAM3FT-ANCHOR25-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--arm', required=True, choices=list(ARMS) + ['R'])
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal')
    p.add_argument('--out', required=True)
    p.add_argument('--rec-dir', default=str(REC))
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('filecheck')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p.add_argument('--rec-dir', default=str(REC))
    for name in ('room', 'card'):
        p = sp.add_parser(name)
        p.add_argument('--dir', required=True)
        p.add_argument('--rec-dir', default=str(REC))
        if name == 'card':
            p.add_argument('--md')
            p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card, 'room': cmd_room, 'filecheck': cmd_filecheck}[a.cmd](a)


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        main()
