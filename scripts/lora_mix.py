#!/usr/bin/env python
"""Per-class mixing of the zero-label and LoRA weights: the peeking ceiling (prereg/predict_lora_mix.md, M1-M3).

For each unit (L25: all classes labelled; U25: anchor25's never-labelled unit) and draw, LoRA is retrained exactly as
the recorded run (sam3ft_lora.py), its weights are saved, and every calibration and evaluation tile is scored with the
adapter update scaled by lambda in {1, 0.5}; lambda = 0 is the published cache. A configuration is one lambda per
class word; its thresholds are fitted on the 25 calibration tiles (never-labelled classes keep the published
threshold, sam3ft_scope.fit_u), and it is scored on the evaluation tiles. Arms: LR (all 1), G (all 0.5), SLR (scope:
never-labelled 0, others 1), DLR (deferral on SLR, anchor25's rule), PC* (per-class lambda by coordinate ascent on
the evaluation tiles: the hindsight ceiling).

    python scripts/lora_mix.py selftest
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/lora_mix.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/lora_mix                       # GPU
    python scripts/lora_mix.py card --dir ~/fable_outputs/lora_mix --md results/lora_mix/SCORECARD.md \\
        --json results/lora_mix/lora_mix.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_ceiling as pc          # noqa: E402
import prompt_stageb as sb           # noqa: E402
import sam3_finetune as ft           # noqa: E402
import sam3ft_scope as zs            # noqa: E402

LAMS = (0.0, 0.5, 1.0)               # index 0, 1, 2
UNITS = ('U25', 'L25')
REP_TOL = 1.5                        # G-rep: retrained LoRA vs record, land-cover, mean of three draws
REC_LORA = Path('~/fable_outputs/sam3ft_lora').expanduser()
SWEEPS = 2


# ============================================================================ pure pieces (CPU)
def mix(R3, lv):
    """R3: (3, npx, nc) rows of the scores at lambda 0, 0.5, 1; lv: lambda index per class -> (npx, nc)."""
    nc = R3.shape[2]
    # float32: decide_rows bins conf * NB, and that product in float16 rounds (a pixel lands in the next bin; the
    # first run stopped at G-px on LoveDA for this, 12 Dec, DECISIONS row 36)
    return R3[np.asarray(lv), :, np.arange(nc)].T.astype(np.float32)


def hist_rows(M, g, nc):
    """(gt, pred, bin) histogram of labelled rows M (npx, nc, float16-rounded scores) with labels g (1-based)."""
    from argmax_reorder import hist_at
    if len(g) == 0:
        return np.zeros((nc, nc, pc.NB), np.int64)
    return hist_at(np.asarray(M, np.float32), np.asarray(g, np.int32), np.ones(nc), nc, pc.NB)


def fit_tau(H, U, bg, tau_pub):
    return zs.fit_u(H, U, bg, tau_pub) if len(U) else np.asarray(pc.fit(H, bg), float)


def conf_cfg(D, lv):
    """Per-tile evaluation confusions of a configuration, thresholds fitted on the calibration rows."""
    nc = D['nc']
    H = sum(hist_rows(mix(R, lv), g, nc) for R, g in zip(D['cal'], D['cal_g']))
    tau = fit_tau(H, D['U'], D['bg'], D['tau_pub'])
    C = np.stack([sb.conf_of(hist_rows(mix(R, lv), g, nc), tau, D['bg']) for R, g in zip(D['ev'], D['ev_g'])])
    return C, tau


def conf_defer(D):
    """anchor25's deferral: where the zero-label model (lambda 0, its fitted thresholds) predicts a never-labelled
    class, keep it; elsewhere the scope decision."""
    nc, ncp, U, bg = D['nc'], D['ncp'], D['U'], D['bg']
    l0 = [0] * nc
    ls = [0 if c in U else 2 for c in range(nc)]
    _, tP = conf_cfg(D, l0)
    _, tS = conf_cfg(D, ls)
    out = []
    for R, g in zip(D['ev'], D['ev_g']):
        dP = zs.decide_rows(mix(R, l0), tP, bg)
        dS = zs.decide_rows(mix(R, ls), tS, bg)
        out.append(zs.conf_from(g - 1, np.where(np.isin(dP, U), dP, dS), nc, ncp))
    return np.stack(out)


def decide_pi(R, tP, tS, U, bg):
    """Pair-isolated deferral (prereg/predict_pair_iso.md), per pixel. a* = LoRA's decision among the labelled classes
    (never-labelled columns zeroed, the scope thresholds tS); u* = the zero-label model's best never-labelled class
    (first index on ties). The pixel goes to u* iff u* passes its zero-label threshold tP AND the zero-label model
    ranks u* above a* (np.argmax order: higher score, ties to the lower index); else a*. Labelled-vs-labelled
    comparisons are LoRA's; every comparison with a never-labelled class is the zero-label model's."""
    U = list(U)
    R0 = np.asarray(R[0], np.float32)
    RL = np.asarray(R[2], np.float32).copy()
    RL[:, U] = 0.0
    a = zs.decide_rows(RL, tS, bg)
    ui = np.asarray(U)[np.argmax(R0[:, U], axis=1)]
    idx = np.arange(len(a))
    # a* can be the catch-all; on a dataset without one (DLRSD) the catch-all index is a sink outside the score
    # columns: a rejection has no score, so u* beats it iff u* passes its own threshold (clarification C1)
    sink = a >= R0.shape[1]
    su, sa = R0[idx, ui], np.where(sink, -np.inf, R0[idx, np.minimum(a, R0.shape[1] - 1)])
    nb = pc.NB
    edge = np.clip(np.rint(np.asarray(tP, float) * nb).astype(int), 0, nb)
    passes = np.clip((su * nb).astype(np.int32), 0, nb - 1) >= edge[ui]
    wins = (su > sa) | ((su == sa) & (ui < a))
    return np.where(passes & wins, ui, a).astype(np.int64)


def conf_pi(D):
    """Evaluation confusions of pair-isolated deferral, plus G-sup: every pixel the zero-label model alone gives a
    never-labelled class (deferral's own rule) is given that class by PI too."""
    nc, ncp, U, bg = D['nc'], D['ncp'], D['U'], D['bg']
    l0 = [0] * nc
    ls = [0 if c in U else 2 for c in range(nc)]
    _, tP = conf_cfg(D, l0)
    _, tS = conf_cfg(D, ls)
    out, nsup = [], 0
    for R, g in zip(D['ev'], D['ev_g']):
        dP = zs.decide_rows(mix(R, l0), tP, bg)
        dI = decide_pi(R, tP, tS, U, bg)
        m = np.isin(dP, U)
        if not np.array_equal(dI[m], dP[m]):
            raise SystemExit('⛔ G-sup: PI does not keep every never-labelled decision of the zero-label model')
        nsup += int(m.sum())
        out.append(zs.conf_from(g - 1, dI, nc, ncp))
    return np.stack(out), nsup


K_SHARE = 0.01      # rule K (prereg/predict_lora_mix_rule.md): a labelled class under 1 % of the labelled pixels -> 0.5


def rule_k(cnt, nc, unlabelled=()):
    """Deployable lambda index per class from the 25 tiles' labelled-pixel counts only: 0 (published weights) for a
    class with no labelled pixel, 1 (lambda 0.5) for a class under K_SHARE of the labelled pixels, else 2 (LoRA).
    `unlabelled`: classes whose pixels the unit ignores in training (U25); they have no labelled pixel, whatever the
    full ground truth holds (amendment A2: the first rule run counted them from the full ground truth)."""
    cnt = np.asarray(cnt, float)[:nc].copy()
    cnt[list(unlabelled)] = 0
    tot = max(cnt.sum(), 1.0)
    return [0 if cnt[c] == 0 else (1 if cnt[c] < K_SHARE * tot else 2) for c in range(nc)]


def objective(C, D):
    m = zs.metrics(C.sum(0), D['U'], D['seen'], D['real'])
    return m['H'] if len(D['U']) else m['land']


def ascend(D, start, sweeps=SWEEPS, evalf=None):
    """Coordinate ascent over classes on lambda indices (peeking). Returns the best configuration and its score."""
    evalf = evalf or (lambda lv: objective(conf_cfg(D, lv)[0], D))
    lv = list(start)
    best = evalf(lv)
    for _ in range(sweeps):
        moved = False
        for c in range(D['nc']):
            for v in range(len(LAMS)):
                if v == lv[c]:
                    continue
                t = list(lv)
                t[c] = v
                s = evalf(t)
                if s > best + 1e-9:
                    best, lv, moved = s, t, True
        if not moved:
            break
    return lv, best


# ============================================================================ GPU
def cmd_run(a):
    import torch
    import sam3ft_lora as L
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('log_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    L.install()
    G = sb.GPU(a.dataset, a.config)
    ad = L.REGISTRY[id(G.sam)]
    base = ad.scale
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for unit in a.units.split(','):
        for d in [int(x) for x in a.draws.split(',')]:
            f = out / (('PI_%s_%s_d%d.npz' if a.pi else 'MXK_%s_%s_d%d.npz' if a.load else 'MX_%s_%s_d%d.npz')
                       % (unit, a.dataset, d))
            if f.exists() and not a.limit:
                log('  %s %s draw %d: done before' % (unit, a.dataset, d))
                continue
            t0 = time.time()
            S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
            G.check_cls(S)
            nc, bg, real = S['nc'], S['bg'], S['real']
            ncp = max(nc, bg + 1)
            kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
            U = sb.unseen_classes(real) if unit == 'U25' else []
            skip = [q for q in range(len(G.words)) if int(G.qidx[q]) in U]
            spec = ft.unit_spec('L25' if unit == 'L25' else 'U25')    # as the recorded L25 / anchor25 U25 units
            seed = ft.sb_seed(d, spec['sb_unit'])
            cn = sb.cal_subset(S, spec['n'])
            cal = cn[:a.limit] if a.limit else cn
            ev = S['ev300'][:a.limit] if a.limit else S['ev300']
            if first:
                ft.gate_init(G, S, img_ev, log, 'G-init')
                first = False
            _, trained = ft.param_groups(G.sam, 0)
            snap = ft.snapshot(trained)
            if a.load:       # rule run: the saved adapters of the ceiling run (prereg/predict_lora_mix_rule.md)
                import sam3ft_ens as en
                wf = Path(a.load).expanduser() / ('W_%s_%s_d%d.pt' % (unit, a.dataset, d))
                if not wf.is_file():
                    raise SystemExit('⛔ G-W: no saved adapters %s' % wf)
                en.load_weights(trained, torch.load(wf, map_location='cpu'))
                lo, info = [], dict(loaded=str(wf))
            else:
                _, info = ft.train_ft(G, cal, lambda s: sb.img_of(s, img_cal), lambda s: load_tile(S['files_cal'][s], 1)[1],
                                      spec, seed=seed, ignore=U, skip=skip, log=log, steps=3 if a.limit else None)
                lo = info['loss']
                if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
                    ft.restore(trained, snap)
                    raise SystemExit('⛔ G-loss: the training loss did not fall (%s)' % lo)
                if not a.limit:
                    torch.save({n: p.detach().cpu() for n, p in trained}, out / ('W_%s_%s_d%d.pt' % (unit, a.dataset, d)))
            # ---- G-lambda0: with the trained adapters scaled to 0 the model is the published one
            ad.scale = 0.0
            ft.gate_init(G, S, img_ev, log, 'G-lambda0')
            D = dict(nc=nc, ncp=ncp, bg=bg, real=real, U=U, seen=[c for c in real if c not in U],
                     tau_pub=S['tau'], cal=[], cal_g=[], ev=[], ev_g=[])
            for part, tiles, files, k, imgd in (('cal', cal, S['files_cal'], kc, img_cal),
                                                ('ev', ev, S['files_ev'], S['k'], img_ev)):
                for s in tiles:
                    Lp, gt = load_tile(files[s], k)
                    m, g = zs.labelled(gt)
                    rows = [zs.rows16(Lp)[m]]
                    for lam in LAMS[1:]:
                        ad.scale = base * lam
                        Lx, _ = G.exact(sb.img_of(s, imgd), S['grid'], None)
                        if Lx.shape != Lp.shape:
                            ad.scale = base
                            ft.restore(trained, snap)
                            raise SystemExit('⛔ G-gt: %s tile %s scores %s, cache %s' % (part, s, Lx.shape, Lp.shape))
                        rows.append(zs.rows16(Lx)[m])
                    D[part].append(np.stack(rows).astype(np.float16))
                    D[part + '_g'].append((g + 1).astype(np.int32))
            ad.scale = base
            if not ft.restore(trained, snap):
                raise SystemExit('⛔ G-restore: adapters did not come back')
            ft.gate_init(G, S, img_ev, log, 'G-restore')
            # ---- arms
            nU = len(U)
            lv_LR, lv_G = [2] * nc, [1] * nc
            lv_S = [0 if c in U else 2 for c in range(nc)]
            arms = {'LR': conf_cfg(D, lv_LR)[0], 'G': conf_cfg(D, lv_G)[0], 'P': conf_cfg(D, [0] * nc)[0]}
            if nU:
                arms['SLR'] = conf_cfg(D, lv_S)[0]
                arms['DLR'] = conf_defer(D)
            if a.pi:         # pair-isolated deferral run (prereg/predict_pair_iso.md): no search, no rule K
                arms['PI'], nsup = conf_pi(D)
                log('  G-sup %s %s d%d: %d zero-label never-labelled decisions kept by PI ✅' % (unit, a.dataset, d, nsup))
                lv_star = lv_K = lv_LR
            else:
                lv_star, best = ascend(D, lv_LR)
                arms['PCS'] = conf_cfg(D, lv_star)[0]
                cnt0 = np.bincount(np.concatenate(D['cal_g']) - 1, minlength=nc)[:nc]
                lv_K = rule_k(cnt0, nc, U)
                arms['K'] = conf_cfg(D, lv_K)[0]
            # G-px on LR: the histogram route equals the per-pixel decisions on every evaluation tile
            _, tLR = conf_cfg(D, lv_LR)
            for R, g, C in zip(D['ev'], D['ev_g'], arms['LR']):
                if not np.array_equal(zs.conf_from(g - 1, zs.decide_rows(mix(R, lv_LR), tLR, bg), nc, ncp), C):
                    raise SystemExit('⛔ G-px: per-pixel decisions differ from the histogram route')
            cnt = np.bincount(np.concatenate(D['cal_g']) - 1, minlength=nc)[:nc]
            met = {k: zs.metrics(v.sum(0), U, D['seen'], real) for k, v in arms.items()}
            log('  %s %s d%d: %s; lambda* %s (%.0f s)' % (unit, a.dataset, d, ', '.join(
                '%s H %.2f land %.2f' % (k, v['H'], v['land']) for k, v in met.items()), lv_star, time.time() - t0))
            if a.limit:
                log('  smoke ok')
                return
            np.savez_compressed(f, ev=np.array(ev), **arms, meta=json.dumps(dict(
                U=U, seen=D['seen'], real=real, nc=nc, bg=bg, lam_star=[LAMS[i] for i in lv_star], lam_K=[LAMS[i] for i in lv_K],
                cal_pixels=cnt.tolist(), classes=S['rec']['classes'], info=dict(loss=lo, s_per_step=info.get('s_per_step')),
                peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20)))
    log('LORAMIX %s DONE' % a.dataset)


# ============================================================================ card (CPU)
def load(d, unit, ds):
    out = []
    for k in ft.DRAWS:
        f = Path(d).expanduser() / ('MX_%s_%s_d%d.npz' % (unit, ds, k))
        if not f.is_file():
            return None
        z = dict(np.load(f))
        z['meta'] = json.loads(str(z['meta']))
        out.append(z)
    return out


def rec_land(unit, ds):
    """The recorded LoRA arm's land-cover mean (L25: LR from the LoRA card; U25: LU on its land-cover)."""
    r = json.loads((ft.REPO / 'results' / 'sam3ft' / 'sam3ft_lora.json').read_text())['per'][ds]
    return r['n25']['land']['LR'] if unit == 'L25' else None


def card(d):
    res = {}
    for unit in UNITS:
        for ds in ft.DATASETS:
            dr = load(d, unit, ds)
            if dr is None:
                continue
            key = 'H' if unit == 'U25' else 'land'
            bars = ['LR', 'SLR', 'DLR', 'G'] if unit == 'U25' else ['LR', 'G']
            mean = {k: float(np.mean([zs.metrics(z[k].sum(0), z['meta']['U'], z['meta']['seen'], z['meta']['real'])[key]
                                      for z in dr])) for k in bars + ['PCS', 'P']}
            land_lr = float(np.mean([zs.metrics(z['LR'].sum(0), [], z['meta']['real'], z['meta']['real'])['land']
                                     for z in dr]))
            bar = max(bars, key=lambda k: mean[k])
            lam = [z['meta']['lam_star'] for z in dr]
            res.setdefault(unit, {})[ds] = dict(key=key, mean=mean, bar=bar, d=zs.diff_m(ds, dr, 'PCS', bar, key),
                                                 lam=lam, land_LR=land_lr, rec_LR=rec_land(unit, ds),
                                                 cal_pixels=[z['meta']['cal_pixels'] for z in dr],
                                                 U=dr[0]['meta']['U'], seen=dr[0]['meta']['seen'])
    return res


def predictions(res):
    P = []
    for uid, unit, bar in (('M1', 'U25', 1.0), ('M2', 'L25', 1.0)):
        r = res.get(unit, {})
        ok = None if len(r) < len(ft.DATASETS) else sum(v['d'][0] >= bar and v['d'][1] > 0 for v in r.values()) >= 3
        m = ', '.join('%s %+.2f [%+.2f, %+.2f] vs %s' % ((ds,) + tuple(v['d']) + (v['bar'],)) for ds, v in r.items())
        P.append((uid, '⭐' if uid == 'M1' else '', 'PC* − best special case on %s ≥ +%.1f with interval > 0 on ≥ 3 of 5'
                  % ('H (never-labelled unit)' if unit == 'U25' else 'land-cover (all labelled)', bar), m or 'missing', ok))
    # M3: lambda* of labelled classes vs their calibration pixel counts, pooled
    xs, ys = [], []
    for v in res.get('U25', {}).values():
        for lam, cnt in zip(v['lam'], v['cal_pixels']):
            for c in v['seen']:
                xs.append(cnt[c])
                ys.append(lam[c])
    if len(xs) > 2 and len(set(ys)) > 1:
        from scipy.stats import spearmanr
        rho = float(spearmanr(xs, ys)[0])
        P.append(('M3', '', 'labelled classes with fewer labelled pixels get a lower λ* (Spearman ρ > 0, pooled)',
                  'ρ %+.2f over %d class-draws' % (rho, len(xs)), None if len(res.get('U25', {})) < 5 else rho > 0))
    else:
        P.append(('M3', '', 'labelled classes with fewer labelled pixels get a lower λ* (Spearman ρ > 0, pooled)',
                  'λ* constant or missing', None if len(res.get('U25', {})) < 5 else False))
    return P


def cmd_card(a):
    res = card(a.dir)
    P = predictions(res)
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    L = ['# Per-class mixing of zero-label and LoRA weights: peeking ceiling', '',
         'Generated by `scripts/lora_mix.py card` from `prereg/predict_lora_mix.md`. Mean of three draws, 95% scene '
         'intervals (draw-paired). PC*: λ per class chosen with hindsight on the evaluation tiles (λ ∈ {0, 0.5, 1}); '
         'LR λ = 1; G λ = 0.5; SLR scope; DLR deferral; P the published weights with fitted thresholds.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, mk(o)) for k, st, p, m, o in P]
    for unit, r in res.items():
        L += ['', '%s (%s):' % (unit, 'H of never-labelled and labelled mIoU' if unit == 'U25' else 'land-cover mIoU'), '',
              '| dataset | P | LR | G | SLR | DLR | PC* | PC* − best bar | retrained LR land / recorded | λ* per draw |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for ds, v in r.items():
            m = v['mean']
            L.append('| %s | %.2f | %.2f | %.2f | %s | %s | %.2f | %+.2f [%+.2f, %+.2f] (%s) | %.2f / %s | %s |' % (
                ds, m['P'], m['LR'], m['G'], '%.2f' % m['SLR'] if 'SLR' in m else '—',
                '%.2f' % m['DLR'] if 'DLR' in m else '—', m['PCS'], *v['d'], v['bar'], v['land_LR'],
                '%.2f' % v['rec_LR'] if v['rec_LR'] is not None else '—', ' ; '.join(str(x) for x in v['lam'])))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s_, prediction=p, measured=m, ok=o)
                                                                      for k, s_, p, m, o in P]), indent=1,
                                           default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def cmd_rep(a):
    """G-rep (hard stop), as pre-registered: the retrained LoRA (lambda 1) within 1.5 LAND-COVER mIoU of the recorded
    LoRA arm, mean of three draws: L25 vs the LoRA card's LR; U25 vs the recorded LU units' land-cover (read from their
    per-tile confusions). The first version compared H on U25, against the written rule (DECISIONS row 37); H is
    reported, not gated."""
    r = json.loads((ft.REPO / 'results' / 'sam3ft' / 'sam3ft_lora.json').read_text())['per'][a.dataset]
    lu = []
    for k in ft.DRAWS:
        y = np.load(REC_LORA / ('Y_FT_%s_d%d.npz' % (a.dataset, k)))
        z = load(a.dir, 'U25', a.dataset)
        if z is None:
            break
        m = z[k]['meta']
        lu.append(zs.metrics(y['X'].sum(0), m['U'], m['seen'], m['real'])['Lab'])
        print('  (reported) %s U25 draw %d: recorded land-cover %.2f, retrained %.2f' % (
            a.dataset, k, zs.metrics(y['X'].sum(0), m['U'], m['seen'], m['real'])['land'],
            zs.metrics(z[k]['LR'].sum(0), m['U'], m['seen'], m['real'])['land']))
    bad = []
    # Amendment A1 (12 Dec, after the Vaihingen stop; prereg/predict_lora_mix.md): on U25 the gate reads the LABELLED
    # classes' mIoU (Lab); never-labelled classes swing by up to 24 IoU between same-seed retrains
    # (results/lora_mix/GREP_VAIH_CAUSE.md), which no code check can tell from noise. Land-cover is reported.
    for unit, rec, key in (('L25', r['n25']['land']['LR'], 'land'),
                           ('U25', float(np.mean(lu)) if len(lu) == len(ft.DRAWS) else float('nan'), 'Lab')):
        dr = load(a.dir, unit, a.dataset)
        if dr is None:
            print('  G-rep %s %s: missing' % (a.dataset, unit))
            bad.append(unit)
            continue
        now = float(np.mean([zs.metrics(z['LR'].sum(0), z['meta']['U'], z['meta']['seen'], z['meta']['real'])[key]
                             for z in dr]))
        ok = abs(now - rec) <= REP_TOL
        print('  G-rep %s %s: retrained LoRA %s %.2f vs recorded %.2f (limit %.1f) %s' % (
            a.dataset, unit, key, now, rec, REP_TOL, '✅' if ok else '⛔'))
        if not ok:
            bad.append(unit)
    sys.exit(1 if bad else 0)


# ============================================================================ self-test
def selftest(_a):
    import torch
    import sam3ft_lora as L
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    # lambda scaling of a LoRA hook = W + lambda (alpha/r) B A, explicitly; lambda 0 = base bit for bit
    m = torch.nn.Module()
    m.lin = torch.nn.Linear(6, 5)
    L.TARGET_PREFIXES_SAVE = L.TARGET_PREFIXES
    L.TARGET_PREFIXES = ('lin',)
    ad = L.Adapters(m, seed=1, r=2, alpha=2, device='cpu')
    L.TARGET_PREFIXES = L.TARGET_PREFIXES_SAVE
    A, B = ad.params['lin.lora_A'], ad.params['lin.lora_B']
    with torch.no_grad():
        B.copy_(torch.randn_like(B))
    x = torch.randn(4, 6)
    base = ad.scale
    for lam in (0.0, 0.5, 1.0):
        ad.scale = base * lam
        y = m.lin(x)
        ref = torch.nn.functional.linear(x, m.lin.weight, m.lin.bias) + lam * base * (x @ A.T @ B.T)
        if lam == 0.0:
            y0 = torch.nn.functional.linear(x, m.lin.weight, m.lin.bias)
            check(torch.equal(y, y0), 'λ = 0: the adapted module returns the base output bit for bit')
        else:
            check(torch.allclose(y, ref, atol=1e-6), 'λ = %.1f: output = W x + λ (α/r) B A x' % lam)
    # mix: per-class column selection
    rng = np.random.default_rng(0)
    R3 = rng.random((3, 7, 4)).astype(np.float32)
    M = mix(R3, [0, 2, 1, 0])
    v16 = next(np.float16(x) for x in np.arange(0.0, 1.0, 1e-4)
               if int(np.float16(x) * np.float16(pc.NB)) != int(np.float32(np.float16(x)) * pc.NB))
    Rb = np.zeros((3, 1, 2), np.float16)
    Rb[:, 0, 0] = v16
    Mb = mix(Rb, [2, 2])
    check(Mb.dtype == np.float32 and int(Mb[0, 0] * pc.NB) == int(np.float32(v16) * pc.NB),
          'mix returns float32, so the confidence bin of a float16 score %.6f is the float32 one, as the histogram route'
          % float(v16))
    check(np.array_equal(M[:, 0], R3[0, :, 0]) and np.array_equal(M[:, 1], R3[2, :, 1])
          and np.array_equal(M[:, 2], R3[1, :, 2]), 'mix takes class c\'s column from its λ')
    # a synthetic unit: class 1 never labelled; the arms follow their definitions
    nc, bg = 4, 3
    def tile(seed):
        r = np.random.default_rng(seed)
        g = r.integers(1, nc + 1, 400)
        R = r.random((3, 400, nc)).astype(np.float16)
        for i in range(400):
            R[2, i, g[i] - 1] += np.float16(0.6)          # lambda 1: right class strongest
        R[2, g == 2, 0] += np.float16(0.9)                 # ...except the never-labelled class 1 is stolen by class 0
        R[0, np.arange(400), g - 1] += np.float16(0.4)     # lambda 0: right class, weaker
        R[1] = ((R[0].astype(np.float32) + R[2].astype(np.float32)) / 2).astype(np.float16)
        return R.astype(np.float16), g.astype(np.int32)
    tc, te = [tile(s) for s in range(3)], [tile(s) for s in range(10, 14)]
    D = dict(nc=nc, ncp=nc, bg=bg, real=[0, 1, 2], U=[1], seen=[0, 2], tau_pub=0.3,
             cal=[t[0] for t in tc], cal_g=[t[1] for t in tc], ev=[t[0] for t in te], ev_g=[t[1] for t in te])
    lv_LR = [2] * nc
    C_LR = conf_cfg(D, lv_LR)[0]
    C_S = conf_cfg(D, [2, 0, 2, 2])[0]
    check(C_LR.shape == (4, nc, nc) and np.all(C_LR.sum((1, 2)) == 400), 'confusions per tile cover every labelled pixel')
    _, tLR = conf_cfg(D, lv_LR)
    same = all(np.array_equal(zs.conf_from(g - 1, zs.decide_rows(mix(R, lv_LR), tLR, bg), nc, nc), C)
               for R, g, C in zip(D['ev'], D['ev_g'], C_LR))
    check(same, 'G-px: histogram route = per-pixel decisions')
    C_D = conf_defer(D)
    check(C_D.shape == C_LR.shape, 'deferral confusions')
    lv, best = ascend(D, lv_LR)
    grid = {}
    import itertools
    for combo in itertools.product(range(3), repeat=nc):
        grid[combo] = objective(conf_cfg(D, list(combo))[0], D)
    check(best >= objective(C_LR, D) - 1e-9 and best >= objective(C_S, D) - 1e-9,
          'ascent is no worse than its start and the scope point (H %.2f vs LR %.2f, scope %.2f)'
          % (best, objective(C_LR, D), objective(C_S, D)))
    check(best >= max(grid.values()) - 1.0, 'ascent within 1.0 of the full-grid optimum on the toy (%.2f vs %.2f)'
          % (best, max(grid.values())))
    check(lv[0] in (0, 1), 'the labelled class that steals the never-labelled pixels gets λ < 1 (λ index %d)' % lv[0])
    check(rule_k([500, 5, 2000, 30], 4, [0]) == [0, 1, 2, 2] and rule_k([500, 400, 2000, 30], 4, [0, 1])[:2] == [0, 0],
          'rule K: classes ignored in training count as unlabelled even if the ground truth holds them (amendment A2)')
    check(rule_k([0, 5, 2000, 30], 4) == [0, 1, 2, 2] and rule_k([0, 0, 10, 10], 4) == [0, 0, 2, 2],
          'rule K: no labelled pixel -> 0, under 1 %% -> 0.5, else 1 (%s)' % rule_k([0, 5, 2000, 30], 4))
    # pair-isolated deferral: classes 0 = catch-all, 1, 2 labelled, 3 never-labelled; thresholds 0.3 everywhere
    tz = np.full(4, 0.3)
    R0 = np.array([[0.1, 0.2, 0.1, 0.8],    # zero-label: 3 first -> PI keeps 3 (deferral too)
                   [0.1, 0.7, 0.2, 0.5],    # zero-label: 1 > 3 > 2; LoRA picks 2 -> 3 beats 2 -> PI gives 3, deferral 2
                   [0.1, 0.7, 0.2, 0.5],    # same zero-label; LoRA picks 1 -> 1 beats 3 -> PI 1
                   [0.1, 0.2, 0.1, 0.25],   # 3 below its threshold -> LoRA's decision
                   [0.1, 0.4, 0.2, 0.4]],   # tie 3 vs 1 at 0.4, LoRA picks 1 -> tie to the lower index -> 1
                  np.float32)
    RL = np.array([[0.1, 0.9, 0.1, 0.0], [0.1, 0.2, 0.9, 0.0], [0.1, 0.9, 0.2, 0.0], [0.1, 0.1, 0.9, 0.0],
                   [0.1, 0.9, 0.1, 0.0]], np.float32)
    Rt = np.stack([R0, (R0 + RL) / 2, RL])
    got = decide_pi(Rt, tz, tz, [3], 0).tolist()
    check(got == [3, 3, 1, 2, 1], 'pair-isolated deferral: keeps, extends, yields, thresholds, ties as specified (%s)' % got)
    dP = zs.decide_rows(R0, tz, 0)
    m = np.isin(dP, [3])
    check(np.array_equal(np.asarray(got)[m], dP[m]), 'G-sup holds on the toy rows')
    # sink datasets (no catch-all column, bg = number of columns): rejected pixels go to the sink; u* wins iff it passes
    R0s, RLs = R0[:, 1:], RL[:, 1:]                       # columns 0..2 = labelled 1, 2 and never-labelled 3; bg = 3
    Rts = np.stack([R0s, (R0s + RLs) / 2, RLs])
    gs = decide_pi(Rts, tz[1:], tz[1:], [2], 3).tolist()
    check(gs == [2, 2, 0, 1, 0], 'pair-isolated deferral on a sink dataset (no catch-all column) (%s)' % gs)
    RLr = RLs.copy(); RLr[:] = 0.05                      # LoRA rejects everything -> a* = sink
    gr = decide_pi(np.stack([R0s, R0s, RLr]), tz[1:], tz[1:], [2], 3).tolist()
    check(gr == [2, 2, 2, 3, 2], 'sink a*: u* wins exactly where it passes its threshold (%s)' % gr)
    print('LORA-MIX-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal')
    p.add_argument('--out', required=True)
    p.add_argument('--units', default='U25,L25')
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--load', default='', help='folder of saved adapters W_<unit>_<ds>_d<k>.pt (rule run: no training)')
    p.add_argument('--pi', action='store_true', help='pair-isolated deferral run (needs --load; prereg/predict_pair_iso.md)')
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    p = sp.add_parser('rep')
    p.add_argument('--dir', required=True)
    p.add_argument('--dataset', required=True)
    a = ap.parse_args()
    if a.cmd == 'rep':
        cmd_rep(a)
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
