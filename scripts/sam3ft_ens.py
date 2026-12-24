"""What carries the fused fine-tune's gain (prereg/predict_sam3ft_ensemble.md), n = 25.

Per dataset and recorded draw d:
  copy 1   phase 1's fine-tune, reloaded from W_<ds>_d<d>_n25.pt (bf16)
  copy 2   a new fine-tune on the same 25 tiles (phase 1's recipe, seed ENS_SEED + 100 d)
  fits     in-sample on the 25 tiles: tau only (Stage B's histogram fit, as phase 1) and scale + tau (Stage C's
           alpha = 0 rule on Stage C's calibration pixels, as FTh)
Arms written (EV tiles): FT1, FT2, FTm (mean of the copies), tau only; FT1C, FTmC, scale + tau.

    python scripts/sam3ft_ens.py selftest                                                         # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_ens.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft                                        # GPU
    python scripts/sam3ft_ens.py card --dir ~/fable_outputs/sam3ft --md results/sam3ft/SCORECARD_ens.md \\
        --json results/sam3ft/sam3ft_ens.json                                                         # CPU
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import prompt_stagec as sc    # noqa: E402
import sam3_finetune as ft    # noqa: E402
import sam3ft_fuse as fu      # noqa: E402

N = 25
ENS_SEED = 9500                # copy 2: 9500 + 100 d (phase 1 uses sb_seed, the A1 halves 9000 + 100 d + {0, 1})
GW_TOL = 0.30
ARMS = ('FT1', 'FT2', 'FTm', 'FT1C', 'FTmC')


def ens_seed(d):
    return ENS_SEED + 100 * d


def load_weights(trained, W):
    """Copy saved weights (any dtype) into the trained parameters; names must match exactly."""
    import torch
    names = [n for n, _ in trained]
    if sorted(names) != sorted(W):
        raise SystemExit('⛔ G-W: saved weight names differ from the trained modules (%d vs %d)' % (len(W), len(names)))
    with torch.no_grad():
        for n, p in trained:
            if tuple(W[n].shape) != tuple(p.shape):
                raise SystemExit('⛔ G-W: shape of %s differs' % n)
            p.copy_(W[n].to(p.device, p.dtype))


def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    from student_distill import fit_rule
    out = Path(a.out).expanduser()
    logf = open(out / ('ens_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('ENS_%s_d%d_n%d.npz' % (a.dataset, d, N))
        if f.exists() and not a.limit:
            log('  %s draw %d: done before' % (a.dataset, d))
            continue
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        G.check_cls(S)
        nc, bg, real = S['nc'], S['bg'], S['real']
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        if first:
            ft.gate_init(G, S, img_ev, log, 'G-init')
            first = False
        cn = sb.cal_subset(S, N)
        zf = np.load(out / ('F_%s_d%d_n%d.npz' % (a.dataset, d, N)))
        mf = json.loads(str(zf['meta']))
        if sorted(mf['cal']) != sorted(cn):
            raise SystemExit('⛔ G-sub: calibration tiles differ from phase 1')
        if list(zf['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from phase 1')
        zs = out / ('FTS_%s_d%d_n%d.npz' % (a.dataset, d, N))
        if zs.is_file() and list(np.load(zs)['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from amendment A1')
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        cal_t = cn[:a.limit] if a.limit else cn
        _, trained = ft.param_groups(G.sam, 0)
        snap = ft.snapshot(trained)
        W = torch.load(out / ('W_%s_d%d_n%d.pt' % (a.dataset, d, N)), map_location='cpu')
        calF, evF, conf_tau, tau, info2 = {}, {}, {}, {}, None
        for c in ('1', '2'):
            if c == '1':
                load_weights(trained, W)
            else:
                spec = ft.unit_spec('n25')
                cache_gt = lambda s: load_tile(S['files_cal'][s], 1)[1]  # noqa: E731
                torch.cuda.reset_peak_memory_stats()
                _, info2 = ft.train_ft(G, cn, lambda s: sb.img_of(s, img_cal), cache_gt, spec, seed=ens_seed(d), log=log,
                                       steps=3 if a.limit else None)
                info2['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
                lo = info2['loss']
                if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
                    ft.restore(trained, snap)
                    raise SystemExit('⛔ G-loss: copy 2 did not learn (%s)' % lo)
            # ---- calibration tiles: tau-only histogram (phase 1's rule) and the scores for the pixel fit
            Hc = np.zeros((nc, nc, pc.NB), np.int64)
            calF[c] = {}
            for s in cal_t:
                L, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
                _, gt = load_tile(S['files_cal'][s], kc)
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: calibration tile %s scores %s, gt %s' % (s, L.shape, gt.shape))
                Hc += pc.hist_of(L, gt)
                calF[c][s] = L.astype(np.float16)
            tau[c] = pc.fit(Hc, bg)
            # ---- evaluation tiles: this copy alone at its tau (float32, as phase 1), scores kept for the mean
            conf_tau[c], evF[c] = [], {}
            for s in ev:
                L, _ = G.exact(sb.img_of(s, img_ev), S['grid'], None)
                _, gt = load_tile(S['files_ev'][s], S['k'])
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
                conf_tau[c].append(sb.conf_of(pc.hist_of(L, gt), tau[c], bg))
                evF[c][s] = L.astype(np.float16)
            if not ft.restore(trained, snap):
                raise SystemExit('⛔ G-restore: weights did not come back')
            ft.gate_init(G, S, img_ev, log, 'G-restore')
            if c == '1':
                ft1 = sb.land_of(np.sum(conf_tau['1'], 0), real)
                rec = sb.land_of(zf['FT_B'][:len(ev)].sum(0), real)
                log('  %s d%d G-W: copy 1 reloaded %.2f vs phase 1 %.2f (limit %.2f)' % (a.dataset, d, ft1, rec, GW_TOL))
                if abs(ft1 - rec) > GW_TOL and not a.limit:
                    raise SystemExit('⛔ G-W: the reloaded fine-tune does not reproduce phase 1')
        # ---- fits on the mean of the copies, and scale + tau (alpha = 0) on Stage C's pixels, in-sample
        Hm = np.zeros((nc, nc, pc.NB), np.int64)
        for s in cal_t:
            _, gt = load_tile(S['files_cal'][s], kc)
            Hm += pc.hist_of(fu.mean_scores(calF['1'][s], calF['2'][s]), gt)
        tau['m'] = pc.fit(Hm, bg)

        def getters(s, _oth):
            A, gt = load_tile(S['files_cal'][s], kc)
            F1 = calF['1'][s].astype(np.float32)
            return dict(F1=F1, Fm=fu.mean_scores(calF['1'][s], calF['2'][s]), gt=gt)
        X, Gs = fu.sample_pixels(cal_t, [], getters, np.random.default_rng([sc.SEED, d, N, 17]))
        opt = {}
        for k_, key in (('1', 'F1'), ('m', 'Fm')):
            w, t, ob = fit_rule(X[key], None, Gs, 0.0, bg, nc)
            opt[k_] = (0.0, np.asarray(w, float), np.asarray(t, float), float(ob))
        # ---- evaluation arms from the kept scores
        acc = dict(FT1=conf_tau['1'], FT2=conf_tau['2'], FTm=[], FT1C=[], FTmC=[])
        for s in ev:
            _, gt = load_tile(S['files_ev'][s], S['k'])
            m = gt > 0
            g1 = gt[m].astype(np.int64)
            Fm = fu.mean_scores(evF['1'][s], evF['2'][s])
            acc['FTm'].append(sb.conf_of(pc.hist_of(Fm, gt), tau['m'], bg))
            F1 = evF['1'][s].astype(np.float32)[:, m].T
            acc['FT1C'].append(sc.fused_conf(F1, None, g1, opt['1'], bg, nc))
            acc['FTmC'].append(sc.fused_conf(Fm.astype(np.float16).astype(np.float32)[:, m].T, None, g1, opt['m'], bg, nc))
        arr = {k_: np.stack(v) for k_, v in acc.items()}
        lands = {k_: sb.land_of(arr[k_].sum(0), real) for k_ in ARMS}
        log('    %s d%d n%d: %s (EV %d tiles)' % (a.dataset, d, N, ', '.join('%s %.2f' % (k_, lands[k_]) for k_ in ARMS),
                                                len(ev)))
        if a.limit:
            log('  smoke ok')
            return
        np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(dict(
            tau={k_: list(map(float, v)) for k_, v in tau.items()}, w={k_: list(map(float, o[1])) for k_, o in opt.items()},
            gw=[float(sb.land_of(arr['FT1'].sum(0), real)), float(sb.land_of(zf['FT_B'].sum(0), real))],
            copy2=info2, seed2=ens_seed(d), real=real, bg=bg, nc=nc)), **arr)
        del calF, evF
    log('ENS %s DONE' % a.dataset)


# ============================================================================ scorecard (CPU)
def load_ens(d_out, ds):
    d_out = Path(d_out).expanduser()
    draws = []
    for k in ft.DRAWS:
        e = d_out / ('ENS_%s_d%d_n%d.npz' % (ds, k, N))
        f = d_out / ('F_%s_d%d_n%d.npz' % (ds, k, N))
        s = d_out / ('FTS_%s_d%d_n%d.npz' % (ds, k, N))
        c = ft.PCD / ('C_%s_d%d_n%d.npz' % (ds, k, N))
        if not all(x.is_file() for x in (e, f, s, c)):
            return None
        ze, zf, zs, zc = dict(np.load(e)), dict(np.load(f)), dict(np.load(s)), dict(np.load(c))
        if not (list(ze['ev']) == list(zf['ev']) == list(zs['ev']) == list(zc['ev'])):
            raise SystemExit('⛔ %s draw %d: evaluation tiles differ between ENS, FT, FTS and Stage C' % (ds, k))
        u = dict(pub=dict(ev=zc['ev']), meta=json.loads(str(ze['meta'])), FT=zf['FT_B'], FTh=zs['FTh'], FTS=zs['FTS'],
                 FS=zc['FS'])
        u.update({k_: ze[k_] for k_ in ARMS})
        draws.append(u)
    return draws


PAIRS = dict(FTm_FT1=('FTm', 'FT1'), FT1C_FT1=('FT1C', 'FT1'), FTmC_FT1=('FTmC', 'FT1'), FTmC_FTm=('FTmC', 'FTm'),
             FTmC_FTh=('FTmC', 'FTh'), FTh_FT1=('FTh', 'FT1'), FS_FT1C=('FS', 'FT1C'), FT2_FT1=('FT2', 'FT1'),
             FTS_FT1C=('FTS', 'FT1C'), FTS_FTmC=('FTS', 'FTmC'))


def card_ens(d_out):
    res = {}
    for ds in ft.DATASETS:
        dr = load_ens(d_out, ds)
        if dr is None:
            continue
        real = dr[0]['meta']['real']
        allc = list(range(dr[0]['meta']['nc']))
        A = lambda k: (lambda u: u[k])  # noqa: E731
        r = res[ds] = {k: sb.diff_ci(ds, dr, A(a_), A(b_), real) for k, (a_, b_) in PAIRS.items()}
        r.update({'full_' + k: sb.diff_ci(ds, dr, A(a_), A(b_), allc) for k, (a_, b_) in PAIRS.items()})
        per = {k: [sb.land_of(u[k].sum(0), real) for u in dr] for k in ARMS + ('FT', 'FTh', 'FTS', 'FS')}
        r['land'] = {k: float(np.mean(v)) for k, v in per.items()}
        r['per_draw'] = per
        r['seed_spread'] = float(np.mean([abs(x - y) for x, y in zip(per['FT2'], per['FT1'])]))
        r['gw'] = [u['meta']['gw'] for u in dr]
    ds_ = [d for d in ft.DATASETS if d in res]
    pend = len(ds_) < len(ft.DATASETS)
    fmt = lambda k, only=None: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(res[d][k])) for d in ds_  # noqa: E731
                                         if only is None or d in only) or 'missing'
    pos = lambda k: sum(res[d][k][1] > 0 for d in ds_)  # noqa: E731
    u_ = res.get('uavid')
    P = [('E1', '⭐', 'full-tile copies explain UAVid: FTmC − FT1 ≥ +1.5 with interval > 0 on UAVid',
          fmt('FTmC_FT1', ['uavid']), None if u_ is None else bool(u_['FTmC_FT1'][0] >= 1.5 and u_['FTmC_FT1'][1] > 0)),
         ('E2', '', 'the ensemble adds: FTm − FT1 > 0 with interval > 0 on ≥ 3 of 5', fmt('FTm_FT1'), pos('FTm_FT1') >= 3),
         ('E3', '', 'the scale adds to a fine-tune: FT1C − FT1 > 0 with interval > 0 on ≥ 3 of 5', fmt('FT1C_FT1'),
          pos('FT1C_FT1') >= 3),
         ('E4', '', 'half tiles + cross-fitting cost: FTmC − FTh ≥ +1.0 with interval > 0 on LoveDA and Potsdam',
          fmt('FTmC_FTh', ['loveda', 'potsdam']),
          None if not all(x in res for x in ('loveda', 'potsdam')) else
          all(res[x]['FTmC_FTh'][0] >= 1.0 and res[x]['FTmC_FTh'][1] > 0 for x in ('loveda', 'potsdam'))),
         ('E5', '', 'seed spread small: mean abs(FT2 − FT1) ≤ 1.0 on ≥ 4 of 5',
          ', '.join('%s %.2f' % (d, res[d]['seed_spread']) for d in ds_) or 'missing',
          sum(res[d]['seed_spread'] <= 1.0 for d in ds_) >= 4),
         ('E6', '', "P1's order survives the scale: FS − FT1C < 0 with interval < 0 on ≥ 3 of 5", fmt('FS_FT1C'),
          sum(res[d]['FS_FT1C'][2] < 0 for d in ds_) >= 3)]
    if pend:
        P = [p[:4] + (None,) for p in P]
    return res, P


def cmd_card(a):
    res, P = card_ens(a.dir)
    mk = lambda o: 'pending' if o is None else ('✅' if o else '⛔')  # noqa: E731
    L = ['# What carries the fused fine-tune\'s gain: scorecard (prereg/predict_sam3ft_ensemble.md)', '',
         'Generated by `scripts/sam3ft_ens.py card`. n = 25, land-cover mIoU, mean of three draws, 95% scene-bootstrap '
         'intervals (draw-paired). FT1 = phase 1\'s fine-tune reloaded (τ only); FT2 = a second fine-tune (τ only); '
         'FTm = mean of the two (τ only); FT1C / FTmC = the same with scale + τ (Stage C\'s α = 0 rule), all fitted '
         'in-sample on the 25 tiles. FTh, FTS from amendment A1; FS from Stage C.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (i, s, p, m, mk(o)) for i, s, p, m, o in P]
    L += ['', '| dataset | FT | FT1 | FT2 | FTm | FT1C | FTmC | FTh | FTS | FS | ensemble FTm − FT1 | scale FTmC − FTm | '
          'half+xfit FTh − FTmC | G-W (FT1 / FT) |', '|' + '---|' * 14]
    for ds, r in res.items():
        la = r['land']
        f = lambda k: '%+.2f [%+.2f, %+.2f]' % tuple(r[k])  # noqa: E731
        hx = (-r['FTmC_FTh'][0], -r['FTmC_FTh'][2], -r['FTmC_FTh'][1])
        L.append('| %s | %s | %s | %s | %s | %s |' % (
            ds, ' | '.join('%.2f' % la[k] for k in ('FT', 'FT1', 'FT2', 'FTm', 'FT1C', 'FTmC', 'FTh', 'FTS', 'FS')),
            f('FTm_FT1'), f('FTmC_FTm'), '%+.2f [%+.2f, %+.2f]' % hx,
            '; '.join('%.2f / %.2f' % tuple(g) for g in r['gw'])))
    L += ['', 'Full mIoU (all classes): ' + '; '.join('%s FT1C − FT1 %+.2f, FTm − FT1 %+.2f' % (
        ds, r['full_FT1C_FT1'][0], r['full_FTm_FT1'][0]) for ds, r in res.items())]
    if a.md:
        Path(a.md).write_text('\n'.join(L) + '\n')
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=i, star=s, prediction=p, measured=m, ok=o)
                                                                      for i, s, p, m, o in P]), indent=1))
    print('\n'.join(L))


def selftest(_a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    seeds = {ens_seed(d) for d in ft.DRAWS}
    others = {fu.ft_seed(d, p) for d in ft.DRAWS for p in 'ab'} | {ft.sb_seed(d, 'n25') for d in ft.DRAWS}
    check(len(seeds) == 3 and not seeds & others, 'copy-2 seeds distinct from phase 1 and A1 seeds')
    # the pixel sampler with an empty half list scores every tile in-sample, in Stage C's order
    tiles = {s: np.random.default_rng(1).integers(0, 4, (20, 20)) for s in ['t0', 't1', 't2']}
    seen = []

    def getters(s, oth):
        seen.append(s)
        return dict(F1=np.stack([tiles[s]] * 3).astype(float), gt=tiles[s])
    X, G = fu.sample_pixels(sorted(tiles), [], getters, np.random.default_rng([0, 1, 25, 17]))
    check(seen == ['t0', 't1', 't2'] and np.array_equal(X['F1'][:, 0], G.astype(np.float32)), 'in-sample pixels aligned')
    # the card on fake units: pairing, decomposition, verdicts
    import tempfile
    rng = np.random.default_rng(2)

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 4)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    sb.SCENE['selftestens'] = dict(scene_re=r'^(\d+)_')
    old_ds, old_pcd = ft.DATASETS, ft.PCD
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ft.DATASETS, ft.PCD = ['selftestens', 'absentds'], tdp
        for k in ft.DRAWS:
            meta = json.dumps(dict(real=[0, 1, 2], nc=3, gw=[50.0, 50.1]))
            np.savez(tdp / ('ENS_selftestens_d%d_n25.npz' % k), ev=ev, meta=meta, FT1=conf(50), FT2=conf(52), FTm=conf(90),
                     FT1C=conf(120), FTmC=conf(160))
            np.savez(tdp / ('F_selftestens_d%d_n25.npz' % k), ev=ev, FT_B=conf(50), meta='{}')
            np.savez(tdp / ('FTS_selftestens_d%d_n25.npz' % k), ev=ev, FTS=conf(170), FTh=conf(100), meta='{}')
            np.savez(tdp / ('C_selftestens_d%d_n25.npz' % k), ev=ev, FS=conf(80), meta='{}')
        res, P = card_ens(tdp)
        r = res['selftestens']
        check(r['FTm_FT1'][1] > 0 and r['FT1C_FT1'][1] > 0 and r['FTmC_FTh'][1] > 0 and r['FS_FT1C'][2] < 0,
              'card pairing: FTm − FT1 %+.2f, FT1C − FT1 %+.2f, FTmC − FTh %+.2f, FS − FT1C %+.2f' % (
                  r['FTm_FT1'][0], r['FT1C_FT1'][0], r['FTmC_FTh'][0], r['FS_FT1C'][0]))
        check(all(o is None for *_, o in P), 'a dataset missing: verdicts pending')
        ft.DATASETS = ['selftestens']
        _, P1 = card_ens(tdp)
        v = {i: o for i, _, _, _, o in P1}
        check(v['E1'] is None and v['E4'] is None and v['E2'] is False and v['E3'] is False,
              'UAVid / LoveDA+Potsdam predictions pending without them; 1 of 5 fails a 3-of-5 bar (%s)' % v)
    ft.DATASETS, ft.PCD = old_ds, old_pcd
    sb.SCENE.pop('selftestens')
    print('SAM3FT-ENS-SELFTEST', 'PASS' if all(ok) else 'FAIL')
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
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
