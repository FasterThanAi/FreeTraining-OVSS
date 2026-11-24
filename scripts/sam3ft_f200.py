"""Fine-tuned SAM 3 fused with the student at 200 tiles (prereg/predict_sam3ft_fuse200.md): amendment A1's design
(scripts/sam3ft_fuse.py) at n = 200. Nothing else changes; sam3ft_fuse.py itself is not edited (its run is recorded).

Per dataset and recorded draw d, n = 200 (Stage C's tiles, halves and student seeds):
  students   SegFormer-B2 on each half (Stage C's recipe, sc.student_seed(d, 200, part)), retrained
  FT halves  SAM 3 fine-tuned on each half (100 tiles), P1's recipe, unit n200's steps (1000), seeds FT_SEED + ...
  fit        Stage C's fusion rule on Stage C's calibration pixels, every tile scored by the copies that did not see it
  test       mean of the two FT copies' scores; mean of the two students' probabilities
Arms written: FTS, FTh (alpha = 0 option), FSr (published scores + retrained students; G-rep' at Stage C's alpha).

    python scripts/sam3ft_f200.py selftest                                                          # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_f200.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft --student-weights W                    # GPU
    python scripts/sam3ft_f200.py card --dir ~/fable_outputs/sam3ft --md results/sam3ft/SCORECARD_f200.md --json ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import prompt_stagec as sc    # noqa: E402
import sam3_finetune as ft    # noqa: E402
import sam3ft_fuse as fu      # noqa: E402

N = 200
TAG = 'n200'
REP_TOL = 1.0
FT_SEED = 9050                 # FT halves at 200: 9050 + 100 d + {a: 0, b: 1}; A1 (n = 25) used 9000 + 100 d + {0, 1}
A1_JSON = HERE.parent / 'results' / 'sam3ft' / 'sam3ft_fuse.json'


def ft_seed(d, part):
    return FT_SEED + 100 * d + {'a': 0, 'b': 1}[part]


def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    from student_distill import predict_logp
    out = Path(a.out).expanduser()
    tmp = out / 'tmp_f200'
    tmp.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('f200_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('FTS_%s_d%d_n%d.npz' % (a.dataset, d, N))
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
        z = np.load(ft.PCD / ('C_%s_d%d_n%d.npz' % (a.dataset, d, N)))
        zmeta = json.loads(str(z['meta']))
        ha, hb = sc.halves(cn, d, N)
        if [sorted(x) for x in zmeta['halves']] != [sorted(ha), sorted(hb)]:
            raise SystemExit('⛔ G-sub: halves differ from Stage C')
        if list(z['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from Stage C')
        zf = np.load(out / ('F_%s_d%d_%s.npz' % (a.dataset, d, TAG))) if not a.limit else None
        if zf is not None and list(zf['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from phase P2 FT')
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        cal_t = cn[:a.limit] if a.limit else cn
        halves = {'a': ha, 'b': hb}
        stu = {}
        for part in ('a', 'b'):
            ck = tmp / ('stu_%s_d%d_%s.pt' % (a.dataset, d, part))
            if not ck.exists() or a.limit:
                items = [(sb.img_of(s, img_cal), (lambda f_: lambda: sc.gt_label(f_))(S['files_cal'][s])) for s in halves[part]]
                args = sc.student_args(a.student_weights, iters=3 if a.limit else None)
                t0 = time.time()
                torch.cuda.reset_peak_memory_stats()
                model, bs = sc.train_one(items, nc, sc.student_seed(d, N, part), args, log)
                log('  %s d%d student %s: %d tiles, seed %d, %d iters, %.0f s, peak %.0f MB' % (
                    a.dataset, d, part, len(halves[part]), sc.student_seed(d, N, part), args.iters, time.time() - t0,
                    torch.cuda.max_memory_allocated() / 2 ** 20))
                torch.save(model.state_dict(), ck)
                del model
                torch.cuda.empty_cache()
            stu[part] = sc.load_student(ck, nc, torch)
        Fcal, Fev, info_ft = {}, {'a': {}, 'b': {}}, {}
        for part in ('a', 'b'):
            spec = ft.unit_spec(TAG)
            _, trained = ft.param_groups(G.sam, 0)
            snap = ft.snapshot(trained)
            cache_gt = lambda s: load_tile(S['files_cal'][s], 1)[1]  # noqa: E731
            torch.cuda.reset_peak_memory_stats()
            log('  %s d%d FT half %s: %d tiles, %d steps, seed %d' % (a.dataset, d, part, len(halves[part]),
                                                                     3 if a.limit else spec['steps'], ft_seed(d, part)))
            _, inf = ft.train_ft(G, halves[part], lambda s: sb.img_of(s, img_cal), cache_gt, spec,
                                 seed=ft_seed(d, part), log=log, steps=3 if a.limit else None)
            inf['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            if not a.limit and not (len(inf['loss']) >= 2 and inf['loss'][-1] < inf['loss'][0]):
                ft.restore(trained, snap)
                raise SystemExit('⛔ G-loss: FT half %s did not learn' % part)
            info_ft[part] = inf
            other = halves['b' if part == 'a' else 'a']
            for s in other:
                if s in cal_t:
                    Fcal[s] = G.exact(sb.img_of(s, img_cal), S['grid'], None)[0].astype(np.float16)
            for s in ev:
                Fev[part][s] = G.exact(sb.img_of(s, img_ev), S['grid'], None)[0].astype(np.float16)
            if not ft.restore(trained, snap):
                raise SystemExit('⛔ G-restore: weights did not come back')
            ft.gate_init(G, S, img_ev, log, 'G-restore')

        def getters(s, oth):
            A, gt = load_tile(S['files_cal'][s], kc)
            full = np.load(S['files_cal'][s])['gt'].shape
            lp = predict_logp(stu[oth], sb.img_of(s, img_cal), torch, full)[:, ::kc, ::kc]
            Fs = Fcal[s].astype(np.float32)
            if lp.shape[1:] != gt.shape or Fs.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s student %s, FT %s, gt %s' % (s, lp.shape, Fs.shape, gt.shape))
            return dict(P=A, F=Fs, L=lp, gt=gt)
        X, Gs = fu.sample_pixels(cal_t, ha, getters, np.random.default_rng([sc.SEED, d, N, 17]))
        del Fcal
        t0 = time.time()
        oP, bP = sc.fit_fusion(X['P'], X['L'], Gs, bg, nc)
        oF, bF = sc.fit_fusion(X['F'], X['L'], Gs, bg, nc)
        fit_s = time.time() - t0
        del X, Gs
        ic = [o_[0] for o_ in oP].index(zmeta['alphas']['FS'])
        log('  %s d%d fits: published alpha %s (Stage C %s), fine-tuned alpha %s; objectives FT %s (%.0f s)' % (
            a.dataset, d, oP[bP][0], zmeta['alphas']['FS'], oF[bF][0], ' '.join('%.2f' % o_[3] for o_ in oF), fit_s))
        acc = {}
        for s in ev:
            A, gt = load_tile(S['files_ev'][s], S['k'])
            m = gt > 0
            g1 = gt[m].astype(np.int64)
            full = np.load(S['files_ev'][s])['gt'].shape
            lps = [predict_logp(stu[p], sb.img_of(s, img_ev), torch, full)[:, ::S['k'], ::S['k']] for p in ('a', 'b')]
            Fm = fu.mean_scores(Fev['a'][s], Fev['b'][s])
            if Fm.shape[1:] != gt.shape or any(x.shape[1:] != gt.shape for x in lps):
                raise SystemExit('⛔ G-gt: %s' % s)
            lpx = fu.mean_logp(lps[0][:, m].T, lps[1][:, m].T)
            A16 = A.astype(np.float16).astype(np.float32)[:, m].T
            F16 = Fm.astype(np.float16).astype(np.float32)[:, m].T
            o = dict(FTS=sc.fused_conf(F16, lpx, g1, oF[bF], bg, nc), FTh=sc.fused_conf(F16, lpx, g1, oF[0], bg, nc),
                     FSr=sc.fused_conf(A16, lpx, g1, oP[bP], bg, nc), FSc=sc.fused_conf(A16, lpx, g1, oP[ic], bg, nc))
            for k_, v in o.items():
                acc.setdefault(k_, []).append(v)
        arr = {k_: np.stack(v) for k_, v in acc.items()}
        nev = len(ev)
        was = sb.land_of(z['FS'][:nev].sum(0), real)
        now_c = sb.land_of(arr['FSc'].sum(0), real)
        lands = {k_: sb.land_of(arr[k_].sum(0), real) for k_ in arr}
        log('  %s d%d G-rep\': fused (published) at Stage C\'s alpha %.2f vs Stage C %.2f' % (a.dataset, d, now_c, was))
        log('    %s d%d n%d: FTS %.2f, FTh %.2f, FSr %.2f (EV %d tiles)%s' % (
            a.dataset, d, N, lands['FTS'], lands['FTh'], lands['FSr'], nev,
            '' if zf is None else '; FT (P2) %.2f, FS (Stage C) %.2f' % (sb.land_of(zf['FT_B'].sum(0), real), was)))
        if abs(now_c - was) > REP_TOL and not a.limit:
            raise SystemExit('⛔ G-rep\': retrained students at Stage C\'s alpha do not reproduce Stage C within %.1f' % REP_TOL)
        if a.limit:
            log('  smoke ok')
            return
        np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(dict(
            alpha=dict(FTS=oF[bF][0], FSr=oP[bP][0], stagec=zmeta['alphas']['FS']), objectives=[o_[3] for o_ in oF],
            rep=[now_c, was], fit_s=fit_s, ft=info_ft, halves=[ha, hb], seeds=[ft_seed(d, 'a'), ft_seed(d, 'b')],
            real=real, bg=bg, nc=nc)), **arr)
        for p in ('a', 'b'):
            (tmp / ('stu_%s_d%d_%s.pt' % (a.dataset, d, p))).unlink(missing_ok=True)
        del stu, Fev
        torch.cuda.empty_cache()
    log('F200 %s DONE' % a.dataset)


# ============================================================================ scorecard (CPU)
def load_f200(d_out, ds):
    d_out = Path(d_out).expanduser()
    draws = []
    for k in ft.DRAWS:
        f, g = d_out / ('FTS_%s_d%d_n%d.npz' % (ds, k, N)), d_out / ('F_%s_d%d_%s.npz' % (ds, k, TAG))
        c = ft.PCD / ('C_%s_d%d_n%d.npz' % (ds, k, N))
        if not (f.is_file() and g.is_file() and c.is_file()):
            return None
        z, zf, zc = dict(np.load(f)), dict(np.load(g)), dict(np.load(c))
        if not (list(z['ev']) == list(zf['ev']) == list(zc['ev'])):
            raise SystemExit('⛔ %s draw %d: evaluation tiles differ between FTS, FT and Stage C' % (ds, k))
        meta = json.loads(str(z['meta']))
        draws.append(dict(pub=dict(ev=zc['ev']), meta=meta, FTS=z['FTS'], FTh=z['FTh'], FSr=z['FSr'], FT=zf['FT_B'],
                          FS=zc['FS'], SS=zc['SS'], P_C=zc['P_C'], P_A=zc['P_A']))
    return draws


def a1_halving(path=A1_JSON):
    """A1's FT − FTh at n = 25 per dataset (the B4 reference)."""
    if not Path(path).is_file():
        return {}
    return {ds: r['FT_FTh'][0] for ds, r in json.loads(Path(path).read_text())['per'].items()}


def card_f200(d_out, a1=None):
    a1 = a1_halving() if a1 is None else a1
    res = {}
    for ds in ft.DATASETS:
        dr = load_f200(d_out, ds)
        if dr is None:
            continue
        real = dr[0]['meta']['real']
        allc = list(range(dr[0]['meta']['nc']))
        A = lambda k: (lambda u: u[k])  # noqa: E731
        D = lambda a_, b_, cls=real: sb.diff_ci(ds, dr, A(a_), A(b_), cls)  # noqa: E731
        res[ds] = dict(FTS_FS=D('FTS', 'FS'), FTS_FT=D('FTS', 'FT'), FTS_SS=D('FTS', 'SS'), FT_FTh=D('FT', 'FTh'),
                       FTS_FTh=D('FTS', 'FTh'), FT_FS=D('FT', 'FS'), full_FTS_FS=D('FTS', 'FS', allc),
                       full_FTS_FT=D('FTS', 'FT', allc), a1_FT_FTh=a1.get(ds),
                       land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in dr]))
                             for k in ('P_A', 'P_C', 'SS', 'FS', 'FT', 'FTh', 'FTS', 'FSr')},
                       alphas=[u['meta']['alpha']['FTS'] for u in dr], rep=[u['meta']['rep'] for u in dr])
    ds_ = [d for d in ft.DATASETS if d in res]
    pend = len(ds_) < len(ft.DATASETS)
    fmt = lambda k: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(res[d][k])) for d in ds_) or 'missing'  # noqa: E731
    b4 = [d for d in ds_ if res[d]['a1_FT_FTh'] is not None and res[d]['FT_FTh'][0] < res[d]['a1_FT_FTh']]
    P = [('B1', '⭐', 'the 25-tile recommendation holds at 200: FTS − FS > 0 with interval > 0 on ≥ 3 of 5', fmt('FTS_FS'),
          sum(res[d]['FTS_FS'][1] > 0 for d in ds_) >= 3),
         ('B2', '', 'the student adds to fine-tuned SAM 3: FTS − FT > 0 with interval > 0 on ≥ 3 of 5', fmt('FTS_FT'),
          sum(res[d]['FTS_FT'][1] > 0 for d in ds_) >= 3),
         ('B3', '', 'fusing beats the student alone: FTS − SS > 0 with interval > 0 on ≥ 3 of 5', fmt('FTS_SS'),
          sum(res[d]['FTS_SS'][1] > 0 for d in ds_) >= 3),
         ('B4', '', 'halving costs less at 200 than at 25: FT − FTh (200) below A1\'s (25) on ≥ 3 of 5',
          ', '.join('%s %+.2f vs %s' % (d, res[d]['FT_FTh'][0], ('%+.2f' % res[d]['a1_FT_FTh'])
                                         if res[d]['a1_FT_FTh'] is not None else '—') for d in ds_) or 'missing',
          len(b4) >= 3),
         ('B5', '', 'B1 in full mIoU: FTS − FS > 0 with interval > 0 on ≥ 3 of 5', fmt('full_FTS_FS'),
          sum(res[d]['full_FTS_FS'][1] > 0 for d in ds_) >= 3)]
    P = [(k, st, p, m, None if pend else o) for k, st, p, m, o in P]
    return res, P


def cmd_card(a):
    res, P = card_f200(a.dir)
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % tuple(x)) if x else '—'  # noqa: E731
    L = ['# Fine-tuned SAM 3 fused with the student at 200 tiles: scorecard (prereg/predict_sam3ft_fuse200.md)', '',
         'Generated by `scripts/sam3ft_f200.py card`. n = 200, land-cover mIoU, mean of three draws, 95%% scene-bootstrap '
         'intervals (draw-paired, %d resamples). FTS = fine-tuned halves (100 tiles each) fused with the cross-fitted '
         'students; FT = SAM 3 fine-tuned on all 200 tiles (phase P2, τ only); FTh = the halves with scale + τ, no network; '
         'FS, SS, P_C = Stage C at 200; FSr = published scores with the retrained students (gate G-rep\').' % sb.B_BOOT, '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, ft.mark(o)) for k, st, p, m, o in P]
    L += ['', '| dataset | P_C | SS | FS | FT | FTh | FTS | FTS − FS | FTS − FT | FTS − SS | FT − FS | FTS − FTh | '
          'FT − FTh (A1 at 25) | full: FTS − FS | full: FTS − FT | α (FTS) | G-rep\' |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        la = r['land']
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s | %s | %s | %s | %s (%s) | %s | %s | %s | %s |' % (
            ds, la['P_C'], la['SS'], la['FS'], la['FT'], la['FTh'], la['FTS'], f(r['FTS_FS']), f(r['FTS_FT']),
            f(r['FTS_SS']), f(r['FT_FS']), f(r['FTS_FTh']), f(r['FT_FTh']),
            '%+.2f' % r['a1_FT_FTh'] if r['a1_FT_FTh'] is not None else '—', f(r['full_FTS_FS']), f(r['full_FTS_FT']),
            ' / '.join(str(x) for x in r['alphas']), '; '.join('%.2f / %.2f' % tuple(x) for x in r['rep'])))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s_, prediction=p, measured=m, ok=o)
                                                                      for k, s_, p, m, o in P]), indent=1))


def selftest(_a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    seeds = {ft_seed(d, p) for d in ft.DRAWS for p in 'ab'}
    a1 = {fu.ft_seed(d, p) for d in ft.DRAWS for p in 'ab'}
    check(len(seeds) == 6 and not (seeds & a1), 'FT half seeds distinct, and distinct from A1\'s')
    check(ft.unit_spec(TAG)['steps'] == 1000 and ft.unit_spec(TAG)['n'] == 200 and ft.unit_spec(TAG)['top'] == 0,
          'each half uses unit n200\'s steps (1000), no trunk blocks')
    check(sc.student_seed(0, N, 'a') != sc.student_seed(0, N, 'b'), 'Stage C student seeds at 200 distinct per half')
    import tempfile
    rng = np.random.default_rng(2)

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 4)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    sb.SCENE['selftestf200'] = dict(scene_re=r'^(\d+)_')
    old_ds, old_pcd = ft.DATASETS, ft.PCD
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ft.DATASETS, ft.PCD = ['selftestf200', 'absentds'], tdp
            for k in ft.DRAWS:
                meta = json.dumps(dict(real=[0, 1, 2], nc=3, alpha=dict(FTS=1.0), rep=[50.0, 50.2]))
                np.savez(tdp / ('FTS_selftestf200_d%d_n200.npz' % k), ev=ev, meta=meta, FTS=conf(150), FTh=conf(40),
                         FSr=conf(90))
                np.savez(tdp / ('F_selftestf200_d%d_n200.npz' % k), ev=ev, FT_B=conf(50), meta='{}')
                np.savez(tdp / ('C_selftestf200_d%d_n200.npz' % k), ev=ev, FS=conf(100), SS=conf(80), P_C=conf(10),
                         P_A=conf(0), meta='{}')
            res, P = card_f200(tdp, a1={'selftestf200': 99.0})
            r = res['selftestf200']
            check(r['FTS_FS'][1] > 0 and r['FTS_FT'][1] > 0 and r['FTS_SS'][1] > 0 and r['FT_FTh'][0] > 0,
                  'card pairing: FTS − FS %+.2f, FTS − FT %+.2f, FT − FTh %+.2f' % (r['FTS_FS'][0], r['FTS_FT'][0],
                                                                                 r['FT_FTh'][0]))
            check(all(o is None for *_, o in P), 'a dataset missing: verdicts pending')
            ft.DATASETS = ['selftestf200']
            _, P1 = card_f200(tdp, a1={'selftestf200': 99.0})
            check(all(o is False for *_, o in P1), 'all present: verdicts decided; bars count datasets, so one '
                                                    'dataset never reaches 3 (%s)' % [o for *_, o in P1])
            ft.DATASETS = ['selftestf200'] * 3
            sb.SCENE['selftestf200'] = dict(scene_re=r'^(\d+)_')
            res3, P3 = card_f200(tdp, a1={'selftestf200': 99.0})
            check([o for *_, o in P3] == [True, True, True, True, True],
                  'three passing datasets reach every bar (%s)' % [o for *_, o in P3])
    finally:
        ft.DATASETS, ft.PCD = old_ds, old_pcd
        sb.SCENE.pop('selftestf200')
    if A1_JSON.is_file():
        h = a1_halving()
        check(set(h) == set(ft.DATASETS) and abs(h['loveda'] - 2.82) < 0.01,
              'A1 halving reference read (LoveDA %+.2f)' % h.get('loveda', float('nan')))
    print('SAM3FT-F200-SELFTEST', 'PASS' if all(ok) else 'FAIL')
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
    p.add_argument('--student-weights', required=True)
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
