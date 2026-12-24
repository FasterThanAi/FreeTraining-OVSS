"""Fine-tuned SAM 3 fused with the student (FTS): the follow-up named in prereg/predict_sam3_finetune.md §5 for
the branch F1 ⛔ F8 ⛔, pre-registered as amendment A1 there before any run.

Per dataset and recorded draw d, n = 25 (Stage C's tiles, halves and seeds):
  students   SegFormer-B2 on each half of the 25 tiles (Stage C's recipe and seeds, sc.student_seed), retrained
  FT halves  SAM 3 fine-tuned on each half (scripts/sam3_finetune.py's recipe, 250 steps, the same objective)
  fit        Stage C's fusion rule (alpha, w, tau over the six alphas) on Stage C's calibration pixels, where every
             tile is scored by the FT copy and the student that did NOT see it (cross-fitting on both sides)
  test       FT score = mean of the two FT copies' scores; student = mean of the two students' probabilities
Arms written: FTS (fused, fine-tuned scores), FTh (alpha = 0 option of the same fit: the fine-tuned halves with
scales and thresholds, no network), FSr (published scores fused with the retrained students, refitted: gate G-rep'
compares it at Stage C's recorded alpha with Stage C's FS within 1.0, as G1 did).

    python scripts/sam3ft_fuse.py selftest                                                         # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_fuse.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft --student-weights W                    # GPU
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import prompt_stagec as sc    # noqa: E402
import sam3_finetune as ft    # noqa: E402

N = 25
REP_TOL = 1.0
FT_SEED = 9000                 # FT halves: 9000 + 100 d + {a: 0, b: 1}


def ft_seed(d, part):
    return FT_SEED + 100 * d + {'a': 0, 'b': 1}[part]


UNITS = {'n25': ('FTS', 'fuse'), 'E25': ('FTES', 'ftes'),     # unit of the halves' fine-tune -> (file prefix, log name)
         'L25': ('LRS', 'lrs')}                              # L25 = LoRA halves; only through `sam3ft_lora.py run-fuse`
STU_OFFSET = int(os.environ.get('SAM3FT_STU_SEED_OFFSET', '0'))   # 0 = Stage C's student seeds (recorded); the seed
#   study (prereg/predict_seeds3.md) varies the networks with the seed; G-rep' then has no record to match and is logged
FS_ONLY = os.environ.get('SAM3FT_FUSE_FS_ONLY', '') == '1'   # GEO: students + published fusion only (no FT halves)
STU_TAG = os.environ.get('SAM3FT_STU_SHARE', '')   # '' = per-unit students (as recorded); a tag = shared, kept
DONE_WORD = {'n25': 'FUSE', 'E25': 'FTES', 'L25': 'LRS'}


def unit_files(unit):
    """FTS (n25, everything after the encoders) or FTES (E25, also the top 8 ViT blocks; prereg/predict_sam3ft_ftes.md)."""
    if unit not in UNITS:
        raise SystemExit('unknown unit %r' % unit)
    return UNITS[unit]


def mean_scores(Fa, Fb):
    """Test-time score of the two fine-tuned copies: their mean (float32)."""
    return (np.asarray(Fa, np.float32) + np.asarray(Fb, np.float32)) / 2


def mean_logp(la, lb):
    return np.log(np.maximum((np.exp(la) + np.exp(lb)) / 2, 1e-12)).astype(np.float32)


def sample_pixels(cn, ha, getters, rng):
    """Stage C's calibration pixels: tiles in `cn` order, PX labelled pixels per tile from one generator.
    getters(s, other_half) -> dict of (nc, h, w) arrays plus 'gt' (h, w). Returns stacked (N, nc) arrays and G."""
    out, G = {}, []
    for s in cn:
        g = getters(s, 'b' if s in ha else 'a')
        gt = g.pop('gt')
        idx = np.flatnonzero(gt.ravel() > 0)
        if not len(idx):
            continue
        idx = rng.choice(idx, min(sc.PX, len(idx)), replace=False)
        for k, v in g.items():
            out.setdefault(k, []).append(v.reshape(v.shape[0], -1)[:, idx].T)
        G.append(gt.ravel()[idx])
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}, np.concatenate(G).astype(np.int32)


def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    from student_distill import predict_logp
    out = Path(a.out).expanduser()
    tmp = out / 'tmp_fuse'
    tmp.mkdir(parents=True, exist_ok=True)
    prefix, logname = unit_files(a.unit)
    if a.unit == 'L25' and getattr(ft.param_groups, '__name__', '') != 'param_groups_lora':
        raise SystemExit('⛔ unit L25 needs the LoRA adapters: run it through scripts/sam3ft_lora.py run-fuse')
    logf = open(out / ('%s_%s.txt' % (logname, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('%s_%s_d%d_n%d.npz' % (prefix, a.dataset, d, N))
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
        OVR = sb.subset_override(S, N) is not None
        if OVR:
            log('  G-sub (halves) not applicable: tile subset from %s (G-override passed)' % sb.SUBSET_FILE)
        elif [sorted(x) for x in zmeta['halves']] != [sorted(ha), sorted(hb)]:
            raise SystemExit('⛔ G-sub: halves differ from Stage C')
        if list(z['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from Stage C')
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        cal_t = cn[:a.limit] if a.limit else cn
        halves = {'a': ha, 'b': hb}
        # ---- students on each half (Stage C's recipe and seeds)
        stu = {}
        for part in ('a', 'b'):
            ck = tmp / ('stu_%s_%s_d%d_%s%s.pt' % (STU_TAG or prefix, a.dataset, d, part,
                                                   ('_o%d' % STU_OFFSET) if STU_OFFSET else ''))
            if not ck.exists():
                items = [(sb.img_of(s, img_cal), (lambda f_: lambda: sc.gt_label(f_))(S['files_cal'][s])) for s in halves[part]]
                args = sc.student_args(a.student_weights, iters=3 if a.limit else None)
                t0 = time.time()
                model, bs = sc.train_one(items, nc, sc.student_seed(d, N, part) + STU_OFFSET, args, log)
                log('  %s d%d student %s: %d tiles, seed %d, %.0f s' % (a.dataset, d, part, len(halves[part]),
                                                                       sc.student_seed(d, N, part) + STU_OFFSET, time.time() - t0))
                torch.save(model.state_dict(), ck)
                del model
                torch.cuda.empty_cache()
            stu[part] = sc.load_student(ck, nc, torch)
        # ---- FT copies on each half; each scores the other half's calibration tiles and every evaluation tile
        Fcal, Fev, info_ft = {}, {'a': {}, 'b': {}}, {}
        for part in (() if FS_ONLY else ('a', 'b')):
            spec = ft.unit_spec(a.unit)
            _, trained = ft.param_groups(G.sam, spec['top'])     # the unit's whole trained set is restored
            snap = ft.snapshot(trained)
            cache_gt = lambda s: load_tile(S['files_cal'][s], 1)[1]  # noqa: E731
            torch.cuda.reset_peak_memory_stats()
            _, inf = ft.train_ft(G, halves[part], lambda s: sb.img_of(s, img_cal), cache_gt, spec,
                                 seed=ft_seed(d, part) + ft.SEED_OFFSET, log=log, steps=3 if a.limit else None)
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
        # ---- calibration pixels (Stage C's generator and order)

        def getters(s, oth):
            A, gt = load_tile(S['files_cal'][s], kc)
            full = np.load(S['files_cal'][s])['gt'].shape
            lp = predict_logp(stu[oth], sb.img_of(s, img_cal), torch, full)[:, ::kc, ::kc]
            Fs = (A if FS_ONLY else Fcal[s]).astype(np.float32)    # FS_ONLY: F unused (no FT arm is fitted or saved)
            if lp.shape[1:] != gt.shape or Fs.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s student %s, FT %s, gt %s' % (s, lp.shape, Fs.shape, gt.shape))
            return dict(P=A, F=Fs.astype(np.float16).astype(np.float32), L=lp, gt=gt)
        X, Gs = sample_pixels(cal_t, ha, getters, np.random.default_rng([sc.SEED, d, N, 17]))
        t0 = time.time()
        oP, bP = sc.fit_fusion(X['P'], X['L'], Gs, bg, nc)
        oF, bF = (None, None) if FS_ONLY else sc.fit_fusion(X['F'], X['L'], Gs, bg, nc)
        fit_s = time.time() - t0
        ic = [o_[0] for o_ in oP].index(zmeta['alphas']['FS'])
        log('  %s d%d fits: published alpha %s (Stage C %s), fine-tuned alpha %s; objectives FT %s' % (
            a.dataset, d, oP[bP][0], zmeta['alphas']['FS'], '-' if FS_ONLY else oF[bF][0],
            '-' if FS_ONLY else ' '.join('%.2f' % o_[3] for o_ in oF)))
        # ---- evaluation tiles
        acc = {}
        for s in ev:
            A, gt = load_tile(S['files_ev'][s], S['k'])
            m = gt > 0
            g1 = gt[m].astype(np.int64)
            full = np.load(S['files_ev'][s])['gt'].shape
            lps = [predict_logp(stu[p], sb.img_of(s, img_ev), torch, full)[:, ::S['k'], ::S['k']] for p in ('a', 'b')]
            Fm = A if FS_ONLY else mean_scores(Fev['a'][s], Fev['b'][s])
            if Fm.shape[1:] != gt.shape or any(x.shape[1:] != gt.shape for x in lps):
                raise SystemExit('⛔ G-gt: %s' % s)
            lpx = mean_logp(lps[0][:, m].T, lps[1][:, m].T)
            A16 = A.astype(np.float16).astype(np.float32)[:, m].T
            F16 = Fm.astype(np.float16).astype(np.float32)[:, m].T
            o = dict(FSr=sc.fused_conf(A16, lpx, g1, oP[bP], bg, nc), FSc=sc.fused_conf(A16, lpx, g1, oP[ic], bg, nc))
            if not FS_ONLY:
                o.update(FTS=sc.fused_conf(F16, lpx, g1, oF[bF], bg, nc), FTh=sc.fused_conf(F16, lpx, g1, oF[0], bg, nc))
            for k_, v in o.items():
                acc.setdefault(k_, []).append(v)
        arr = {k_: np.stack(v) for k_, v in acc.items()}
        nev = len(ev)
        was = sb.land_of(z['FS'][:nev].sum(0), real)
        now_c = sb.land_of(arr['FSc'].sum(0), real)
        lands = {k_: sb.land_of(arr[k_].sum(0), real) for k_ in arr}
        log('  %s d%d G-rep\': fused (published) at Stage C\'s alpha %.2f vs Stage C %.2f' % (a.dataset, d, now_c, was))
        log('    %s d%d n%d: %s (EV %d tiles)' % (a.dataset, d, N, ', '.join('%s %.2f' % (k_, lands[k_]) for k_ in
                                                                    ('FTS', 'FTh', 'FSr') if k_ in lands), nev))
        if OVR:
            log("    G-rep' not applicable: tile subset from %s (FSr %.2f at Stage C's alpha vs Stage C %.2f, descriptive)"
                % (sb.SUBSET_FILE, now_c, was))
        elif STU_OFFSET:
            log("    G-rep' not applicable: students retrained with seed offset %d (FSr %.2f at Stage C's alpha vs Stage C %.2f, "
                "descriptive)" % (STU_OFFSET, now_c, was))
        elif abs(now_c - was) > REP_TOL and not a.limit:
            raise SystemExit('⛔ G-rep\': retrained students at Stage C\'s alpha do not reproduce Stage C within %.1f' % REP_TOL)
        if a.limit:
            log('  smoke ok')
            return
        np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(dict(
            alpha=dict(FTS=None if FS_ONLY else oF[bF][0], FSr=oP[bP][0], stagec=zmeta['alphas']['FS']),
            objectives=[] if FS_ONLY else [o_[3] for o_ in oF], fs_only=FS_ONLY,
            rep=[now_c, was], fit_s=fit_s, ft=info_ft, halves=[ha, hb], real=real, bg=bg, nc=nc)), **arr)
        for p in ('a', 'b'):
            if not STU_TAG:      # shared students (same seeds for every unit) are kept for the next unit of the draw
                (tmp / ('stu_%s_%s_d%d_%s.pt' % (prefix, a.dataset, d, p))).unlink(missing_ok=True)
        del stu
        torch.cuda.empty_cache()
    log('%s %s DONE' % (DONE_WORD[a.unit], a.dataset))


# ============================================================================ scorecard (CPU)
def load_fuse(d_out, ds):
    """Per draw: FTS units, the n = 25 FT unit and Stage C's arms, on the same EV300 tiles."""
    d_out = Path(d_out).expanduser()
    draws = []
    for k in ft.DRAWS:
        f, g = d_out / ('FTS_%s_d%d_n%d.npz' % (ds, k, N)), d_out / ('F_%s_d%d_n25.npz' % (ds, k))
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


def card_fuse(d_out):
    res = {}
    for ds in ft.DATASETS:
        dr = load_fuse(d_out, ds)
        if dr is None:
            continue
        real = dr[0]['meta']['real']
        allc = list(range(dr[0]['meta']['nc']))
        A = lambda k: (lambda u: u[k])  # noqa: E731
        D = lambda a_, b_, cls=real: sb.diff_ci(ds, dr, A(a_), A(b_), cls)  # noqa: E731
        res[ds] = dict(FTS_FT=D('FTS', 'FT'), FTS_FS=D('FTS', 'FS'), FT_FTh=D('FT', 'FTh'), FTS_SS=D('FTS', 'SS'),
                       full_FTS_FT=D('FTS', 'FT', allc), full_FTS_FS=D('FTS', 'FS', allc),
                       land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in dr]))
                             for k in ('P_A', 'P_C', 'SS', 'FS', 'FT', 'FTh', 'FTS', 'FSr')},
                       alphas=[u['meta']['alpha']['FTS'] for u in dr], rep=[u['meta']['rep'] for u in dr])
    ds_ = [d for d in ft.DATASETS if d in res]
    pend = len(ds_) < len(ft.DATASETS)
    fmt = lambda k: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(res[d][k])) for d in ds_) or 'missing'  # noqa: E731
    P = [('A1-1', '⭐', 'the student adds to fine-tuned SAM 3: FTS − FT > 0 with interval > 0 on ≥ 3 of 5', fmt('FTS_FT'),
          sum(res[d]['FTS_FT'][1] > 0 for d in ds_) >= 3),
         ('A1-2', '', 'the fused fine-tune beats the fused published model: FTS − FS > 0 with interval > 0 on ≥ 3 of 5',
          fmt('FTS_FS'), sum(res[d]['FTS_FS'][1] > 0 for d in ds_) >= 3),
         ('A1-3', '', 'halving the tiles costs the fine-tune little: FT − FTh < 1.0 on ≥ 3 of 5', fmt('FT_FTh'),
          sum(res[d]['FT_FTh'][0] < 1.0 for d in ds_) >= 3)]
    P = [(k, st, p, m, None if pend else o) for k, st, p, m, o in P]
    return res, P


def cmd_card(a):
    res, P = card_fuse(a.dir)
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % tuple(x)) if x else '—'  # noqa: E731
    L = ['# Fine-tuned SAM 3 fused with the student: scorecard (prereg/predict_sam3_finetune.md, amendment A1)', '',
         'Generated by `scripts/sam3ft_fuse.py card`. n = 25, land-cover mIoU, mean of three draws, 95%% scene-bootstrap '
         'intervals (draw-paired, %d resamples). FTS = fine-tuned halves fused with the cross-fitted students; FT = SAM 3 '
         'fine-tuned on all 25 tiles (phase 1); FTh = the fine-tuned halves with scales and thresholds, no network; '
         'FS = Stage C\'s fused model; FSr = published scores with the retrained students (gate G-rep\').' % sb.B_BOOT, '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, ft.mark(o)) for k, st, p, m, o in P]
    L += ['', '| dataset | P_C | SS | FS | FT | FTh | FTS | FTS − FT | FTS − FS | full: FTS − FT | full: FTS − FS | FT − FTh | '
          'α (FTS) | G-rep\' (FSr at Stage C α / Stage C) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        la = r['land']
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s | %s | %s | %s | %s | %s |' % (
            ds, la['P_C'], la['SS'], la['FS'], la['FT'], la['FTh'], la['FTS'], f(r['FTS_FT']), f(r['FTS_FS']),
            f(r['full_FTS_FT']), f(r['full_FTS_FS']), f(r['FT_FTh']), ' / '.join(str(x) for x in r['alphas']),
            '; '.join('%.2f / %.2f' % tuple(x) for x in r['rep'])))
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
    check(ft_seed(0, 'a') != ft_seed(0, 'b') and ft_seed(1, 'a') != ft_seed(0, 'a'), 'FT half seeds distinct')
    a_, b_ = np.random.default_rng(0).random((2, 3, 4, 4)).astype(np.float16)
    check(np.allclose(mean_scores(a_, b_), (a_.astype(np.float32) + b_.astype(np.float32)) / 2), 'mean of FT scores')
    la, lb = np.log([[0.2, 0.8]]), np.log([[0.6, 0.4]])
    check(np.allclose(np.exp(mean_logp(la, lb)), [[0.4, 0.6]]), 'mean of student probabilities')
    # sample_pixels draws Stage C's pixels: same generator, same order, PX per tile
    rng_gt = np.random.default_rng(1)
    tiles = {s: rng_gt.integers(0, 4, (30, 30)) for s in ['t0', 't1', 't2', 't3']}
    cn, ha = sorted(tiles), ['t0', 't2']
    seen = []

    def getters(s, oth):
        seen.append((s, oth))
        return dict(P=np.stack([tiles[s]] * 3).astype(float), gt=tiles[s])
    old = sc.PX
    sc.PX = 50
    X, G = sample_pixels(cn, ha, getters, np.random.default_rng([0, 1, 25, 17]))
    r2 = np.random.default_rng([0, 1, 25, 17])
    ref = []
    for s in cn:
        idx = np.flatnonzero(tiles[s].ravel() > 0)
        ref.append(tiles[s].ravel()[r2.choice(idx, min(50, len(idx)), replace=False)])
    sc.PX = old
    check(np.array_equal(G, np.concatenate(ref)) and np.array_equal(X['P'][:, 0], G.astype(np.float32)),
          'pixels: Stage C generator and order; scores aligned with labels')
    check(seen == [('t0', 'b'), ('t1', 'a'), ('t2', 'b'), ('t3', 'a')], 'each tile scored by the other half')
    # the card on fake units: pairing and verdicts
    import tempfile
    rng = np.random.default_rng(2)

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 4)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    sb.SCENE['selftestfuse'] = dict(scene_re=r'^(\d+)_')
    old_ds, old_pcd = ft.DATASETS, ft.PCD
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ft.DATASETS, ft.PCD = ['selftestfuse', 'absentds'], tdp
        for k in ft.DRAWS:
            meta = json.dumps(dict(real=[0, 1, 2], nc=3, alpha=dict(FTS=1.0), rep=[50.0, 50.2]))
            np.savez(tdp / ('FTS_selftestfuse_d%d_n25.npz' % k), ev=ev, meta=meta, FTS=conf(150), FTh=conf(40), FSr=conf(90))
            np.savez(tdp / ('F_selftestfuse_d%d_n25.npz' % k), ev=ev, FT_B=conf(50), meta='{}')
            np.savez(tdp / ('C_selftestfuse_d%d_n25.npz' % k), ev=ev, FS=conf(100), SS=conf(80), P_C=conf(10), P_A=conf(0),
                     meta='{}')
        res, P = card_fuse(tdp)
        r = res['selftestfuse']
        check(r['FTS_FT'][1] > 0 and r['FTS_FS'][1] > 0 and r['FT_FTh'][0] > 0 and r['FTS_SS'][0] > 0,
              'card pairing: FTS − FT %+.2f, FTS − FS %+.2f, FT − FTh %+.2f' % (r['FTS_FT'][0], r['FTS_FS'][0], r['FT_FTh'][0]))
        check(all(o is None for *_, o in P), 'a dataset missing: verdicts pending')
        ft.DATASETS = ['selftestfuse']
        _, P1 = card_fuse(tdp)
        check([o for *_, o in P1] == [True, True, True] or [o for *_, o in P1][:2] == [False, False],
              'all datasets present: verdicts decided (%s)' % [o for *_, o in P1])
    ft.DATASETS, ft.PCD = old_ds, old_pcd
    sb.SCENE.pop('selftestfuse')
    check(unit_files('n25') == ('FTS', 'fuse') and unit_files('E25') == ('FTES', 'ftes')
          and unit_files('L25') == ('LRS', 'lrs') and DONE_WORD == dict(n25='FUSE', E25='FTES', L25='LRS'),
          'unit -> file prefix, log name and done word (n25 unchanged: FTS_, fuse_, FUSE)')
    check(ft.unit_spec('n25')['top'] == 0 and ft.unit_spec('E25')['top'] == ft.TOP == 8
          and ft.unit_spec('E25')['n'] == 25 and ft.unit_spec('E25')['steps'] == ft.unit_spec('n25')['steps']
          and ft.unit_spec('E25')['sb_unit'] == 'n25',
          'E25 = n25 plus the top 8 ViT blocks (same tiles order, steps, lr)')
    print('SAM3FT-FUSE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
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
    p.add_argument('--unit', default='n25', choices=sorted(UNITS))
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
