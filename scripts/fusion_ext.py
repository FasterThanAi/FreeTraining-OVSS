"""Fusion extension (prereg/predict_fusion_ext.md): three things the equal-label paper still owes.

  fullmiou   CPU. mIoU over ALL classes for Stage C's recorded arms, from its stored per-tile confusions.
  K          the 25-tile fused model on a CLIP pipeline (SegEarth-OV), same tiles, same students.
  U          classes that were never labelled, under fusion (Stage B's unseen unit, 200 tiles).
  maps       draw-0 prediction maps (zero-label, tuned, fused) for the qualitative figure.

Students are Stage C's recipe (prompt_stagec / student_distill, unchanged). SAM 3 is never run: both pipelines are
read from the recorded score caches.

    python scripts/fusion_ext.py selftest
    python scripts/fusion_ext.py fullmiou --dir ~/outputs/promptc --json results/promptc/full_miou.json
    python scripts/fusion_ext.py students --dataset potsdam --part K --img-cal CAL --out OUT --student-weights W
    python scripts/fusion_ext.py score    --dataset potsdam --part K --img-ev EV --img-cal CAL --out OUT
    python scripts/fusion_ext.py card --dir OUT --md results/fusion_ext/SCORECARD.md --json results/fusion_ext/fusion_ext.json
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

DATASETS = pc.DATASETS
NB = pc.NB
DRAWS = [0, 1, 2]
SAM, CLIP = 'SegEarth-OV3', 'SegEarth-OV'
N_K, N_U = 25, 200
CLIP_TOL = 0.0025            # G-clip (amendment A2): at most 0.25% of a tile's labelled pixels may change score bin
CLIP_MOVED = []
REP_TOL = 1.0                 # G-rep: retrained students reproduce Stage C's recorded FS land-cover within this
U_SEED = 1000                 # offset of the unseen-unit student seeds


# ============================================================================ pure pieces
def select(ds, method, draw, fair_dir=None, alt_root=None):
    old = pc.METHOD
    pc.METHOD = method
    try:
        kw = {}
        if fair_dir:
            kw['fair_dir'] = fair_dir
        if alt_root:
            kw['alt_root'] = alt_root
        return pc.selection(ds, draw=draw, **kw)
    finally:
        pc.METHOD = old


def edges_of(tau, nb=NB):
    return np.clip(np.rint(np.asarray(tau, float) * nb).astype(int), 0, nb)


def decide_fused(S16, lp, w, tau, alpha, bg, nb=NB):
    """Per-pixel fused decision, the rule hist_split + confusion_at score: argmax of log s + log w + alpha * lp,
    kept if the RAW score of that class reaches its threshold bin, else the catch-all / sink."""
    L = np.log(np.maximum(S16, 1e-12)) + np.log(np.asarray(w, np.float64))
    if alpha:
        L = L + alpha * lp
    pred = np.argmax(L, 1)
    conf = S16[np.arange(len(S16)), pred]
    b = np.clip((conf * nb).astype(np.int32), 0, nb - 1)
    e = edges_of(tau, nb)
    keep = (pred != bg) & (b >= e[np.minimum(pred, len(e) - 1)])
    return np.where(keep, pred, bg)


def neutral(lp, U):
    """Unlabelled classes get the student's best seen-class log-probability at the pixel: the student neither
    favours nor penalises them. lp: (N, nc)."""
    if not len(U):
        return lp
    out = np.array(lp, copy=True)
    seen = [c for c in range(lp.shape[1]) if c not in U]
    out[:, U] = lp[:, seen].max(1, keepdims=True)
    return out


def full_land(C, real):
    v = sb.iou_batch(np.asarray(C, float)[None])[0]
    return float(np.nanmean(v)), float(np.nanmean(v[real]))


def ci_diff(ds, per_draw, classes):
    """per_draw: list of (ev, A, B) with A, B (tiles, nc, ncp). Mean over draws of the difference of the mean IoU
    over `classes`, with a 95% scene-bootstrap interval, draw-paired (Stage B's diff_ci)."""
    est, boots = [], []
    for k, (ev, A, Bm) in enumerate(per_draw):
        W = sb.boot_weights(sb.scene_keys(ds, list(ev)), DRAWS[k])
        ca = np.einsum('bt,tij->bij', W, A.astype(float))
        cb = np.einsum('bt,tij->bij', W, Bm.astype(float))
        d = np.nanmean(sb.iou_batch(ca)[:, classes], 1) - np.nanmean(sb.iou_batch(cb)[:, classes], 1)
        est.append(d[0])
        boots.append(d)
    bt = np.mean(boots, 0)
    return [float(np.mean(est)), float(np.percentile(bt[1:], 2.5)), float(np.percentile(bt[1:], 97.5))]


# ============================================================================ fullmiou (CPU)
def cmd_fullmiou(a):
    d = Path(a.dir).expanduser()
    rec = json.loads((pc.REPO / 'results/promptc/stagec.json').read_text())['per']
    out, worst = {}, 0.0
    for ds in DATASETS:
        out[ds] = {}
        for n in sc.BUDGETS:
            acc = {}
            for k in DRAWS:
                z = np.load(d / ('C_%s_d%d_n%d.npz' % (ds, k, n)))
                real = json.loads(str(z['meta']))['real']
                for arm in ('P_A', 'P_C', 'L_B', 'SS', 'FS'):
                    f, l = full_land(z[arm].sum(0), real)
                    acc.setdefault(arm, []).append((f, l))
            cell = {}
            for arm, v in acc.items():
                cell[arm] = dict(full=float(np.mean([x[0] for x in v])), land=float(np.mean([x[1] for x in v])))
                worst = max(worst, abs(cell[arm]['land'] - rec[ds][str(n)]['land'][arm]))
            out[ds][str(n)] = cell
    print('  G-land: recomputed land-cover means against stagec.json, largest difference %.2e' % worst)
    if worst > 1e-6:
        raise SystemExit('⛔ G-land: the stored confusions do not reproduce stagec.json')
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    for ds in DATASETS:
        print('  %-9s full mIoU, n=25: no labels %.2f  tuned %.2f  network %.2f  fused %.2f' % (
            ds, *[out[ds]['25'][k]['full'] for k in ('P_A', 'P_C', 'SS', 'FS')]))
    print('FULLMIOU DONE')


# ============================================================================ students (GPU)
def unit_of(part):
    return (N_K, 0) if part == 'K' else (N_U, U_SEED)


def label_fn(f, U):
    def fn():
        g = sc.gt_label(f)
        if len(U):
            g = g.copy()
            g[np.isin(g, U)] = 255
        return g
    return fn


def cmd_students(a):
    import torch
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('students_%s_%s.txt' % (a.part, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    n, off = unit_of(a.part)
    draws = DRAWS if a.draws is None else [int(x) for x in a.draws.split(',')]
    for d in draws:
        S = select(a.dataset, SAM, d)
        U = sb.unseen_classes(S['real']) if a.part == 'U' else []
        cn = sb.cal_subset(S, n)
        ha, hb = sc.halves(cn, d, n)
        for part, tiles in (('a', ha), ('b', hb)):
            ck = out / ('stu_%s_%s_d%d_%s.pt' % (a.part, a.dataset, d, part))
            if (ck.exists() or (out / ('%s_%s_d%d.npz' % (a.part, a.dataset, d))).exists()) and not a.limit_iters:
                continue
            items = [(sb.img_of(s, a.img_cal), label_fn(S['files_cal'][s], U)) for s in tiles]
            args = sc.student_args(a.student_weights, iters=a.limit_iters or None)
            log('  %s part %s draw %d student %s: %d tiles, %d iters%s' % (
                a.dataset, a.part, d, part, len(tiles), args.iters,
                (', unlabelled classes %s' % [S['rec']['classes'][c] for c in U]) if U else ''))
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            model, bs = sc.train_one(items, S['nc'], sc.student_seed(d, n, part) + off, args, log)
            info = dict(seconds=time.time() - t0, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, batch=bs,
                        tiles=tiles, iters=args.iters, unseen=U)
            log('    %.0f s, peak %.0f MB' % (info['seconds'], info['peak_mb']))
            if a.limit_iters:
                return
            torch.save(model.state_dict(), ck)
            (out / (ck.stem + '.json')).write_text(json.dumps(info))
            del model
            torch.cuda.empty_cache()
    log('STUDENTS %s %s DONE' % (a.part, a.dataset))


# ============================================================================ score (GPU for the students only)
def clip_gate(root, ds, s, B, gt, train=False):
    """G-clip (amendment A2): the histogram of a regenerated CLIP score map differs from the recorded histogram of that
    tile on at most CLIP_TOL of its labelled pixels (half the L1 distance). Returns None where the record holds no
    histogram (Potsdam: the recorded full cache itself is used)."""
    from resolve_test import tile_hist
    f = Path(root).expanduser() / ('%s_%s%s' % (ds, CLIP, '_train' if train else '')) / 'cache' / (s + '.npz')
    if not f.is_file():
        return None
    h, o = tile_hist(B, gt)[0].astype(np.int64), np.load(f)['hist'].astype(np.int64)
    moved = np.abs(h - o).sum() / 2 / max(o.sum(), 1)
    CLIP_MOVED.append(float(moved))
    return bool(moved <= CLIP_TOL)


def cal_pixels(S, SC, cn, ha, stu, img_cal, d, n, torch, limit=0, gate=None):
    """Stage C's calibration pixels (same seed, same order): scores of both pipelines, cross-fitted student
    log-probabilities, ground truth."""
    from fair_eval import load_tile, cache_stride
    from student_distill import predict_logp
    nc = S['nc']
    k3 = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
    kc = (SC['k'] if not SC['sep'] else int(SC['rec']['grid_stride']) // cache_stride(SC['cal_cache'])) if SC else None
    rng = np.random.default_rng([sc.SEED, d, n, 17])
    P3, PC, Lp, Gs = [], [], [], []
    for s in (cn[:limit] if limit else cn):
        A, gt = load_tile(S['files_cal'][s], k3)
        other = stu['b'] if s in ha else stu['a']
        full = np.load(S['files_cal'][s])['gt'].shape
        lp = predict_logp(other, sb.img_of(s, img_cal), torch, full)[:, ::k3, ::k3]
        if lp.shape[1:] != gt.shape:
            raise SystemExit('⛔ G-gt: %s student %s, gt %s' % (s, lp.shape, gt.shape))
        idx = np.flatnonzero(gt.ravel() > 0)
        if not len(idx):
            continue
        idx = rng.choice(idx, min(sc.PX, len(idx)), replace=False)
        P3.append(A.reshape(nc, -1)[:, idx].T)
        if SC:
            B, gt2 = load_tile(SC['files_cal'][s], kc)
            if gt2.shape != gt.shape or not np.array_equal(gt2, gt):
                raise SystemExit('⛔ G-grid: %s: the two pipelines\' caches hold different ground truth' % s)
            if gate and gate(s, B, gt, SC['sep']) is False:
                print('⛔ G-clip: calibration tile %s: regenerated CLIP scores differ from the recorded histogram' % s, file=sys.stderr)
                raise SystemExit('⛔ G-clip: calibration tile %s' % s)
            PC.append(B.reshape(nc, -1)[:, idx].T)
        Lp.append(lp.reshape(nc, -1)[:, idx].T)
        Gs.append(gt.ravel()[idx])
    cat = lambda x: np.concatenate(x).astype(np.float32) if x else None  # noqa: E731
    return cat(P3), cat(PC), cat(Lp), np.concatenate(Gs).astype(np.int32)


def fit_unseen(Sx, Lp, G, U, bg, nc, tau_pub):
    """The fit never sees the unlabelled classes: their ground-truth pixels are dropped and their score columns are
    zeroed (so they are neither labels nor competitors). Afterwards they return with scale 1 and the published
    threshold."""
    keep = ~np.isin(G - 1, U)
    Sz = np.array(Sx[keep], copy=True)
    Sz[:, U] = 0.0
    opts, best = sc.fit_fusion(Sz, Lp[keep], G[keep], bg, nc)
    fixed = []
    for al, w, t, ob in opts:
        w, t = np.array(w, float), np.array(t, float)
        w[U] = 1.0
        t[U] = tau_pub
        fixed.append((al, w, t, ob))
    return fixed, best


def conf_px(S16, lp, g1, opt, bg, nc):
    return sc.conf_labels(g1, decide_fused(S16, lp, opt[1], opt[2], opt[0], bg), nc, sc.ncp_of(nc, bg))


def cmd_score(a):
    import torch
    from fair_eval import load_tile
    from student_distill import predict_logp
    out = Path(a.out).expanduser()
    logf = open(out / ('score_%s_%s.txt' % (a.part, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    n, _ = unit_of(a.part)
    pb, pcd = Path(a.promptb).expanduser(), Path(a.promptc).expanduser()
    draws = DRAWS if a.draws is None else [int(x) for x in a.draws.split(',')]
    for d in draws:
        f = out / ('%s_%s_d%d.npz' % (a.part, a.dataset, d))
        if f.exists() and not a.limit:
            log('  %s part %s draw %d: done before' % (a.dataset, a.part, d))
            continue
        S = select(a.dataset, SAM, d)
        SC = select(a.dataset, CLIP, d, alt_root=a.clip_alt_root) if a.part == 'K' else None
        gate = lambda s_, B_, g_, tr: clip_gate(a.clip_hist_root, a.dataset, s_, B_, g_, tr)  # noqa: E731
        n_gate = 0
        nc, bg, real = S['nc'], S['bg'], S['real']
        ncp = sc.ncp_of(nc, bg)
        U = sb.unseen_classes(real) if a.part == 'U' else []
        pub = dict(np.load(pb / ('pub_%s_d%d.npz' % (a.dataset, d))))
        pmeta = json.loads(str(pub.pop('meta')))
        ev = list(S['ev300'])
        if list(pub['ev']) != ev or (SC and (SC['ev300'] != ev or sorted(SC['cal']) != sorted(S['cal']))):
            raise SystemExit('⛔ G-sub: tiles differ from Stage B (or between the two pipelines)')
        cn = sb.cal_subset(S, n)
        if sorted(pmeta['params'][str(n)]['cal']) != sorted(cn):
            raise SystemExit('⛔ G-sub: calibration subset differs from Stage B')
        ha, hb = sc.halves(cn, d, n)
        stu = {p: sc.load_student(out / ('stu_%s_%s_d%d_%s.pt' % (a.part, a.dataset, d, p)), nc, torch) for p in ('a', 'b')}
        P3, PC, Lp, Gs = cal_pixels(S, SC, cn, ha, stu, a.img_cal, d, n, torch, a.limit, gate)
        t0 = time.time()
        fits = {}
        if a.part == 'K':
            fits['S'] = sc.fit_fusion(P3, Lp, Gs, bg, nc)
            fits['K'] = sc.fit_fusion(PC, Lp, Gs, bg, nc)
        else:
            fits['U'] = fit_unseen(P3, Lp, Gs, U, bg, nc, S['tau'])
        fit_s = time.time() - t0
        for k_, (o, b) in fits.items():
            log('  %s part %s draw %d fit %s: alpha %s, objective %s' % (
                a.dataset, a.part, d, k_, o[b][0], ' '.join('%.2f' % x[3] for x in o)))
        par = pmeta['params'][str(N_K)]
        tuned = (0.0, np.array(par['w'], float), np.array(par['tau_c'], float), 0.0)       # Stage B's P_C at 25 tiles
        acc, pix_ok, sec, maps = {}, True, [], {}
        for s in (ev[:a.limit] if a.limit else ev):
            A, gt = load_tile(S['files_ev'][s], S['k'])
            m = gt > 0
            g1 = gt[m].astype(np.int64)
            full = np.load(S['files_ev'][s])['gt'].shape
            t1 = time.time()
            lps = [predict_logp(stu[p], sb.img_of(s, a.img_ev), torch, full)[:, ::S['k'], ::S['k']] for p in ('a', 'b')]
            sec.append(time.time() - t1)
            if any(x.shape[1:] != gt.shape for x in lps):
                raise SystemExit('⛔ G-gt: %s' % s)
            lpx_map = np.log(np.maximum((np.exp(lps[0]) + np.exp(lps[1])) / 2, 1e-12)).astype(np.float32)
            lpx = lpx_map[:, m].T
            A16 = A.astype(np.float16).astype(np.float32)[:, m].T
            o = dict(P_A=sb.conf_of(pc.hist_of(A, gt), np.full(nc, S['tau']), bg))
            if a.part == 'K':
                B, gt2 = load_tile(SC['files_ev'][s], SC['k'])
                if not np.array_equal(gt2, gt):
                    raise SystemExit('⛔ G-grid: %s' % s)
                g_ok = gate(s, B, gt, False)
                if g_ok is False:
                    log('⛔ G-clip: evaluation tile %s: regenerated CLIP scores differ from the recorded histogram' % s)
                    raise SystemExit('⛔ G-clip: evaluation tile %s' % s)
                n_gate += g_ok is True
                B16 = B.astype(np.float16).astype(np.float32)[:, m].T
                o['K_A'] = sb.conf_of(pc.hist_of(B, gt), np.full(nc, SC['tau']), bg)
                for tag, X16 in (('S', A16), ('K', B16)):
                    opts, best = fits[tag]
                    for j, op in enumerate(opts):
                        o['%s_%d' % (tag, j)] = sc.fused_conf(X16, lpx, g1, op, bg, nc)
                    pix_ok &= bool(np.array_equal(conf_px(X16, lpx, g1, opts[best], bg, nc), o['%s_%d' % (tag, best)]))
                if d == 0:                                    # maps for the qualitative figure (SAM 3 pipeline)
                    Af = A.astype(np.float16).astype(np.float32).reshape(nc, -1).T
                    lf = lpx_map.reshape(nc, -1).T
                    one = np.ones(nc)
                    opb = fits['S'][0][fits['S'][1]]
                    maps[s] = np.stack([
                        decide_fused(Af, lf, one, np.full(nc, S['tau']), 0.0, bg),
                        decide_fused(Af, lf, tuned[1], tuned[2], 0.0, bg),
                        decide_fused(Af, lf, opb[1], opb[2], opb[0], bg),
                        gt.ravel().astype(np.int64) - 1]).astype(np.int16).reshape(4, *gt.shape)
            else:
                opts, best = fits['U']
                keep = neutral(lpx, U)
                o['R_U'] = sc.fused_conf(A16, None, g1, opts[0], bg, nc)
                o['U_keep'] = sc.fused_conf(A16, keep, g1, opts[best], bg, nc)
                o['U_naive'] = sc.fused_conf(A16, lpx, g1, opts[best], bg, nc)
                pix_ok &= bool(np.array_equal(conf_px(A16, keep, g1, opts[best], bg, nc), o['U_keep']))
            for k_, v in o.items():
                acc.setdefault(k_, []).append(v)
        arr = {k_: np.stack(v) for k_, v in acc.items()}
        nev = len(arr['P_A'])
        if not np.array_equal(arr['P_A'], pub['P_A'][:nev]):
            raise SystemExit('⛔ G-A: published SAM 3 does not reproduce Stage B on %s draw %d' % (a.dataset, d))
        if not pix_ok:
            raise SystemExit('⛔ G-pix: the per-pixel fused decision differs from the histogram path')
        info = dict(part=a.part, n=n, real=real, bg=bg, nc=nc, classes=S['rec']['classes'], unseen=U, fit_s=fit_s,
                    student_s_per_tile=float(np.mean(sec)), halves=[ha, hb],
                    students={p: json.loads((out / ('stu_%s_%s_d%d_%s.json' % (a.part, a.dataset, d, p))).read_text())
                              for p in ('a', 'b')})
        if a.part == 'K':
            bS, bK = fits['S'][1], fits['K'][1]
            arr['S_FS'], arr['K_C'], arr['K_FS'] = arr['S_%d' % bS], arr['K_0'], arr['K_%d' % bK]
            info['alphas'] = dict(S=fits['S'][0][bS][0], K=fits['K'][0][bK][0])
            info['tau_clip'] = SC['tau']
            info['clip_gate_tiles'] = int(n_gate)
            info['clip_moved_max'] = max(CLIP_MOVED) if CLIP_MOVED else None
            info['clip_moved_mean'] = float(np.mean(CLIP_MOVED)) if CLIP_MOVED else None
            log('  %s draw %d G-clip: %d evaluation tiles within %.2f%% of the recorded histograms (largest %.4f%%)%s' % (
                a.dataset, d, n_gate, 100 * CLIP_TOL, 100 * (max(CLIP_MOVED) if CLIP_MOVED else 0),
                '' if n_gate else ' (none recorded: the recorded full cache is used)'))
            z = np.load(pcd / ('C_%s_d%d_n%d.npz' % (a.dataset, d, n)))
            if list(z['ev'])[:nev] != ev[:nev]:
                raise SystemExit('⛔ G-sub: Stage C evaluation tiles differ')
            now, was = sb.land_of(arr['S_FS'].sum(0), real), sb.land_of(z['FS'][:nev].sum(0), real)
            info['rep'] = [now, was]
            log('  %s draw %d G-rep: fused SAM 3 with retrained students %.2f, Stage C recorded %.2f' % (a.dataset, d, now, was))
            if abs(now - was) > REP_TOL and not a.limit:
                raise SystemExit('⛔ G-rep: retrained students do not reproduce Stage C within %.1f' % REP_TOL)
            log('    land-cover: CLIP no labels %.2f  tuned %.2f  fused %.2f (alpha %s)' % (
                sb.land_of(arr['K_A'].sum(0), real), sb.land_of(arr['K_C'].sum(0), real),
                sb.land_of(arr['K_FS'].sum(0), real), info['alphas']['K']))
        else:
            info['alpha'] = fits['U'][0][fits['U'][1]][0]
            seen = [c for c in real if c not in U]
            row = lambda k_: (np.nanmean(sb.iou_batch(arr[k_].sum(0)[None].astype(float))[0][U]),  # noqa: E731
                              np.nanmean(sb.iou_batch(arr[k_].sum(0)[None].astype(float))[0][seen]))
            log('  %s draw %d unlabelled / labelled classes IoU: reference %.2f / %.2f  keep %.2f / %.2f  naive %.2f / %.2f' % (
                a.dataset, d, *row('R_U'), *row('U_keep'), *row('U_naive')))
        if a.limit:
            log('  smoke (%d tiles) ok' % nev)
            return
        np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(info), **arr)
        if maps:
            np.savez_compressed(out / ('maps_%s.npz' % a.dataset), tiles=np.array(list(maps)),
                                **{'m%d' % i: v for i, v in enumerate(maps.values())})
        for p in ('a', 'b'):
            ck = out / ('stu_%s_%s_d%d_%s.pt' % (a.part, a.dataset, d, p))
            if a.drop_students and ck.exists():
                ck.unlink()
        del stu
        torch.cuda.empty_cache()
    log('SCORE %s %s DONE' % (a.part, a.dataset))


# ============================================================================ scorecard
def load(d, part, ds):
    out = []
    for k in DRAWS:
        f = Path(d) / ('%s_%s_d%d.npz' % (part, ds, k))
        if not f.is_file():
            return None
        z = dict(np.load(f))
        z['meta'] = json.loads(str(z['meta']))
        out.append(z)
    return out


def results(d, promptc):
    R = dict(K={}, U={})
    for ds in DATASETS:
        K = load(d, 'K', ds)
        if K:
            real = K[0]['meta']['real']
            allc = list(range(K[0]['meta']['nc']))
            rec = [np.load(Path(promptc) / ('C_%s_d%d_n%d.npz' % (ds, k, N_K))) for k in DRAWS]
            pair = lambda a_, b_, src_a=None, src_b=None: [  # noqa: E731
                (z['ev'], (src_a or z)[a_] if src_a is None else src_a[i][a_], (src_b or z)[b_] if src_b is None else src_b[i][b_])
                for i, z in enumerate(K)]
            mean = lambda arm, cls, src=None: float(np.mean([  # noqa: E731
                np.nanmean(sb.iou_batch((src[i] if src else z)[arm].sum(0)[None].astype(float))[0][cls]) for i, z in enumerate(K)]))
            r = dict(
                K_A=mean('K_A', real), K_C=mean('K_C', real), K_FS=mean('K_FS', real),
                K_A_full=mean('K_A', allc), K_C_full=mean('K_C', allc), K_FS_full=mean('K_FS', allc),
                S_A=mean('P_A', real), S_C=mean('P_C', real, rec), S_FS=mean('S_FS', real), S_FS_rec=mean('FS', real, rec),
                SS=mean('SS', real, rec),
                K_FS_C=ci_diff(ds, pair('K_FS', 'K_C'), real), K_FS_C_full=ci_diff(ds, pair('K_FS', 'K_C'), allc),
                K_FS_A=ci_diff(ds, pair('K_FS', 'K_A'), real), K_C_A=ci_diff(ds, pair('K_C', 'K_A'), real),
                S_FS_C=ci_diff(ds, pair('S_FS', 'P_C', None, rec), real),
                S_K=ci_diff(ds, pair('S_FS', 'K_FS'), real),
                K_SS=ci_diff(ds, pair('K_FS', 'SS', None, rec), real),
                alphas=[z['meta']['alphas'] for z in K], rep=[z['meta']['rep'] for z in K],
                cost=dict(student_min=float(np.mean([s['seconds'] for z in K for s in z['meta']['students'].values()])) / 60,
                          peak_gb=float(np.max([s['peak_mb'] for z in K for s in z['meta']['students'].values()])) / 1024,
                          s_per_tile=float(np.mean([z['meta']['student_s_per_tile'] for z in K]))))
            R['K'][ds] = r
        Uu = load(d, 'U', ds)
        if Uu:
            m = Uu[0]['meta']
            U, real = m['unseen'], m['real']
            seen = [c for c in real if c not in U]
            pair = lambda a_, b_: [(z['ev'], z[a_], z[b_]) for z in Uu]  # noqa: E731
            mean = lambda arm, cls: float(np.mean([  # noqa: E731
                np.nanmean(sb.iou_batch(z[arm].sum(0)[None].astype(float))[0][cls]) for z in Uu]))
            R['U'][ds] = dict(
                classes=[m['classes'][c] for c in U],
                ref_unseen=mean('R_U', U), ref_seen=mean('R_U', seen),
                keep_unseen=ci_diff(ds, pair('U_keep', 'R_U'), U), naive_unseen=ci_diff(ds, pair('U_naive', 'R_U'), U),
                keep_seen=ci_diff(ds, pair('U_keep', 'R_U'), seen), keep_land=ci_diff(ds, pair('U_keep', 'R_U'), real),
                keep_full=ci_diff(ds, pair('U_keep', 'R_U'), list(range(m['nc']))),
                naive_land=ci_diff(ds, pair('U_naive', 'R_U'), real), alphas=[z['meta']['alpha'] for z in Uu])
    return R


def predictions(R):
    K, U = R['K'], R['U']
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    P = []

    def add(key, star, text, cells, ok_fn, need, src):
        got = {ds: cells(src[ds]) for ds in src}
        n_ok = sum(bool(ok_fn(src[ds])) for ds in src)
        P.append(dict(key=key, star=star, text=text, cells=got, passed=n_ok, need=need, ok=bool(n_ok >= need and len(src) >= need)))
    if K:
        add('K1', True, 'kill line: on the CLIP pipeline, with 25 tiles, fused − tuned ≥ +1.0 land-cover with its interval above 0, on ≥ 4 of 5',
            lambda r: f(r['K_FS_C']), lambda r: r['K_FS_C'][0] >= 1.0 and r['K_FS_C'][1] > 0, 4, K)
        add('K2', False, 'the gain is larger on the weaker pipeline: (fused − tuned) on CLIP > on SAM 3, on ≥ 4 of 5',
            lambda r: '%+.2f vs %+.2f' % (r['K_FS_C'][0], r['S_FS_C'][0]), lambda r: r['K_FS_C'][0] > r['S_FS_C'][0], 4, K)
        add('K3', False, 'the foundation model still matters: fused SAM 3 − fused CLIP > 0 (interval above 0), on ≥ 4 of 5',
            lambda r: f(r['S_K']), lambda r: r['S_K'][1] > 0, 4, K)
        add('K4', False, 'fused CLIP is not clearly below the network alone: fused CLIP − network ≥ −1.0, on ≥ 4 of 5',
            lambda r: f(r['K_SS']), lambda r: r['K_SS'][0] >= -1.0, 4, K)
        add('K5', False, 'full mIoU agrees: fused − tuned on CLIP > 0 over all classes (interval above 0), on ≥ 4 of 5',
            lambda r: f(r['K_FS_C_full']), lambda r: r['K_FS_C_full'][1] > 0, 4, K)
    if U:
        add('U1', True, 'kill line: unlabelled classes survive fusion: keep − reference ≥ −1.0 IoU on the unlabelled classes, on ≥ 4 of 5',
            lambda r: f(r['keep_unseen']), lambda r: r['keep_unseen'][0] >= -1.0, 4, U)
        add('U2', False, 'the plain fused rule loses them: naive − reference ≤ −5.0 on the unlabelled classes, on ≥ 4 of 5',
            lambda r: f(r['naive_unseen']), lambda r: r['naive_unseen'][0] <= -5.0, 4, U)
        add('U3', False, 'the labelled classes still gain: keep − reference ≥ +2.0 with its interval above 0, on ≥ 4 of 5',
            lambda r: f(r['keep_seen']), lambda r: r['keep_seen'][0] >= 2.0 and r['keep_seen'][1] > 0, 4, U)
        add('U4', False, 'land-cover mIoU over all real classes rises: keep − reference > 0 (interval above 0), on ≥ 4 of 5',
            lambda r: f(r['keep_land']), lambda r: r['keep_land'][1] > 0, 4, U)
    return P


def branch(P):
    ok = {p['key']: p['ok'] for p in P}
    out = []
    if 'K1' in ok:
        out.append('K1 ✅: the 25-tile result is not specific to SAM 3; the paper reports both pipelines.' if ok['K1'] else
                   'K1 ⛔: the fused model\'s 25-tile lead is not shown on the CLIP pipeline; the paper states that its result is for SAM 3 only. No other CLIP pipeline, weight grid or student is tried on these tiles.')
    if 'U1' in ok:
        out.append('U1 ✅: with the neutral rule the fused model keeps the classes that were never labelled; the paper lifts the restriction to labelled classes, for this rule.' if ok['U1'] else
                   'U1 ⛔: fusion costs the unlabelled classes even with the neutral rule; the paper keeps its claim restricted to labelled classes and reports the loss. No second rule is tried on these tiles.')
    return ' '.join(out)


def cmd_card(a):
    R = results(Path(a.dir).expanduser(), Path(a.promptc).expanduser())
    P = predictions(R)
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    L = ['# Fusion extension: scorecard (prereg/predict_fusion_ext.md)', '',
         'Generated by `scripts/fusion_ext.py card` from the prediction list. Land-cover mIoU unless marked; mean of three draws, '
         '300 evaluation tiles per draw (UAVid 70), 95% scene bootstrap. K: 25 labelled tiles, SegEarth-OV (CLIP) scores from the '
         'recorded caches, Stage C\'s students retrained from the same seeds. U: 200 labelled tiles with a third of the classes '
         'never labelled (Stage B\'s unseen unit).', '',
         '| | | prediction | measured | passed | |', '|---|---|---|---|---|---|']
    for p in P:
        L.append('| %s | %s | %s | %s | %d (need %d) | %s |' % (
            p['key'], '⭐' if p['star'] else '', p['text'], ', '.join('%s %s' % kv for kv in p['cells'].items()),
            p['passed'], p['need'], '✅' if p['ok'] else '⛔'))
    L += ['', '**Branch:** ' + branch(P)]
    if R['K']:
        L += ['', '## K: the fused model on a CLIP pipeline, 25 tiles', '',
              '| dataset | CLIP no labels | tuned | fused | fused − tuned | fused − tuned, full mIoU | SAM 3 fused − tuned (same students) | SAM 3 fused − CLIP fused | CLIP fused − network alone |',
              '|---|---|---|---|---|---|---|---|---|']
        for ds, r in R['K'].items():
            L.append('| %s | %.2f | %.2f | %.2f | %s | %s | %s | %s | %s |' % (
                ds, r['K_A'], r['K_C'], r['K_FS'], f(r['K_FS_C']), f(r['K_FS_C_full']), f(r['S_FS_C']), f(r['S_K']), f(r['K_SS'])))
        L += ['', 'Full mIoU (all classes): ' + '; '.join('%s no labels %.2f, tuned %.2f, fused %.2f' % (
            ds, r['K_A_full'], r['K_C_full'], r['K_FS_full']) for ds, r in R['K'].items()) + '.', '',
              '### Gate G-rep and fusion weights', '',
              '| dataset | fused SAM 3, retrained students (per draw) | Stage C recorded | alpha on SAM 3 | alpha on CLIP | student min | peak GB | student s/tile (two passes) |',
              '|---|---|---|---|---|---|---|---|']
        for ds, r in R['K'].items():
            L.append('| %s | %s | %s | %s | %s | %.0f | %.1f | %.2f |' % (
                ds, ' / '.join('%.2f' % x[0] for x in r['rep']), ' / '.join('%.2f' % x[1] for x in r['rep']),
                ' / '.join(str(x['S']) for x in r['alphas']), ' / '.join(str(x['K']) for x in r['alphas']),
                r['cost']['student_min'], r['cost']['peak_gb'], r['cost']['s_per_tile']))
    if R['U']:
        L += ['', '## U: classes never labelled, 200 tiles', '',
              '| dataset | unlabelled classes | reference IoU, unlabelled / labelled | keep − reference, unlabelled | naive − reference, unlabelled | keep − reference, labelled | keep − reference, land-cover | full mIoU | alpha |',
              '|---|---|---|---|---|---|---|---|---|']
        for ds, r in R['U'].items():
            L.append('| %s | %s | %.2f / %.2f | %s | %s | %s | %s | %s | %s |' % (
                ds, ', '.join(r['classes']), r['ref_unseen'], r['ref_seen'], f(r['keep_unseen']), f(r['naive_unseen']),
                f(r['keep_seen']), f(r['keep_land']), f(r['keep_full']), ' / '.join(str(x) for x in r['alphas'])))
        L += ['', 'Reference: scales and thresholds fitted on the labelled classes only; unlabelled classes at scale 1 and the '
              'published threshold. Keep: the fused rule with the student\'s term for an unlabelled class set to its best '
              'labelled-class value at the pixel. Naive: the fused rule with the student\'s own (near-zero) probability.']
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(predictions=P, branch=branch(P), results=R), indent=1))
    for p in P:
        print('| %s | %s | %s |' % (p['key'], ', '.join('%s %s' % kv for kv in p['cells'].items()), '✅' if p['ok'] else '⛔'))
    print('CARD DONE')


# ============================================================================ self-test (CPU)
def selftest(a):
    ok = True

    def check(c, msg):
        nonlocal ok
        ok &= bool(c)
        print('  %s %s' % ('✅' if c else '⛔', msg))
    rng = np.random.default_rng(0)
    nc, N = 5, 4000
    for bg in (0, 5):                                                  # a catch-all class, and a sink
        G = rng.integers(1, nc + 1, N).astype(np.int32)
        S = rng.random((N, nc)).astype(np.float16).astype(np.float32) * 0.6
        S[np.arange(N), G - 1] += 0.3 * (rng.random(N) < 0.6)
        S = np.clip(S, 0, 1).astype(np.float16).astype(np.float32)
        lp = np.log(np.maximum(rng.dirichlet(np.ones(nc), N), 1e-12)).astype(np.float32)
        w = np.array([1.0, 0.8, 1.3, 1.0, 0.6])
        t = np.array([0.2, 0.35, 0.1, 0.5, 0.3])
        for al in (0.0, 0.5, 2.0):
            op = (al, w, t, 0.0)
            same = np.array_equal(conf_px(S, lp, G.astype(np.int64), op, bg, nc), sc.fused_conf(S, lp, G, op, bg, nc))
            check(same, 'per-pixel fused decision equals the histogram path (bg %d, alpha %s)' % (bg, al))
    # neutral rule: an unlabelled class the student never saw
    U = [2]
    G = np.repeat(np.arange(1, nc + 1), 400).astype(np.int32)
    S = np.full((len(G), nc), 0.2, np.float32)
    S[np.arange(len(G)), G - 1] = 0.7                                  # SAM 3 is right everywhere
    p = np.full((len(G), nc), 0.02, np.float64)
    seen_true = np.where(np.isin(G - 1, U), 0, G - 1)                  # the student calls the unlabelled class "class 0"
    p[np.arange(len(G)), seen_true] = 0.9
    p[:, U] = 1e-6
    lp = np.log(p / p.sum(1, keepdims=True)).astype(np.float32)
    op = (2.0, np.ones(nc), np.full(nc, 0.3), 0.0)
    iou = lambda C: sb.iou_batch(C[None].astype(float))[0]  # noqa: E731
    naive = iou(sc.fused_conf(S, lp, G, op, nc, nc))
    keep = iou(sc.fused_conf(S, neutral(lp, U), G, op, nc, nc))
    check(naive[2] < 1 and keep[2] > 99, 'neutral rule keeps an unlabelled class that the plain fused rule erases (%.0f vs %.0f IoU)' % (keep[2], naive[2]))
    check(np.array_equal(neutral(lp, U)[:, [0, 1, 3, 4]], lp[:, [0, 1, 3, 4]]), 'neutral rule leaves the labelled classes\' student terms unchanged')
    # fit_unseen: unlabelled classes return with scale 1 and the published threshold
    opts, best = fit_unseen(S, lp, G, U, nc, nc, 0.3)
    check(all(o[1][2] == 1.0 and o[2][2] == 0.3 for o in opts), 'fit for the unseen unit: unlabelled classes keep scale 1 and the published threshold')
    # label function hides unlabelled classes
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / 't.npz'
        np.savez(fp, gt=np.array([[0, 1, 2], [3, 4, 5]], np.uint8))
        g = label_fn(fp, [2])()
        check(g.tolist() == [[255, 0, 1], [255, 3, 4]], 'student labels: unlabelled classes become ignore (255), others unchanged')
    # bootstrap difference and scorer on synthetic units
    C = np.zeros((6, 3, 3), np.int64)
    C[:, np.arange(3), np.arange(3)] = 50
    Bm = C.copy()
    Bm[:, 0, 0], Bm[:, 0, 1] = 25, 25
    old = sb.SCENE.get('zz')
    sb.SCENE['zz'] = {}
    d = ci_diff('zz', [(np.array(list('abcdef')), C, Bm)] * 3, [0, 1, 2])
    if old is None:
        del sb.SCENE['zz']
    check(d[0] > 0 and d[1] > 0, 'scene bootstrap: a better arm has a positive difference with its interval above 0 (%+.1f)' % d[0])
    fake = dict(K={ds: dict(K_FS_C=[3, 1, 5], S_FS_C=[2, 1, 3], S_K=[9, 5, 12], K_SS=[0.5, -1, 2], K_FS_C_full=[2, 1, 3]) for ds in DATASETS},
                U={ds: dict(keep_unseen=[-3, -5, -1], naive_unseen=[-30, -40, -20], keep_seen=[5, 3, 7], keep_land=[2, 1, 3]) for ds in DATASETS})
    Pf = {p['key']: p['ok'] for p in predictions(fake)}
    check(Pf == dict(K1=True, K2=True, K3=True, K4=True, K5=True, U1=False, U2=True, U3=True, U4=True),
          'scorer: synthetic units give K1-K5 ✅, U1 ⛔, U2-U4 ✅')
    check('restricted to labelled classes' in branch(predictions(fake)), 'branch text follows the verdicts')
    print('FUSION-EXT-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('fullmiou'); p.add_argument('--dir', default='~/outputs/promptc'); p.add_argument('--json', required=True)
    for name in ('students', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--dataset', required=True, choices=DATASETS)
        p.add_argument('--part', required=True, choices=['K', 'U'])
        p.add_argument('--img-cal', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--draws')
        if name == 'students':
            p.add_argument('--student-weights', required=True)
            p.add_argument('--limit-iters', type=int, default=0)
        else:
            p.add_argument('--img-ev', required=True)
            p.add_argument('--promptb', default='~/outputs/promptb')
            p.add_argument('--promptc', default='~/outputs/promptc')
            p.add_argument('--clip-alt-root', default='~/outputs/resolve_hist')
            p.add_argument('--clip-hist-root', default='~/outputs/resolve_hist')
            p.add_argument('--limit', type=int, default=0)
            p.add_argument('--drop-students', action='store_true')
    p = sub.add_parser('card')
    p.add_argument('--dir', required=True); p.add_argument('--promptc', default='~/outputs/promptc')
    p.add_argument('--md', required=True); p.add_argument('--json', required=True)
    a = ap.parse_args()
    dict(selftest=selftest, fullmiou=cmd_fullmiou, students=cmd_students, score=cmd_score, card=cmd_card)[a.cmd](a)


if __name__ == '__main__':
    main()
