"""Keeping never-labelled classes after fine-tuning SAM 3, phase 0: the ceiling (prereg/predict_sam3ft_scope.md).

Phase P3's unseen unit (200 calibration tiles, a fixed third of the real classes never labelled: ignored in training,
their tau = published) is retrained with P3's tiles, seed, tile order, recipe and steps (the weights were not kept).
On the same EV300 tiles every known label-free remedy is scored on the same fine-tuned model, next to two bounds:

  P    published scores (recorded cache), P_U's tau                        -- equals recorded P_U exactly (G-pub)
  FT   fine-tuned scores for every word, tau refitted (P3's FT_B rule)
  S    scope: fine-tuned rows for labelled classes, published rows for never-labelled ones (DitHub's routing;
       FC-CLIP's ensemble at alpha 0, beta 1)
  E    FC-CLIP's geometric ensemble at its defaults: s_ft^(1-a) s_pub^a (a 0.4) labelled, s_ft^(1-b) s_pub^b (b 0.8) not
  W    WiSE-FT: weights 0.5 published + 0.5 fine-tuned (second GPU pass)
  D    deferral: where P decides a never-labelled class keep it, else S
  CSf  calibrated stacking on S: labelled scores x exp(-gamma) in the argmax only; gamma (grid 0..3) matches P's share
       of never-labelled pixels on the evaluation images, no labels
  CSp  the same, gamma chosen with the evaluation labels (peeking bound)
  O    anchor ceiling (peeking): never-labelled pixels decided as P, all others as S
Labelled classes' tau is refitted on the 200 tiles for each arm's own scores (never-labelled rows zeroed); the
never-labelled tau stays published. Decisions: the segmentor's rule per pixel (float16, argmax, binned conf >= tau).

    python scripts/sam3ft_scope.py selftest                                                     # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_scope.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft --save-weights                    # GPU
    python scripts/sam3ft_scope.py card --dir ~/fable_outputs/sam3ft --md results/sam3ft/SCORECARD_scope.md \\
        --json results/sam3ft/sam3ft_scope.json                                                  # CPU
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc      # noqa: E402
import prompt_stageb as sb       # noqa: E402
import sam3_finetune as ft       # noqa: E402
import sam3ft_pixels as px       # noqa: E402

WISE_A = 0.5                     # WiSE-FT: "we recommend alpha = 0.5 when no domain knowledge is available"
FC_A, FC_B = 0.4, 0.8            # FC-CLIP's defaults (alpha seen, beta unseen)
GAMMAS = np.round(np.arange(31) * 0.1, 1)          # 0.0, 0.1, ..., 3.0 (log units)
ROOM = 2.0                       # Z1, Z6: O - B on H
LOSING = ['loveda', 'vaihingen', 'uavid', 'dlrsd']  # fixed from P3's record (F6 < -0.5)
REP_TOL = 2.0                    # G-rep: retrained FT land-cover within 2.0 of P3's record, per unit
F6_HARM = -0.5
TILE_ARMS = ['P', 'FT', 'S', 'E', 'W', 'D', 'CSf', 'O']
FREE = ['S', 'E', 'W', 'D', 'CSf']
KEYS = ['U', 'Lab', 'H', 'land', 'full']
DATASETS = ft.DATASETS


# ============================================================================ pure pieces
def rows16(L):
    """(pixels, classes) matrix of the float16-rounded scores, row-major pixel order (as resolve_test.tile_hist)."""
    L16 = np.asarray(L).astype(np.float16).astype(np.float32)
    return L16.reshape(L16.shape[0], -1).T


def decide_rows(S, tau, bg, w=None, nb=pc.NB):
    """The segmentor's rule on a rows16 matrix: argmax of the scores x w (w scales the argmax only, as
    argmax_reorder.hist_at), confidence = the raw score binned into nb bins, kept if bin >= rint(tau * nb), else the
    catch-all / sink."""
    pred = np.argmax(S if w is None else S * np.asarray(w, float), axis=1)
    conf = S[np.arange(len(pred)), pred]
    b = np.clip((conf * nb).astype(np.int32), 0, nb - 1)
    edges = np.clip(np.rint(np.asarray(tau, float) * nb).astype(int), 0, nb)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, len(edges) - 1)])
    return np.where(keep, pred, bg).astype(np.int64)


def decide_grid(L, tau, bg, w=None, nb=pc.NB):
    """The segmentor's rule for EVERY grid pixel (row-major). With gt > 0 selected it equals
    sam3ft_pixels.decide_px, and summed per class it equals conf_of(hist_of(L, gt, w), tau) (self-test)."""
    return decide_rows(rows16(L), tau, bg, w, nb)


def labelled(gt):
    """Mask of labelled grid pixels (row-major) and their class index (gt - 1)."""
    g = np.asarray(gt).reshape(-1)
    m = g > 0
    return m, g[m].astype(np.int64) - 1


def conf_from(g, dec, nc, ncp):
    return np.bincount(g * ncp + dec, minlength=nc * ncp).reshape(nc, ncp).astype(np.int64)


def mix_rows(Lf, Lp, U):
    """Scope: fine-tuned rows, never-labelled rows replaced by the published ones (exact copies)."""
    L = np.array(Lf, np.float32, copy=True)
    L[list(U)] = np.asarray(Lp, np.float32)[list(U)]
    return L


def geo_ens(Lf, Lp, U, a=FC_A, b=FC_B):
    """FC-CLIP Eq. 7 on SAM 3's per-word scores: s_ft^(1-a) s_pub^a for labelled classes, s_ft^(1-b) s_pub^b for U."""
    nc = np.asarray(Lf).shape[0]
    e = np.full((nc,) + (1,) * (np.asarray(Lf).ndim - 1), a, np.float64)
    e[list(U)] = b
    f = np.clip(np.asarray(Lf, np.float64), 0.0, 1.0)
    p = np.clip(np.asarray(Lp, np.float64), 0.0, 1.0)
    return (f ** (1.0 - e) * p ** e).astype(np.float32)


def w_vec(nc, U, gamma):
    """Calibrated stacking as a per-class argmax scale: every class not in U (labelled, catch-all included) x e^-gamma."""
    w = np.full(nc, np.exp(-float(gamma)))
    w[list(U)] = 1.0
    return w


def fit_u(H, U, bg, tau_pub):
    """P3's rule: tau fitted on the calibration histogram with never-labelled rows zeroed; never-labelled tau published."""
    t = np.asarray(pc.fit(sb.zero_rows(H, U), bg), float)
    t[list(U)] = tau_pub
    return t


def pick_gamma(share_p, shares):
    """Label-free gamma: the grid value whose never-labelled pixel share is closest to the published model's; ties to
    the smaller gamma."""
    return int(np.argmin(np.abs(np.asarray(shares, float) - float(share_p))))


def mvec(Cb, U, seen, real):
    """Metrics for a batch of confusions (B, nc, ncp): U-, Lab-mIoU, their harmonic mean H, land-cover, full."""
    iou = sb.iou_batch(np.asarray(Cb, float))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        u = np.nanmean(iou[:, U], 1)
        lb = np.nanmean(iou[:, seen], 1)
        h = np.where(u + lb > 0, 2 * u * lb / np.where(u + lb > 0, u + lb, 1), 0.0)
        return dict(U=u, Lab=lb, H=h, land=np.nanmean(iou[:, real], 1), full=np.nanmean(iou, 1))


def metrics(C, U, seen, real):
    return {k: float(v[0]) for k, v in mvec(np.asarray(C)[None], U, seen, real).items()}


# ============================================================================ GPU
def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rec_dir = Path(a.rec_dir).expanduser()
    logf = open(out / ('scope_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('Z_%s_d%d.npz' % (a.dataset, d))
        if f.exists() and not a.limit:
            log('  %s draw %d: done before' % (a.dataset, d))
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
        zr = np.load(rec_dir / ('F_%s_d%d_U.npz' % (a.dataset, d)))
        mr = json.loads(str(zr['meta']))
        pub = np.load(ft.PBD / ('pub_%s_d%d.npz' % (a.dataset, d)))
        pm = json.loads(str(pub['meta']))
        cn = sb.cal_subset(S, 200)
        # ---- G-sub
        if sorted(cn) != sorted(mr['cal']) or list(mr['unseen']) != list(U) or sorted(cn) != sorted(S['cal']):
            raise SystemExit('⛔ G-sub: calibration tiles / never-labelled classes differ from P3 (%s draw %d)' % (a.dataset, d))
        if not (list(zr['ev']) == list(pub['ev']) == list(S['ev300'])):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from P3 / Stage B (%s draw %d)' % (a.dataset, d))
        if first:
            ft.gate_init(G, S, img_ev, log, 'G-init')
            first = False
        # ---- P's tau from the cache, as Stage B (G-pubtau)
        Hp = np.zeros((nc, nc, pc.NB), np.int64)
        for s in S['cal']:
            Hp += pc.hist_of(*load_tile(S['files_cal'][s], kc))
        tau_P = fit_u(Hp, U, bg, S['tau'])
        if not np.allclose(tau_P, pm['params']['U']['tau']):
            raise SystemExit('⛔ G-pubτ: P_U tau does not reproduce Stage B (%s draw %d)' % (a.dataset, d))
        cal = cn[:a.limit] if a.limit else cn
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        log('  %s draw %d: never labelled %s; %d calibration tiles, %d evaluation tiles; G-sub ✅ G-pubτ ✅'
            % (a.dataset, d, [S['rec']['classes'][c] for c in U], len(cal), len(ev)))
        # ---- retrain P3's unit
        spec = ft.unit_spec('U')
        _, trained = ft.param_groups(G.sam, 0)
        snap_pub = ft.snapshot(trained)
        torch.cuda.reset_peak_memory_stats()
        _, info = ft.train_ft(G, cal, lambda s: sb.img_of(s, img_cal), lambda s: load_tile(S['files_cal'][s], 1)[1], spec,
                              seed=ft.sb_seed(d, spec['sb_unit']), ignore=U, skip=skip, log=log,
                              steps=3 if a.limit else None)
        info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
        lo = info['loss']
        if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
            ft.restore(trained, snap_pub)
            raise SystemExit('⛔ G-loss: the training loss did not fall (%s)' % lo)
        snap_ft = ft.snapshot(trained)

        def stop(msg):
            ft.restore(trained, snap_pub)
            raise SystemExit(msg)

        def cal_pass(tag):
            """Calibration tiles with the weights now in place: histograms of the arms built on them."""
            H = {}
            for s in cal:
                Lf, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
                Lp, gt = load_tile(S['files_cal'][s], kc)
                if Lf.shape != Lp.shape:
                    stop('⛔ G-gt: calibration tile %s scores %s, cache %s' % (s, Lf.shape, Lp.shape))
                parts = {'W': Lf} if tag == 'W' else {'FT': Lf, 'S': mix_rows(Lf, Lp, U), 'E': geo_ens(Lf, Lp, U)}
                for k, L in parts.items():
                    H[k] = H.get(k, 0) + pc.hist_of(L, gt)
            return {k: fit_u(v, U, bg, S['tau']) for k, v in H.items()}
        # ---- pass 1: fine-tuned weights
        tau = cal_pass('FT')
        conf = {k: [] for k in ('P', 'FT', 'S', 'E', 'D', 'O')}
        csT = np.zeros((len(ev), len(GAMMAS), nc, ncp), np.int64)
        nU_p, nU_cs, n_all, sec = 0, np.zeros(len(GAMMAS)), 0, []
        for i, s in enumerate(ev):
            Lf, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
            sec.append(dt)
            Lp, gt = load_tile(S['files_ev'][s], S['k'])
            if Lf.shape != Lp.shape or Lp.shape[1:] != gt.shape:
                stop('⛔ G-gt: %s scores %s, cache %s, gt %s' % (s, Lf.shape, Lp.shape, gt.shape))
            m, g = labelled(gt)
            aP = decide_grid(Lp, tau_P, bg)
            dP = aP[m]
            cP = conf_from(g, dP, nc, ncp)
            if not np.array_equal(cP, pub['P_U'][i]):
                stop('⛔ G-pub: %s tile %s: published decisions differ from recorded P_U' % (a.dataset, s))
            dF = decide_grid(Lf, tau['FT'], bg)[m]
            cF = conf_from(g, dF, nc, ncp)
            Ls = mix_rows(Lf, Lp, U)
            if not np.array_equal(Ls[U], Lp[U]):
                stop('⛔ G-scope: %s tile %s: never-labelled rows differ from the published scores' % (a.dataset, s))
            dS = decide_grid(Ls, tau['S'], bg)[m]
            cS = conf_from(g, dS, nc, ncp)
            if not (np.array_equal(cF, sb.conf_of(pc.hist_of(Lf, gt), tau['FT'], bg))
                    and np.array_equal(cS, sb.conf_of(pc.hist_of(Ls, gt), tau['S'], bg))):
                stop('⛔ G-px: %s tile %s: per-pixel decisions differ from the histogram route' % (a.dataset, s))
            dE = decide_grid(geo_ens(Lf, Lp, U), tau['E'], bg)[m]
            conf['P'].append(cP)
            conf['FT'].append(cF)
            conf['S'].append(cS)
            conf['E'].append(conf_from(g, dE, nc, ncp))
            conf['D'].append(conf_from(g, np.where(np.isin(dP, U), dP, dS), nc, ncp))
            conf['O'].append(conf_from(g, np.where(np.isin(g, U), dP, dS), nc, ncp))
            nU_p += int(np.isin(aP, U).sum())
            n_all += aP.size
            Rs = rows16(Ls)
            for j, gm in enumerate(GAMMAS):
                aC = decide_rows(Rs, tau['S'], bg, w_vec(nc, U, gm))
                csT[i, j] = conf_from(g, aC[m], nc, ncp)
                nU_cs[j] += int(np.isin(aC, U).sum())
            if not np.array_equal(csT[i, 0], cS):
                stop('⛔ G-px: %s tile %s: calibrated stacking at gamma 0 differs from scope' % (a.dataset, s))
        land_ft = sb.land_of(np.sum(conf['FT'], 0), real)
        land_rec = sb.land_of(zr['FT_B'][:len(ev)].sum(0), real)
        mu_ft = metrics(np.sum(conf['FT'], 0), U, seen, real)
        mu_rec = metrics(zr['FT_B'][:len(ev)].sum(0), U, seen, real)
        log('    %s draw %d G-rep: retrained FT land-cover %.2f vs P3 %.2f (%+.2f, limit %.1f); never-labelled mIoU %.2f vs '
            '%.2f; labelled %.2f vs %.2f' % (a.dataset, d, land_ft, land_rec, land_ft - land_rec, REP_TOL, mu_ft['U'],
                                            mu_rec['U'], mu_ft['Lab'], mu_rec['Lab']))
        if not a.limit and abs(land_ft - land_rec) > REP_TOL:
            if ft.restore(trained, snap_pub):
                ft.gate_init(G, S, img_ev, log, 'G-restore')
            raise SystemExit('⛔ G-rep: the retrained fine-tune is %+.2f from P3 (limit %.1f)' % (land_ft - land_rec, REP_TOL))
        if a.save_weights and not a.limit:
            torch.save({n: snap_ft[n].to(torch.bfloat16) for n in snap_ft}, out / ('W_%s_d%d_Uscope.pt' % (a.dataset, d)))
        # ---- pass 2: WiSE-FT weights (G-W)
        with torch.no_grad():
            for n, p in trained:
                p.copy_((WISE_A * snap_ft[n] + (1.0 - WISE_A) * snap_pub[n]).to(p.device, p.dtype))
        for n, p in trained[:4] + trained[-4:]:
            ref = (WISE_A * snap_ft[n] + (1.0 - WISE_A) * snap_pub[n]).to(p.dtype)
            if not torch.equal(p.detach().cpu(), ref):
                stop('⛔ G-W: parameter %s is not the 0.5 / 0.5 mix' % n)
        tau.update(cal_pass('W'))
        conf['W'], secw = [], []
        for i, s in enumerate(ev):
            Lw, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
            secw.append(dt)
            _, gt = load_tile(S['files_ev'][s], S['k'])
            m, g = labelled(gt)
            cW = conf_from(g, decide_grid(Lw, tau['W'], bg)[m], nc, ncp)
            if not np.array_equal(cW, sb.conf_of(pc.hist_of(Lw, gt), tau['W'], bg)):
                stop('⛔ G-px: %s tile %s: WiSE-FT per-pixel decisions differ from the histogram route' % (a.dataset, s))
            conf['W'].append(cW)
        # ---- restore the published weights (G-restore)
        if not ft.restore(trained, snap_pub):
            raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
        ft.gate_init(G, S, img_ev, log, 'G-restore')
        share_p = nU_p / max(n_all, 1)
        shares = nU_cs / max(n_all, 1)
        jf = pick_gamma(share_p, shares)
        conf['CSf'] = list(csT[:, jf])
        mm = {k: metrics(np.sum(conf[k], 0), U, seen, real) for k in TILE_ARMS}
        line = ', '.join('%s %.2f/%.2f' % (k, mm[k]['U'], mm[k]['Lab']) for k in TILE_ARMS)
        log('    %s draw %d (U / Lab mIoU): %s; gamma_free %.1f (share P %.4f, S %.4f, CSf %.4f); %.0f min'
            % (a.dataset, d, line, GAMMAS[jf], share_p, shares[0], shares[jf], (time.time() - t_unit) / 60))
        if a.limit:
            log('  smoke ok')
            return
        info.update(exact_s_per_tile=float(np.mean(sec)), exact_s_per_tile_w=float(np.mean(secw)))
        np.savez_compressed(f, ev=np.array(ev), CSgrid=csT.sum(0), **{k: np.stack(v) for k, v in conf.items()},
                            meta=json.dumps(dict(
                                info=info, tau={k: list(map(float, v)) for k, v in dict(tau, P=tau_P).items()},
                                gamma_free=float(GAMMAS[jf]), share_p=float(share_p), shares=list(map(float, shares)),
                                land_ft=float(land_ft), land_rec=float(land_rec), U_ft=mu_ft['U'], U_rec=mu_rec['U'],
                                Lab_ft=mu_ft['Lab'], Lab_rec=mu_rec['Lab'], U=U, seen=seen, real=real, bg=bg, nc=nc,
                                classes=S['rec']['classes'], cal=cal, words=G.words)))
    log('SCOPE %s DONE' % a.dataset)


# ============================================================================ pre-check (CPU, recorded files only)
def cmd_precheck(a):
    """The run's CPU gates on the recorded files, before any GPU time: G-sub, G-pubτ, and G-pub on the first tiles."""
    from fair_eval import load_tile, cache_stride
    rec_dir = Path(a.rec_dir).expanduser()
    for ds in a.datasets.split(','):
        for d in ft.DRAWS:
            S = pc.selection(ds, a.fair_dir, a.alt_root, draw=d)
            nc, bg, real = S['nc'], S['bg'], S['real']
            ncp = max(nc, bg + 1)
            kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
            U = sb.unseen_classes(real)
            zr = np.load(rec_dir / ('F_%s_d%d_U.npz' % (ds, d)))
            mr = json.loads(str(zr['meta']))
            pub = np.load(ft.PBD / ('pub_%s_d%d.npz' % (ds, d)))
            pm = json.loads(str(pub['meta']))
            cn = sb.cal_subset(S, 200)
            if sorted(cn) != sorted(mr['cal']) or list(mr['unseen']) != list(U) or sorted(cn) != sorted(S['cal']):
                raise SystemExit('⛔ G-sub: %s draw %d calibration tiles / never-labelled classes differ from P3' % (ds, d))
            if not (list(zr['ev']) == list(pub['ev']) == list(S['ev300'])):
                raise SystemExit('⛔ G-sub: %s draw %d evaluation tiles differ' % (ds, d))
            Hp = np.zeros((nc, nc, pc.NB), np.int64)
            for s in S['cal']:
                Hp += pc.hist_of(*load_tile(S['files_cal'][s], kc))
            tau_P = fit_u(Hp, U, bg, S['tau'])
            if not np.allclose(tau_P, pm['params']['U']['tau']):
                raise SystemExit('⛔ G-pubτ: %s draw %d' % (ds, d))
            for i, s in enumerate(S['ev300'][:a.tiles]):
                Lp, gt = load_tile(S['files_ev'][s], S['k'])
                m, g = labelled(gt)
                if not np.array_equal(conf_from(g, decide_grid(Lp, tau_P, bg)[m], nc, ncp), pub['P_U'][i]):
                    raise SystemExit('⛔ G-pub: %s draw %d tile %s' % (ds, d, s))
            print('  %s draw %d: G-sub ✅ G-pubτ ✅ G-pub ✅ (%d tiles); never labelled %s; %d cal, %d EV tiles'
                  % (ds, d, a.tiles, [S['rec']['classes'][c] for c in U], len(cn), len(S['ev300'])), flush=True)
    print('SCOPE-PRECHECK PASS')


# ============================================================================ scorecard (CPU)
def load_units(d_out, ds):
    fs = [Path(d_out).expanduser() / ('Z_%s_d%d.npz' % (ds, k)) for k in ft.DRAWS]
    if not all(f.is_file() for f in fs):
        return None
    out = []
    for f in fs:
        z = dict(np.load(f))
        z['meta'] = json.loads(str(z['meta']))
        out.append(z)
    return out


def diff_m(ds, draws, A, B, key):
    """Mean over draws of metric(A) - metric(B), 95% scene-bootstrap interval (draw-paired, Stage B's resamples)."""
    m0 = draws[0]['meta']
    U, seen, real = m0['U'], m0['seen'], m0['real']
    est, boots = [], []
    for k, z in enumerate(draws):
        W = sb.boot_weights(sb.scene_keys(ds, [str(t) for t in z['ev']]), ft.DRAWS[k])
        da = (mvec(np.einsum('bt,tij->bij', W, z[A].astype(float)), U, seen, real)[key]
              - mvec(np.einsum('bt,tij->bij', W, z[B].astype(float)), U, seen, real)[key])
        est.append(da[0])
        boots.append(da)
    bt = np.mean(boots, 0)[1:]
    return float(np.mean(est)), float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))


def score_ds(ds, draws):
    m0 = draws[0]['meta']
    U, seen, real = m0['U'], m0['seen'], m0['real']
    per = {A: [metrics(z[A].sum(0), U, seen, real) for z in draws] for A in TILE_ARMS}
    per['CSp'], g_peek, curve = [], [], []
    for z in draws:
        mm = [metrics(z['CSgrid'][j], U, seen, real) for j in range(len(GAMMAS))]
        j = int(np.argmax([x['H'] for x in mm]))
        per['CSp'].append(mm[j])
        g_peek.append(float(GAMMAS[j]))
        curve.append([(x['U'], x['Lab']) for x in mm])
    mean = {A: {k: float(np.mean([x[k] for x in v])) for k in KEYS} for A, v in per.items()}
    loss = mean['P']['U'] - mean['FT']['U']
    gain = mean['FT']['Lab'] - mean['P']['Lab']
    rec = {A: ((mean[A]['U'] - mean['FT']['U']) / loss if loss > 0 else None) for A in mean}
    kept = {A: ((mean[A]['Lab'] - mean['P']['Lab']) / gain if gain > 0 else None) for A in mean}
    B = max(FREE, key=lambda A: mean[A]['H'])
    ci = dict(O_B_H=diff_m(ds, draws, 'O', B, 'H'), FT_P_U=diff_m(ds, draws, 'FT', 'P', 'U'),
              FT_P_Lab=diff_m(ds, draws, 'FT', 'P', 'Lab'), FT_P_H=diff_m(ds, draws, 'FT', 'P', 'H'))
    for A in FREE + ['O']:
        ci['%s_FT_U' % A] = diff_m(ds, draws, A, 'FT', 'U')
        ci['%s_FT_Lab' % A] = diff_m(ds, draws, A, 'FT', 'Lab')
        ci['%s_FT_H' % A] = diff_m(ds, draws, A, 'FT', 'H')
        ci['%s_P_land' % A] = diff_m(ds, draws, A, 'P', 'land')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # a class absent from every draw: NaN -> None
        per_class = {A: [float(x) if np.isfinite(x) else None for x in
                         np.nanmean([sb.iou_batch(z[A].sum(0)[None].astype(float))[0] for z in draws], 0)]
                     for A in TILE_ARMS}
    return dict(classes=m0['classes'], U=U, seen=seen, real=real, mean=mean, per_draw=per, loss=loss, gain=gain,
                recovered=rec, kept=kept, B=B, ci=ci, gamma_free=[z['meta']['gamma_free'] for z in draws],
                gamma_peek=g_peek, share_p=[z['meta']['share_p'] for z in draws],
                curve=np.mean(curve, 0).tolist(), per_class=per_class,
                rep=[dict(land_ft=z['meta']['land_ft'], land_rec=z['meta']['land_rec'], U_ft=z['meta']['U_ft'],
                          U_rec=z['meta']['U_rec']) for z in draws],
                cost=dict(s_per_step=float(np.mean([z['meta']['info']['s_per_step'] for z in draws])),
                          exact=float(np.mean([z['meta']['info']['exact_s_per_tile'] for z in draws])),
                          peak_mb=float(np.max([z['meta']['info']['peak_mb'] for z in draws]))))


def predictions(res):
    have = [d for d in DATASETS if d in res]
    los = [d for d in LOSING if d in res]
    complete = len(have) == len(DATASETS)
    g6 = sum(res[d]['ci']['FT_P_U'][0] < F6_HARM for d in los) >= 3 if complete else None
    f2 = lambda x: 'n/a' if x is None else '%.2f' % x  # noqa: E731
    ci = lambda x: '%+.2f [%+.2f, %+.2f]' % x  # noqa: E731
    P = []
    z1 = {d: res[d]['ci']['O_B_H'] for d in los}
    P.append(('Z1', '⭐', 'room for a learned anchor: O − B on H ≥ +%.1f with interval above 0, on ≥ 3 of the 4 losing '
              'datasets (B = best label-free arm, hindsight)' % ROOM,
              ', '.join('%s %s (B = %s)' % (d, ci(x), res[d]['B']) for d, x in z1.items()),
              sum(x[0] >= ROOM and x[1] > 0 for x in z1.values()) >= 3))
    P.append(('Z2', '', 'the main route is competition: scope recovers less than half of FT\'s never-labelled loss on ≥ 3 '
              'of 4 losing datasets', ', '.join('%s %s' % (d, f2(res[d]['recovered']['S'])) for d in los),
              sum(res[d]['recovered']['S'] is not None and res[d]['recovered']['S'] < 0.5 for d in los) >= 3))
    P.append(('Z3', '', 'scope is nearly free for labelled classes: kept(S) ≥ 0.9 on ≥ 3 of 5',
              ', '.join('%s %s' % (d, f2(res[d]['kept']['S'])) for d in have),
              sum(res[d]['kept']['S'] is not None and res[d]['kept']['S'] >= 0.9 for d in have) >= 3))
    z4a = sum(res[d]['recovered']['D'] is not None and res[d]['recovered']['D'] >= 0.8 for d in los) >= 3
    z4b = all(d in res and res[d]['kept']['D'] is not None and res[d]['kept']['D'] < 0.9 for d in ('uavid', 'dlrsd'))
    P.append(('Z4', '', 'deferral restores never-labelled classes (recovered ≥ 0.8 on ≥ 3 of 4 losing) but costs labelled '
              'classes on UAVid and DLRSD (kept < 0.9 on both)',
              'recovered: %s; kept: %s' % (', '.join('%s %s' % (d, f2(res[d]['recovered']['D'])) for d in los),
                                           ', '.join('%s %s' % (d, f2(res[d]['kept']['D'])) for d in have)),
              bool(z4a and z4b)))
    P.append(('Z5', '', 'WiSE-FT pays for retention with adaptation: kept(W) < 0.9 on ≥ 3 of 5',
              ', '.join('%s %s' % (d, f2(res[d]['kept']['W'])) for d in have),
              sum(res[d]['kept']['W'] is not None and res[d]['kept']['W'] < 0.9 for d in have) >= 3))
    z6 = {d: res[d]['mean']['O']['H'] - res[d]['mean']['CSp']['H'] for d in los}
    P.append(('Z6', '', 'one global shift cannot replace a spatial constraint: O − CSp on H ≥ +%.1f on ≥ 3 of 4 losing '
              'datasets (point estimates; CSp peeks)' % ROOM, ', '.join('%s %+.2f' % kv for kv in z6.items()),
              sum(v >= ROOM for v in z6.values()) >= 3))
    ok_all = complete and g6
    return [(k, st, p, m, (bool(o) if ok_all else None)) for k, st, p, m, o in P], g6


def branch(P, g6):
    ok = {k: o for k, _, _, _, o in P}
    if g6 is None:
        return ['Pending: not every dataset has three scored draws.']
    if not g6:
        return ['G-F6 ⛔: the retrained fine-tune does not reproduce the never-labelled loss on ≥ 3 of the 4 losing datasets. '
                'No verdict is scored; the difference to P3 is root-caused first (CLAUDE.md).']
    if ok['Z1']:
        return ['Z1 ✅: a perfect anchor beats the best label-free remedy by ≥ %.1f on H on ≥ 3 of 4 losing datasets. Phase 1 '
                '(scope + anchor, anchor weight fixed in advance, ZiRa\'s loss as the training-time baseline, B as the bar) '
                'gets its own pre-registration and runs only after the user\'s approval.' % ROOM]
    return ['Z1 ⛔: no room. The anchor is not built. The paper reports the measured trade-off and the best label-free remedy '
            'per dataset (B), each credited to its source (DitHub / FC-CLIP, WiSE-FT, calibrated stacking); no method claim.']


def cmd_card(a):
    res = {}
    for ds in DATASETS:
        dr = load_units(a.dir, ds)
        if dr is not None:
            res[ds] = score_ds(ds, dr)
    P, g6 = predictions(res)
    mk = lambda o: '⏳ pending' if o is None else ('✅' if o else '⛔')  # noqa: E731
    ci = lambda x: '%+.2f [%+.2f, %+.2f]' % x  # noqa: E731
    f2 = lambda x: '—' if x is None else '%.2f' % x  # noqa: E731
    L = ['# Never-labelled classes after fine-tuning SAM 3, phase 0: scorecard (prereg/predict_sam3ft_scope.md)', '',
         'Generated by `scripts/sam3ft_scope.py card`. P3\'s unseen unit (200 labelled tiles, a fixed third of the real '
         'classes never labelled), retrained; EV300 tiles (UAVid 70 frames); mean of three draws; intervals: 95%% scene '
         'bootstrap, draw-paired. U = never-labelled-class mIoU, Lab = labelled land-cover-class mIoU, H = their harmonic '
         'mean, land = land-cover mIoU, full = all classes. Arms: P published (= recorded P_U); FT fine-tuned; S scope '
         '(DitHub / FC-CLIP α 0, β 1); E FC-CLIP ensemble (α 0.4, β 0.8); W WiSE-FT (α 0.5); D deferral to P\'s '
         'never-labelled decisions; CSf calibrated stacking, label-free γ; CSp the same with γ chosen by peeking (bound); '
         'O anchor ceiling (peeking). recovered = share of FT\'s never-labelled loss won back; kept = share of FT\'s '
         'labelled gain kept.', '',
         'G-F6 (the retrained FT loses never-labelled classes on ≥ 3 of the 4 losing datasets): %s' % mk(g6), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, s_, p, m, mk(o)) for k, s_, p, m, o in P]
    L += ['', '**Branch:**', ''] + ['- ' + b for b in branch(P, g6)]
    for ds, r in res.items():
        L += ['', '## %s (never labelled: %s)' % (ds, ', '.join(r['classes'][c] for c in r['U'])), '',
              '| arm | U | Lab | H | land | full | recovered | kept |', '|---|---|---|---|---|---|---|---|']
        for A in ['P', 'FT', 'S', 'E', 'W', 'D', 'CSf', 'CSp', 'O']:
            mm = r['mean'][A]
            L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s |' % (
                A, mm['U'], mm['Lab'], mm['H'], mm['land'], mm['full'], f2(r['recovered'][A]), f2(r['kept'][A])))
        c = r['ci']
        L += ['', '- FT − P: U %s, Lab %s, H %s. Best label-free arm B = %s; **O − B on H %s**.' % (
            ci(c['FT_P_U']), ci(c['FT_P_Lab']), ci(c['FT_P_H']), r['B'], ci(c['O_B_H']))]
        for A in FREE + ['O']:
            L.append('- %s − FT: U %s, Lab %s, H %s; %s − P land-cover %s.' % (
                A, ci(c['%s_FT_U' % A]), ci(c['%s_FT_Lab' % A]), ci(c['%s_FT_H' % A]), A, ci(c['%s_P_land' % A])))
        L.append('- γ label-free %s (published never-labelled share %s); γ peeking %s.' % (
            ' / '.join('%.1f' % x for x in r['gamma_free']), ' / '.join('%.3f' % x for x in r['share_p']),
            ' / '.join('%.1f' % x for x in r['gamma_peek'])))
        L.append('- G-rep (retrained FT vs P3, per draw): land-cover %s; never-labelled mIoU %s.' % (
            ', '.join('%.2f vs %.2f' % (x['land_ft'], x['land_rec']) for x in r['rep']),
            ', '.join('%.2f vs %.2f' % (x['U_ft'], x['U_rec']) for x in r['rep'])))
        cu = r['curve']
        L.append('- Calibrated-stacking curve (U / Lab at γ = 0, 0.5, 1, 2, 3): %s.' % ', '.join(
            '%.2f / %.2f' % tuple(cu[j]) for j in (0, 5, 10, 20, 30)))
        L += ['', '| class | ' + ' | '.join(TILE_ARMS) + ' |', '|---|' + '---|' * len(TILE_ARMS)]
        for i in r['real']:
            L.append('| %s%s | %s |' % (r['classes'][i], ' (never labelled)' if i in r['U'] else '',
                                        ' | '.join(f2(r['per_class'][A][i]) for A in TILE_ARMS)))
        co = r['cost']
        L.append('')
        L.append('Cost: %.2f s per training step, %.2f s per tile scored, peak %.0f MB.' % (co['s_per_step'], co['exact'],
                                                                                         co['peak_mb']))
    md = '\n'.join(L) + '\n'
    print(md)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(md)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, g6=g6, predictions=[dict(id=k, star=s_, prediction=p, measured=m,
                                                                                    ok=o) for k, s_, p, m, o in P]),
                                           indent=1, default=float))


# ============================================================================ self-test (CPU)
def selftest(_a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    rng = np.random.default_rng(0)
    # 1 decisions: every grid pixel, equal to decide_px and to the histogram route, with and without an argmax scale
    good = True
    for nc, bg in ((7, 0), (6, 5), (5, 5)):
        ncp = max(nc, bg + 1)
        for t in range(5):
            L = rng.random((nc, 19, 23)).astype(np.float32)
            L[:, :2, :] = 0.145                                         # ties and a value on a bin edge
            gt = rng.integers(0, nc + 1, (19, 23))
            tau = rng.uniform(0.1, 0.9, nc)
            tau[0] = 0.145
            m, g = labelled(gt)
            dg = decide_grid(L, tau, bg)
            d0, g0 = px.decide_px(L, gt, tau, bg)
            good &= np.array_equal(dg[m], d0) and np.array_equal(g, g0)
            good &= np.array_equal(conf_from(g, dg[m], nc, ncp), sb.conf_of(pc.hist_of(L, gt), tau, bg))
            U = [1, 3] if nc > 4 else [1]
            for gm in (0.0, 0.3, 2.0):
                w = w_vec(nc, U, gm)
                dw = decide_grid(L, tau, bg, w)
                good &= np.array_equal(conf_from(g, dw[m], nc, ncp), sb.conf_of(pc.hist_of(L, gt, w), tau, bg))
            good &= np.array_equal(decide_grid(L, tau, bg, w_vec(nc, U, 0.0)), dg)
    check(good, 'decide_grid = decide_px = conf_of(hist_of) (catch-all inside, sink outside; scaled argmax = hist_at)')
    # 2 scope rows, FC-CLIP ensemble, the scale vector
    Lf = rng.random((5, 4, 4)).astype(np.float32)
    Lp = rng.random((5, 4, 4)).astype(np.float32)
    Ls = mix_rows(Lf, Lp, [1, 3])
    check(np.array_equal(Ls[[1, 3]], Lp[[1, 3]]) and np.array_equal(Ls[[0, 2, 4]], Lf[[0, 2, 4]]),
          'scope: never-labelled rows exactly published, the others exactly fine-tuned')
    E = geo_ens(Lf, Lp, [1, 3])
    check(np.allclose(E[0], Lf[0] ** 0.6 * Lp[0] ** 0.4, atol=1e-6) and np.allclose(E[1], Lf[1] ** 0.2 * Lp[1] ** 0.8, atol=1e-6)
          and np.array_equal(geo_ens(Lf, Lp, [1, 3], 0.0, 1.0)[[0, 1]], np.stack([Lf[0], Lp[1]])),
          'FC-CLIP ensemble: labelled ft^0.6 pub^0.4, never-labelled ft^0.2 pub^0.8; α 0, β 1 is scope')
    w = w_vec(5, [1, 3], 1.0)
    check(np.allclose(w, [np.exp(-1), 1, np.exp(-1), 1, np.exp(-1)]), 'calibrated stacking scales every class not in U')
    # 3 deferral and the anchor ceiling on a hand case: classes 0 (catch-all), 1, 2; class 2 never labelled
    g = np.array([1, 1, 2, 2, 2, 0])
    dP = np.array([2, 1, 2, 0, 1, 0])
    dS = np.array([1, 1, 1, 2, 1, 0])
    dD = np.where(np.isin(dP, [2]), dP, dS)
    dO = np.where(np.isin(g, [2]), dP, dS)
    check(dD.tolist() == [2, 1, 2, 2, 1, 0] and dO.tolist() == [1, 1, 2, 0, 1, 0], 'deferral and anchor-ceiling rules')
    # 4 label-free gamma: closest share, ties to the smaller gamma
    check(pick_gamma(0.30, [0.10, 0.20, 0.29, 0.31, 0.40]) == 2 and pick_gamma(0.25, [0.20, 0.30]) == 0
          and pick_gamma(0.05, [0.10, 0.20]) == 0, 'label-free gamma picks the closest share, ties to the smaller gamma')
    # 5 metrics: U, Lab, H on a hand confusion (classes 0 catch-all, 1, 2, 3; U = [2]; real = [1, 2, 3])
    C = np.zeros((4, 4), np.int64)
    C[1, 1], C[1, 0] = 8, 2
    C[2, 2], C[2, 1] = 3, 3
    C[3, 3] = 10
    C[0, 0] = 5
    r = metrics(C, [2], [1, 3], [1, 2, 3])
    iou1, iou2 = 8 / (10 + 11 - 8), 3 / 6
    check(abs(r['U'] - 100 * iou2) < 1e-9 and abs(r['Lab'] - 100 * (iou1 + 1.0) / 2) < 1e-9
          and abs(r['H'] - 2 * r['U'] * r['Lab'] / (r['U'] + r['Lab'])) < 1e-9, 'metrics: U %.2f, Lab %.2f, H %.2f'
          % (r['U'], r['Lab'], r['H']))
    C0 = C.copy()
    C0[2, 2] = 0
    check(metrics(C0, [2], [1, 3], [1, 2, 3])['H'] == 0.0, 'H is 0 when the never-labelled classes score 0')
    # 6 fit_u keeps the published tau for never-labelled classes
    H = np.zeros((4, 4, pc.NB), np.int64)
    for c in range(4):
        H[c, c, 120:] = 50
        H[c, (c + 1) % 4, :60] = 20
    t = fit_u(H, [2], 0, 0.3)
    check(abs(t[2] - 0.3) < 1e-12 and len(t) == 4, 'fit_u: never-labelled tau = published (%s)' % np.round(t, 3).tolist())
    # 7 WiSE-FT mixing and restore on a toy module
    import torch
    lin = torch.nn.Linear(3, 3)
    tr = list(lin.named_parameters())
    sp = ft.snapshot(tr)
    with torch.no_grad():
        for _, p in tr:
            p.add_(torch.randn_like(p))
    sf = ft.snapshot(tr)
    with torch.no_grad():
        for n, p in tr:
            p.copy_((WISE_A * sf[n] + (1 - WISE_A) * sp[n]).to(p.device, p.dtype))
    mixed = all(torch.equal(p.detach(), (0.5 * sf[n] + 0.5 * sp[n])) for n, p in tr)
    check(mixed and ft.restore(tr, sp), 'WiSE-FT weights are the 0.5 / 0.5 mix; the published weights come back exactly')
    # 8 the scorecard on fake units: pending, G-F6, verdicts
    import tempfile
    old_scene = dict(sb.SCENE)

    def unit(ft_u_loss, kept_s, d_cost, tiles=12):
        """Fake confusions: classes 0 catch-all, 1, 2, 3, 4; U = [2]. A labelled class's IoU is lab_tp / 100 (nothing
        else is predicted as it); the never-labelled class's IoU is u_tp / (100 + 3 * lab_fp_to_u)."""
        def C(u_tp, lab_tp, lab_fp_to_u=0):
            M = np.zeros((tiles, 5, 5), np.int64)
            M[:, 0, 0] = 50
            for c in (1, 3, 4):
                M[:, c, c] = lab_tp
                M[:, c, 0] = 100 - lab_tp - lab_fp_to_u
                M[:, c, 2] = lab_fp_to_u
            M[:, 2, 2] = u_tp
            M[:, 2, 0] = 100 - u_tp
            return M
        z = dict(ev=np.array(['%d_%d_x' % (i % 4, i) for i in range(tiles)]),
                 P=C(80, 60), FT=C(80 - ft_u_loss, 90), S=C(80 - (2 * ft_u_loss) // 3, 60 + int(30 * kept_s)),
                 E=C(70, 80), W=C(75, 75), D=C(95 if d_cost else 80, 90 - d_cost, d_cost), CSf=C(72, 85), O=C(85, 90))
        z['CSgrid'] = np.stack([z['S'].sum(0)] * len(GAMMAS))
        z['meta'] = dict(U=[2], seen=[1, 3, 4], real=[1, 2, 3, 4], nc=5, bg=0, classes=['bg', 'a', 'u', 'c', 'd'],
                         gamma_free=0.5, share_p=0.1, land_ft=60.0, land_rec=60.5, U_ft=40.0, U_rec=41.0,
                         info=dict(s_per_step=1.0, exact_s_per_tile=1.0, peak_mb=1.0))
        return z
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        names = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
        for ds in names:
            sb.SCENE[ds] = dict(scene_re=r'^(\d+)_')

        def write(ds, z, k):
            np.savez(tdp / ('Z_%s_d%d.npz' % (ds, k)), **{kk: v for kk, v in z.items() if kk != 'meta'},
                     meta=json.dumps(z['meta']))
        for ds in names[:4]:
            for k in ft.DRAWS:
                write(ds, unit(40, 0.95, 10 if ds == 'uavid' else 0), k)
        res = {ds: score_ds(ds, load_units(tdp, ds)) for ds in names if load_units(tdp, ds)}
        P, g6 = predictions(res)
        check(g6 is None and all(o is None for *_, o in P), 'a dataset missing: everything pending')
        for k in ft.DRAWS:
            write('dlrsd', unit(40, 0.95, 10), k)
        res = {ds: score_ds(ds, load_units(tdp, ds)) for ds in names}
        P, g6 = predictions(res)
        v = {i: o for i, *_, o in P}
        r0 = res['loveda']
        check(g6 is True and r0['B'] in FREE and r0['recovered']['S'] is not None and abs(r0['recovered']['P'] - 1) < 1e-9
              and abs(r0['kept']['FT'] - 1) < 1e-9, 'fractions: P recovers 1, FT keeps 1; B = %s' % r0['B'])
        ru = res['uavid']
        check(abs(r0['recovered']['S'] - (54 - 40) / 40) < 1e-9 and abs(r0['kept']['S'] - 28 / 30) < 1e-9
              and abs(ru['kept']['D'] - 20 / 30) < 1e-9 and abs(ru['recovered']['D'] - (100 * 95 / 130 - 40) / 40) < 1e-9
              and r0['B'] == 'D' and ru['B'] == 'CSf', 'hand values: recovered(S) 0.35, kept(S) 0.93, UAVid kept(D) 0.67, '
              'recovered(D) 0.83; B = D (LoveDA), CSf (UAVid)')
        check(v == dict(Z1=True, Z2=True, Z3=True, Z4=True, Z5=True, Z6=True), 'verdicts with 5 of 5: %s' % v)
        cmd_card(argparse.Namespace(dir=str(tdp), md=str(tdp / 'c.md'), json=str(tdp / 'c.json')))
        txt = (tdp / 'c.md').read_text()
        check('## loveda' in txt and 'O − B on H' in txt and json.loads((tdp / 'c.json').read_text())['predictions'],
              'card writes markdown and JSON')
        for k in ft.DRAWS:
            for ds in names:
                write(ds, unit(0, 0.95, 0), k)
        res = {ds: score_ds(ds, load_units(tdp, ds)) for ds in names}
        P, g6 = predictions(res)
        check(g6 is False and all(o is None for *_, o in P) and 'G-F6 ⛔' in branch(P, g6)[0],
              'no never-labelled loss in the retrain: G-F6 fails, no verdict')
    sb.SCENE.clear()
    sb.SCENE.update(old_scene)
    # 9 the GPU command end to end on CPU: a fake segmentor and fake caches drive the real cmd_run
    check(mock_run(), 'mock run: cmd_run end to end (gates, both passes, restore, saved arms, G-rep and G-pub stops)')
    print('SAM3FT-SCOPE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def mock_run():
    """cmd_run on CPU with a fake segmentor whose scores are the cache's while the weights are the published ones and
    move with the weights otherwise; P3's record and Stage B's arms are built from the same fake caches."""
    import tempfile
    import torch
    import fair_eval
    nc, bg, real, tau0 = 5, 0, [1, 2, 3, 4], 0.3
    U = sb.unseen_classes(real)

    class Toy(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.backbone = torch.nn.Module()
            s.backbone.vision_backbone = torch.nn.Module()
            s.backbone.vision_backbone.convs = torch.nn.ModuleList([torch.nn.Conv2d(2, 2, 1)])
            s.transformer = torch.nn.Linear(3, 3)
            s.segmentation_head = torch.nn.Linear(3, 3)
            s.dot_prod_scoring = torch.nn.Linear(3, 3)
            s.geometry_encoder = torch.nn.Linear(3, 3)
    saved = dict(GPU=sb.GPU, selection=pc.selection, train_ft=ft.train_ft, gate_init=ft.gate_init, PBD=ft.PBD,
                 img_of=sb.img_of, rep=globals()['REP_TOL'], rps=torch.cuda.reset_peak_memory_stats,
                 mma=torch.cuda.max_memory_allocated)
    good = True
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rng = np.random.default_rng(3)
        files = {}
        for kind, n in (('cal', 200), ('ev', 6)):
            (td / kind).mkdir()
            for i in range(n):
                s = '%s%03d_t' % (kind, i)
                Lc = rng.random((nc, 6, 7)).astype(np.float16)
                gt = rng.integers(0, nc + 1, (6, 7)).astype(np.uint8)
                np.savez(td / kind / (s + '.npz'), logits=Lc, gt=gt)
                files[s] = td / kind / (s + '.npz')
        cal = sorted(s for s in files if s.startswith('cal'))
        ev = sorted(s for s in files if s.startswith('ev'))
        S0 = dict(ds='fake', rec=dict(classes=['bg', 'a', 'u', 'c', 'd'], grid_stride=1), nc=nc, bg=bg, real=real,
                  tau=tau0, cs=1, k=1, grid=1, cal=cal, ev=ev, ev300=ev, peek=ev, files_ev={s: files[s] for s in ev},
                  files_cal={s: files[s] for s in cal}, sep=False, s0={}, draw=0, ev_cache='', cal_cache='')
        # Stage B's arms and P3's record from the fake caches
        Hp = sum(pc.hist_of(*fair_eval.load_tile(files[s], 1)) for s in cal)
        tau_P = fit_u(Hp, U, bg, tau0)
        PU = np.stack([sb.conf_of(pc.hist_of(*fair_eval.load_tile(files[s], 1)), tau_P, bg) for s in ev])
        (td / 'pb').mkdir()
        np.savez(td / 'pb' / 'pub_fake_d0.npz', ev=np.array(ev), P_U=PU,
                 meta=json.dumps(dict(params={'U': dict(classes=U, tau=list(map(float, tau_P)))})))
        np.savez(td / 'F_fake_d0_U.npz', ev=np.array(ev), FT_B=PU, meta=json.dumps(dict(cal=sb.cal_subset(S0, 200),
                                                                                          unseen=U)))

        class FakeGPU:
            def __init__(s, ds, config):
                s.sam = Toy().eval()
                s.words, s.qidx = ['w%d' % c for c in range(nc)], np.arange(nc)
                s.pub = {n: p.detach().clone() for n, p in s.sam.named_parameters()}

            def check_cls(s, S):
                pass

            def exact(s, path, grid, R):
                st = Path(path).stem
                L = fair_eval.load_tile(files[st], 1)[0]
                dev = sum(float((p.detach() - s.pub[n]).abs().sum()) for n, p in s.sam.named_parameters())
                sh = 0.3 * np.tanh(dev)
                pat = np.random.default_rng(int(st[-5:-2])).random(L.shape[1:]).astype(np.float32)
                L = L.copy()
                for c in range(nc):
                    L[c] = np.clip(L[c] + (-0.5 if c in U else 1.0) * sh * pat, 0, 1)
                return L.astype(np.float32), 0.01

        def fake_train(G, tiles, img_fn, gt_fn, spec, seed, ignore=(), skip=(), log=None, steps=None):
            _, tr = ft.param_groups(G.sam, 0)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for _, p in tr:
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
            return tr, dict(loss=[1.0, 0.5], steps=3, s_per_step=0.1, n_trained=1, first_grad=None)
        sb.GPU, ft.train_ft, ft.PBD = FakeGPU, fake_train, td / 'pb'
        pc.selection = lambda ds, fd, ar, draw=0: dict(S0, draw=draw)
        ft.gate_init = lambda *x, **k: dict(agree=1.0, maxabs=0.0)
        sb.img_of = lambda s, d: Path(d) / (s + '.png')
        torch.cuda.reset_peak_memory_stats = lambda *x, **k: None
        torch.cuda.max_memory_allocated = lambda *x, **k: 0
        args = dict(dataset='fake', config='x', img_ev=str(td), img_cal=str(td), out=str(td / 'out'), rec_dir=str(td),
                    draws='0', limit=0, save_weights=True, fair_dir='x', alt_root='x')
        try:
            globals()['REP_TOL'] = 1e9
            cmd_run(argparse.Namespace(**args))
            z = dict(np.load(td / 'out' / 'Z_fake_d0.npz'))
            seen_rows = [c for c in range(nc) if c not in U]
            good &= np.array_equal(z['P'], PU)                                   # P equals the recorded arm
            good &= np.array_equal(z['O'][:, U], z['P'][:, U]) and np.array_equal(z['O'][:, seen_rows], z['S'][:, seen_rows])
            good &= np.array_equal(z['CSgrid'][0], z['S'].sum(0)) and not np.array_equal(z['FT'], z['P'])
            good &= not np.array_equal(z['W'], z['FT']) and (td / 'out' / 'W_fake_d0_Uscope.pt').is_file()
            good &= all(set(z) >= {k} for k in TILE_ARMS + ['CSgrid', 'ev', 'meta'])
            m = json.loads(str(z['meta']))
            good &= sorted(m['tau']) == ['E', 'FT', 'P', 'S', 'W'] and 0.0 <= m['gamma_free'] <= 3.0
            # G-rep stops a retrain that is far from the record; G-pub stops a wrong recorded arm
            globals()['REP_TOL'] = -1.0
            try:
                cmd_run(argparse.Namespace(**dict(args, out=str(td / 'o2'))))
                good = False
            except SystemExit as e:
                good &= 'G-rep' in str(e)
            globals()['REP_TOL'] = 1e9
            bad = PU.copy()
            bad[0, 1, 1] += 1
            np.savez(td / 'pb' / 'pub_fake_d0.npz', ev=np.array(ev), P_U=bad,
                     meta=json.dumps(dict(params={'U': dict(classes=U, tau=list(map(float, tau_P)))})))
            try:
                cmd_run(argparse.Namespace(**dict(args, out=str(td / 'o3'))))
                good = False
            except SystemExit as e:
                good &= 'G-pub' in str(e)
        finally:
            sb.GPU, pc.selection, ft.train_ft, ft.gate_init, ft.PBD = (saved['GPU'], saved['selection'], saved['train_ft'],
                                                                      saved['gate_init'], saved['PBD'])
            sb.img_of, globals()['REP_TOL'] = saved['img_of'], saved['rep']
            torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated = saved['rps'], saved['mma']
    return bool(good)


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
    p.add_argument('--rec-dir', default='~/fable_outputs/sam3ft', help="where P3's F_<ds>_d<d>_U.npz are")
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--save-weights', action='store_true')
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('precheck')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p.add_argument('--tiles', type=int, default=3)
    p.add_argument('--rec-dir', default='~/fable_outputs/sam3ft')
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card, 'precheck': cmd_precheck}[a.cmd](a)


if __name__ == '__main__':
    main()
