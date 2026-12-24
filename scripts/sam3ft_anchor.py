"""Keeping never-labelled classes after fine-tuning SAM 3, phase 1: the anchor (prereg/predict_sam3ft_anchor.md).

P3's never-labelled unit (200 calibration tiles, a fixed third of the real classes never labelled), with one change
to the per-query loss of `sam3_finetune.train_ft`:
  A   (anchor)  on the pixels of never-labelled classes, every labelled word's fused score is trained towards the
                published model's fused score there (soft BCE; the same pixel-weighted mean as the labelled pixels)
  Ev  (keep close everywhere, ZiRa's form at the output) A's terms plus the same teacher term on the labelled pixels
The teacher is the published model (eval mode, no dropout), computed once per unit on the 200 tiles before training.
With the anchor off, `train_ft_anchor` equals `train_ft` bit for bit; with a zero teacher, A equals the negatives
arm's `train_ft_neg` bit for bit (self-test).

Scored per trained model X: X (all words), SX (scope: published rows for never-labelled words; the method), DX
(deferral on SX), OX (bound: true never-labelled pixels decided as P). Comparators from records on the same tiles:
P, FT, B (phase 0, `Z_*.npz`), N (negatives, `F_*_U.npz`), P3 (noise only).

    python scripts/sam3ft_anchor.py selftest                                                         # CPU
    python scripts/sam3ft_anchor.py filecheck                                                        # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_anchor.py run --arm A --dataset loveda \\
        --config configs/cfg_loveda.py --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft_anchor     # GPU
    python scripts/sam3ft_anchor.py card --dir ~/fable_outputs/sam3ft_anchor \\
        --md results/sam3ft/SCORECARD_anchor.md --json results/sam3ft/sam3ft_anchor.json               # CPU
"""
import argparse
import contextlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc          # noqa: E402
import prompt_stageb as sb           # noqa: E402
import sam3_finetune as ft           # noqa: E402
import sam3ft_scope as zs            # noqa: E402
from sam3ft_unseen_flow import flow  # noqa: E402

ANC = 251                            # label value of a never-labelled pixel in training (anchored)
ARMS = ('A', 'Ev')
REC = Path('~/fable_outputs/sam3ft').expanduser()        # phase 0 Z_*.npz and P3's F_*_U.npz
NEGD = Path('~/fable_outputs/sam3ft_neg').expanduser()   # negatives arm F_*_U.npz
LOSING = ['loveda', 'vaihingen', 'uavid', 'dlrsd']       # F6 < -0.5 in P3's record
B_FIXED = dict(loveda='CSf', potsdam='D', vaihingen='CSf', uavid='E', dlrsd='E')   # phase 0's B, from the record
BAR1 = 1.0                           # A1: SA - B on H
BAR4 = 3.0                           # A4: A - N on Lab, UAVid
KEPT3 = 0.9                          # A3
TEACH_TOL = 0.02                     # G-teacher (bf16 rounding)
DATASETS = ft.DATASETS
KEYS = zs.KEYS


# ============================================================================ pure pieces
def anc_gt(gt, ignore):
    """Pixels of the never-labelled classes -> ANC; every other value unchanged."""
    g = np.array(gt, copy=True)
    if len(ignore):
        g[np.isin(g, np.array([c + 1 for c in ignore], dtype=np.int64))] = ANC
    return g


def loss_of(P, g_, qcls, T, mode):
    """Per-query loss. mode None: train_ft's expression exactly. 'A': labelled pixels target 1[class = q], anchored
    pixels target T, one mean. 'Ev': A's sum plus BCE(P, T) on the labelled pixels, over the same pixel count."""
    import torch
    bce = torch.nn.functional.binary_cross_entropy
    m = g_ > 0
    if not bool(m.any()):
        return None
    Pc = P.float().clamp(1e-6, 1 - 1e-6)
    y = (g_ == int(qcls) + 1).float()
    if mode is None:
        return bce(Pc[m], y[m])
    a = g_ == ANC
    tgt = torch.where(a, T, y)
    if mode == 'A':
        return bce(Pc[m], tgt[m])
    if mode == 'Ev':
        lab = m & ~a
        return (bce(Pc[m], tgt[m], reduction='sum') + bce(Pc[lab], T[lab], reduction='sum')) / m.sum()
    raise SystemExit('⛔ unknown anchor mode %s' % mode)


# ============================================================================ torch pieces
def teacher_maps(G, tiles, img_dir, qs):
    """The published model's fused score per (tile index, query), eval mode, no dropout, kept on the CPU (float16)."""
    import torch
    sam = G.sam
    R0 = pc.make_residual(len(G.words)).to(G.dev)
    for p in R0.parameters():
        p.requires_grad_(False)
    T = {}
    with torch.no_grad():
        for i, s in enumerate(tiles):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                x = G.proc.transform(G.v2.functional.to_image(pc.load_image(img_dir(s), G.ms)).to(G.dev)).unsqueeze(0)
                bo = sam.backbone.forward_image(x)
            for q in qs:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    P = pc.surrogate(sam, G.proc.find_stage, bo, G.txt[q], R0, q, G.conf_thr)
                T[(i, q)] = P.detach().float().cpu().to(torch.float16)
    return T


def train_ft_anchor(G, tiles, img_dir, get_gt, spec, seed, ignore=(), skip=(), log=None, steps=None, teacher=None,
                    mode=None, never=()):
    """sam3_finetune.train_ft with the per-query loss replaced by loss_of(..., mode). Every other line is train_ft's
    (the self-test checks mode None against train_ft and mode 'A' with a zero teacher against train_ft_neg).
    `never` = the never-labelled classes (their pixels arrive as ANC; `ignore` stays empty in anchor modes)."""
    import torch
    if mode is not None:
        qcls = {q: int(G.qidx[q]) for q in range(len(G.words))}
        if not len(never) or any(qcls[q] in list(never) for q in qcls if q not in skip):
            raise SystemExit('⛔ G-skip: a never-labelled word is trained (or the never-labelled set is empty)')
        if teacher is None:
            raise SystemExit('⛔ anchor mode %s without a teacher' % mode)
    sam = G.sam
    groups, trained = ft.param_groups(sam, spec['top'])
    for _, p in trained:
        p.requires_grad_(True)
    nd = ft.set_dropout(sam, spec['top'], True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    torch.manual_seed(seed)
    steps = steps or spec['steps']
    seq = ft.tile_seq(len(tiles), steps, seed)
    ign = np.array([c + 1 for c in ignore], dtype=np.int64)
    R0 = pc.make_residual(len(G.words)).to(G.dev)
    for p in R0.parameters():
        p.requires_grad_(False)
    qs = [q for q in range(len(G.words)) if q not in skip]
    hist, tot, cnt, t0, gnorms = [], 0.0, 0, time.time(), []
    first = None
    try:
        for step, i in enumerate(seq):
            f = ft.sched(step + 1, steps)
            for g in opt.param_groups:
                g['lr'] = g['base'] * f * spec['lr']
            gt = np.array(get_gt(tiles[i]), copy=True)
            if len(ign):
                gt[np.isin(gt, ign)] = 0
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                x = G.proc.transform(G.v2.functional.to_image(pc.load_image(img_dir(tiles[i]), G.ms)).to(G.dev)).unsqueeze(0)
                bo = sam.backbone.forward_image(x)
            leaves, roots = [], []
            bol = ft.leafify(bo, leaves, roots)
            nq = 0
            for q in qs:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    P = pc.surrogate(sam, G.proc.find_stage, bol, G.txt[q], R0, q, G.conf_thr)
                g_ = torch.as_tensor(pc.nearest(gt, tuple(P.shape)), device=P.device)
                T = None
                if mode is not None:
                    T = teacher[(i, q)].to(P.device).float()
                    if tuple(T.shape) != tuple(P.shape):
                        raise SystemExit('⛔ G-teacher: teacher %s vs score %s' % (tuple(T.shape), tuple(P.shape)))
                loss = loss_of(P, g_, int(G.qidx[q]), T, mode)
                if loss is None:
                    continue
                (loss / len(qs)).backward()
                tot += float(loss)
                cnt += 1
                nq += 1
            nb = ft.backbone_backward(leaves, roots)
            if step == 0:
                parts = {}
                for name, p in trained:
                    key = 'trunk' if '.trunk.' in name else name.split('.')[0] if not name.startswith('backbone.') else 'neck'
                    ok = p.grad is None or bool(torch.isfinite(p.grad).all())
                    parts.setdefault(key, []).append((ok, float(p.grad.abs().sum()) if p.grad is not None else 0.0))
                first = {k: dict(finite=all(o for o, _ in v), nonzero=sum(1 for _, s in v if s > 0), n=len(v))
                         for k, v in parts.items()}
                need = ['transformer', 'segmentation_head', 'neck'] + (['trunk'] if spec['top'] else [])
                bad = [k for k in need if k not in first or not first[k]['finite'] or first[k]['nonzero'] == 0]
                if bad or nb == 0:
                    raise SystemExit('⛔ G-grad: no finite, nonzero gradient reaches %s (backbone leaves %d): %s'
                                     % (bad, nb, first))
            gnorms.append(float(torch.nn.utils.clip_grad_norm_([p for _, p in trained], ft.CLIP)))
            opt.step()
            if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
                hist.append(tot / max(cnt, 1))
                tot, cnt = 0.0, 0
                if log:
                    log('      step %d/%d: mean loss %.5f, grad norm %.3f, lr x%.3f (%.0f s)'
                        % (step + 1, steps, hist[-1], gnorms[-1], f, time.time() - t0))
    finally:
        for _, p in trained:
            p.requires_grad_(False)
            p.grad = None
        ft.set_dropout(sam, spec['top'], False)
        del opt
    return trained, dict(loss=hist, steps=steps, s_per_step=(time.time() - t0) / max(steps, 1), first_grad=first,
                         n_trained=int(sum(p.numel() for _, p in trained)), dropout_modules=nd,
                         grad_norm_median=float(np.median(gnorms)) if gnorms else None, anchor=mode)


# ============================================================================ GPU
def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rec_dir, neg_dir = Path(a.rec_dir).expanduser(), Path(a.neg_dir).expanduser()
    logf = open(out / ('anchor_%s_%s.txt' % (a.arm, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    if a.arm not in ARMS:
        raise SystemExit('⛔ unknown arm %s' % a.arm)
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('Y_%s_%s_d%d.npz' % (a.arm, a.dataset, d))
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
        zr = np.load(rec_dir / ('F_%s_d%d_U.npz' % (a.dataset, d)))
        mr = json.loads(str(zr['meta']))
        zz = np.load(rec_dir / ('Z_%s_d%d.npz' % (a.dataset, d)))
        zn = np.load(neg_dir / ('F_%s_d%d_U.npz' % (a.dataset, d)))
        pub = np.load(ft.PBD / ('pub_%s_d%d.npz' % (a.dataset, d)))
        pm = json.loads(str(pub['meta']))
        cn = sb.cal_subset(S, 200)
        if sorted(cn) != sorted(mr['cal']) or list(mr['unseen']) != list(U) or sorted(cn) != sorted(S['cal']):
            raise SystemExit('⛔ G-sub: calibration tiles / never-labelled classes differ from P3 (%s draw %d)' % (a.dataset, d))
        if not (list(zr['ev']) == list(pub['ev']) == list(S['ev300']) == list(zz['ev']) == list(zn['ev'])):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from P3 / Stage B / phase 0 / N (%s draw %d)' % (a.dataset, d))
        if first:
            ft.gate_init(G, S, img_ev, log, 'G-init')
            first = False
        Hp = np.zeros((nc, nc, pc.NB), np.int64)
        for s in S['cal']:
            Hp += pc.hist_of(*load_tile(S['files_cal'][s], kc))
        tau_P = zs.fit_u(Hp, U, bg, S['tau'])
        if not np.allclose(tau_P, pm['params']['U']['tau']):
            raise SystemExit('⛔ G-pubτ: P_U tau does not reproduce Stage B (%s draw %d)' % (a.dataset, d))
        cal = cn[:a.limit] if a.limit else cn
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        log('  %s %s draw %d: never labelled %s; %d calibration tiles, %d evaluation tiles; G-sub ✅ G-pubτ ✅'
            % (a.arm, a.dataset, d, [S['rec']['classes'][c] for c in U], len(cal), len(ev)))
        # ---- teacher (published weights, before any training)
        spec = ft.unit_spec('U')
        _, trained = ft.param_groups(G.sam, 0)
        snap_pub = ft.snapshot(trained)
        t_t = time.time()
        Tm = teacher_maps(G, cal, lambda s: sb.img_of(s, img_cal), qs)
        tv = [v for v in Tm.values()]
        tmin, tmax = min(float(v.float().min()) for v in tv), max(float(v.float().max()) for v in tv)
        if not all(bool(torch.isfinite(v.float()).all()) for v in tv) or tmin < 0 or tmax > 1.0 + 1e-3:
            raise SystemExit('⛔ G-teacher: teacher maps not finite in [0, 1] (%.4f .. %.4f)' % (tmin, tmax))
        tmb = sum(v.numel() * 2 for v in tv) / 2 ** 20
        log('    teacher: %d maps, %.0f MB, %.0f s; range %.4f .. %.4f' % (len(Tm), tmb, time.time() - t_t, tmin, tmax))
        # ---- train
        torch.cuda.reset_peak_memory_stats()
        _, info = train_ft_anchor(G, cal, lambda s: sb.img_of(s, img_cal),
                                  lambda s: anc_gt(load_tile(S['files_cal'][s], 1)[1], U), spec,
                                  seed=ft.sb_seed(d, spec['sb_unit']), ignore=(), skip=skip, log=log,
                                  steps=3 if a.limit else None, teacher=Tm, mode=a.arm, never=U)
        info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
        info['teacher_mb'] = tmb
        lo = info['loss']
        if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
            ft.restore(trained, snap_pub)
            raise SystemExit('⛔ G-loss: the training loss did not fall (%s)' % lo)

        def stop(msg):
            ft.restore(trained, snap_pub)
            raise SystemExit(msg)
        # ---- calibration pass: tau of X and SX
        Hc = {}
        for s in cal:
            Lf, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
            Lp, gt = load_tile(S['files_cal'][s], kc)
            if Lf.shape != Lp.shape:
                stop('⛔ G-gt: calibration tile %s scores %s, cache %s' % (s, Lf.shape, Lp.shape))
            for k, L in (('X', Lf), ('SX', zs.mix_rows(Lf, Lp, U))):
                Hc[k] = Hc.get(k, 0) + pc.hist_of(L, gt)
        tau = {k: zs.fit_u(v, U, bg, S['tau']) for k, v in Hc.items()}
        # ---- evaluation pass
        conf = {k: [] for k in ('P', 'X', 'SX', 'DX', 'OX')}
        sec = []
        for i, s in enumerate(ev):
            Lf, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
            sec.append(dt)
            Lp, gt = load_tile(S['files_ev'][s], S['k'])
            if Lf.shape != Lp.shape or Lp.shape[1:] != gt.shape:
                stop('⛔ G-gt: %s scores %s, cache %s, gt %s' % (s, Lf.shape, Lp.shape, gt.shape))
            m, g = zs.labelled(gt)
            dP = zs.decide_grid(Lp, tau_P, bg)[m]
            cP = zs.conf_from(g, dP, nc, ncp)
            if not np.array_equal(cP, pub['P_U'][i]):
                stop('⛔ G-pub: %s tile %s: published decisions differ from recorded P_U' % (a.dataset, s))
            dX = zs.decide_grid(Lf, tau['X'], bg)[m]
            cX = zs.conf_from(g, dX, nc, ncp)
            Ls = zs.mix_rows(Lf, Lp, U)
            if not np.array_equal(Ls[U], Lp[U]):
                stop('⛔ G-scope: %s tile %s: never-labelled rows differ from the published scores' % (a.dataset, s))
            dS = zs.decide_grid(Ls, tau['SX'], bg)[m]
            cS = zs.conf_from(g, dS, nc, ncp)
            if not (np.array_equal(cX, sb.conf_of(pc.hist_of(Lf, gt), tau['X'], bg))
                    and np.array_equal(cS, sb.conf_of(pc.hist_of(Ls, gt), tau['SX'], bg))):
                stop('⛔ G-px: %s tile %s: per-pixel decisions differ from the histogram route' % (a.dataset, s))
            conf['P'].append(cP)
            conf['X'].append(cX)
            conf['SX'].append(cS)
            conf['DX'].append(zs.conf_from(g, np.where(np.isin(dP, U), dP, dS), nc, ncp))
            conf['OX'].append(zs.conf_from(g, np.where(np.isin(g, U), dP, dS), nc, ncp))
        # ---- restore, G-restore, G-teacher
        if not ft.restore(trained, snap_pub):
            raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
        ft.gate_init(G, S, img_ev, log, 'G-restore')
        T2 = teacher_maps(G, cal[:2], lambda s: sb.img_of(s, img_cal), qs)
        dmax = max(float((T2[k].float() - Tm[k].float()).abs().max()) for k in T2)
        log('    G-teacher: recomputed on 2 tiles, max |Δ| %.4f (limit %.2f) %s' % (dmax, TEACH_TOL,
                                                                                 '✅' if dmax <= TEACH_TOL else '⛔'))
        if dmax > TEACH_TOL:
            raise SystemExit('⛔ G-teacher: the stored teacher is not the published model (max |Δ| %.4f)' % dmax)
        del Tm, T2
        mm = {k: zs.metrics(np.sum(v, 0), U, seen, real) for k, v in conf.items()}
        log('    %s %s draw %d (U / Lab / H): %s; %.0f min' % (
            a.arm, a.dataset, d, ', '.join('%s %.2f/%.2f/%.2f' % (k, v['U'], v['Lab'], v['H']) for k, v in mm.items()),
            (time.time() - t_unit) / 60))
        if a.limit:
            log('  smoke ok')
            return
        info.update(exact_s_per_tile=float(np.mean(sec)), teacher_check=dmax, teacher_range=[tmin, tmax])
        np.savez_compressed(f, ev=np.array(ev), **{k: np.stack(v) for k, v in conf.items()},
                            meta=json.dumps(dict(arm=a.arm, info=info,
                                                 tau={k: list(map(float, v)) for k, v in dict(tau, P=tau_P).items()},
                                                 U=U, seen=seen, real=real, bg=bg, nc=nc, classes=S['rec']['classes'],
                                                 cal=cal, words=G.words, spec=spec)))
    log('ANCHOR %s %s DONE' % (a.arm, a.dataset))


# ============================================================================ file check (CPU, recorded files only)
def cmd_filecheck(a):
    rec_dir, neg_dir = Path(a.rec_dir).expanduser(), Path(a.neg_dir).expanduser()
    for ds in a.datasets.split(','):
        for d in ft.DRAWS:
            fz, fn, fr = (rec_dir / ('Z_%s_d%d.npz' % (ds, d)), neg_dir / ('F_%s_d%d_U.npz' % (ds, d)),
                          rec_dir / ('F_%s_d%d_U.npz' % (ds, d)))
            for p in (fz, fn, fr):
                if not p.is_file():
                    raise SystemExit('⛔ missing %s' % p)
            z, n, r = np.load(fz), np.load(fn), np.load(fr)
            mz = json.loads(str(z['meta']))
            if not (list(z['ev']) == list(n['ev']) == list(r['ev'])):
                raise SystemExit('⛔ G-sub: %s draw %d: phase 0 / N / P3 evaluation tiles differ' % (ds, d))
            if B_FIXED[ds] not in z.files:
                raise SystemExit('⛔ %s draw %d: phase 0 has no arm %s' % (ds, d, B_FIXED[ds]))
            mn = json.loads(str(n['meta']))
            if mn['unseen'] != mz['U'] or sorted(mn['cal']) != sorted(mz['cal']):
                raise SystemExit('⛔ G-same: %s draw %d: N and phase 0 differ in never-labelled classes or tiles' % (ds, d))
            print('  %s draw %d: phase 0, N and P3 files agree (%d EV tiles; B = %s)' % (ds, d, len(z['ev']), B_FIXED[ds]))
    print('ANCHOR-FILECHECK PASS')


# ============================================================================ scorecard (CPU)
def load_ds(d_out, ds, rec_dir=REC, neg_dir=NEGD):
    """Per draw: one dict of per-tile confusions by arm (phase 0 P, FT, B; N; P3 R; A / SA / DA / OA; Ev / ...)."""
    draws = []
    for d in ft.DRAWS:
        fz = Path(rec_dir) / ('Z_%s_d%d.npz' % (ds, d))
        fn, fr = Path(neg_dir) / ('F_%s_d%d_U.npz' % (ds, d)), Path(rec_dir) / ('F_%s_d%d_U.npz' % (ds, d))
        if not (fz.is_file() and fn.is_file() and fr.is_file()):
            return None
        z, n, r = dict(np.load(fz)), dict(np.load(fn)), dict(np.load(fr))
        meta = json.loads(str(z['meta']))
        u = dict(ev=z['ev'], meta=meta, P=z['P'], FT=z['FT'], B=z[B_FIXED[ds]], N=n['FT_B'],
                 R=r['FT_B'][:len(z['ev'])])
        for arm in ARMS:
            fy = Path(d_out).expanduser() / ('Y_%s_%s_d%d.npz' % (arm, ds, d))
            if not fy.is_file():
                continue
            y = dict(np.load(fy))
            my = json.loads(str(y['meta']))
            if list(y['ev']) != list(z['ev']) or my['U'] != meta['U'] or sorted(my['cal']) != sorted(meta['cal']):
                raise SystemExit('⛔ G-same: %s %s draw %d differs from phase 0 (tiles or classes)' % (arm, ds, d))
            if not np.array_equal(y['P'], z['P']):
                raise SystemExit('⛔ G-pub: %s %s draw %d: P differs from phase 0' % (arm, ds, d))
            for k, v in (('X', arm), ('SX', 'S' + arm), ('DX', 'D' + arm), ('OX', 'O' + arm)):
                u[v] = y[k]
            u['info_' + arm] = my['info']
        if list(n['ev']) != list(z['ev']) or list(r['ev'][:len(z['ev'])]) != list(z['ev']):
            raise SystemExit('⛔ G-sub: %s draw %d: N / P3 tiles differ from phase 0' % (ds, d))
        draws.append(u)
    return draws


def score_ds(ds, draws):
    m0 = draws[0]['meta']
    U, seen, real, bg = m0['U'], m0['seen'], m0['real'], m0['bg']
    arms = [k for k in ('P', 'FT', 'B', 'N', 'R', 'A', 'SA', 'DA', 'OA', 'Ev', 'SEv', 'DEv', 'OEv')
            if all(k in z for z in draws)]
    per = {A: [zs.metrics(z[A].sum(0), U, seen, real) for z in draws] for A in arms}
    mean = {A: {k: float(np.mean([x[k] for x in v])) for k in KEYS} for A, v in per.items()}
    loss = mean['P']['U'] - mean['FT']['U']
    gain = mean['FT']['Lab'] - mean['P']['Lab']
    rec = {A: ((mean[A]['U'] - mean['FT']['U']) / loss if loss > 0 else None) for A in mean}
    kept = {A: ((mean[A]['Lab'] - mean['P']['Lab']) / gain if gain > 0 else None) for A in mean}
    nu = abs(mean['FT']['H'] - mean['R']['H'])
    ci = {}
    pairs = [('SA', 'B', 'H'), ('SA', 'N', 'H'), ('A', 'N', 'Lab'), ('A', 'N', 'U'), ('A', 'N', 'H'), ('SA', 'FT', 'H'),
             ('SA', 'FT', 'U'), ('SA', 'FT', 'Lab'), ('SA', 'P', 'land'), ('SA', 'FT', 'land'), ('DA', 'B', 'H'),
             ('SA', 'SEv', 'H'), ('SEv', 'B', 'H'), ('N', 'B', 'H')]
    for a_, b_, k in pairs:
        if a_ in arms and b_ in arms:
            ci['%s_%s_%s' % (a_, b_, k)] = zs.diff_m(ds, draws, a_, b_, k)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per_class = {A: [float(x) if np.isfinite(x) else None for x in
                         np.nanmean([sb.iou_batch(z[A].sum(0)[None].astype(float))[0] for z in draws], 0)]
                     for A in arms}
    pooled = {A: sum(z[A].sum(0).astype(float) for z in draws) for A in arms}
    fl = {A: flow(pooled[A], U, real, bg) for A in arms if A not in ('R',)}
    cost = {}
    for arm in ARMS:
        if all(('info_' + arm) in z for z in draws):
            inf = [z['info_' + arm] for z in draws]
            cost[arm] = dict(s_per_step=float(np.mean([x['s_per_step'] for x in inf])),
                             exact=float(np.mean([x['exact_s_per_tile'] for x in inf])),
                             peak_mb=float(np.max([x['peak_mb'] for x in inf])),
                             teacher_mb=float(np.max([x['teacher_mb'] for x in inf])),
                             teacher_check=float(np.max([x['teacher_check'] for x in inf])),
                             loss=[x['loss'] for x in inf])
    return dict(classes=m0['classes'], U=U, seen=seen, real=real, arms=arms, mean=mean, per_draw=per, loss=loss,
                gain=gain, recovered=rec, kept=kept, nu_H=nu, B=B_FIXED.get(ds, 'B'), ci=ci, per_class=per_class, flow=fl,
                cost=cost)


def predictions(res):
    have = [d for d in DATASETS if d in res]
    los = [d for d in LOSING if d in res]
    hasA = len(have) == len(DATASETS) and all('SA' in res[d]['arms'] for d in DATASETS)
    hasE = hasA and all('SEv' in res[d]['arms'] for d in DATASETS)
    ci = lambda x: '%+.2f [%+.2f, %+.2f]' % x  # noqa: E731
    f2 = lambda x: 'n/a' if x is None else '%.2f' % x  # noqa: E731
    P = []
    if hasA:
        a1 = {d: res[d]['ci']['SA_B_H'] for d in los}
        P.append(('A1', '⭐', 'the anchor beats the best known label-free remedy: SA − B on H ≥ +%.1f, interval above 0 '
                  'and above ν_H, on ≥ 3 of the 4 losing datasets' % BAR1,
                  ', '.join('%s %s (B = %s, ν_H %.2f)' % (d, ci(x), res[d]['B'], res[d]['nu_H']) for d, x in a1.items()),
                  sum(x[0] >= BAR1 and x[1] > 0 and x[0] > res[d]['nu_H'] for d, x in a1.items()) >= 3))
        a2 = {d: res[d]['ci']['SA_N_H'] for d in los}
        P.append(('A2', '⭐', 'the anchor beats the free negatives: SA − N on H > 0, interval above 0, on ≥ 3 of the 4 '
                  'losing datasets', ', '.join('%s %s' % (d, ci(x)) for d, x in a2.items()),
                  sum(x[0] > 0 and x[1] > 0 for x in a2.values()) >= 3))
        P.append(('A3', '', 'the anchor keeps the labelled gain: kept(SA) ≥ %.1f on ≥ 4 of 5' % KEPT3,
                  ', '.join('%s %s' % (d, f2(res[d]['kept']['SA'])) for d in have),
                  sum(res[d]['kept']['SA'] is not None and res[d]['kept']['SA'] >= KEPT3 for d in have) >= 4))
        a4 = res['uavid']['ci']['A_N_Lab']
        P.append(('A4', '', 'on UAVid the soft target avoids the negatives\' labelled cost: A − N on Lab ≥ +%.1f, '
                  'interval above 0' % BAR4, 'uavid %s' % ci(a4), a4[0] >= BAR4 and a4[1] > 0))
    else:
        for k, s_ in (('A1', '⭐'), ('A2', '⭐'), ('A3', ''), ('A4', '')):
            P.append((k, s_, '(arm A not complete on all five datasets)', '—', None))
    if hasE:
        a5 = {d: res[d]['ci']['SA_SEv_H'] for d in los}
        P.append(('A5', '', 'only where nobody labelled: SA − SEv on H > 0, interval above 0, on ≥ 3 of the 4 losing '
                  'datasets', ', '.join('%s %s' % (d, ci(x)) for d, x in a5.items()),
                  sum(x[0] > 0 and x[1] > 0 for x in a5.values()) >= 3))
    else:
        P.append(('A5', '', '(arm Ev not complete on all five datasets)', '—', None))
    return P


def branch(P):
    ok = {k: o for k, _, _, _, o in P}
    if ok['A1'] is None:
        return ['Pending: arm A is not scored on all five datasets.']
    if ok['A1'] and ok['A2']:
        return ['A1 ✅ A2 ✅: the anchor is a method candidate. Before any "new" sentence, MiB, PLOP and LwF are read in '
                'full; phase 2 (25 tiles, LoveDA region arm) gets its own pre-registration; the paper gets a paragraph '
                'and table rows next to deferral, with no novelty claim until then.']
    if ok['A1']:
        return ['A1 ✅ A2 ⛔: the anchor beats the post-hoc remedies but not the free negatives. The paper reports both '
                'as training-time remedies; no method claim.']
    return ['A1 ⛔: a trained anchor does not beat the post-hoc remedies. The recommendation stays deferral (B); the '
            'anchor is reported as tried; phase 2 is not run.']


def cmd_card(a):
    res = {}
    for ds in DATASETS:
        dr = load_ds(a.dir, ds, a.rec_dir, a.neg_dir)
        if dr is not None:
            res[ds] = score_ds(ds, dr)
    P = predictions(res)
    mk = lambda o: '⏳ pending' if o is None else ('✅' if o else '⛔')  # noqa: E731
    ci = lambda x: '%+.2f [%+.2f, %+.2f]' % x  # noqa: E731
    f2 = lambda x: '—' if x is None else '%.2f' % x  # noqa: E731
    L = ['# Never-labelled classes after fine-tuning SAM 3, phase 1, the anchor: scorecard '
         '(prereg/predict_sam3ft_anchor.md)', '',
         'Generated by `scripts/sam3ft_anchor.py card`. P3\'s unseen unit (200 labelled tiles, a fixed third of the real '
         'classes never labelled); EV300 tiles (UAVid 70 frames); mean of three draws; intervals: 95% scene bootstrap, '
         'draw-paired. U = never-labelled mIoU, Lab = labelled land-cover mIoU, H = their harmonic mean. Arms: P '
         'published, FT fine-tuned, B phase 0\'s best label-free remedy (fixed from the record), N never-labelled pixels '
         'as negatives (recorded), A anchor (all words), SA scope + anchor (the method), DA deferral on SA, OA bound '
         '(peeking); Ev / SEv / DEv / OEv the keep-close-everywhere control (ZiRa\'s form at the output). recovered and '
         'kept against phase 0\'s P and FT. ν_H: phase 0\'s same-seed retrain vs P3, |Δ H|.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, s_, p, m, mk(o)) for k, s_, p, m, o in P]
    L += ['', '**Branch:**', ''] + ['- ' + b for b in branch(P)]
    for ds, r in res.items():
        L += ['', '## %s (never labelled: %s; B = %s)' % (ds, ', '.join(r['classes'][c] for c in r['U']), r['B']), '',
              '| arm | U | Lab | H | land | full | recovered | kept |', '|---|---|---|---|---|---|---|---|']
        for A in r['arms']:
            mm = r['mean'][A]
            L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s |' % (
                'R (P3, noise only)' if A == 'R' else A, mm['U'], mm['Lab'], mm['H'], mm['land'], mm['full'],
                f2(r['recovered'][A]), f2(r['kept'][A])))
        L.append('')
        for k, x in r['ci'].items():
            a_, b_, m_ = k.split('_')
            L.append('- %s − %s on %s: %s' % (a_, b_, m_, ci(x)))
        L.append('- ν_H %.2f' % r['nu_H'])
        L.append('- never-labelled pixels (%, pooled): ' + '; '.join(
            '%s kept %.1f / to labelled %.1f / discarded %.1f' % (A, f['kept'], f['to_labelled'], f['discarded'])
            for A, f in r['flow'].items() if A in ('P', 'FT', 'N', 'A', 'SA', 'SEv')))
        cols = [A for A in ('P', 'FT', 'B', 'N', 'A', 'SA', 'DA', 'OA', 'SEv') if A in r['arms']]
        L += ['', '| class | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]
        for i in r['real']:
            L.append('| %s%s | %s |' % (r['classes'][i], ' (never labelled)' if i in r['U'] else '',
                                        ' | '.join(f2(r['per_class'][A][i]) for A in cols)))
        for arm, co in r['cost'].items():
            L.append('')
            L.append('Cost %s: %.2f s per training step, %.2f s per tile scored, peak %.0f MB GPU, teacher %.0f MB RAM; '
                     'G-teacher max |Δ| %.4f; loss first → last per draw: %s.' % (
                         arm, co['s_per_step'], co['exact'], co['peak_mb'], co['teacher_mb'], co['teacher_check'],
                         ', '.join('%.4f → %.4f' % (lo[0], lo[-1]) for lo in co['loss'])))
    md = '\n'.join(L) + '\n'
    print(md)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(md)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s_, prediction=p, measured=m, ok=o)
                                                                      for k, s_, p, m, o in P]), indent=1, default=float))


# ============================================================================ self-test (CPU)
def _toy_setup():
    """A SAM-shaped toy (trained-module names as SAM 3) and a fake G, with pc.load_image / pc.surrogate patched."""
    import torch

    class Blk(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.lin, s.norm, s.drop = torch.nn.Linear(4, 4), torch.nn.LayerNorm(4), torch.nn.Dropout(0.1)

        def forward(s, x):
            return s.drop(s.norm(s.lin(x)))

    class VB(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.convs = torch.nn.ModuleList([torch.nn.Conv2d(3, 4, 1)])

    class BB(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.vision_backbone = VB()

        def forward_image(s, x):
            return {'f': s.vision_backbone.convs[0](x), 'pos': [torch.zeros(2)]}

    class Toy(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.backbone, s.transformer, s.segmentation_head = BB(), Blk(), torch.nn.Linear(4, 1)
            s.dot_prod_scoring, s.geometry_encoder = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def fake_surrogate(sam, find_stage, bo, txt, R, q, conf_thr):
        f = bo['f'][0].permute(1, 2, 0)
        return torch.sigmoid(sam.segmentation_head(sam.transformer(f))[..., 0] + txt)

    rng = np.random.default_rng(3)
    imgs = {'t%d' % k: rng.integers(0, 255, (6, 7, 3)).astype(np.uint8) for k in range(4)}
    gts = {'t%d' % k: rng.integers(0, 5, (6, 7)).astype(np.int64) for k in range(4)}   # 0 no-data, classes 1..4

    class V2F:
        @staticmethod
        def to_image(a):
            return torch.as_tensor(np.asarray(a)).permute(2, 0, 1)

    class V2:
        functional = V2F

    class Proc:
        find_stage = None

        @staticmethod
        def transform(t):
            return t.float() / 255.0

    class G:
        pass
    G.v2, G.proc, G.ms, G.dev, G.conf_thr = V2, Proc, 0, torch.device('cpu'), 0.5
    G.words = ['a', 'b', 'c', 'd']
    G.qidx = np.array([0, 1, 2, 3])
    G.txt = [torch.tensor(0.1 * q) for q in range(4)]
    pc_load, pc_sur = pc.load_image, pc.surrogate
    pc.load_image = lambda path, ms: imgs[str(path)]
    pc.surrogate = fake_surrogate
    return Toy, G, imgs, gts, (pc_load, pc_sur)


def selftest(_a):
    import copy
    import torch
    import sam3ft_neg as neg
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    # 1 relabelling
    g = np.array([[0, 1, 2], [3, 2, 4]])
    check(anc_gt(g, [1]).tolist() == [[0, 1, ANC], [3, ANC, 4]] and anc_gt(g, []).tolist() == g.tolist()
          and ANC > 4 and ANC != neg.NEG, 'anc_gt: never-labelled pixels -> ANC, others unchanged')
    # 2 the loss: off = train_ft's expression; A; Ev = its formula
    torch.manual_seed(0)
    P = torch.rand(5, 6)
    g_ = torch.as_tensor(np.random.default_rng(0).choice([0, 1, 2, 3, ANC], (5, 6)))
    T = torch.rand(5, 6)
    m = g_ > 0
    ref = torch.nn.functional.binary_cross_entropy(P.float().clamp(1e-6, 1 - 1e-6)[m], (g_ == 2).float()[m])
    check(torch.equal(loss_of(P, g_, 1, None, None), ref), 'loss off = train_ft\'s BCE exactly')
    Pn, Tn, gn = P.numpy().astype(np.float64).clip(1e-6, 1 - 1e-6), T.numpy().astype(np.float64), g_.numpy()
    yn = (gn == 2).astype(float)
    b = lambda p, t: -(t * np.log(p) + (1 - t) * np.log(1 - p))  # noqa: E731
    mm_, aa = gn > 0, gn == ANC
    tg = np.where(aa, Tn, yn)
    eA = b(Pn, tg)[mm_].mean()
    eE = (b(Pn, tg)[mm_].sum() + b(Pn, Tn)[mm_ & ~aa].sum()) / mm_.sum()
    check(abs(float(loss_of(P, g_, 1, T, 'A')) - eA) < 1e-5 and abs(float(loss_of(P, g_, 1, T, 'Ev')) - eE) < 1e-5,
          'anchor A and Ev losses equal their formulas (%.5f, %.5f)' % (eA, eE))
    check(loss_of(P, torch.zeros_like(g_), 1, T, 'A') is None, 'a tile with no labelled or anchored pixel: no loss')
    # 3 training loop equivalences on a toy SAM
    Toy, G, imgs, gts, saved = _toy_setup()
    try:
        tiles = sorted(imgs)
        spec = dict(top=0, steps=4, lr=1.0)
        idir = lambda s: s  # noqa: E731
        U, skip = [2], [2]
        torch.manual_seed(11)
        base = Toy().eval()

        def run(fn, **kw):
            G.sam = copy.deepcopy(base)
            fn(G, tiles, idir, kw.pop('get_gt'), spec, 5, log=None, **kw)
            return {n: p.detach().clone() for n, p in G.sam.named_parameters()}
        w0 = run(ft.train_ft, get_gt=lambda s: gts[s], ignore=U, skip=skip)
        w1 = run(train_ft_anchor, get_gt=lambda s: gts[s], ignore=U, skip=skip)
        check(all(torch.equal(w0[k], w1[k]) for k in w0) and any(not torch.equal(w0[k], base.state_dict()[k])
                                                                 for k in w0),
              'anchor off: train_ft_anchor = train_ft bit for bit (and the weights moved)')
        G.sam = copy.deepcopy(base)
        Tm = teacher_maps(G, tiles, idir, [0, 1, 3])
        Tm2 = teacher_maps(G, tiles, idir, [0, 1, 3])
        with torch.no_grad():
            direct = pc.surrogate(G.sam, None, G.sam.backbone.forward_image(
                G.proc.transform(G.v2.functional.to_image(imgs[tiles[1]])).unsqueeze(0)), G.txt[3], None, 3, 0.5)
        check(all(torch.equal(Tm[k], Tm2[k]) for k in Tm) and torch.equal(Tm[(1, 3)], direct.float().to(torch.float16))
              and not any(mo.training for mo in G.sam.modules()) and len(Tm) == 12,
              'teacher: published weights, dropout off, deterministic, one map per (tile, trained word)')
        Tz = {k: torch.zeros_like(v) for k, v in Tm.items()}
        neg.install()
        w2 = run(neg.train_ft_neg, get_gt=lambda s: gts[s], ignore=U, skip=skip)
        ft.train_ft = neg._ORIG
        w3 = run(train_ft_anchor, get_gt=lambda s: anc_gt(gts[s], U), ignore=(), skip=skip, teacher=Tz, mode='A',
                 never=U)
        check(all(torch.equal(w2[k], w3[k]) for k in w2), 'anchor A with a zero teacher = negatives arm bit for bit')
        w4 = run(train_ft_anchor, get_gt=lambda s: anc_gt(gts[s], U), ignore=(), skip=skip, teacher=Tm, mode='A',
                 never=U)
        w5 = run(train_ft_anchor, get_gt=lambda s: anc_gt(gts[s], U), ignore=(), skip=skip, teacher=Tm, mode='Ev',
                 never=U)
        check(any(not torch.equal(w4[k], w3[k]) for k in w4) and any(not torch.equal(w5[k], w4[k]) for k in w4),
              'a real teacher changes training (A ≠ N, Ev ≠ A)')
        gates = []
        for kw in (dict(skip=(), never=U), dict(skip=skip, never=())):
            try:
                G.sam = copy.deepcopy(base)
                train_ft_anchor(G, tiles, idir, lambda s: anc_gt(gts[s], U), spec, 5, ignore=(), teacher=Tm, mode='A',
                                **kw)
                gates.append(False)
            except SystemExit:
                gates.append(True)
        check(all(gates), 'G-skip: a never-labelled word in training, or an empty never-labelled set, stops the run')
    finally:
        pc.load_image, pc.surrogate = saved
    # 4 scorecard on fake units
    rng = np.random.default_rng(1)

    def conf(bias_u, bias_l):
        C = rng.integers(50, 100, (12, 4, 4)).astype(np.int64)
        for c in range(4):
            C[:, c, c] += 300 + (bias_u if c == 2 else bias_l)
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    old = sb.SCENE.get('selftest')
    sb.SCENE['selftest'] = dict(scene_re=r'^(\d+)_')
    meta = dict(U=[2], seen=[1, 3], real=[1, 2, 3], bg=0, nc=4, classes=['bg', 'a', 'b', 'c'], cal=['t'])
    info = dict(s_per_step=1.0, exact_s_per_tile=1.0, peak_mb=1.0, teacher_mb=1.0, teacher_check=0.0, loss=[1.0, 0.5])
    draws = []
    for _ in ft.DRAWS:
        draws.append(dict(ev=ev, meta=meta, P=conf(200, 0), FT=conf(0, 200), R=conf(0, 200), B=conf(150, 150),
                          N=conf(150, 60), A=conf(190, 190), SA=conf(200, 200), DA=conf(200, 190), OA=conf(250, 200),
                          Ev=conf(190, 100), SEv=conf(200, 100), DEv=conf(200, 100), OEv=conf(250, 100),
                          info_A=info, info_Ev=info))
    r = score_ds('selftest', draws)
    check(r['ci']['SA_B_H'][0] > 1.0 and r['ci']['SA_B_H'][1] > 0 and r['ci']['SA_SEv_H'][0] > 0
          and r['kept']['SA'] > 0.9 and r['ci']['A_N_Lab'][0] > 3.0, 'pairing and fractions on fake units')
    res = {d: dict(r, B=B_FIXED[d]) for d in DATASETS}
    Pr = predictions(res)
    okd = {k: o for k, _, _, _, o in Pr}
    check(okd == dict(A1=True, A2=True, A3=True, A4=True, A5=True) and 'method candidate' in branch(Pr)[0],
          'predictions and branch on a world where the anchor works')
    r2 = dict(r, arms=[x for x in r['arms'] if x not in ('Ev', 'SEv', 'DEv', 'OEv')])
    Pr2 = predictions({d: dict(r2, B=B_FIXED[d]) for d in DATASETS})
    check({k: o for k, _, _, _, o in Pr2}['A5'] is None and {k: o for k, _, _, _, o in Pr2}['A1'] is True,
          'Ev missing: A5 pending, A1-A4 scored')
    Pr3 = predictions({d: dict(r, B=B_FIXED[d]) for d in DATASETS[:4]})
    check(all(o is None for *_, o in Pr3) and 'Pending' in branch(Pr3)[0], 'fewer than five datasets: pending')
    if old is None:
        sb.SCENE.pop('selftest')
    print('SAM3FT-ANCHOR-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal')
    p.add_argument('--out', required=True)
    p.add_argument('--rec-dir', default=str(REC))
    p.add_argument('--neg-dir', default=str(NEGD))
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('filecheck')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p.add_argument('--rec-dir', default=str(REC))
    p.add_argument('--neg-dir', default=str(NEGD))
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--rec-dir', default=str(REC))
    p.add_argument('--neg-dir', default=str(NEGD))
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card, 'filecheck': cmd_filecheck}[a.cmd](a)


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        main()
