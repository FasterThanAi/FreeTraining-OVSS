#!/usr/bin/env python3
"""Zero target labels: published SAM 3 teaches a student on unlabelled tiles, and the two are fused with a fixed
weight (prereg/predict_zero_label.md). GPU, segov3 env (read-only use), the recorded student recipe.

  Teacher   SegEarth-OV3 at its published setting (one threshold, no scale): its decisions are the pseudo-labels;
            pixels it discards are ignored.
  Students  SegFormer-B2, 2000 iterations (Stage C's recipe, unchanged).
            T (transductive, primary, 2 seeds): trained on every unlabelled tile of the evaluated split.
            I (inductive, 1 seed): trained only on tiles that are NOT evaluated.
  Fusion    argmax of  log s + alpha * log p,  alpha = 1 fixed; the published threshold on the raw score s.
  Scored on the recorded evaluation tiles of fair-eval draw 0, against A (published) and C (200-tile calibration).

  python scripts/zero_label.py selftest
  python scripts/zero_label.py prep|train|score --dataset potsdam ;  python scripts/zero_label.py card
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
IMG_EV = dict(loveda='~/SegEarth-OV-3/data/LoveDA/img_dir/val', potsdam='~/SegEarth-OV-3/data/Potsdam/img_dir/val',
              vaihingen='~/SegEarth-OV-3/data/Vaihingen/img_dir/val', uavid='~/SegEarth-OV-3/data/UAVid/img_dir/val',
              dlrsd='~/SegEarth-OV-3/data/DLRSD/img_dir/val')
IMG_CAL = dict(vaihingen='~/SegEarth-OV-3/data/Vaihingen/img_dir/train', uavid='~/data/uavid_train_real/img')
STUDENT = dict(arch='segformer-b2', iters=2000, batch=8, crop=512, lr=6e-5, accum=1)     # Stage C's recipe
STUDENTS = ['T0', 'T1', 'I0']                      # arm + seed
SEED0 = 4100
ALPHAS = [0.25, 0.5, 1.0, 2.0, 4.0]
A_FIX = 1.0
NB = 200
IGNORE = 255
TOL_LAND = 0.005
EXTS = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')
# bars (prereg section 6)
Z1_BAR, Z1_NEED = 1.0, 4
Z2_FLOOR = -0.5
Z3_NEED, Z4_NEED, Z5_NEED = 3, 4, 2
Z6_TOL, Z6_NEED = 0.5, 4


def arms_list():
    return ['A', 'C'] + ['S_%s' % s for s in STUDENTS] + ['F_%s_%g' % (s, al) for s in STUDENTS for al in ALPHAS]


def img_index(*dirs):
    out = {}
    for d in dirs:
        if d is None:
            continue
        for p in Path(d).expanduser().iterdir():
            if p.suffix.lower() in EXTS:
                out.setdefault(p.stem, p)
    return out


def selection(ds, a):
    import prompt_ceiling as pc
    return pc.selection(ds, a.fair_dir, a.alt_root, draw=0)


def pools(ds, S):
    """Unlabelled training pools. T: every tile of the evaluated split. I: tiles that are not evaluated (the record's
    calibration tiles; for a separate calibration split, that split)."""
    ev = set(S['ev'])
    fe, fc = S['files_ev'], S['files_cal']
    T = {s: fe[s] for s in fe}
    if S['sep']:
        I = {s: fc[s] for s in fc if s not in ev}
    else:
        I = {s: fe[s] for s in fe if s not in ev}
    return T, I


# ============================================================================ prep: pseudo-labels (CPU)
def _pl_job(job):
    from student_distill import pseudo_label
    s, f, dst, tau, bg, nc = job
    if Path(dst).exists():
        return s, None
    z = np.load(f)
    L = z['logits'].astype(np.float32)
    y = pseudo_label(L, np.ones(nc, np.float32), np.full(nc + 1, tau, np.float32), bg)
    g = z['gt']
    lab = g > 0
    np.savez_compressed(dst, y=y)
    return s, (int((y != IGNORE).sum()), int(y.size), int(((y != IGNORE) & lab).sum()),
               int(((y == g.astype(np.int64) - 1) & lab & (y != IGNORE)).sum()))


def cmd_prep(a):
    import multiprocessing as mp
    out = Path(a.out).expanduser() / ('pl_%s' % a.dataset)
    out.mkdir(parents=True, exist_ok=True)
    S = selection(a.dataset, a)
    T, I = pools(a.dataset, S)
    imgs = img_index(IMG_EV[a.dataset], IMG_CAL.get(a.dataset))
    allf = {**I, **T}
    miss = [s for s in allf if s not in imgs]
    if miss:
        raise SystemExit('⛔ %s: %d pool tiles have no image (e.g. %s)' % (a.dataset, len(miss), miss[:3]))
    if set(I) & set(S['ev']):
        raise SystemExit('⛔ G-pool: the inductive pool contains evaluation tiles')
    jobs = [(s, str(f), str(out / ('%s.npz' % s)), S['tau'], S['bg'], S['nc']) for s, f in sorted(allf.items())]
    st = np.zeros(4, np.int64)
    with mp.get_context('fork').Pool(a.workers) as pool:
        for s, r in pool.imap_unordered(_pl_job, jobs, chunksize=8):
            if r:
                st += r
    info = dict(n_T=len(T), n_I=len(I), n_ev=len(S['ev']))
    if st[1]:
        info.update(coverage=float(st[0] / st[1]), accuracy=float(st[3] / max(st[2], 1)))
        (out / 'info.json').write_text(json.dumps(info))
    elif (out / 'info.json').exists():
        info = json.loads((out / 'info.json').read_text())
    print('PREP %s: pool T %d tiles, pool I %d tiles (none evaluated), %d evaluation tiles; pseudo-label coverage '
          '%.1f%%, accuracy where labelled %.1f%% (diagnostic only)' % (
              a.dataset, info['n_T'], info['n_I'], info['n_ev'], 100 * info.get('coverage', float('nan')),
              100 * info.get('accuracy', float('nan'))))


# ============================================================================ train (GPU)
def cmd_train(a):
    import torch
    from segformer_lite import fetch_mit_weights
    from student_distill import train_student
    out = Path(a.out).expanduser()
    pl = out / ('pl_%s' % a.dataset)
    S = selection(a.dataset, a)
    T, I = pools(a.dataset, S)
    imgs = img_index(IMG_EV[a.dataset], IMG_CAL.get(a.dataset))
    weights = None if a.arch == 'tiny' else fetch_mit_weights('b2')
    for tag in STUDENTS:
        ck = out / ('stu_%s_%s.pt' % (a.dataset, tag))
        if ck.exists() and not a.limit_iters:
            print('  %s student %s: done before' % (a.dataset, tag))
            continue
        pool = T if tag[0] == 'T' else I
        items = [(imgs[s], (lambda f: lambda: np.load(f)['y'])(pl / ('%s.npz' % s))) for s in sorted(pool)]
        st = dict(STUDENT, arch=a.arch)
        if a.limit_iters:
            st['iters'] = a.limit_iters
        args = SimpleNamespace(student_weights=weights, no_pretrained=a.arch == 'tiny', **st)
        seed = SEED0 + 10 * DATASETS.index(a.dataset) + STUDENTS.index(tag)
        print('  %s student %s: %d unlabelled tiles, %d iterations, seed %d' % (a.dataset, tag, len(items), args.iters,
                                                                               seed), flush=True)
        t0 = time.time()
        try:
            m = train_student(items, S['nc'], args, seed, torch, lambda s_: print(s_, flush=True))
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            print('    out of memory at batch %d -> batch 4 x 2 accumulation' % args.batch)
            m = train_student(items, S['nc'], SimpleNamespace(**{**vars(args), 'batch': 4, 'accum': 2}), seed, torch,
                              lambda s_: print(s_, flush=True))
        if a.limit_iters:
            print('  smoke: %.2f s/iter' % ((time.time() - t0) / args.iters))
            return
        torch.save(m.state_dict(), ck)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        (out / ('stu_%s_%s.json' % (a.dataset, tag))).write_text(json.dumps(dict(
            seconds=time.time() - t0, tiles=len(items), iters=args.iters, seed=seed, peak_gb=peak)))
        del m
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print('TRAIN %s DONE' % a.dataset)


# ============================================================================ score (GPU for the student passes)
def decide(pred, raw, edges, bg):
    b = np.clip((raw * NB).astype(np.int32), 0, NB - 1)
    return np.where((pred != bg) & (b >= edges[pred]), pred, bg)


def tile_confusions(flat, g0, lps, nc, bg, e_pub, w_c, e_c):
    """flat (P, nc) SAM 3 scores; lps: {student tag: (P, nc) log-probabilities}. Returns {arm: (nc, ncp)}."""
    ncp = max(nc, bg + 1)
    ar = np.arange(len(g0))
    base = g0.astype(np.int64) * ncp

    def conf(dec):
        return np.bincount(base + dec, minlength=nc * ncp).reshape(nc, ncp)

    out = {}
    p = flat.argmax(1)
    out['A'] = conf(decide(p, flat[ar, p], e_pub, bg))
    p = (flat * w_c).argmax(1)
    out['C'] = conf(decide(p, flat[ar, p], e_c, bg))
    ls = np.log(np.maximum(flat.astype(np.float64), 1e-12))
    for tag, lp in lps.items():
        out['S_' + tag] = conf(lp.argmax(1))
        for al in ALPHAS:
            p = (ls + al * lp).argmax(1)
            out['F_%s_%g' % (tag, al)] = conf(decide(p, flat[ar, p], e_pub, bg))
    return out


def cmd_score(a):
    import torch
    from fair_eval import load_tile
    from point_budget import edges_of, land_full
    from student_distill import build_model, predict_logp
    out = Path(a.out).expanduser()
    S = selection(a.dataset, a)
    nc, bg, real, s0 = S['nc'], S['bg'], S['real'], S['s0']
    ncp = max(nc, bg + 1)
    imgs = img_index(IMG_EV[a.dataset])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = {}
    for tag in STUDENTS:
        m = build_model(nc, a.arch, torch, pretrained=False)
        m.load_state_dict(torch.load(out / ('stu_%s_%s.pt' % (a.dataset, tag)), map_location='cpu'))
        models[tag] = m.to(dev).eval()
    e_pub, e_c, w_c = edges_of(np.full(nc, S['tau'])), edges_of(s0['tau_c']), np.asarray(s0['w'], np.float32)
    ev = sorted(S['ev'])
    if a.limit:
        ev = ev[:a.limit]
    arms = arms_list()
    K = np.zeros((len(ev), len(arms), nc, ncp), np.int32)
    t0, tp = time.time(), 0.0
    for i, s in enumerate(ev):
        L, gt = load_tile(S['files_ev'][s], S['k'])
        m = gt > 0
        if not m.any():
            continue
        full = np.load(S['files_ev'][s])['gt'].shape
        t1 = time.time()
        lps = {tag: predict_logp(mod, imgs[s], torch, full)[:, ::S['k'], ::S['k']][:, m].T.astype(np.float64)
               for tag, mod in models.items()}
        tp += time.time() - t1
        c = tile_confusions(L[:, m].T, gt[m].astype(np.int64) - 1, lps, nc, bg, e_pub, w_c, e_c)
        for j, arm in enumerate(arms):
            K[i, j] = c[arm]
        if not np.all(K[i].sum((1, 2)) == m.sum()):
            raise SystemExit('⛔ G-px: %s: an arm does not count every labelled pixel' % s)
        if (i + 1) % 300 == 0:
            print('    %s %d / %d tiles (%.0f s)' % (a.dataset, i + 1, len(ev), time.time() - t0), flush=True)
    lA = float(land_full(K[:, 0].sum(0), real)[0])
    lC = float(land_full(K[:, 1].sum(0), real)[0])
    print('  %s gates: A %.3f vs %.3f | C %.3f vs %.3f' % (a.dataset, lA, s0['A_land'], lC, s0['C_land']))
    if not a.limit and (abs(lA - s0['A_land']) > TOL_LAND or abs(lC - s0['C_land']) > TOL_LAND):
        raise SystemExit('⛔ G-A/C: %s does not reproduce the recorded land-cover mIoU' % a.dataset)
    if a.limit:
        print('  smoke only: nothing saved')
        return
    info = json.loads((out / ('pl_%s' % a.dataset) / 'info.json').read_text())
    stu = {t: json.loads((out / ('stu_%s_%s.json' % (a.dataset, t))).read_text()) for t in STUDENTS}
    meta = dict(dataset=a.dataset, nc=nc, bg=bg, real=real, classes=S['rec']['classes'], arms=arms, pl=info,
                students=stu, gates=dict(A=[lA, s0['A_land']], C=[lC, s0['C_land']]),
                s_per_tile_students=tp / len(ev) / len(STUDENTS))
    np.savez_compressed(out / ('Z_%s.npz' % a.dataset), ev=np.array(ev), K=K, meta=json.dumps(meta))
    print('SCORE %s DONE (%d tiles, %.0f s)' % (a.dataset, len(ev), time.time() - t0))


# ============================================================================ card
def analyse(ds, meta, K, ev):
    from point_budget import scene_keys_of, boot_weights, land_full, iou_batch
    real, arms = meta['real'], meta['arms']
    T = K.shape[0]
    W = boot_weights(scene_keys_of(ds, list(ev)), 0)
    Kb = (W @ K.reshape(T, -1).astype(np.float64)).reshape((len(W),) + K.shape[1:])
    land, full = land_full(Kb, real)                                          # (boot, arm)
    ix = {a_: i for i, a_ in enumerate(arms)}

    def ci(v):
        return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]

    def mean_of(names, M):
        return np.mean([M[:, ix[n]] for n in names], 0)

    tT = [s for s in STUDENTS if s[0] == 'T']
    tI = [s for s in STUDENTS if s[0] == 'I']
    A_l, A_f, C_l = land[:, ix['A']], full[:, ix['A']], land[:, ix['C']]
    fT = {al: mean_of(['F_%s_%g' % (s, al) for s in tT], land) for al in ALPHAS}
    fTf = {al: mean_of(['F_%s_%g' % (s, al) for s in tT], full) for al in ALPHAS}
    sT = mean_of(['S_%s' % s for s in tT], land)
    fI = mean_of(['F_%s_%g' % (s, A_FIX) for s in tI], land)
    best = max(ALPHAS, key=lambda al: fT[al][0])
    iouA = iou_batch(K[:, ix['A']].sum(0))
    iouZ = np.mean([iou_batch(K[:, ix['F_%s_%g' % (s, A_FIX)]].sum(0)) for s in tT], 0)
    return dict(
        n_tiles=T, n_scenes=len(set(scene_keys_of(ds, list(ev)))), A_land=float(A_l[0]), A_full=float(A_f[0]),
        C_land=float(C_l[0]), Z=ci(fT[A_FIX] - A_l), Z_full=ci(fTf[A_FIX] - A_f), Z_vs_C=ci(fT[A_FIX] - C_l),
        I=ci(fI - A_l), Z_minus_S=ci(fT[A_FIX] - sT), S=ci(sT - A_l),
        S_full=ci(mean_of(['S_%s' % s for s in tT], full) - A_f),
        seeds=[float(land[0, ix['F_%s_%g' % (s, A_FIX)]] - A_l[0]) for s in tT],
        alphas={'%g' % al: float(fT[al][0] - A_l[0]) for al in ALPHAS}, best_alpha=best,
        best_gain=float(fT[best][0] - A_l[0]),
        per_class={meta['classes'][c]: [float(iouA[c]), float(iouZ[c])] for c in range(meta['nc'])})


def predictions(res):
    dss = [d for d in DATASETS if d in res]
    n = len(dss)

    def need(k):
        return min(k, n)

    def fmt(key):
        return ', '.join('%s %+.2f [%+.2f, %+.2f]' % (d, *res[d][key]) for d in dss)
    rows = [
        ('Z1', '⭐', 'kill line: with zero target labels the fused rule adds ≥ +%.1f land-cover over published SAM 3, '
         'scene interval above 0, on ≥ %d of %d' % (Z1_BAR, Z1_NEED, n), fmt('Z'),
         sum(res[d]['Z'][0] >= Z1_BAR and res[d]['Z'][1] > 0 for d in dss) >= need(Z1_NEED)),
        ('Z2', '⭐', 'safety: full mIoU (catch-all included) does not fall by more than %.1f on any dataset' % -Z2_FLOOR,
         ', '.join('%s %+.2f' % (d, res[d]['Z_full'][0]) for d in dss),
         all(res[d]['Z_full'][0] >= Z2_FLOOR for d in dss)),
        ('Z3', '', 'the gain does not need the evaluated images: a student that never saw them still adds '
         '(interval above 0) on ≥ %d of %d' % (Z3_NEED, n), fmt('I'),
         sum(res[d]['I'][1] > 0 for d in dss) >= need(Z3_NEED)),
        ('Z4', '', 'SAM 3 is still needed: fused beats the student alone (interval above 0) on ≥ %d of %d'
         % (Z4_NEED, n), fmt('Z_minus_S'), sum(res[d]['Z_minus_S'][1] > 0 for d in dss) >= need(Z4_NEED)),
        ('Z5', '', 'worth 200 labelled tiles: the zero-label rule is at least as good as thresholds + scales fitted '
         'on 200 tiles on ≥ %d of %d' % (Z5_NEED, n), fmt('Z_vs_C'),
         sum(res[d]['Z_vs_C'][0] >= 0 for d in dss) >= need(Z5_NEED)),
        ('Z6', '', 'the fixed weight is not a lucky pick: alpha = 1 is within %.1f of the best alpha chosen with '
         'hindsight on ≥ %d of %d' % (Z6_TOL, Z6_NEED, n),
         ', '.join('%s %+.2f vs %+.2f (alpha %g)' % (d, res[d]['Z'][0], res[d]['best_gain'], res[d]['best_alpha'])
                   for d in dss),
         sum(res[d]['best_gain'] - res[d]['Z'][0] <= Z6_TOL for d in dss) >= need(Z6_NEED)),
        ('Z7', '', 'two training seeds agree in sign on every dataset',
         ', '.join('%s %s' % (d, ' / '.join('%+.2f' % v for v in res[d]['seeds'])) for d in dss),
         all(len({np.sign(v) for v in res[d]['seeds']}) == 1 for d in dss)),
    ]
    return rows


def branch(rows):
    ok = {r[0]: r[4] for r in rows}
    if ok['Z1'] and ok['Z2']:
        return ('Z1 ✅ Z2 ✅: the pipeline has a zero-label point. Next pre-registration: classes the student was not '
                'taught (does SAM 3 keep them), the label curve with this student added, and a prior-art reading '
                'before any contribution sentence.')
    if ok['Z1']:
        return ('Z1 ✅ Z2 ⛔: the land-cover gain is paid for by the catch-all. No zero-label claim in full mIoU; '
                'report as a trade.')
    return ('Z1 ⛔: no zero-label claim. The pipeline\'s claims start at 25 labelled tiles (Stage C, FS − P_C on 5 of '
            '5); this run is reported as a measured negative.')


def render(res, metas):
    rows = predictions(res)
    L = ['# Zero target labels: scorecard (prereg/predict_zero_label.md)', '',
         'Generated by `scripts/zero_label.py card` from the prediction list. Teacher: SegEarth-OV3 at its published '
         'setting. Students: SegFormer-B2 on the teacher\'s pseudo-labels (T: every unlabelled tile of the evaluated '
         'split, 2 seeds; I: only tiles that are not evaluated, 1 seed). Fused rule: argmax of log s + alpha log p, '
         'alpha = %g fixed, published threshold. No target label is used anywhere in the method. Recorded evaluation '
         'tiles of fair-eval draw 0; gains over published SAM 3 (A), land-cover (real-class) mIoU unless marked '
         'full; 95%% scene bootstrap. Datasets present: %s.' % (A_FIX, ', '.join(res)), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    for k, star, text, meas, ok in rows:
        L.append('| %s | %s | %s | %s | %s |' % (k, star, text, meas, '✅' if ok else '⛔'))
    L += ['', '**Branch:** ' + branch(rows), '', '## Gates, pseudo-labels and cost', '',
          '| dataset | tiles | scenes | A ours / record | C ours / record | pool T / I (tiles) | pseudo-label coverage '
          '| pseudo-label accuracy (diagnostic) | min per student | peak GB | student s/tile |', '|' + '---|' * 11]
    for ds, m in metas.items():
        st = m['students']
        L.append('| %s | %d | %d | %.2f / %.2f | %.2f / %.2f | %d / %d | %.1f%% | %.1f%% | %.1f | %.1f | %.2f |' % (
            ds, res[ds]['n_tiles'], res[ds]['n_scenes'], *m['gates']['A'], *m['gates']['C'], m['pl']['n_T'],
            m['pl']['n_I'], 100 * m['pl']['coverage'], 100 * m['pl']['accuracy'],
            np.mean([s['seconds'] for s in st.values()]) / 60, max(s['peak_gb'] for s in st.values()),
            m['s_per_tile_students']))
    L += ['', '## All arms (gain over published SAM 3)', '',
          '| dataset | A land / full | fused, land-cover | fused, full | student alone, land-cover | student alone, '
          'full | inductive fused | fused − C (200 tiles) | ' + ' | '.join('alpha %g' % al for al in ALPHAS) + ' |',
          '|' + '---|' * (8 + len(ALPHAS))]
    for ds, r in res.items():
        L.append('| %s | %.2f / %.2f | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] | %+.2f | '
                 '%+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] | %s |' % (
                     ds, r['A_land'], r['A_full'], *r['Z'], *r['Z_full'], *r['S'], r['S_full'][0], *r['I'],
                     *r['Z_vs_C'], ' | '.join('%+.2f' % r['alphas']['%g' % al] for al in ALPHAS)))
    L += ['', '## Per-class IoU: published SAM 3 → fused (alpha = %g, mean of seeds)' % A_FIX, '']
    for ds, r in res.items():
        L.append('- **%s:** ' % ds + '; '.join('%s %.1f → %.1f' % (n_, v[0], v[1]) for n_, v in r['per_class'].items()))
    return rows, L


def cmd_card(a):
    out = Path(a.out).expanduser()
    res, metas = {}, {}
    for ds in DATASETS:
        f = out / ('Z_%s.npz' % ds)
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        metas[ds] = json.loads(str(z['meta']))
        res[ds] = analyse(ds, metas[ds], z['K'], [str(s) for s in z['ev']])
    if not res:
        raise SystemExit('no results')
    rows, L = render(res, metas)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(
        predictions=[dict(key=k, text=t, measured=m, ok=bool(o)) for k, _, t, m, o in rows], branch=branch(rows),
        results=res, meta=metas), indent=1))
    for r in rows:
        print('| %s | %s | %s | %s |' % (r[0], r[2][:60], r[3][:230], '✅' if r[4] else '⛔'))
    print('- ' + branch(rows))


# ============================================================================ self-test (CPU, synthetic)
def selftest(a):
    import tempfile
    import torch
    from PIL import Image
    from point_budget import edges_of
    from student_distill import pseudo_label, train_student, predict_logp
    rng = np.random.default_rng(5)
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print('  %s %s' % ('✅' if cond else '⛔', name))

    for nc, bg in ((5, 0), (4, 4)):
        ncp = max(nc, bg + 1)
        P = 5000
        g0 = rng.integers(0, nc, P)
        flat = np.clip(rng.random((P, nc)).astype(np.float32) * 0.6, 1e-3, 0.999)
        flat[np.arange(P), g0] = np.clip(flat[np.arange(P), g0] + 0.25, 0, 0.999)
        e = edges_of(np.full(nc, 0.3))
        w = np.exp(rng.normal(0, 0.2, nc)).astype(np.float32)
        lp_flat = np.log(np.full((P, nc), 1.0 / nc))                           # an uninformative student
        lp_good = np.log(np.full((P, nc), 0.02)); lp_good[np.arange(P), g0] = np.log(0.92)
        global STUDENTS
        keep = STUDENTS
        c = tile_confusions(flat, g0, {'T0': lp_flat, 'T1': lp_good, 'I0': lp_flat}, nc, bg, e, w, e)
        chk('nc %d bg %d: an uninformative student leaves the published decision unchanged at every alpha' % (nc, bg),
            all(np.array_equal(c['F_T0_%g' % al], c['A']) for al in ALPHAS))
        pr = flat.argmax(1)
        direct = np.where((pr != bg) & (np.clip((flat[np.arange(P), pr] * NB).astype(int), 0, NB - 1) >= e[pr]), pr, bg)
        chk('base A equals the direct rule', np.array_equal(c['A'], np.bincount(g0 * ncp + direct, minlength=nc * ncp)
                                                            .reshape(nc, ncp)))
        chk('a perfect student alone is perfect, and fusing it helps',
            np.trace(c['S_T1']) == P and np.trace(c['F_T1_1']) > np.trace(c['A']))
        chk('every arm counts every pixel', all(v.sum() == P for v in c.values()) and set(c) == set(arms_list()))
        STUDENTS = keep
    # pseudo-labels: discarded pixels are ignored, never taught
    L = np.clip(rng.random((3, 8, 8)).astype(np.float32), 0, 0.999)
    y = pseudo_label(L, np.ones(3, np.float32), np.full(4, 0.5, np.float32), 3)
    chk('pseudo-labels ignore what the threshold discards', np.array_equal(y == IGNORE, L.max(0) < 0.5))
    # train -> predict on images on disk (tiny architecture, CPU)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        items = []
        for i in range(6):
            lab = np.zeros((40, 40), np.uint8); lab[:, 20:] = 1
            img = np.zeros((40, 40, 3), np.uint8); img[:, 20:] = 220
            Image.fromarray(img).save(td / ('t%d.png' % i))
            items.append((td / ('t%d.png' % i), (lambda l: lambda: l)(lab)))
        args = SimpleNamespace(arch='tiny', iters=40, batch=2, crop=32, lr=3e-3, accum=1, student_weights=None,
                               no_pretrained=True)
        m = train_student(items, 2, args, 0, torch, lambda s_: None)
        lp = predict_logp(m, td / 't0.png', torch, (40, 40))
        chk('student trains on pseudo-labels and predicts log-probabilities (accuracy %.2f)'
            % float((lp.argmax(0) == items[0][1]()).mean()),
            lp.shape == (2, 40, 40) and (lp.argmax(0) == items[0][1]()).mean() > 0.9
            and np.allclose(np.exp(lp).sum(0), 1, atol=1e-3))
    # card path end to end on synthetic confusions
    nc, bg, T = 5, 0, 10
    arms = arms_list()
    K = np.zeros((T, len(arms), nc, nc), np.int32)
    for t in range(T):
        g0 = rng.integers(0, nc, 3000)
        flat = np.clip(rng.random((3000, nc)).astype(np.float32) * 0.6, 1e-3, 0.999)
        flat[np.arange(3000), g0] = np.clip(flat[np.arange(3000), g0] + 0.2, 0, 0.999)
        lp = np.log(np.full((3000, nc), 0.1)); hit = rng.random(3000) < 0.7
        lp[np.arange(3000)[hit], g0[hit]] = np.log(0.6)
        c = tile_confusions(flat, g0, {s: lp for s in STUDENTS}, nc, bg, edges_of(np.full(nc, 0.3)),
                            np.ones(nc, np.float32), edges_of(np.full(nc, 0.3)))
        for j, arm in enumerate(arms):
            K[t, j] = c[arm]
    meta = dict(real=[1, 2, 3, 4], arms=arms, nc=nc, classes=['bg', 'a', 'b', 'c', 'd'],
                gates=dict(A=[1, 1], C=[1, 1]), pl=dict(n_T=10, n_I=5, coverage=.9, accuracy=.8),
                students={s: dict(seconds=60, peak_gb=1.0) for s in STUDENTS}, s_per_tile_students=0.1)
    r = analyse('synthetic', meta, K, ['t%d' % t for t in range(T)])
    chk('analyse: a helpful student gives a positive fused gain with its interval', r['Z'][0] > 0 and r['Z'][1] <= r['Z'][0] <= r['Z'][2])
    chk('analyse: C equals A when its parameters are the published ones', abs(r['Z_vs_C'][0] - r['Z'][0]) < 1e-9)
    rows, lines = render({'potsdam': r}, {'potsdam': meta})
    chk('render: seven predictions and one row per table', len(rows) == 7 and sum(l.startswith('| potsdam |') for l in lines) == 2)

    def fab(z, zf, i, zs, zc, best, seeds):
        return dict(Z=[z, z - .4, z + .4], Z_full=[zf, zf - .4, zf + .4], I=[i, i - .3, i + .3],
                    Z_minus_S=[zs, zs - .3, zs + .3], Z_vs_C=[zc, zc - .3, zc + .3], best_gain=best, best_alpha=2.0,
                    seeds=seeds)
    good = {d: fab(2.0, 1.5, 1.0, 1.0, 0.2, 2.2, [1.9, 2.1]) for d in DATASETS}
    bad = {d: fab(0.3, -1.5, 0.1, -1.0, -3.0, 2.0, [-0.2, 0.8]) for d in DATASETS}
    chk('evaluator: planted pass', all(x[4] for x in predictions(good)))
    chk('evaluator: planted fail', not any(x[4] for x in predictions(bad)))
    chk('three branch sentences', len({branch(predictions(good)), branch(predictions(bad)),
                                        branch(predictions({d: fab(2.0, -1.5, 1, 1, 0, 2, [1, 2]) for d in DATASETS}))}) == 3)
    print('ZERO-LABEL-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    for name in ('prep', 'train', 'score', 'card'):
        p = sub.add_parser(name)
        p.add_argument('--out', default='~/fable_outputs/zero')
        p.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
        p.add_argument('--alt-root', default='~/outputs/resolve_hist')
        if name != 'card':
            p.add_argument('--dataset', required=True, choices=DATASETS)
            p.add_argument('--arch', default=STUDENT['arch'])
    sub.choices['prep'].add_argument('--workers', type=int, default=8)
    sub.choices['train'].add_argument('--limit-iters', type=int, default=0)
    sub.choices['score'].add_argument('--limit', type=int, default=0)
    c = sub.choices['card']
    c.add_argument('--md', default=str(REPO / 'results' / 'zero_label' / 'SCORECARD.md'))
    c.add_argument('--json', default=str(REPO / 'results' / 'zero_label' / 'zero_label.json'))
    a = ap.parse_args()
    {'selftest': selftest, 'prep': cmd_prep, 'train': cmd_train, 'score': cmd_score, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
