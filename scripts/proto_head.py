"""A prototype head: fuse SAM 3's own image features into its class scores, then both levers.

Pre-registration: prereg/predict_prototype_head.md.

    # 1. GPU, segov3, any directory: save SAM 3 `vision_features` for the 300 held-out tiles (~3 min)
    python ~/FreeTraining-OVSS/scripts/proto_head.py run \
        --config configs/cfg_potsdam.py \
        --export ~/FreeTraining-OVSS/results/explainer/potsdam \
        --feat ~/outputs/feat_potsdam --sep ~/outputs/sep_potsdam --out ~/outputs/proto_potsdam

    # 2. CPU, segov3 (~15-30 min)
    python ~/FreeTraining-OVSS/scripts/proto_head.py analyse \
        --feat ~/outputs/feat_potsdam --sep ~/outputs/sep_potsdam --out ~/outputs/proto_potsdam \
        --md results/proto/potsdam_head.md --json results/proto/potsdam_head.json

Fused score, per class c:   s'_c = s_c * exp(alpha * (cos(f, p_c) - 1)),   alpha = 0 is the pipeline.
  s_c    SAM 3's score (the T arm of the self-exemplar screen, stride 2)
  f      SAM 3 vision_features (72x72x256), bilinear at the pixel
  p_c    mean L2-normalised feature of class c over the 200 CALIBRATION tiles
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ALPHAS = [0, 1, 2, 4, 8, 16, 32, 64, 128]


def fused(S, Cos, alpha):
    """alpha = 0 returns S unchanged, bit for bit."""
    if alpha == 0:
        return S
    return (S * np.exp(alpha * (Cos - 1.0))).astype(np.float32)


def hist_split(S, Cos, G, w, alpha, nc, nbins, chunk=2_000_000):
    """v2. (gt, pred, bin) histogram where the ARGMAX reads the fused score
    log s + alpha*cos + log w, and the BIN (what the threshold reads) is the RAW s.

    alpha = 0, w = 1 gives exactly argmax_reorder.hist_at(S, G, 1): log is
    monotone, and float16 scores have no values in (0, 1e-12) for the clamp to merge.
    Log space, so a large alpha cannot overflow.
    """
    H = np.zeros(nc * nc * nbins, np.int64)
    lw = np.log(np.asarray(w, np.float64))
    for s in range(0, len(S), chunk):
        e = min(s + chunk, len(S))
        blk = S[s:e]
        L = np.log(np.maximum(blk, 1e-12)) + lw
        if alpha:
            L = L + alpha * Cos[s:e]
        pred = np.argmax(L, axis=1)
        conf = blk[np.arange(e - s), pred]
        b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
        H += np.bincount((G[s:e] - 1) * nc * nbins + pred * nbins + b, minlength=nc * nc * nbins)
    return H.reshape(nc, nc, nbins)


def fit_scale_split(S, Cos, G, alpha, bg, nc, rounds=3):
    """argmax_reorder.fit_scale, with the argmax/threshold split of hist_split:
    same grid, coordinate ascent, tau refit inside every trial, geometric mean -> 1."""
    from vocab_calibrate import fast_fit_tau, W_GRID, full_and_real
    from tau_oracle import confusion_at, NBINS

    def score(w):
        H = hist_split(S, Cos, G, w, alpha, nc, NBINS)
        t = fast_fit_tau(H, bg, NBINS, rounds=3)
        return full_and_real(confusion_at(H, t, bg, NBINS), bg)[1]

    w = np.ones(nc)
    best = score(w)
    for _ in range(rounds):
        moved = False
        for c in range(nc):
            for cand in W_GRID:
                if cand == w[c]:
                    continue
                trial = w.copy()
                trial[c] = cand
                sc = score(trial)
                if sc > best + 1e-9:
                    best, w, moved = sc, trial, True
        w = w / float(np.exp(np.mean(np.log(w))))
        best = score(w)
        if not moved:
            break
    return w


def build_T(model, meta, sep_T, stride, sep, torch, Image, inference_model,
            tiles=None, dirs=None):
    """The text-only (T) cache for the scored tiles, in exactly the format
    self_exemplar_screen writes (on Potsdam, T came from that run). Gate G0:
    the forward pass reproduces model.predict on the first 5 tiles."""
    import torch.nn.functional as F
    sep_T.mkdir(parents=True, exist_ok=True)
    classes = meta['classes']
    nc = len(classes)
    (sep_T / '_meta.json').write_text(json.dumps(dict(bg_idx=int(meta['bg']), classes=classes,
                                                      arm='T', stride=stride)))
    tiles = meta['held'] if tiles is None else tiles
    if dirs is None:
        dirs = (Path(meta['img_dir']), Path(meta['ann_dir']), meta['ext'], meta['aext'], meta['rzl'])
    img_dir, ann_dir, ext, aext, rzl = dirs
    qidx = model.query_idx.cpu().numpy()
    g0 = []
    t0 = time.time()
    for i, stem in enumerate(tiles, 1):
        if (sep_T / f'{stem}.npz').exists():
            continue
        gt = np.array(Image.open(ann_dir / f'{stem}{aext}')).astype(np.int32)
        if not rzl:
            gt = np.where(gt == 255, 0, gt + 1)
        img_p = img_dir / f'{stem}{ext}'
        image = Image.open(img_p).convert('RGB')
        W_, H_ = image.size
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = model.processor.set_image(image)
        S = sep.collapse(sep.infer(model, state, H_, W_, {}, torch, F), qidx, nc)
        if len(g0) < 5:
            ref = inference_model(model, str(img_p)).seg_logits.data.float().cpu().numpy()
            g0.append(float(np.abs(ref - S).max()))
        L = S[:, ::stride, ::stride].astype(np.float16)
        top = np.argsort(-L.astype(np.float32), 0)[:2]
        np.savez_compressed(sep_T / f'{stem}.npz', logits=L,
                            gt=gt[::stride, ::stride].astype(np.uint8),
                            conf=np.take_along_axis(L, top[:1], 0)[0],
                            pred=top[0].astype(np.uint8), classes=np.array(classes))
        if i % 50 == 0 or i == len(tiles):
            print(f'  T cache {i}/{len(tiles)}  {(time.time() - t0) / i:.2f} s/tile',
                  flush=True)
    if g0:
        ok = max(g0) <= 1e-3
        print(f'G0 T cache reproduces model.predict, max |Δ| {max(g0):.2e} '
              f'{"✅" if ok else "⛔ STOP -- the cache is not the pipeline"}')
        if not ok:
            for f in sep_T.glob('*.npz'):      # never leave a cache G0 rejected
                f.unlink()
            raise SystemExit(1)


# --------------------------------------------------------------------------- #
def run(args):
    import self_exemplar_screen as sep
    sep.preflight(args)
    import os
    sys.path.insert(0, os.getcwd())
    import segearthov3_segmentor  # noqa: F401
    import custom_datasets        # noqa: F401
    import custom_transforms      # noqa: F401
    import torch
    from PIL import Image
    from mmseg.apis import init_model, inference_model

    feat = Path(args.feat).expanduser()
    meta = json.loads((feat / 'meta.json').read_text())
    sep_T = Path(args.sep).expanduser() / 'T'
    out = Path(args.out).expanduser()
    (out / 'vis').mkdir(parents=True, exist_ok=True)
    # the scored split's dirs come from the CONFIG (the source of truth; older
    # feature-screen meta files do not record the annotation dir)
    from mmengine.config import Config
    ds = Config.fromfile(args.config).test_dataloader['dataset']
    root = Path(ds['data_root'])
    v_img, v_ann = root / ds['data_prefix']['img_path'], root / ds['data_prefix']['seg_map_path']
    rzl = ds.get('reduce_zero_label', True)
    exts = ('.png', '.tif', '.jpg')
    ext = next(e for e in exts if any(v_img.glob(f'*{e}')))
    aext = next((e for e in exts if any(v_ann.glob(f'*{e}'))), ext)
    if args.tiles == 'held':
        tiles, img_dir, ann_dir = meta['held'], v_img, v_ann
    else:
        # the CALIBRATION tiles (prototype tiles), so alpha/tau/w can be fitted there
        tiles = meta['cal']
        img_dir = Path(meta.get('cal_img_dir', meta['img_dir']))
        if args.cal_ann_dir:
            ann_dir = Path(args.cal_ann_dir).expanduser()
        elif img_dir.resolve() == v_img.resolve():
            ann_dir = v_ann
        else:
            raise SystemExit('⛔ calibration images are in a different split: pass --cal-ann-dir '
                             '(Vaihingen: data/Vaihingen/ann_dir/train)')
        if not all((ann_dir / f'{s}{aext}').is_file() for s in tiles[:5]):
            raise SystemExit(f'⛔ no annotations for the calibration tiles in {ann_dir}')
    model = init_model(args.config, device='cuda')
    if args.build_T:
        build_T(model, meta, sep_T, args.stride, sep, torch, Image, inference_model,
                tiles=tiles, dirs=(img_dir, ann_dir, ext, aext, rzl))
    sep_stems = sorted(f.stem for f in sep_T.glob('*.npz'))
    if sep_stems != sorted(tiles):
        raise SystemExit('⛔ the text-only (T) cache and the feature screen hold different tiles '
                         f'({len(sep_stems)} vs {len(tiles)}). On a new dataset or split pass '
                         f'--build-T.')
    t0 = time.time()
    for i, stem in enumerate(sep_stems, 1):
        if (out / 'vis' / f'{stem}.npz').exists():
            continue
        image = Image.open(img_dir / f'{stem}{ext}').convert('RGB')
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = model.processor.set_image(image)
        v = state['backbone_out']['vision_features'][0].float().cpu().numpy().astype(np.float16)
        np.savez_compressed(out / 'vis' / f'{stem}.npz', vis=v, size=np.array(image.size))
        if i % 50 == 0 or i == len(sep_stems):
            print(f'  {i}/{len(sep_stems)}  {(time.time() - t0) / i:.2f} s/tile', flush=True)
    (out / 'vis' / '_done').write_text('ok\n')
    print(f'vision_features saved for every {args.tiles} tile')


# --------------------------------------------------------------------------- #
def cos_maps(out, feat, sep_dir, stems, P, stride):
    """Per tile: cosine of every LABELLED stride-grid pixel to each prototype, in the
    order `gt > 0` enumerates them (the order the score caches use). Cached to disk."""
    import torch
    import feature_screen as fs
    cdir = out / 'cos'
    cdir.mkdir(exist_ok=True)
    for i, stem in enumerate(stems, 1):
        p = cdir / f'{stem}.npy'
        if p.exists():
            continue
        z = np.load(sep_dir / 'T' / f'{stem}.npz')
        gt = z['gt'].astype(np.int32)
        ys, xs = np.nonzero(gt > 0)
        yx = np.stack([ys * stride, xs * stride], 1)
        v = np.load(out / 'vis' / f'{stem}.npz')
        W_, H_ = (int(x) for x in v['size'])
        f = fs.sample_map(v['vis'].astype(np.float32), yx, H_, W_, torch)
        np.save(p, fs.cosines(f, P).astype(np.float16))
        if i % 100 == 0 or i == len(stems):
            print(f'  cosines {i}/{len(stems)}', flush=True)


def make_folds(stems, seed, nfolds, group_re, log=print):
    """Random folds (Potsdam), or group-disjoint folds by a regex on the stem
    (Vaihingen: whole areas), dealt as tau_cv.py --group-re does."""
    T = len(stems)
    if not group_re:
        return np.array_split(np.random.default_rng(seed).permutation(T), nfolds)
    import re
    pat = re.compile(group_re)
    keys = []
    for st in stems:
        mm = pat.search(st)
        if not mm:
            raise SystemExit(f'--group-re {group_re!r} matched nothing on {st!r}')
        keys.append(mm.group(1) if mm.groups() else mm.group(0))
    uniq = sorted(set(keys))
    if len(uniq) < nfolds:
        raise SystemExit(f'{len(uniq)} groups is fewer than {nfolds} folds')
    gid = np.array([uniq.index(k) for k in keys])
    gperm = np.random.default_rng(seed).permutation(len(uniq))
    gof = np.empty(len(uniq), dtype=int)
    for k, part in enumerate(np.array_split(gperm, nfolds)):
        gof[part] = k
    folds = [np.where(gof[gid] == k)[0] for k in range(nfolds)]
    log(f'grouping: {len(uniq)} groups from {T} tiles, fold sizes '
        f'{[len(f) for f in folds]}, folds are group-disjoint')
    return folds


def analyse(args):
    from vocab_calibrate import fast_fit_tau, W_GRID, full_and_real
    from argmax_reorder import hist_at, fit_scale
    from tau_oracle import confusion_at, per_class_iou, NBINS
    import feature_screen as fs

    feat, sep_dir, out = (Path(p).expanduser() for p in (args.feat, args.sep, args.out))
    if not (out / 'vis' / '_done').is_file():
        raise SystemExit('⛔ run the `run` step first (no vis/_done)')
    fmeta = json.loads((feat / 'meta.json').read_text())
    smeta = json.loads((sep_dir / 'T' / '_meta.json').read_text())
    classes, bg, stride = fmeta['classes'], int(fmeta['bg']), int(smeta.get('stride', 2))
    nc = len(classes)
    a, b = (classes.index(s) for s in args.pair.split(','))
    real = [c for c in range(nc) if c != bg]
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    # prototypes: calibration pixels of the feature screen, SAM 3 vision_features
    gcal = np.concatenate([np.load(feat / 'pixels' / f'{s}.npz')['gt'] for s in fmeta['cal']])
    Fcal = np.concatenate([np.load(feat / 'sam3' / f'{s}.npz')['vis'].astype(np.float32)
                           for s in fmeta['cal']])
    P = fs.prototypes(Fcal, gcal, nc)
    files = sorted((sep_dir / 'T').glob('*.npz'))
    stems = [f.stem for f in files]
    T = len(stems)
    cos_maps(out, feat, sep_dir, stems, P, stride)

    # the SAME folds and paired subsample as self_exemplar_screen.analyse
    folds = make_folds(stems, args.seed, args.folds, args.group_re, log)
    prng = np.random.default_rng(args.seed + 1000)
    X, Cz, G = [], [], []
    for i in range(T):
        z = np.load(files[i])
        gt = z['gt'].astype(np.int32)
        m = gt > 0
        nv = int(m.sum())
        cos = np.load(out / 'cos' / f'{stems[i]}.npy').astype(np.float32)
        sel = prng.choice(nv, min(args.subsample, nv), replace=nv < args.subsample) if nv else []
        G.append(gt[m][sel] if nv else np.zeros(0, np.int32))
        X.append(z['logits'][:, m].T[sel].astype(np.float32) if nv else np.zeros((0, nc), np.float32))
        Cz.append(cos[sel] if nv else np.zeros((0, nc), np.float32))
    cat = lambda L, idx: np.concatenate([L[j] for j in idx])
    ones = np.ones(nc)
    obj = lambda H, t: full_and_real(confusion_at(H, t, bg, NBINS), bg)[1]

    # H1: alpha = 0 is the pipeline, bit for bit (both versions)
    assert all(fused(x, c, 0) is x for x, c in zip(X[:3], Cz[:3]))
    for x, c, g in list(zip(X, Cz, G))[:5]:
        if len(g):
            assert np.array_equal(hist_split(x, c, g, ones, 0, nc, NBINS),
                                  hist_at(x, g, ones, nc, NBINS)), 'H1 failed for v2'
    log(f'prototype head, version {args.version}\n')

    if args.diagnose:
        # Read-only check of the H2 failure, with the alphas the run ACTUALLY chose.
        # Two suspected artefacts of the fused-score SCALE (not of the features):
        #  (1) s*exp(alpha*(cos-1)) squashes scores toward 0, so the 200-bin threshold
        #      grid (0.005 wide) loses its resolution;
        #  (2) the pair statistic log(s+1e-4) saturates once fused scores fall below 1e-4.
        j = json.loads(Path(args.json).read_text())
        log('## Diagnose -- is the H2 failure a scale artefact?\n')
        log('| fold | alpha | winning score < 0.005 (bin 0): text | fused '
            '| pair AUC text | fused, log(s+1e-4) | fused, exact log space |')
        log('|---|---|---|---|---|---|---|')
        for k in range(args.folds):
            al = j['alphas'][k]
            Xte, Cte, Gte = cat(X, folds[k]), cat(Cz, folds[k]), cat(G, folds[k])
            Fte = fused(Xte, Cte, al)
            pm = np.isin(Gte, [a + 1, b + 1])
            y = Gte[pm] == a + 1
            lt = np.log(Xte[pm][:, a].astype(np.float64) + 1e-12) - \
                np.log(Xte[pm][:, b].astype(np.float64) + 1e-12)
            lf_eps = np.log(Fte[pm][:, a] + 1e-4) - np.log(Fte[pm][:, b] + 1e-4)
            lf_exact = lt + al * (Cte[pm][:, a] - Cte[pm][:, b])
            log(f'| {k + 1} | {al} | {100 * (Xte.max(1) < 0.005).mean():.1f}% | '
                f'{100 * (Fte.max(1) < 0.005).mean():.1f}% | {fs.auc(lt, y):.3f} | '
                f'{fs.auc(lf_eps, y):.3f} | {fs.auc(lf_exact, y):.3f} |')
        q = np.quantile(cat(Cz, range(T)), [0.1, 0.5, 0.9])
        log(f'\ncosine to prototypes, all classes: p10 {q[0]:.3f}  median {q[1]:.3f}  p90 {q[2]:.3f}')
        if args.md:
            Path(args.md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md).write_text('\n'.join(lines) + '\n')
        return

    R = {k: [] for k in ('A', 'B', 'C', 'Bp', 'Cp')}
    RR = {k: [] for k in R}
    pooled = {k: np.zeros((nc, max(nc, bg + 1)), np.int64) for k in R}
    alphas, auc_rows = [], []
    for k in range(args.folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
        Xtr, Ctr, Gtr = cat(X, tr), cat(Cz, tr), cat(G, tr)
        # arm T
        tB = fast_fit_tau(hist_at(Xtr, Gtr, ones, nc, NBINS), bg, NBINS, rounds=3)
        wC, _ = fit_scale(Xtr, Gtr, bg, nc, NBINS, W_GRID, 'real', 3, 3, verbose=False)
        tC = fast_fit_tau(hist_at(Xtr, Gtr, wC, nc, NBINS), bg, NBINS, rounds=3)
        # arm P: alpha and tau on calibration folds, then lever 2
        #   v1: the fused score replaces s everywhere (threshold included) -- badly posed
        #   v2: the prototype acts at the argmax only; the threshold reads the RAW score
        if args.version == 1:
            HP = lambda S_, C_, G_, w_, al_: hist_at(fused(S_, C_, al_), G_, w_, nc, NBINS)
        else:
            HP = lambda S_, C_, G_, w_, al_: hist_split(S_, C_, G_, w_, al_, nc, NBINS)
        best = None
        for al in ALPHAS:
            H = HP(Xtr, Ctr, Gtr, ones, al)
            t = fast_fit_tau(H, bg, NBINS, rounds=3)
            sc = obj(H, t)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, al, t)
        _, al, tBp = best
        alphas.append(al)
        if args.version == 1:
            wCp, _ = fit_scale(fused(Xtr, Ctr, al), Gtr, bg, nc, NBINS, W_GRID, 'real', 3, 3,
                               verbose=False)
        else:
            wCp = fit_scale_split(Xtr, Ctr, Gtr, al, bg, nc)
        tCp = fast_fit_tau(HP(Xtr, Ctr, Gtr, wCp, al), bg, NBINS, rounds=3)
        # exact evaluation over every cached pixel of the held-out fold
        Hs = {kk: np.zeros((nc, nc, NBINS), np.int64) for kk in ('t1', 'tw', 'p1', 'pw')}
        for j in te:
            z = np.load(files[j])
            gt = z['gt'].astype(np.int32)
            m = gt > 0
            if not m.any():
                continue
            L = z['logits'][:, m].T.astype(np.float32)
            Cj = np.load(out / 'cos' / f'{stems[j]}.npy').astype(np.float32)
            Hs['t1'] += hist_at(L, gt[m], ones, nc, NBINS)
            Hs['tw'] += hist_at(L, gt[m], wC, nc, NBINS)
            Hs['p1'] += HP(L, Cj, gt[m], ones, al)
            Hs['pw'] += HP(L, Cj, gt[m], wCp, al)
        for key, (H, t) in {'A': (Hs['t1'], np.full(nc, args.tau)), 'B': (Hs['t1'], tB),
                            'C': (Hs['tw'], tC), 'Bp': (Hs['p1'], tBp),
                            'Cp': (Hs['pw'], tCp)}.items():
            Cm = confusion_at(H, t, bg, NBINS)
            pooled[key] += Cm
            f_, r_, _ = full_and_real(Cm, bg)
            R[key].append(f_)
            RR[key].append(r_)
        # H2: pair AUC on the held-out subsample, text vs fused at this fold's alpha
        Xte, Cte, Gte = cat(X, te), cat(Cz, te), cat(G, te)
        pm = np.isin(Gte, [a + 1, b + 1])
        y = Gte[pm] == a + 1
        if args.version == 1:
            d = lambda S_: np.log(S_[pm][:, a] + 1e-4) - np.log(S_[pm][:, b] + 1e-4)
            auc_rows.append((fs.auc(d(Xte), y), fs.auc(d(fused(Xte, Cte, al)), y)))
        else:                                    # exact log space (H2')
            lt = np.log(np.maximum(Xte[pm][:, a], 1e-12).astype(np.float64)) - \
                np.log(np.maximum(Xte[pm][:, b], 1e-12).astype(np.float64))
            auc_rows.append((fs.auc(lt, y),
                             fs.auc(lt + al * (Cte[pm][:, a] - Cte[pm][:, b]), y)))
        log(f'fold {k + 1}: alpha {al:>3}   T  A {R["A"][-1]:.2f} B {R["B"][-1]:.2f} '
            f'C {R["C"][-1]:.2f}   P  B\' {R["Bp"][-1]:.2f} C\' {R["Cp"][-1]:.2f}   '
            f'pair AUC {auc_rows[-1][0]:.3f} -> {auc_rows[-1][1]:.3f}')

    def stat(x):
        x = np.asarray(x)
        sd = x.std(ddof=1)
        return x.mean(), sd, int((x > 0).sum()), bool(x.mean() - 2 * sd > 0 and (x > 0).all())

    log(f'\n## Gates\n')
    log(f'- H0 T row: A {np.mean(R["A"]):.2f} B {np.mean(R["B"]):.2f} C {np.mean(R["C"]):.2f} '
        f'(Potsdam self-exemplar screen: 58.97 / 58.96 / 63.99; other datasets: no reference)')
    log('- H1 alpha = 0 is the pipeline bit for bit: ✅ (asserted)')
    at, af = np.mean([r[0] for r in auc_rows]), np.mean([r[1] for r in auc_rows])
    log(f'- H2 pair AUC, held-out: text {at:.3f} -> fused {af:.3f} '
        f'{"✅" if af >= at else "⛔"}')

    dB = np.array(R['Bp']) - np.array(R['B'])
    dC = np.array(R['Cp']) - np.array(R['C'])
    log('\n## Paired gains (same folds, same pixels)\n')
    log('| | mean | sd | folds + | gate | catch-all-excluded |')
    log('|---|---|---|---|---|---|')
    for name, d_, key, base in (("B' − B (head + lever 1)", dB, 'Bp', 'B'),
                                ("C' − C (head + both levers)", dC, 'Cp', 'C')):
        m_, sd, pos_, gate = stat(d_)
        dr = np.array(RR[key]) - np.array(RR[base])
        log(f'| {name} | {m_:+.2f} | {sd:.2f} | {pos_}/5 | {"✅" if gate else "⛔"} | {dr.mean():+.2f} |')

    iou = {k: per_class_iou(pooled[k]) for k in pooled}
    dcls = iou['Cp'] - iou['C']
    log('\n### per class at C (pooled)\n')
    log('| class | C | C\' | Δ |')
    log('|---|---|---|---|')
    for c in range(nc):
        log(f'| {classes[c]} | {iou["C"][c]:.2f} | {iou["Cp"][c]:.2f} | {dcls[c]:+.2f} |')

    mC, sdC, posC, gateC = stat(dC)
    q1 = gateC and mC >= 1.0
    pos_sum = sum(max(dcls[c], 0) for c in real)
    share = (max(dcls[a], 0) + max(dcls[b], 0)) / pos_sum if pos_sum > 0 else 0.0
    log('\n## Predictions (numbered as in prereg/predict_prototype_head_v2.md; Vaihingen maps Q1->V1, Q2->V4, Q4->V3)\n')
    log(f'- **Q1** C\' − C ≥ +1.0, gated: **{"HOLDS" if q1 else "FAILS"}** ({mC:+.2f} ± {sdC:.2f}, {posC}/5)')
    log(f'- **Q2** B\' − B > C\' − C: **{"HOLDS" if dB.mean() > dC.mean() else "FAILS"}** '
        f'({dB.mean():+.2f} vs {dC.mean():+.2f})')
    log(f'- **Q3** `{classes[a]}`+`{classes[b]}` carry > 50% of the real-class gain: '
        f'**{"HOLDS" if share > 0.5 else "FAILS"}** ({100 * share:.0f}%)')
    log(f'- **Q4** alpha > 0 in 5/5 folds: **{"HOLDS" if all(x > 0 for x in alphas) else "FAILS"}** '
        f'(alphas {alphas})')
    log(f'\n**{"CLOSURE FIRES (Q1 fails)" if not q1 else "Q1 HOLDS -- the gain beyond both levers clears the pre-registered bar on this dataset; read the prereg for this dataset for what follows"}**')

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(lines) + '\n')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(R=R, RR=RR, alphas=alphas, auc=auc_rows,
                                                   dC=dC.tolist(), dB=dB.tolist()), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('run')
    r.add_argument('--segearth', default='~/SegEarth-OV-3')
    r.add_argument('--config', required=True)
    r.add_argument('--export', required=True)
    r.add_argument('--feat', required=True)
    r.add_argument('--sep', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--build-T', action='store_true',
                   help='build the text-only cache in --sep/T first (a new dataset)')
    r.add_argument('--stride', type=int, default=2)
    r.add_argument('--tiles', choices=['held', 'cal'], default='held',
                   help='held: the scored tiles (default); cal: the calibration/prototype tiles, '
                        'for an end-to-end deployment fit (use separate --sep/--out dirs)')
    r.add_argument('--cal-ann-dir', default=None,
                   help='annotations of the calibration split when it is not the config split')
    a = sub.add_parser('analyse')
    a.add_argument('--feat', required=True)
    a.add_argument('--sep', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--pair', default='tree,grass')
    a.add_argument('--tau', type=float, default=0.1)
    a.add_argument('--folds', type=int, default=5)
    a.add_argument('--group-re', default=None,
                   help='group-disjoint folds by this regex on the stem (Vaihingen: "^(area[0-9]+)_")')
    a.add_argument('--subsample', type=int, default=20000)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--md', default=None)
    a.add_argument('--json', default=None)
    a.add_argument('--version', type=int, choices=[1, 2], default=2,
                   help='1 = the badly-posed v1 (kept for reproduction); 2 = prereg v2')
    a.add_argument('--diagnose', action='store_true',
                   help='read-only: re-check H2 using the alphas in --json (no fitting)')
    args = ap.parse_args()
    run(args) if args.mode == 'run' else analyse(args)


if __name__ == '__main__':
    main()
