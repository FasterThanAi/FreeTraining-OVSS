"""Can SAM 3 prompt itself with its own confident regions? The screen.

Pre-registration: prereg/predict_self_exemplar.md -- every rule below is fixed there.

    # GPU, from any directory -- the run chdirs to --segearth (default ~/SegEarth-OV-3)
    python ~/FreeTraining-OVSS/scripts/self_exemplar_screen.py run \
        --config configs/cfg_potsdam.py \
        --export ~/FreeTraining-OVSS/results/explainer/potsdam \
        --out ~/outputs/sep_potsdam

    # CPU, from ~/FreeTraining-OVSS
    python scripts/self_exemplar_screen.py analyse --out ~/outputs/sep_potsdam \
        --pair tree,grass --md results/sep/potsdam_screen.md --json results/sep/potsdam_screen.json

Arms (one image encoding per tile, shared):
  T   text only -- the published pipeline, reimplemented; gate G0 checks it
  E1  text + up to 3 POSITIVE box exemplars per class, taken from pass T of the SAME image
  E2  E1 + the positive boxes of the class's most-confused partner as NEGATIVE exemplars

Seed rule (label-free at inference; thresholds from the 200 calibration tiles only):
  pass T -> deployed decision (argmax of w*s, keep if raw s >= tau_C) -> for class c the
  pixels predicted c with raw score >= s90_c, where s90_c is the lowest score at which the
  calibration pixels predicted c are >= 90% precise (cumulative from the top) -> 8-connected
  components >= 0.1% of the tile -> the 3 largest -> a box each: the component's bbox if it
  covers <= 5% of the image, else a square of 5% of the image area centred on the component's
  most interior pixel.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

NB = 200
SEED_PREC, MIN_AREA, K_BOX, MAX_BOX = 0.90, 0.001, 3, 0.05
ARMS = ['T', 'E1', 'E2']


# --------------------------------------------------------------------------- #
# pure functions (tested in test_self_exemplar.py)
# --------------------------------------------------------------------------- #
def seed_thresholds(H, bg, prec=SEED_PREC, nb=NB):
    """s90_c from a calibration histogram H[gt, pred, bin] (pred under the fitted w).
    None where the class never reaches `prec`."""
    nc = H.shape[0]
    out = []
    for c in range(nc):
        tp = H[c, c, ::-1].cumsum()[::-1].astype(float)
        pr = H[:, c, :].sum(0)[::-1].cumsum()[::-1].astype(float)
        ok = np.where((pr > 0) & (tp >= prec * pr))[0]
        out.append(float(ok[0]) / nb if len(ok) else None)
    return out


def partners(H, bg):
    """Each real class's most-confused real partner, from calibration counts."""
    C = H.sum(2).astype(float)
    S = C + C.T
    nc = C.shape[0]
    real = [c for c in range(nc) if c != bg]
    return {c: max((p for p in real if p != c), key=lambda p: S[c, p]) for c in real}


def decide(S, w, tau):
    """The deployed decision on a class-score stack S (nc, H, W): returns pred, keep."""
    pred = np.argmax(S * np.asarray(w)[:, None, None], 0)
    conf = np.take_along_axis(S, pred[None], 0)[0]
    return pred, conf >= np.asarray(tau)[pred]


def boxes_for(seed):
    """Seed mask -> up to K_BOX boxes, [cx, cy, w, h] normalised to [0, 1]."""
    import cv2
    Hh, Ww = seed.shape
    area = Hh * Ww
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_AREA * area]
    comps = sorted(comps, key=lambda i: -st[i, cv2.CC_STAT_AREA])[:K_BOX]
    out = []
    for i in comps:
        x, y, bw, bh = (int(st[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        if bw * bh <= MAX_BOX * area:
            out.append([(x + bw / 2) / Ww, (y + bh / 2) / Hh, bw / Ww, bh / Hh])
            continue
        m = (lab == i).astype(np.uint8)
        dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        side = int(round(np.sqrt(MAX_BOX * area)))
        sw, sh = min(side, Ww), min(side, Hh)
        x0 = int(np.clip(cx - sw // 2, 0, Ww - sw))
        y0 = int(np.clip(cy - sh // 2, 0, Hh - sh))
        out.append([(x0 + sw / 2) / Ww, (y0 + sh / 2) / Hh, sw / Ww, sh / Hh])
    return out


def exemplar_plan(S_T, w, tau, s90, partner, bg):
    """Class -> (positive boxes, negative boxes) for E1 / E2."""
    pred, keep = decide(S_T, w, tau)
    pos = {}
    for c in range(S_T.shape[0]):
        if s90[c] is None:
            pos[c] = []
            continue
        pos[c] = boxes_for((pred == c) & keep & (S_T[c] >= s90[c]))
    neg = {c: (pos.get(partner[c], []) if c in partner else []) for c in pos}
    return pos, neg


def collapse(L, query_idx, nc):
    """(n_queries, H, W) -> (n_classes, H, W): max over each class's queries."""
    qi = np.asarray(query_idx)
    return np.stack([L[qi == c].max(0) for c in range(nc)])


# --------------------------------------------------------------------------- #
# the forward pass with prompts -- mirrors segearthov3_segmentor._inference_single_view
# --------------------------------------------------------------------------- #
def infer(model, state, h, w, qboxes, torch, F):
    """qboxes: {query index: [(box, label_bool), ...]}. Returns (n_queries, h, w) float32."""
    P = model.processor
    seg = torch.zeros((model.num_queries, h, w), device=model.device)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        for qi, word in enumerate(model.query_words):
            P.reset_all_prompts(state)
            state = P.set_text_prompt(state=state, prompt=word)
            for box, lab in qboxes.get(qi, []):
                state = P.add_geometric_prompt(box=list(map(float, box)), label=bool(lab),
                                               state=state)
            if model.use_transformer_decoder and state['masks_logits'].shape[0] > 0:
                for k in range(state['masks_logits'].shape[0]):
                    il = state['masks_logits'][k].squeeze()
                    sc = state['object_score'][k]
                    if il.shape != (h, w):
                        il = F.interpolate(il.view(1, 1, *il.shape), size=(h, w),
                                           mode='bilinear', align_corners=False).squeeze()
                    seg[qi] = torch.max(seg[qi], il * sc)
            if model.use_sem_seg:
                sl = state['semantic_mask_logits']
                if sl.shape != (h, w):
                    sl = F.interpolate(sl, size=(h, w), mode='bilinear',
                                       align_corners=False).squeeze()
                seg[qi] = torch.max(seg[qi], sl)
            if model.use_presence_score:
                seg[qi] = seg[qi] * state['presence_score']
    return seg.float().cpu().numpy()


# --------------------------------------------------------------------------- #
def preflight(args):
    """Fail in the first second, with the fix, instead of deep inside mmseg.

    The SegEarth-OV-3 code opens its checkpoint as the RELATIVE path
    weights/sam3/sam3.pt, and its configs name data/... relatively too, so the
    process must run with ~/SegEarth-OV-3 as its working directory. We chdir
    there ourselves rather than depend on the shell."""
    seg = Path(args.segearth).expanduser().resolve()
    if not (seg / 'segearthov3_segmentor.py').is_file():
        raise SystemExit(f'⛔ --segearth {seg} is not the SegEarth-OV-3 clone '
                         f'(no segearthov3_segmentor.py there)')
    os.chdir(seg)
    problems = []
    ck = seg / 'weights' / 'sam3' / 'sam3.pt'
    if not ck.exists():
        problems.append(f'checkpoint missing or a broken symlink: {ck}\n'
                        f'      ls -la {ck}   (it should point into ~/.cache/huggingface)')
    if not (seg / args.config).is_file():
        problems.append(f'config not found: {seg / args.config}   (ls {seg}/configs | grep -i potsdam)')
    ex = Path(args.export).expanduser()
    for suf in ('.json', '.npz'):
        if not ex.with_suffix(suf).is_file():
            problems.append(f'export missing: {ex.with_suffix(suf)}   (git pull in ~/FreeTraining-OVSS)')
    if problems:
        raise SystemExit('⛔ preflight failed -- nothing was run:\n  - ' + '\n  - '.join(problems))
    print(f'preflight ok: cwd {seg}, checkpoint {ck.resolve()}')


def run(args):
    preflight(args)
    sys.path.insert(0, os.getcwd())
    try:
        import segearthov3_segmentor  # noqa: F401
        import custom_datasets        # noqa: F401
        import custom_transforms      # noqa: F401
    except ImportError as e:
        raise SystemExit(f'run from inside ~/SegEarth-OV-3 ({e})')
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from mmengine.config import Config
    from mmseg.apis import init_model, inference_model

    ex = Path(args.export).expanduser()
    meta = json.loads(ex.with_suffix('.json').read_text())
    d = np.load(ex.with_suffix('.npz'))
    classes, bg = meta['classes'], int(meta['bg'])
    nc = len(classes)
    w, tau = np.asarray(d['w'], float), np.asarray(d['tau_C'], float)
    s90 = seed_thresholds(d['H_cal_w'], bg)
    part = partners(d['H_cal_w'], bg)
    print('seed thresholds s90: ' + ', '.join(
        f'{classes[c]} {"—" if s is None else f"{s:.3f}"}' for c, s in enumerate(s90)))
    print('partners: ' + ', '.join(f'{classes[c]}→{classes[p]}' for c, p in part.items()))

    cfg = Config.fromfile(args.config)
    ds = cfg.test_dataloader['dataset']
    root = Path(ds['data_root'])
    img_dir = Path(args.img_dir) if args.img_dir else root / ds['data_prefix']['img_path']
    ann_dir = Path(args.ann_dir) if args.ann_dir else root / ds['data_prefix']['seg_map_path']
    rzl = ds.get('reduce_zero_label', True)
    exts = ('.png', '.tif', '.jpg')
    ext = next(e for e in exts if any(img_dir.glob(f'*{e}')))
    aext = next((e for e in exts if any(ann_dir.glob(f'*{e}'))), ext)
    stems = sorted(p.stem for p in img_dir.glob(f'*{ext}'))
    cal = set(meta['cal_stems'])
    pool = [s for s in stems if s not in cal]
    if len(pool) != len(stems) - len(cal):
        raise SystemExit('calibration stems do not all appear in the image directory')
    pick = sorted(np.random.default_rng(args.seed).choice(pool, min(args.n, len(pool)),
                                                          replace=False))
    print(f'{len(stems)} tiles, {len(cal)} calibration, screening {len(pick)} held-out tiles')

    model = init_model(args.config, device='cuda')
    if model.num_cls != nc:
        raise SystemExit(f'model has {model.num_cls} classes, export has {nc}')
    qidx = model.query_idx.cpu().numpy()
    out = Path(args.out).expanduser()
    for a in ARMS:
        (out / a).mkdir(parents=True, exist_ok=True)
        (out / a / '_meta.json').write_text(json.dumps(dict(bg_idx=bg, classes=classes, arm=a,
                                                            stride=args.stride)))
    log_p = out / 'tiles.jsonl'
    done = {json.loads(l)['stem'] for l in log_p.read_text().splitlines()} if log_p.exists() else set()
    s = args.stride
    t0, n_new = time.time(), 0
    for i, stem in enumerate(pick, 1):
        if stem in done:
            continue
        gt = np.array(Image.open(ann_dir / f'{stem}{aext}')).astype(np.int32)
        if not rzl:
            gt = np.where(gt == 255, 0, gt + 1)
        img_p = img_dir / f'{stem}{ext}'
        image = Image.open(img_p).convert('RGB')
        W_, H_ = image.size
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = model.processor.set_image(image)
        LT = infer(model, state, H_, W_, {}, torch, F)
        ST = collapse(LT, qidx, nc)
        rec = dict(stem=stem)
        if i <= 5:                                             # G0
            ref = inference_model(model, str(img_p)).seg_logits.data.float().cpu().numpy()
            rec['g0_maxdiff'] = float(np.abs(ref - ST).max())
        pos, neg = exemplar_plan(ST, w, tau, s90, part, bg)
        rec['n_pos'] = {classes[c]: len(b) for c, b in pos.items()}
        rec['boxes'] = {classes[c]: b for c, b in pos.items() if b}
        stacks = {'T': ST}
        for arm in ('E1', 'E2'):
            qb = {}
            for q in range(len(qidx)):
                c = int(qidx[q])
                items = [(b, True) for b in pos[c]]
                if arm == 'E2':
                    items += [(b, False) for b in neg[c]]
                if items:
                    qb[q] = items
            if not qb:
                stacks[arm] = ST
                continue
            stacks[arm] = collapse(infer(model, state, H_, W_, qb, torch, F), qidx, nc)
        rec['g1_mean_abs'] = float(np.abs(stacks['E1'] - ST).mean())
        rec['had_exemplars'] = any(len(b) for b in pos.values())
        for arm, S_ in stacks.items():
            L = S_[:, ::s, ::s].astype(np.float16)
            top = np.argsort(-L.astype(np.float32), 0)[:2]
            np.savez_compressed(
                out / arm / f'{stem}.npz', logits=L, gt=gt[::s, ::s].astype(np.uint8),
                conf=np.take_along_axis(L, top[:1], 0)[0], pred=top[0].astype(np.uint8),
                classes=np.array(classes))
        with log_p.open('a') as fh:
            fh.write(json.dumps(rec) + '\n')
        n_new += 1
        if n_new % 20 == 0 or i == len(pick):
            el = time.time() - t0
            print(f'  {i}/{len(pick)}  {el / n_new:.2f} s/tile', flush=True)

    (out / '_done').write_text(f'{len(pick)} tiles\n')
    recs = [json.loads(l) for l in log_p.read_text().splitlines()]
    g0 = [r['g0_maxdiff'] for r in recs if 'g0_maxdiff' in r]
    print(f'\nG0 reimplementation vs model.predict, max |Δ| over {len(g0)} tiles: '
          f'{max(g0):.2e}  {"✅" if max(g0) <= 1e-3 else "⛔ STOP -- the passes are not the pipeline"}')


# --------------------------------------------------------------------------- #
def analyse(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vocab_calibrate import fast_fit_tau, W_GRID, full_and_real   # patches argmax_reorder
    from argmax_reorder import hist_at, fit_scale
    from tau_oracle import confusion_at, per_class_iou, NBINS

    out = Path(args.out).expanduser()
    if not (out / '_done').is_file():
        raise SystemExit(f'⛔ {out} is not a finished `run` (no _done marker). If the run is '
                         f'still going, wait for its "G0 ..." line (tail ~/logs/sep_*.log), '
                         f'then analyse.')
    meta = json.loads((out / 'T' / '_meta.json').read_text())
    classes, bg = meta['classes'], int(meta['bg_idx'])
    nc = len(classes)
    a_name, b_name = args.pair.split(',')
    pa, pb = classes.index(a_name), classes.index(b_name)
    files = {a: sorted((out / a).glob('*.npz')) for a in ARMS}
    stems = [f.stem for f in files['T']]
    for a in ARMS:
        if [f.stem for f in files[a]] != stems:
            raise SystemExit(f'arm {a} does not hold the same tiles as T')
    T = len(stems)
    recs = [json.loads(l) for l in (out / 'tiles.jsonl').read_text().splitlines()]
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    log(f'# Self-exemplar screen -- {out}\n')
    log(f'{T} held-out tiles, classes {classes}, pair {a_name}/{b_name}\n')

    # ---- gates G0-G2
    g0 = [r['g0_maxdiff'] for r in recs if 'g0_maxdiff' in r]
    ex = [r for r in recs if r.get('had_exemplars')]
    g1 = float(np.mean([r['g1_mean_abs'] for r in ex])) if ex else 0.0
    g2 = np.mean([(r['n_pos'].get(a_name, 0) + r['n_pos'].get(b_name, 0)) > 0 for r in recs])
    log('## Gates\n')
    log(f'- G0 pass T reproduces model.predict: max |Δ| {max(g0):.2e} '
        f'{"✅" if max(g0) <= 1e-3 else "⛔"}')
    log(f'- G1 exemplars change the scores: mean |E1 − T| {g1:.2e} on {len(ex)} tiles '
        f'{"✅" if g1 > 1e-4 else "⛔ -- SAM 3 ignores the exemplars; idea closed"}')
    log(f'- G2 tiles with a `{a_name}` or `{b_name}` exemplar: {100 * g2:.0f}% '
        f'{"✅" if g2 >= 0.6 else "⛔"}')
    nb = {k: int(np.mean([r['n_pos'].get(k, 0) for r in recs]) * 100) / 100 for k in classes}
    log(f'- mean exemplars per tile: ' + ', '.join(f'{k} {v:.2f}' for k, v in nb.items()) + '\n')

    # ---- folds, and a PAIRED pixel subsample (same pixels in every arm)
    order = np.random.default_rng(args.seed).permutation(T)
    folds = np.array_split(order, args.folds)
    X = {a: [] for a in ARMS}
    G = []
    prng = np.random.default_rng(args.seed + 1000)
    for i in range(T):
        zs = {a: np.load(files[a][i]) for a in ARMS}
        gt = zs['T']['gt'].astype(np.int32)
        m = gt > 0
        nv = int(m.sum())
        sel = prng.choice(nv, min(args.subsample, nv), replace=nv < args.subsample) if nv else []
        G.append(gt[m][sel] if nv else np.zeros(0, np.int32))
        for a in ARMS:
            X[a].append(zs[a]['logits'][:, m].T[sel].astype(np.float32) if nv
                        else np.zeros((0, nc), np.float32))

    def cat(lst, idx):
        return np.concatenate([lst[j] for j in idx])

    res = {a: {r: [] for r in 'ABC'} for a in ARMS}
    real_res = {a: {r: [] for r in 'ABC'} for a in ARMS}
    pooled = {a: {r: np.zeros((nc, max(nc, bg + 1)), np.int64) for r in 'ABC'} for a in ARMS}
    ones = np.ones(nc)
    for k in range(args.folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
        Gtr = cat(G, tr)
        for a in ARMS:
            Xtr = cat(X[a], tr)
            tB = fast_fit_tau(hist_at(Xtr, Gtr, ones, nc, NBINS), bg, NBINS, rounds=3)
            wC, _ = fit_scale(Xtr, Gtr, bg, nc, NBINS, W_GRID, 'real', 3, 3, verbose=False)
            tC = fast_fit_tau(hist_at(Xtr, Gtr, wC, nc, NBINS), bg, NBINS, rounds=3)
            H1 = np.zeros((nc, nc, NBINS), np.int64)
            Hw = np.zeros((nc, nc, NBINS), np.int64)
            for j in te:
                z = np.load(files[a][j])
                gt = z['gt'].astype(np.int32)
                m = gt > 0
                if not m.any():
                    continue
                L = z['logits'][:, m].T.astype(np.float32)
                H1 += hist_at(L, gt[m], ones, nc, NBINS)
                Hw += hist_at(L, gt[m], wC, nc, NBINS)
            for r, (H, t) in {'A': (H1, np.full(nc, args.tau)), 'B': (H1, tB),
                              'C': (Hw, tC)}.items():
                Cm = confusion_at(H, t, bg, NBINS)
                pooled[a][r] += Cm
                f, rl, _ = full_and_real(Cm, bg)
                res[a][r].append(f)
                real_res[a][r].append(rl)
        log(f'fold {k + 1}: ' + '   '.join(
            f'{a} A {res[a]["A"][-1]:.2f} B {res[a]["B"][-1]:.2f} C {res[a]["C"][-1]:.2f}'
            for a in ARMS))

    def stat(x):
        x = np.asarray(x)
        sd = x.std(ddof=1) if len(x) > 1 else 0.0
        return x.mean(), sd, int((x > 0).sum()), bool(x.mean() - 2 * sd > 0 and (x > 0).all())

    log('\n## Paired gains over T (same folds, same pixels)\n')
    log('| arm | rung | mean | sd | folds + | gate | catch-all-excluded |')
    log('|---|---|---|---|---|---|---|')
    summ = {}
    for a in ('E1', 'E2'):
        for r in 'ABC':
            d_ = np.array(res[a][r]) - np.array(res['T'][r])
            dr = np.array(real_res[a][r]) - np.array(real_res['T'][r])
            m_, sd, pos_, gate = stat(d_)
            summ[f'{a}-{r}'] = dict(mean=float(m_), sd=float(sd), folds=d_.tolist(), gate=gate,
                                    real=float(dr.mean()))
            log(f'| {a} − T | {r} | {m_:+.2f} | {sd:.2f} | {pos_}/{len(d_)} | '
                f'{"✅" if gate else "⛔"} | {dr.mean():+.2f} |')
    log('\n| arm | A | B | C (mean over folds) |')
    log('|---|---|---|---|')
    for a in ARMS:
        log(f'| {a} | ' + ' | '.join(f'{np.mean(res[a][r]):.2f}' for r in 'ABC') + ' |')

    # per class at C, and recall
    log('\n### per class at rung C (pooled over held-out folds)\n')
    log('| class | ' + ' | '.join(f'{a} IoU' for a in ARMS) + ' | ' +
        ' | '.join(f'{a} recall' for a in ARMS) + ' |')
    log('|---|' + '---|' * (2 * len(ARMS)))
    iou = {a: per_class_iou(pooled[a]['C']) for a in ARMS}
    rec_ = {a: 100 * np.diag(pooled[a]['C'][:, :nc]) / np.maximum(pooled[a]['C'].sum(1), 1)
            for a in ARMS}
    for c in range(nc):
        log(f'| {classes[c]} | ' + ' | '.join(f'{iou[a][c]:.2f}' for a in ARMS) + ' | '
            + ' | '.join(f'{rec_[a][c]:.1f}' for a in ARMS) + ' |')

    # pair AUC, all pixels of the two true classes (paired subsample)
    Gall = np.concatenate(G)
    msk = np.isin(Gall, [pa + 1, pb + 1])
    y = Gall[msk] == pa + 1
    aucs = {}
    for a in ARMS:
        Xa = np.concatenate(X[a])[msk]
        x = np.log(Xa[:, pa] + 1e-4) - np.log(Xa[:, pb] + 1e-4)
        rk = np.argsort(np.argsort(x)) + 1
        aucs[a] = float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
    log(f'\npair AUC {a_name}/{b_name} ({int(msk.sum())} px): '
        + ', '.join(f'{a} {aucs[a]:.3f}' for a in ARMS))

    # predictions
    E1C, E2C, E1A = summ['E1-C'], summ['E2-C'], summ['E1-A']
    log('\n## Predictions (prereg/predict_self_exemplar.md)\n')
    s1 = E1C['gate'] and E1C['mean'] >= 1.0
    log(f'- **S1** C(E1) − C(T) ≥ +1.0, gated: **{"HOLDS" if s1 else "FAILS"}** '
        f'({E1C["mean"]:+.2f} ± {E1C["sd"]:.2f})')
    log(f'- **S2** pair AUC +0.03: **{"HOLDS" if aucs["E1"] - aucs["T"] >= 0.03 else "FAILS"}** '
        f'({aucs["E1"] - aucs["T"]:+.3f})')
    log(f'- **S3** E2 < E1 at C: **{"HOLDS" if E2C["mean"] < E1C["mean"] else "FAILS"}** '
        f'(E2 {E2C["mean"]:+.2f}, E1 {E1C["mean"]:+.2f})')
    log(f'- **S4** A-gain > C-gain: **{"HOLDS" if E1A["mean"] > E1C["mean"] else "FAILS"}** '
        f'(A {E1A["mean"]:+.2f}, C {E1C["mean"]:+.2f})')
    log(f'- **S5** `{a_name}` recall at C rises: '
        f'**{"HOLDS" if rec_["E1"][pa] > rec_["T"][pa] else "FAILS"}** '
        f'({rec_["T"][pa]:.1f} → {rec_["E1"][pa]:.1f})')
    log(f'\n**CLOSURE (S1 fails): {"FIRES" if not s1 else "does not fire -- run Vaihingen"}**')

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(lines) + '\n')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(summary=summ, auc=aucs, res=res,
                                                   gates=dict(g0=max(g0), g1=g1, g2=float(g2))),
                                              indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('run')
    r.add_argument('--segearth', default='~/SegEarth-OV-3',
                   help='the SegEarth-OV-3 clone; the run chdirs there (its paths are relative)')
    r.add_argument('--config', required=True, help='relative to --segearth')
    r.add_argument('--export', required=True, help='results/explainer/<name> (no suffix)')
    r.add_argument('--out', required=True)
    r.add_argument('--img-dir', default=None)
    r.add_argument('--ann-dir', default=None)
    r.add_argument('--n', type=int, default=300)
    r.add_argument('--stride', type=int, default=2)
    r.add_argument('--seed', type=int, default=0)
    a = sub.add_parser('analyse')
    a.add_argument('--out', required=True)
    a.add_argument('--pair', default='tree,grass')
    a.add_argument('--tau', type=float, default=0.1, help='the published tau (Potsdam 0.1)')
    a.add_argument('--folds', type=int, default=5)
    a.add_argument('--subsample', type=int, default=20000)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--md', default=None)
    a.add_argument('--json', default=None)
    args = ap.parse_args()
    run(args) if args.mode == 'run' else analyse(args)


if __name__ == '__main__':
    main()
