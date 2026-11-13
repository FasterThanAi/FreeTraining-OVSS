#!/usr/bin/env python3
"""An image-aware combiner trained on other datasets, applied with zero target labels
(prereg/predict_combiner.md). GPU, segov3 env (read-only use).

  The network answers one question for any class: given the image, SAM 3's score map of the queried class and the
  best score among the other class words, where is the queried class? It has no class list.
    output logit = net(image, s_c, s_other) + a * logit(s_c) + b        (a = 1, b = 0 at the start)
  Decision on the target: argmax over the real classes; below 0.5 -> catch-all. Nothing is fitted on the target.

  Models per target dataset:
    X0, X1  trained on every cached labelled tile of the four OTHER datasets (primary, two seeds)
    N       the same with the image channels zeroed (control)
    W       trained on the target's own 200 calibration tiles (in-domain bound, run first: gate H0)

  python scripts/combiner.py selftest
  python scripts/combiner.py train|score --dataset potsdam --model X0 ;  python scripts/combiner.py h0|card
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
MODELS = ['W', 'X0', 'X1', 'N']
RECIPE = dict(X=dict(iters=4000, batch=8, crop=512, lr=6e-5), W=dict(iters=2000, batch=8, crop=512, lr=6e-5))
ARCH = 'segformer-b2'
SEED0 = 7300
THRS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
T_FIX = 0.5
P_PRESENT = 0.5                    # share of training queries drawn from the classes present in the tile
EPS = 1e-4
TOL_LAND = 0.005
# bars (prereg section 5)
H0_BAR, H0_NEED = 3.0, 3
X1_BAR, X1_NEED = 1.0, 3
X2_FLOOR = -1.0
X3_FLOOR, X3_NEED = -0.5, 4
X4_NEED = 3
X5_SHARE, X5_NEED = 0.25, 3
X6_NEED, X7_NEED = 3, 2
X9_TOL, X9_NEED = 0.5, 3


def arms_list():
    return ['A', 'C'] + ['t%g' % t for t in THRS]


def kind_of(tag):
    return 'W' if tag == 'W' else 'X'


def seed_of(ds, tag):
    return SEED0 + 100 * DATASETS.index(ds) + MODELS.index(tag)


# ============================================================================ data
def selection(ds, a):
    import prompt_ceiling as pc
    return pc.selection(ds, a.fair_dir, a.alt_root, draw=0)


def dataset_tiles(ds, S, which):
    """[(stem, cache file, image path)] . which: 'all' (every cached labelled tile), 'cal' (draw-0 calibration tiles),
    'ev' (draw-0 evaluation tiles). Evaluation-split and calibration-split images are looked up separately, so equal
    stems in two splits cannot be confused."""
    import zero_label as zl
    img_ev = zl.img_index(zl.IMG_EV[ds])
    img_cal = zl.img_index(zl.IMG_CAL[ds]) if S['sep'] else img_ev
    out = []
    if which in ('all', 'ev'):
        stems = sorted(S['files_ev']) if which == 'all' else sorted(S['ev'])
        out += [(s, S['files_ev'][s], img_ev.get(s)) for s in stems]
    if which == 'cal' or (which == 'all' and S['sep']):
        stems = sorted(S['files_cal']) if which == 'all' else sorted(S['cal'])
        out += [(s, S['files_cal'][s], img_cal.get(s)) for s in stems]
    miss = [s for s, _, p in out if p is None]
    if miss:
        raise SystemExit('⛔ G-img: %s: %d tiles have no image (e.g. %s)' % (ds, len(miss), miss[:3]))
    return out


def check_img(tiles, ds):
    """G-img: the image is the cache grid times one whole number (UAVid frames are 4x their cache)."""
    from PIL import Image
    for s, f, p in tiles:
        with np.load(f) as z:
            h, w = z['gt'].shape
        W_, H_ = Image.open(p).size
        if H_ % h or W_ % w or H_ // h != W_ // w:
            raise SystemExit('⛔ G-img: %s %s: image %dx%d, cache grid %dx%d' % (ds, s, H_, W_, h, w))


def score_channels(L, c):
    """SAM 3's score of the queried class, and the best score among all the other class words. (2, H, W) in [0, 1]."""
    s = L[c]
    if L.shape[0] > 1:
        o = np.delete(L, c, 0).max(0)
    else:
        o = np.zeros_like(s)
    return np.stack([s, o]).astype(np.float32)


def to_input(img, sc, no_image=False):
    """img (H, W, 3) normalised RGB, sc (2, H, W) scores -> (5, H, W). Scores enter as 4 s - 1."""
    rgb = img.transpose(2, 0, 1)
    if no_image:
        rgb = np.zeros_like(rgb)
    return np.concatenate([rgb, 4.0 * sc - 1.0]).astype(np.float32)


def pick_class(present, real, u_present, u_class):
    pool = present if (u_present < P_PRESENT and len(present)) else real
    return int(pool[min(int(u_class * len(pool)), len(pool) - 1)])


def make_sample(tile, real, crop, r, no_image):
    """One training sample. r: the random numbers drawn in the main thread (so threads do not change the result)."""
    from student_distill import load_img
    _, f, p = tile
    with np.load(f) as z:
        L = z['logits'].astype(np.float32)
        gt = z['gt'].astype(np.int32)
    H, W = gt.shape
    present = [c for c in real if (gt == c + 1).any()]
    c = pick_class(present, real, r['u_present'], r['u_class'])
    cs = min(crop, H, W)
    r0 = min(int(r['u_r'] * (H - cs + 1)), H - cs)
    c0 = min(int(r['u_c'] * (W - cs + 1)), W - cs)
    img = load_img(p, (H, W))[r0:r0 + cs, c0:c0 + cs]
    sc = score_channels(L[:, r0:r0 + cs, c0:c0 + cs], c)
    g = gt[r0:r0 + cs, c0:c0 + cs]
    x = to_input(img, sc, no_image)
    y = (g == c + 1).astype(np.float32)
    m = (g > 0).astype(np.float32)
    k = r['rot']
    x, y, m = np.rot90(x, k, (1, 2)), np.rot90(y, k), np.rot90(m, k)
    if r['flip']:
        x, y, m = x[:, :, ::-1], y[:, ::-1], m[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(m)


# ============================================================================ model
def build_refiner(arch, torch, weights=None):
    nn = torch.nn

    if arch == 'tiny':                                           # synthetic tests only
        net = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                            nn.Conv2d(16, 1, 1))
        last = net[-1]
    else:
        from segformer_lite import build_segformer
        net = build_segformer(1, arch.split('-')[1], weights=weights)
        old = net.encoder.patch_embeddings[0].proj
        new = nn.Conv2d(5, old.out_channels, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            new.weight[:, :3] = old.weight
            new.weight[:, 3:] = old.weight.mean(1, keepdim=True)
            new.bias.copy_(old.bias)
        net.encoder.patch_embeddings[0].proj = new
        last = net.decode_head.classifier

    class Refiner(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = net
            s.a = nn.Parameter(torch.ones(()))
            s.b = nn.Parameter(torch.zeros(()))

        def forward(s, x):
            sc = ((x[:, 3:4].float() + 1.0) / 4.0).clamp(EPS, 1.0 - EPS)
            return s.net(x).float() + s.a * torch.logit(sc) + s.b

    m = Refiner()
    m.last_layer = [last]                                        # a list, so it is not registered twice
    return m


def groups(model, lr, head_mult=10.0, wd=0.01):
    """The SegFormer recipe (decoder at 10x, no decay on norms and biases); a, b and the widened first layer's new
    weights train with the decoder."""
    g = {}
    for n, p in model.named_parameters():
        head = ('decode_head.' in n) or n in ('a', 'b')
        key = (head, p.ndim <= 1)
        g.setdefault(key, []).append(p)
    return [{'params': ps, 'lr': lr * (head_mult if head else 1.0), 'weight_decay': 0.0 if nd else wd}
            for (head, nd), ps in g.items()]


def train(pools, recipe, seed, arch, weights, torch, log, no_image=False, threads=8):
    """pools: [(real classes, [tiles])], one per source dataset; one dataset per iteration, in turn."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_refiner(arch, torch, weights).to(dev)
    it_n = recipe['iters']
    if arch == 'tiny':
        opt = torch.optim.AdamW(model.parameters(), lr=recipe['lr'])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.0)
    else:
        opt = torch.optim.AdamW(groups(model, recipe['lr']), lr=recipe['lr'])
        wu = min(150, it_n // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: min(1.0, (i + 1) / max(1, wu)) * (1 - i / it_n) ** 0.9)
    lossf = torch.nn.BCEWithLogitsLoss(reduction='none')
    model.train()
    t0 = time.time()
    ex = ThreadPoolExecutor(threads)
    run = 0.0
    for it in range(it_n):
        real, tiles = pools[it % len(pools)]
        jobs = []
        for _ in range(recipe['batch']):
            j = int(rng.integers(0, len(tiles)))
            r = dict(u_present=float(rng.random()), u_class=float(rng.random()), u_r=float(rng.random()),
                     u_c=float(rng.random()), rot=int(rng.integers(0, 4)), flip=bool(rng.random() < 0.5))
            jobs.append((tiles[j], r))
        smp = list(ex.map(lambda jr: make_sample(jr[0], real, recipe['crop'], jr[1], no_image), jobs))
        x = torch.from_numpy(np.stack([s[0] for s in smp])).to(dev)
        y = torch.from_numpy(np.stack([s[1] for s in smp])).to(dev)
        m = torch.from_numpy(np.stack([s[2] for s in smp])).to(dev)
        opt.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            out = model(x)
        loss = (lossf(out.float()[:, 0], y) * m).sum() / m.sum().clamp(min=1.0)
        loss.backward()
        opt.step()
        sched.step()
        run = loss.item() if it == 0 else 0.98 * run + 0.02 * loss.item()
        if (it + 1) % max(1, it_n // 10) == 0:
            mem = (', peak %.1f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30)) if dev == 'cuda' else ''
            log('    iter %d/%d loss %.4f (%.0f s%s; a %.3f b %.3f)' % (it + 1, it_n, run, time.time() - t0, mem,
                                                                        model.a.item(), model.b.item()))
    ex.shutdown()
    model.eval()
    return model


def predict(model, img, L, real, torch, no_image=False):
    """(n_real, H, W) probabilities: one query per real class, flip-averaged logits."""
    dev = next(model.parameters()).device
    H, W = L.shape[1:]
    step = max(1, min(len(real), int(8 * 512 * 512 // (H * W)) or 1))
    out = np.zeros((len(real), H, W), np.float32)
    for i in range(0, len(real), step):
        cs = real[i:i + step]
        x = torch.from_numpy(np.stack([to_input(img, score_channels(L, c), no_image) for c in cs])).to(dev)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            o = model(x).float() + model(torch.flip(x, [3])).float().flip([3])
        out[i:i + len(cs)] = torch.sigmoid(o[:, 0] / 2).cpu().numpy()
    return out


# ============================================================================ decisions
def combiner_confusions(P, g0, real, nc, bg):
    """P (pixels, n_real) combiner outputs; g0 true class index. {'t0.5': (nc, ncp), ...}: argmax over the real
    classes, below the threshold -> catch-all."""
    ncp = max(nc, bg + 1)
    best = P.argmax(1)
    pmax = P[np.arange(len(g0)), best]
    cls = np.asarray(real)[best]
    base = g0.astype(np.int64) * ncp
    return {'t%g' % t: np.bincount(base + np.where(pmax >= t, cls, bg), minlength=nc * ncp).reshape(nc, ncp)
            for t in THRS}


# ============================================================================ train (GPU)
def cmd_train(a):
    import torch
    from segformer_lite import fetch_mit_weights
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ds, tag = a.dataset, a.model
    ck = out / ('m_%s_%s.pt' % (ds, tag))
    if ck.exists() and not a.limit_iters:
        print('  %s %s: trained before' % (ds, tag))
        return
    pools, desc = [], []
    if tag == 'W':
        S = selection(ds, a)
        tiles = dataset_tiles(ds, S, 'cal')
        if set(s for s, _, _ in tiles) & set(S['ev']) and not S['sep']:
            raise SystemExit('⛔ G-leak: %s: the in-domain pool holds evaluation tiles' % ds)
        check_img(tiles, ds)
        pools.append((list(S['real']), tiles))
        desc.append('%s %d (its calibration tiles)' % (ds, len(tiles)))
    else:
        for src in DATASETS:
            if src == ds:
                continue
            S = selection(src, a)
            tiles = dataset_tiles(src, S, 'all')
            check_img(tiles, src)
            pools.append((list(S['real']), tiles))
            desc.append('%s %d' % (src, len(tiles)))
        if any(d.split()[0] == ds for d in desc) or len(pools) != len(DATASETS) - 1:
            raise SystemExit('⛔ G-leak: the target dataset is in its own training pool')
    recipe = dict(RECIPE[kind_of(tag)])
    if a.limit_iters:
        recipe['iters'] = a.limit_iters
    seed = seed_of(ds, tag)
    print('  %s %s: pools %s; %d iterations, seed %d%s' % (ds, tag, ', '.join(desc), recipe['iters'], seed,
                                                           ', image channels zeroed' if tag == 'N' else ''), flush=True)
    arch = a.arch
    weights = None if arch == 'tiny' else fetch_mit_weights(arch.split('-')[1])
    t0 = time.time()
    m = train(pools, recipe, seed, arch, weights, torch, lambda s_: print(s_, flush=True), no_image=tag == 'N')
    if a.limit_iters:
        print('  smoke: %.2f s/iter, peak %.1f GB' % ((time.time() - t0) / recipe['iters'],
                                                      torch.cuda.max_memory_allocated() / 2 ** 30
                                                      if torch.cuda.is_available() else 0.0))
        return
    torch.save(m.state_dict(), ck)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    (out / ('m_%s_%s.json' % (ds, tag))).write_text(json.dumps(dict(
        seconds=time.time() - t0, pools=desc, iters=recipe['iters'], seed=seed, peak_gb=peak,
        a=float(m.a.item()), b=float(m.b.item()))))
    print('TRAIN %s %s DONE (%.0f min)' % (ds, tag, (time.time() - t0) / 60))


# ============================================================================ score (GPU)
def cmd_score(a):
    import torch
    import zero_label as zl
    from point_budget import edges_of, land_full
    from student_distill import load_img
    out = Path(a.out).expanduser()
    ds, tag = a.dataset, a.model
    dst = out / ('R_%s_%s.npz' % (ds, tag))
    if dst.exists() and not a.limit:
        print('  %s %s: scored before' % (ds, tag))
        return
    S = selection(ds, a)
    nc, bg, real, s0 = S['nc'], S['bg'], list(S['real']), S['s0']
    ncp = max(nc, bg + 1)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_refiner(a.arch, torch)
    model.load_state_dict(torch.load(out / ('m_%s_%s.pt' % (ds, tag)), map_location='cpu'))
    model = model.to(dev).eval()
    tiles = dataset_tiles(ds, S, 'ev')
    check_img(tiles, ds)
    if a.limit:
        tiles = tiles[:a.limit]
    e_pub, e_c, w_c = edges_of(np.full(nc, S['tau'])), edges_of(s0['tau_c']), np.asarray(s0['w'], np.float32)
    arms = arms_list()
    K = np.zeros((len(tiles), len(arms), nc, ncp), np.int64)
    t0, tp = time.time(), 0.0
    for i, (s, f, p) in enumerate(tiles):
        with np.load(f) as z:
            Lf = z['logits'].astype(np.float32)
            gtf = z['gt'].astype(np.int32)
        k = S['k']
        gt = gtf[::k, ::k]
        m = gt > 0
        if not m.any():
            continue
        t1 = time.time()
        P = predict(model, load_img(p, gtf.shape), Lf, real, torch, no_image=tag == 'N')[:, ::k, ::k][:, m].T
        tp += time.time() - t1
        g0 = gt[m].astype(np.int64) - 1
        c = zl.tile_confusions(Lf[:, ::k, ::k][:, m].T, g0, {}, nc, bg, e_pub, w_c, e_c)
        c.update(combiner_confusions(P, g0, real, nc, bg))
        for j, arm in enumerate(arms):
            K[i, j] = c[arm]
        if not np.all(K[i].sum((1, 2)) == m.sum()):
            raise SystemExit('⛔ G-px: %s: an arm does not count every labelled pixel' % s)
        if (i + 1) % 300 == 0:
            print('    %s %s %d / %d tiles (%.0f s)' % (ds, tag, i + 1, len(tiles), time.time() - t0), flush=True)
    lA = float(land_full(K[:, 0].sum(0), real)[0])
    lC = float(land_full(K[:, 1].sum(0), real)[0])
    lX = float(land_full(K[:, arms.index('t%g' % T_FIX)].sum(0), real)[0])
    print('  %s %s gates: A %.3f vs %.3f | C %.3f vs %.3f ; combiner at %.1f: %.2f (%+.2f over A)' % (
        ds, tag, lA, s0['A_land'], lC, s0['C_land'], T_FIX, lX, lX - lA))
    if a.limit:
        print('  smoke only: %.2f s/tile, nothing saved' % (tp / len(tiles)))
        return
    if abs(lA - s0['A_land']) > TOL_LAND or abs(lC - s0['C_land']) > TOL_LAND:
        raise SystemExit('⛔ G-A/C: %s does not reproduce the recorded land-cover mIoU' % ds)
    tr = json.loads((out / ('m_%s_%s.json' % (ds, tag))).read_text())
    meta = dict(dataset=ds, model=tag, nc=nc, bg=bg, real=real, classes=S['rec']['classes'], arms=arms, train=tr,
                gates=dict(A=[lA, s0['A_land']], C=[lC, s0['C_land']]), s_per_tile=tp / len(tiles))
    np.savez_compressed(dst, ev=np.array([s for s, _, _ in tiles]), K=K, meta=json.dumps(meta))
    print('SCORE %s %s DONE (%d tiles, %.0f s)' % (ds, tag, len(tiles), time.time() - t0))


# ============================================================================ analysis
def load_results(out, tags):
    res = {}
    for ds in DATASETS:
        got = {}
        for tag in tags:
            f = out / ('R_%s_%s.npz' % (ds, tag))
            if f.exists():
                z = np.load(f, allow_pickle=False)
                got[tag] = (json.loads(str(z['meta'])), z['K'], [str(s) for s in z['ev']])
        if got:
            res[ds] = got
    return res


def analyse(ds, got, zrec=None):
    """got: {tag: (meta, K (tiles, arms, nc, ncp), ev)}. Land-cover and full mIoU with one paired scene bootstrap."""
    from point_budget import scene_keys_of, boot_weights, land_full, iou_batch
    tags = list(got)
    meta, K0, ev = got[tags[0]]
    for t in tags[1:]:
        if got[t][2] != ev or not np.array_equal(got[t][1][:, :2], K0[:, :2]):
            raise SystemExit('⛔ %s: models were scored on different tiles or bases' % ds)
    real, arms = meta['real'], meta['arms']
    T = K0.shape[0]
    Wb = boot_weights(scene_keys_of(ds, list(ev)), 0)
    B = len(Wb)

    def lf(K):                                                   # (tiles, nc, ncp) -> land (B,), full (B,)
        Kb = (Wb @ K.reshape(T, -1).astype(np.float64)).reshape((B,) + K.shape[1:])
        return land_full(Kb, real)

    def ci(v):
        return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]

    ix = {a_: i for i, a_ in enumerate(arms)}
    fix = ix['t%g' % T_FIX]
    A_l, A_f = lf(K0[:, ix['A']])
    C_l, _ = lf(K0[:, ix['C']])
    r = dict(n_tiles=T, n_scenes=len(set(scene_keys_of(ds, list(ev)))), A_land=float(A_l[0]), A_full=float(A_f[0]),
             C_land=float(C_l[0]), models=tags, classes=meta['classes'], real=real,
             cost={t: dict(minutes=got[t][0]['train']['seconds'] / 60, peak_gb=got[t][0]['train']['peak_gb'],
                           s_per_tile=got[t][0]['s_per_tile'], a=got[t][0]['train']['a'], b=got[t][0]['train']['b'],
                           pools=got[t][0]['train']['pools']) for t in tags},
             gates={t: got[t][0]['gates'] for t in tags})
    land = {t: {th: lf(got[t][1][:, ix['t%g' % th]]) for th in THRS} for t in tags}
    if 'W' in tags:
        r['W'] = ci(land['W'][T_FIX][0] - A_l)
        r['W_full'] = ci(land['W'][T_FIX][1] - A_f)
        r['W_vs_C'] = ci(land['W'][T_FIX][0] - C_l)
    xs = [t for t in tags if t[0] == 'X']
    if xs:
        Xl = {th: np.mean([land[t][th][0] for t in xs], 0) for th in THRS}
        Xf = np.mean([land[t][T_FIX][1] for t in xs], 0)
        r['X'] = ci(Xl[T_FIX] - A_l)
        r['X_full'] = ci(Xf - A_f)
        r['X_vs_C'] = ci(Xl[T_FIX] - C_l)
        r['seeds'] = [float(land[t][T_FIX][0][0] - A_l[0]) for t in xs]
        r['thr'] = {'%g' % th: float(Xl[th][0] - A_l[0]) for th in THRS}
        best = max(THRS, key=lambda th: Xl[th][0])
        r['best_thr'], r['best_gain'] = best, float(Xl[best][0] - A_l[0])
        if 'N' in tags:
            r['N'] = ci(land['N'][T_FIX][0] - A_l)
            r['X_vs_N'] = ci(Xl[T_FIX] - land['N'][T_FIX][0])
        if 'W' in tags:
            r['X_vs_W'] = ci(Xl[T_FIX] - land['W'][T_FIX][0])
        iouA = iou_batch(K0[:, ix['A']].sum(0))
        iouX = np.mean([iou_batch(got[t][1][:, fix].sum(0)) for t in xs], 0)
        r['per_class'] = {meta['classes'][c]: [float(iouA[c]), float(iouX[c])] for c in range(meta['nc'])}
    if zrec is not None:
        r['Z'] = zrec
    return r


def h0_row(res):
    dss = list(res)
    ok = sum(res[d]['W'][0] >= H0_BAR for d in dss) >= min(H0_NEED, len(dss))
    return ('H0', '', 'the in-domain bound has room: the same network trained on the target\'s own 200 tiles gains '
            '≥ %+.1f land-cover on ≥ %d of %d' % (H0_BAR, H0_NEED, len(dss)),
            ', '.join('%s %+.2f [%+.2f, %+.2f]' % (d, *res[d]['W']) for d in dss), ok)


def predictions(res):
    dss = list(res)
    n = len(dss)

    def need(k):
        return min(k, n)

    def fmt(key):
        return ', '.join('%s %+.2f [%+.2f, %+.2f]' % (d, *res[d][key]) for d in dss)
    rows = [h0_row(res)] if all('W' in res[d] for d in dss) else []
    rows += [
        ('X1', '⭐', 'kill line: trained on the four other datasets, the combiner adds ≥ %+.1f land-cover over '
         'published SAM 3 with its interval above 0, on ≥ %d of %d' % (X1_BAR, X1_NEED, n), fmt('X'),
         sum(res[d]['X'][0] >= X1_BAR and res[d]['X'][1] > 0 for d in dss) >= need(X1_NEED)),
        ('X2', '⭐', 'safety: no dataset loses more than %.1f land-cover' % -X2_FLOOR,
         ', '.join('%s %+.2f' % (d, res[d]['X'][0]) for d in dss), all(res[d]['X'][0] >= X2_FLOOR for d in dss)),
        ('X3', '', 'full mIoU does not fall by more than %.1f, on ≥ %d of %d' % (-X3_FLOOR, X3_NEED, n),
         ', '.join('%s %+.2f' % (d, res[d]['X_full'][0]) for d in dss),
         sum(res[d]['X_full'][0] >= X3_FLOOR for d in dss) >= need(X3_NEED)),
        ('X4', '', 'the image matters: the combiner beats the same network without the image (interval above 0), '
         'on ≥ %d of %d' % (X4_NEED, n), fmt('X_vs_N'), sum(res[d]['X_vs_N'][1] > 0 for d in dss) >= need(X4_NEED)),
        ('X5', '', 'transfer keeps a quarter of the in-domain gain: X − A ≥ %.2f · (W − A), on ≥ %d of %d'
         % (X5_SHARE, X5_NEED, n),
         ', '.join('%s %+.2f of %+.2f' % (d, res[d]['X'][0], res[d]['W'][0]) for d in dss),
         sum(res[d]['W'][0] > 0 and res[d]['X'][0] >= X5_SHARE * res[d]['W'][0] for d in dss) >= need(X5_NEED)),
        ('X6', '', 'it beats zero-label self-training on the same tiles (Z1 record), on ≥ %d of %d' % (X6_NEED, n),
         ', '.join('%s %+.2f vs %+.2f' % (d, res[d]['X'][0], res[d]['Z']) for d in dss),
         sum(res[d]['X'][0] > res[d]['Z'] for d in dss) >= need(X6_NEED)),
        ('X7', '', 'it reaches 200 labelled calibration tiles: X − C ≥ 0, on ≥ %d of %d' % (X7_NEED, n), fmt('X_vs_C'),
         sum(res[d]['X_vs_C'][0] >= 0 for d in dss) >= need(X7_NEED)),
        ('X8', '', 'the two seeds agree in sign on every dataset',
         ', '.join('%s %s' % (d, ' / '.join('%+.2f' % v for v in res[d]['seeds'])) for d in dss),
         all(len({np.sign(v) for v in res[d]['seeds']}) == 1 for d in dss)),
        ('X9', '', 'the fixed threshold is not far off: 0.5 is within %.1f of the threshold that is best with '
         'hindsight, on ≥ %d of %d' % (X9_TOL, X9_NEED, n),
         ', '.join('%s %+.2f vs %+.2f (at %g)' % (d, res[d]['X'][0], res[d]['best_gain'], res[d]['best_thr'])
                   for d in dss),
         sum(res[d]['best_gain'] - res[d]['X'][0] <= X9_TOL for d in dss) >= need(X9_NEED)),
    ]
    return rows


def branch(rows):
    ok = {r[0]: r[4] for r in rows}
    if not ok.get('H0', True):
        return 'H0 ⛔: stopped. The network does not help even with the target\'s own labels.'
    if not ok['X1']:
        return ('X1 ⛔: closed. A combiner trained on other datasets does not improve published SAM 3 on most '
                'datasets. No second architecture, input, loss, recipe or threshold is tried on these tiles. With '
                'the fixed rules closed, target-label-free combination is closed by measurement in both readings.')
    if not ok['X2']:
        return ('X1 ✅, X2 ⛔: it gains on most datasets and clearly loses on at least one. No method claim without a '
                'label-free rule for when to use it.')
    if not ok['X4']:
        return ('X1 ✅, X2 ✅, X4 ⛔: the gain does not come from the image. Reported as a score recalibration that '
                'transfers, to be checked against Stage 0.')
    return ('X1 ✅, X2 ✅, X4 ✅: a candidate method. Before any claim: the prior art (mask refinement, '
            'domain-generalised segmentation), a second pipeline, more seeds and a pair-removed arm.')


def render(res):
    rows = predictions(res)
    L = ['# Image-aware combiner trained on other datasets: scorecard (prereg/predict_combiner.md)', '',
         'Generated by `scripts/combiner.py card` from the prediction list. Published SegEarth-OV3 score maps; the '
         'combiner (SegFormer-B2, 5 input channels) is queried once per real class and decides by argmax, with '
         'outputs below %.1f sent to the catch-all. X: trained on the four other datasets, zero labels of the '
         'evaluated dataset (mean of two seeds). N: the same without the image. W: trained on the evaluated '
         'dataset\'s own 200 calibration tiles. Draw-0 evaluation tiles; gains over published SAM 3 (A); land-cover '
         '(real-class) mIoU unless marked full; 95%% scene bootstrap.' % T_FIX, '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    for k, star, text, meas, ok in rows:
        L.append('| %s | %s | %s | %s | %s |' % (k, star, text, meas, '✅' if ok else '⛔'))
    L += ['', '**Branch:** ' + branch(rows), '', '## All arms (gain over published SAM 3, land-cover)', '',
          '| dataset | A land / full | C − A (200 tiles) | X | X, full mIoU | N (no image) | X − N | W (in-domain) | '
          'X − W | self-training (record) |', '|' + '---|' * 10]
    f3 = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)
    for ds, r in res.items():
        L.append('| %s | %.2f / %.2f | %+.2f | %s | %s | %s | %s | %s | %s | %+.2f |' % (
            ds, r['A_land'], r['A_full'], r['C_land'] - r['A_land'], f3(r['X']), f3(r['X_full']), f3(r['N']),
            f3(r['X_vs_N']), f3(r['W']), f3(r['X_vs_W']), r['Z']))
    L += ['', '## Threshold on the combiner\'s output (X, diagnostic)', '',
          '| dataset | ' + ' | '.join('%g' % t for t in THRS) + ' |', '|' + '---|' * (1 + len(THRS))]
    for ds, r in res.items():
        L.append('| %s | %s |' % (ds, ' | '.join('%+.2f' % r['thr']['%g' % t] for t in THRS)))
    L += ['', '## Per-class IoU: published SAM 3 → X (mean of seeds)', '']
    for ds, r in res.items():
        L.append('- **%s:** ' % ds + '; '.join('%s %.1f → %.1f' % (n_, v[0], v[1]) for n_, v in r['per_class'].items()))
    L += ['', '## Gates and cost', '', '| dataset | tiles | scenes | model | training tiles | minutes | peak GB | '
          's/tile (all class queries) | a | b | A here / record | C here / record |', '|' + '---|' * 12]
    for ds, r in res.items():
        for t in r['models']:
            c, g = r['cost'][t], r['gates'][t]
            L.append('| %s | %d | %d | %s | %s | %.0f | %.1f | %.2f | %.2f | %.2f | %.2f / %.2f | %.2f / %.2f |' % (
                ds, r['n_tiles'], r['n_scenes'], t, ', '.join(c['pools']), c['minutes'], c['peak_gb'], c['s_per_tile'],
                c['a'], c['b'], *g['A'], *g['C']))
    return rows, L


def zero_record(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit('no zero-label record at %s' % p)
    z = json.loads(p.read_text())['results']
    return {d: float(z[d]['Z'][0]) for d in z}


def cmd_h0(a):
    res = load_results(Path(a.out).expanduser(), ['W'])
    if len(res) != len(DATASETS):
        raise SystemExit('⛔ H0 needs W on all %d datasets; have %s' % (len(DATASETS), list(res)))
    r = {ds: analyse(ds, got) for ds, got in res.items()}
    row = h0_row(r)
    print('| %s | %s | %s | %s |' % (row[0], row[2], row[3], '✅' if row[4] else '⛔'))
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join([
        '# Image-aware combiner, gate H0 (the in-domain bound)', '',
        'Generated by `scripts/combiner.py h0`. The combiner trained on the evaluated dataset\'s own 200 calibration '
        'tiles (draw 0), scored on its evaluation tiles; land-cover mIoU, 95% scene bootstrap.', '',
        '| | prediction | measured | |', '|---|---|---|---|',
        '| %s | %s | %s | %s |' % (row[0], row[2], row[3], '✅' if row[4] else '⛔'), '',
        '| dataset | A | W − A | W − A, full mIoU | W − C (200-tile calibration) |', '|---|---|---|---|---|'] + [
        '| %s | %.2f | %+.2f [%+.2f, %+.2f] | %+.2f | %+.2f [%+.2f, %+.2f] |' % (
            ds, x['A_land'], *x['W'], x['W_full'][0], *x['W_vs_C']) for ds, x in r.items()]) + '\n')
    sys.exit(0 if row[4] else 3)


def cmd_card(a):
    out = Path(a.out).expanduser()
    got = load_results(out, MODELS)
    miss = [(d, t) for d in DATASETS for t in MODELS if t not in got.get(d, {})]
    if miss:
        raise SystemExit('⛔ card: missing results %s' % miss)
    zr = zero_record(a.zero)
    res = {ds: analyse(ds, g, zr[ds]) for ds, g in got.items()}
    rows, L = render(res)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(
        predictions=[dict(key=k, text=t, measured=m, ok=bool(o)) for k, _, t, m, o in rows], branch=branch(rows),
        results=res), indent=1))
    for r in rows:
        print('| %s | %s | %s | %s |' % (r[0], r[2][:70], r[3][:260], '✅' if r[4] else '⛔'))
    print('- ' + branch(rows))


# ============================================================================ self-test (CPU, synthetic)
def selftest(a):
    import tempfile
    import torch
    from PIL import Image
    rng = np.random.default_rng(3)
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print('  %s %s' % ('✅' if cond else '⛔', name))

    # score channels and the input layout
    L = rng.random((4, 6, 7)).astype(np.float32)
    sc = score_channels(L, 2)
    chk('score channels: the queried class, and the best of the others',
        np.array_equal(sc[0], L[2]) and np.array_equal(sc[1], np.maximum(np.maximum(L[0], L[1]), L[3])))
    img = rng.normal(size=(6, 7, 3)).astype(np.float32)
    x = to_input(img, sc)
    chk('input: 5 channels, image first, scores as 4 s − 1; the control zeroes only the image',
        x.shape == (5, 6, 7) and np.allclose(x[:3], img.transpose(2, 0, 1)) and np.allclose(x[3:], 4 * sc - 1)
        and not to_input(img, sc, True)[:3].any() and np.array_equal(to_input(img, sc, True)[3:], x[3:]))
    chk('class choice: a present class when asked for one, any real class otherwise, never out of range',
        pick_class([4], [1, 2, 4], 0.1, 0.99) == 4 and pick_class([4], [1, 2, 4], 0.9, 0.0) == 1
        and pick_class([], [1, 2, 4], 0.1, 0.999999) == 4)
    # decisions
    for nc, bg in ((5, 0), (4, 4)):
        real = [c for c in range(nc) if c != bg]
        ncp = max(nc, bg + 1)
        n = 4000
        g0 = rng.integers(0, nc, n)
        Pp = np.full((n, len(real)), 0.01, np.float32)
        for j, c in enumerate(real):
            Pp[g0 == c, j] = 0.99
        c_ = combiner_confusions(Pp, g0, real, nc, bg)
        chk('nc %d bg %d: a perfect combiner is perfect at every threshold; every arm counts every pixel' % (nc, bg),
            all(np.trace(v[:, :nc]) == n and v.sum() == n for v in c_.values())
            and set(c_) == {'t%g' % t for t in THRS})
        z_ = combiner_confusions(np.zeros((n, len(real)), np.float32), g0, real, nc, bg)
        chk('nc %d bg %d: a silent combiner sends everything to the catch-all' % (nc, bg),
            all(v[:, bg].sum() == n for v in z_.values()))
        Pq = rng.random((n, len(real))).astype(np.float32)
        q = combiner_confusions(Pq, g0, real, nc, bg)
        kept = [n - q['t%g' % t][:, bg].sum() for t in THRS]
        direct = np.where(Pq.max(1) >= 0.5, np.asarray(real)[Pq.argmax(1)], bg)
        chk('nc %d bg %d: a higher threshold keeps fewer pixels; 0.5 equals the direct rule' % (nc, bg),
            all(kept[i] >= kept[i + 1] for i in range(len(kept) - 1))
            and np.array_equal(q['t0.5'], np.bincount(g0 * ncp + direct, minlength=nc * ncp).reshape(nc, ncp)))
    # the network: widened first layer, and the start equals SAM 3's score
    for arch in ('tiny', 'segformer-b0'):
        torch.manual_seed(0)
        m = build_refiner(arch, torch).eval()
        with torch.no_grad():
            m.last_layer[0].weight.zero_()
            m.last_layer[0].bias.zero_()
            s = torch.rand(2, 1, 64, 64) * 0.98 + 0.01
            xx = torch.cat([torch.randn(2, 3, 64, 64), 4 * s - 1, torch.rand(2, 1, 64, 64)], 1)
            o = torch.sigmoid(m(xx))
        chk('G-init (%s): with the last layer zeroed the output is SAM 3\'s score (max diff %.1e)'
            % (arch, float((o - s).abs().max())), float((o - s).abs().max()) < 1e-4 and o.shape == (2, 1, 64, 64))
    from segformer_lite import build_segformer
    torch.manual_seed(1)
    ref = build_segformer(1, 'b0')
    torch.manual_seed(1)
    m = build_refiner('segformer-b0', torch)
    w_old, w_new = ref.encoder.patch_embeddings[0].proj.weight, m.net.encoder.patch_embeddings[0].proj.weight
    chk('widened first layer keeps the image weights; the new channels start at their mean',
        w_new.shape[1] == 5 and torch.equal(w_new[:, :3], w_old)
        and torch.allclose(w_new[:, 3], w_old.mean(1)) and torch.allclose(w_new[:, 4], w_old.mean(1)))
    gs = groups(m, 1e-4)
    chk('optimiser groups hold every parameter once; a and b train at the decoder rate',
        sum(len(g['params']) for g in gs) == len(list(m.parameters()))
        and any(any(p is m.a for p in g['params']) and g['lr'] == 1e-3 for g in gs))
    # train -> predict on files on disk: the image holds the truth, the score map is noise plus a weak hint
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        def make(i):
            # class c scores high on stripe c; only the bright half of a stripe is class c, the dark half is the
            # catch-all. The score says which stripe, only the image says which pixels.
            r_ = np.random.default_rng(100 + i)
            stripe = np.repeat(np.arange(3), 16)[None].repeat(48, 0)
            if i % 2:
                stripe = stripe.T.copy()
            bright = np.kron(r_.random((6, 6)) < 0.5, np.ones((8, 8), bool))
            gt = np.where(bright, stripe + 1, 4)
            im = np.repeat(np.where(bright, 220, 20)[..., None], 3, 2).astype(np.uint8)
            Lg = np.stack([np.where(stripe == c, 0.7, 0.1) for c in range(3)]) + r_.uniform(-0.05, 0.05, (3, 48, 48))
            Image.fromarray(im).save(td / ('t%d.png' % i))
            np.savez_compressed(td / ('t%d.npz' % i), logits=Lg.astype(np.float16), gt=gt.astype(np.uint8))
            return ('t%d' % i, td / ('t%d.npz' % i), td / ('t%d.png' % i))
        tiles = [make(i) for i in range(8)]
        check_img(tiles, 'synthetic')
        rec = dict(iters=150, batch=4, crop=32, lr=3e-3)
        r1 = dict(u_present=0.2, u_class=0.5, u_r=0.3, u_c=0.9, rot=1, flip=True)
        s1, s2 = make_sample(tiles[0], [0, 1, 2], 32, r1, False), make_sample(tiles[0], [0, 1, 2], 32, r1, False)
        chk('a training sample is a function of its random numbers; shapes 5 x crop x crop',
            all(np.array_equal(u, v) for u, v in zip(s1, s2)) and s1[0].shape == (5, 32, 32) and s1[1].shape == (32, 32)
            and set(np.unique(s1[1])) <= {0.0, 1.0} and s1[2].min() == 1.0)
        m1 = train([([0, 1, 2], tiles[:6])], rec, 0, 'tiny', None, torch, lambda s_: None, threads=2)
        m2 = train([([0, 1, 2], tiles[:6])], rec, 0, 'tiny', None, torch, lambda s_: None, threads=4)
        chk('training is repeatable (same seed, another thread count)',
            all(torch.equal(p, q_) for p, q_ in zip(m1.parameters(), m2.parameters())))
        from student_distill import load_img
        accs = {}
        for name, mod, noimg in (('image', m1, False),
                                 ('no image', train([([0, 1, 2], tiles[:6])], rec, 0, 'tiny', None, torch,
                                                    lambda s_: None, no_image=True, threads=2), True)):
            hit = tot = 0
            for s, f, p in tiles[6:]:
                z = np.load(f)
                Lg, gt = z['logits'].astype(np.float32), z['gt'].astype(np.int32)
                P = predict(mod, load_img(p, gt.shape), Lg, [0, 1, 2], torch, no_image=noimg)
                hit += int((np.where(P.max(0) >= T_FIX, P.argmax(0), 3) == gt - 1).sum())
                tot += gt.size
                shp = P.shape
            accs[name] = hit / tot
        chk('on held-out tiles the combiner reads the image (accuracy %.2f) and the control cannot (%.2f)'
            % (accs['image'], accs['no image']),
            accs['image'] > 0.9 and accs['no image'] < 0.75 and shp == (3, 48, 48))
    # analysis and card on synthetic confusions
    nc, bg, T = 5, 0, 12
    real = [1, 2, 3, 4]
    arms = arms_list()

    def fake(acc):
        K = np.zeros((T, len(arms), nc, nc), np.int64)
        for t in range(T):
            r_ = np.random.default_rng(t)
            g0 = r_.integers(0, nc, 3000)
            for j in range(len(arms)):
                a_ = 0.5 if j < 2 else acc - 0.02 * abs(j - 6)
                hit = np.random.default_rng(1000 * j + t).random(3000) < a_
                dec = np.where(hit, g0, (g0 + 1) % nc)
                K[t, j] = np.bincount(g0 * nc + dec, minlength=nc * nc).reshape(nc, nc)
        meta = dict(real=real, arms=arms, nc=nc, classes=['bg', 'a', 'b', 'c', 'd'], gates=dict(A=[1, 1], C=[1, 1]),
                    train=dict(seconds=600, peak_gb=1.0, a=1.0, b=0.0, pools=['x 10']), s_per_tile=0.1)
        return meta, K, ['t%d' % t for t in range(T)]
    got = {'W': fake(0.8), 'X0': fake(0.7), 'X1': fake(0.72), 'N': fake(0.55)}
    r = analyse('synthetic', got, 0.5)
    chk('analyse: W > X > N > A as built, intervals contain their points, X is the mean of its seeds',
        r['W'][0] > r['X'][0] > r['N'][0] > 0 and r['X'][1] <= r['X'][0] <= r['X'][2]
        and abs(r['X'][0] - np.mean(r['seeds'])) < 1e-9 and r['X_vs_N'][0] > 0 and r['best_gain'] >= r['X'][0])
    rows, lines = render({'potsdam': r})
    chk('render: H0 and nine predictions, one row per dataset in each table',
        [x[0] for x in rows] == ['H0'] + ['X%d' % i for i in range(1, 10)]
        and sum(l.startswith('| potsdam |') for l in lines) == 2 + len(MODELS))

    def fab(x, w, n, full, c, z, seeds, best):
        return dict(X=[x, x - .4, x + .4], W=[w, w - .4, w + .4], N=[n, n - .3, n + .3],
                    X_vs_N=[x - n, x - n - .3, x - n + .3], X_full=[full, full - .3, full + .3],
                    X_vs_C=[c, c - .3, c + .3], Z=z, seeds=seeds, best_gain=best, best_thr=0.4)
    good = {d: fab(2.0, 6.0, 0.5, 1.0, 0.3, 0.9, [1.9, 2.1], 2.2) for d in DATASETS}
    bad = {d: fab(-2.0, 6.0, -1.9, -3.0, -4.0, 0.9, [-2.5, 0.5], 1.0) for d in DATASETS}
    chk('evaluator: planted pass', all(x[4] for x in predictions(good)))
    chk('evaluator: planted fail', not any(x[4] for x in predictions(bad) if x[0] != 'H0'))
    mixed = {d: fab(2.0, 6.0, 0.5, 1.0, 0.3, 0.9, [1.9, 2.1], 2.2) for d in DATASETS}
    mixed['loveda'] = fab(-3.0, 6.0, 0.5, 1.0, 0.3, 0.9, [-2.9, -3.1], 2.2)
    noimg = {d: fab(2.0, 6.0, 2.0, 1.0, 0.3, 0.9, [1.9, 2.1], 2.2) for d in DATASETS}
    noroom = {d: fab(2.0, 1.0, 0.5, 1.0, 0.3, 0.9, [1.9, 2.1], 2.2) for d in DATASETS}
    chk('five branch sentences', len({branch(predictions(v)) for v in (good, bad, mixed, noimg, noroom)}) == 5)
    print('COMBINER-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    for name in ('train', 'score', 'h0', 'card'):
        p = sub.add_parser(name)
        p.add_argument('--out', default='~/fable_outputs/combiner')
        p.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
        p.add_argument('--alt-root', default='~/outputs/resolve_hist')
        if name in ('train', 'score'):
            p.add_argument('--dataset', required=True, choices=DATASETS)
            p.add_argument('--model', required=True, choices=MODELS)
            p.add_argument('--arch', default=ARCH)
    sub.choices['train'].add_argument('--limit-iters', type=int, default=0)
    sub.choices['score'].add_argument('--limit', type=int, default=0)
    sub.choices['h0'].add_argument('--md', default=str(REPO / 'results' / 'combiner' / 'H0.md'))
    c = sub.choices['card']
    c.add_argument('--md', default=str(REPO / 'results' / 'combiner' / 'SCORECARD.md'))
    c.add_argument('--json', default=str(REPO / 'results' / 'combiner' / 'combiner.json'))
    c.add_argument('--zero', default=str(REPO / 'results' / 'zero_label' / 'zero_label.json'))
    a = ap.parse_args()
    {'selftest': selftest, 'train': cmd_train, 'score': cmd_score, 'h0': cmd_h0, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
