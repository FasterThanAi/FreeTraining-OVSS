"""Stage B: learned concept prompts on frozen SAM 3, the label curve, unseen classes and a cross-domain arm
(prereg/predict_prompt_stageb.md). Builds on Stage A (scripts/prompt_ceiling.py): the same residual, the same
training copy, the same exact scoring through the published segmentor.

Per dataset and recorded draw d (0, 1, 2), with n in 5 / 25 / 50 / 100 / 200 labelled tiles (nested subsets of the
draw's 200 calibration tiles), all scored on 300 of the draw's evaluation tiles (EV300):
  P_A     published prompts, published tau
  P_B(n)  published prompts, per-class tau fitted on the n tiles                    (lever 1)
  P_C(n)  published prompts, per-class scale + tau fitted on the n tiles             (levers 1 + 2, fair_eval's rule)
  L_B(n)  prompts learned on the n tiles, per-class tau refitted on the n tiles
  L_A(n)  prompts learned on the n tiles, published tau                               (descriptive)
Unseen classes (n = 200): a fixed third of the real classes is never labelled. Their pixels are ignored in training,
their query residuals stay zero (they get only the shared vector), and their tau stays published in both arms.
Cross-domain (zero target labels): Potsdam <-> Vaihingen, prompts learned on one (n = 200), scored on the other at
the published tau, against the published prompts.

    python scripts/prompt_stageb.py selftest                     # CPU (torch; runs fair_eval.py on fake caches)
    python scripts/prompt_stageb.py published --dataset loveda --out ~/outputs/promptb       # CPU, all draws
    cd ~/SegEarth-OV-3 && python ~/FreeTraining-OVSS/scripts/prompt_stageb.py train --dataset loveda \\
        --config configs/cfg_loveda.py --img-ev EV --img-cal CAL --out ~/outputs/promptb          # GPU, all draws
    cd ~/SegEarth-OV-3 && python ~/FreeTraining-OVSS/scripts/prompt_stageb.py cross --src potsdam --tgt vaihingen \\
        --config configs/cfg_vaihingen.py --img-ev EV --out ~/outputs/promptb
    python scripts/prompt_stageb.py score --dir ~/outputs/promptb --md results/promptb/SCORECARD.md --json ...
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc  # noqa: E402

REPO = pc.REPO
DATASETS = pc.DATASETS
NB = pc.NB
SEED = 0
DRAWS = [0, 1, 2]
BUDGETS = [5, 25, 50, 100, 200]
STEPS = {5: 250, 25: 250, 50: 500, 100: 1000, 200: 1000}
LR = pc.LR
B_BOOT = 1000
SUBSAMPLE, W_MIN, W_MAX, W_STEPS, ROUNDS = 40000, 0.40, 2.50, 11, 3      # fair_eval.py's defaults, as recorded
SCENE = {'loveda': dict(scene_map=str(REPO / 'results' / 'loveda_blocks' / 'scene_map_block4.json')),
         'potsdam': dict(scene_re=r'^(\d+_\d+)_'), 'vaihingen': dict(scene_re=r'(area\d+)(?=_)'),
         'uavid': dict(scene_re=r'([a-z]+[0-9]+)(?=[-_][0-9]+$)'), 'dlrsd': {}}
CROSS = [('potsdam', 'vaihingen'), ('vaihingen', 'potsdam')]
UNSEEN_HARM = -0.5


UNSEEN_PART = int(os.environ.get('SB_UNSEEN_PART', '1'))   # 1 = the recorded partition; 0, 2 = the other two thirds
#   (prereg/predict_held_partitions.md): with 0, 1, 2 every real class is never labelled exactly once


def unseen_classes(real):
    """Fixed now: every third real class, starting with the second (positions 1, 4, 7, ... of the real list).
    SB_UNSEEN_PART = 0 or 2 starts at the first or the third position instead."""
    return [c for i, c in enumerate(real) if i % 3 == UNSEEN_PART]


SUBSET_FILE = os.environ.get('SB_SUBSET_FILE', '')   # '' = the recorded subsets; a JSON {"ds|draw|n": [tiles]} file
#   replaces a subset (prereg/predict_geo_sampling.md); the tiles must be in the dataset's pool (G-override)


def subset_override(S, n):
    if not SUBSET_FILE:
        return None
    m = json.loads(Path(SUBSET_FILE).read_text())
    key = '%s|%d|%d' % (S['ds'], S['draw'], n)
    if key not in m:
        return None
    tiles = sorted(str(x) for x in m[key])
    missing = [x for x in tiles if x not in S['files_cal']]
    if missing or len(set(tiles)) != len(tiles):
        raise SystemExit('⛔ G-override: %s: %d tiles not in the pool or repeated (%s)' % (key, len(missing), missing[:3]))
    return tiles


def cal_subset(S, n):
    o = subset_override(S, n)
    if o is not None:
        return o
    perm = [str(x) for x in np.random.default_rng([SEED, S['draw'], 7]).permutation(sorted(S['cal']))]
    return sorted(perm[:n])


def conf_of(H, taus, bg):
    from tau_oracle import confusion_at
    return confusion_at(np.asarray(H, np.int64), np.asarray(taus, float), bg, NB)


def zero_rows(H, classes):
    H = np.array(H, np.int64, copy=True)
    for c in classes:
        H[c] = 0
    return H


def iou_batch(C):
    """C (B, nc, ncp) -> per-class IoU (B, nc), NaN where undefined (as tau_oracle.per_class_iou)."""
    nc = C.shape[1]
    tp = C[:, np.arange(nc), np.arange(nc)].astype(float)
    den = C.sum(2) + C.sum(1)[:, :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def scene_keys(ds, tiles):
    import re
    sc = SCENE[ds]
    if 'scene_map' in sc:
        mp = json.loads(Path(sc['scene_map']).read_text())['map']
        miss = [t for t in tiles if t not in mp]
        if miss:
            raise SystemExit('⛔ scene map has no scene for %d tiles, e.g. %s' % (len(miss), miss[0]))
        return [mp[t] for t in tiles]
    if 'scene_re' in sc:
        rx = re.compile(sc['scene_re'])
        out = []
        for t in tiles:
            m = rx.search(t)
            if m is None:
                raise SystemExit('⛔ scene rule %r matched nothing on %r' % (sc['scene_re'], t))
            out.append(m.group(1))
        return out
    return list(tiles)


def boot_weights(keys, draw, B=B_BOOT):
    """(B, n) weights: scenes resampled with replacement; row 0 is the identity."""
    uniq = sorted(set(keys))
    g = np.array([uniq.index(k) for k in keys])
    rs = np.random.default_rng([SEED, draw, 4242])
    W = np.ones((B, len(keys)))
    for b in range(1, B):
        W[b] = np.bincount(rs.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[g]
    return W


# ============================================================================ published arms (CPU, cache only)
def subsamples(S, rec):
    """fair_eval.py's lever-2 pixel subsample, reproduced exactly: one generator (seed 12345), called in sorted order
    over the union of the three recorded draws' calibration tiles, 40000 labelled pixels per tile."""
    from fair_eval import draw_split, load_tile
    from types import SimpleNamespace
    sep = S['sep']
    fe, fc = S['files_ev'], S['files_cal']
    sp = SimpleNamespace(calib=rec['calib'], **{k: rec['split'].get(k) for k in ('stratify_re', 'group_re', 'group_block')})
    sp.group_block = sp.group_block or 0
    need = set()
    for sd in rec['seeds']:
        cal, _, _ = draw_split({s: None for s in fc}, {s: None for s in fe}, not sep, sp, sd['seed'])
        need |= set(cal)
    kf = {str(Path(S['ev_cache'])): S['k']}
    if sep:
        from fair_eval import cache_stride
        kf[str(Path(S['cal_cache']))] = int(rec['grid_stride']) // cache_stride(S['cal_cache'])
    rng = np.random.default_rng(12345)
    sub = {}
    for s in sorted(need):
        path = fe[s] if s in fe else fc[s]
        k = kf[str(Path(S['ev_cache']))] if s in fe else kf[str(Path(S['cal_cache']))]
        L, gt = load_tile(path, k)
        m = gt > 0
        if not m.any():
            continue
        flat, g = L[:, m].T, gt[m]
        n = len(g)
        sel = rng.choice(n, SUBSAMPLE, replace=n < SUBSAMPLE)
        sub[s] = (flat[sel], g[sel])
    return sub


def published_draw(ds, draw, fair_dir, alt_root, log=print):
    from argmax_reorder import fit_scale, hist_at
    from fair_eval import load_tile
    S = pc.selection(ds, fair_dir, alt_root, draw=draw)
    rec, s0 = S['rec'], S['s0']
    nc, bg, real = S['nc'], S['bg'], S['real']
    kc = S['k']
    if S['sep']:
        from fair_eval import cache_stride
        kc = int(rec['grid_stride']) // cache_stride(S['cal_cache'])
    tau_pub = np.full(nc, S['tau'])
    Hcal = {s: pc.hist_of(*load_tile(S['files_cal'][s], kc)) for s in S['cal']}
    ev = S['ev300']
    n_scenes = len(set(scene_keys(ds, ev))) if ds in SCENE else len(ev)   # checked now, used by the scorer
    log('  %s draw %d: %d calibration tiles, %d evaluation tiles (EV300) in %d scenes'
        % (ds, draw, len(S['cal']), len(ev), n_scenes))
    Lev = {s: load_tile(S['files_ev'][s], S['k']) for s in ev}
    Hev = {s: pc.hist_of(*Lev[s]) for s in ev}
    sub = subsamples(S, rec)
    grid = np.exp(np.linspace(np.log(W_MIN), np.log(W_MAX), W_STEPS))
    out = dict(ev=ev, P_A=np.stack([conf_of(Hev[s], tau_pub, bg) for s in ev]))
    params, gates = {}, {}
    U = unseen_classes(real)
    for n in BUDGETS:
        cn = cal_subset(S, n)
        tb = pc.fit(sum(Hcal[s] for s in cn), bg)
        Sx = np.concatenate([sub[s][0] for s in cn if s in sub])
        Gx = np.concatenate([sub[s][1] for s in cn if s in sub])
        w, _ = fit_scale(Sx, Gx, bg, nc, NB, grid, 'real', ROUNDS, ROUNDS, verbose=False)
        tc = pc.fit(hist_at(Sx, Gx, w, nc, NB), bg)
        out['P_B_%d' % n] = np.stack([conf_of(Hev[s], tb, bg) for s in ev])
        out['P_C_%d' % n] = np.stack([conf_of(pc.hist_of(*Lev[s], w), tc, bg) for s in ev])
        params[n] = dict(tau_b=list(map(float, tb)), w=list(map(float, w)), tau_c=list(map(float, tc)), cal=cn)
        log('  %s draw %d n=%d: P_B %.2f  P_C %.2f' % (ds, draw, n, land_of(out['P_B_%d' % n].sum(0), real),
                                                       land_of(out['P_C_%d' % n].sum(0), real)))
    nmax = BUDGETS[-1]                         # 200: all of the draw's calibration tiles, as the record fitted them
    if nmax != len(S['cal']) or sorted(params[nmax]['cal']) != sorted(S['cal']):
        raise SystemExit('⛔ G-lev: %s draw %d has %d calibration tiles, the largest budget is %d'
                         % (ds, draw, len(S['cal']), nmax))
    pm = params[nmax]
    gates['lev'] = dict(tau_b=bool(np.allclose(pm['tau_b'], s0['tau_b'])), w=bool(np.allclose(pm['w'], s0['w'])),
                        tau_c=bool(np.allclose(pm['tau_c'], s0['tau_c'])))
    if not all(gates['lev'].values()):
        raise SystemExit('⛔ G-lev: %s draw %d: lever 1/2 at n = %d do not reproduce the record (%s)'
                         % (ds, draw, nmax, gates['lev']))
    tu = pc.fit(zero_rows(sum(Hcal.values()), U), bg)
    tu[U] = S['tau']
    out['P_U'] = np.stack([conf_of(Hev[s], tu, bg) for s in ev])
    params['U'] = dict(classes=U, tau=list(map(float, tu)))
    return out, dict(params=params, gates=gates, real=real, bg=bg, nc=nc, classes=rec['classes'], tau=S['tau'],
                     n_scenes=n_scenes)


def land_of(C, real):
    return float(np.nanmean(iou_batch(C[None])[0][real]))


def cmd_published(a):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for d in DRAWS:
        f = out / ('pub_%s_d%d.npz' % (a.dataset, d))
        if f.exists():
            print('  %s draw %d: published arms done before' % (a.dataset, d))
            continue
        arrs, meta = published_draw(a.dataset, d, a.fair_dir, a.alt_root)
        np.savez_compressed(f, meta=json.dumps(meta), **{k: (np.array(v) if k == 'ev' else v) for k, v in arrs.items()})
        print('  %s draw %d: G-lev ✅ (lever 1 and 2 at n = 200 equal the record)' % (a.dataset, d))
    print('PUBLISHED %s DONE' % a.dataset)


# ============================================================================ training (GPU, or a stand-in on CPU)
def train_residual(nq, tiles, get_bo, get_gt, score_q, qidx, steps, dev, seed, ignore=(), skip=(), log=None):
    """Stage A's loop with a step budget: BCE of each query's fused score against its class mask, one backward per
    query, one optimiser step per tile. `ignore`: classes whose pixels are unlabelled; `skip`: queries not trained
    (their residual rows stay exactly zero)."""
    import torch
    R = pc.make_residual(nq).to(dev)
    opt = torch.optim.Adam(R.parameters(), lr=LR)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seq = []
    while len(seq) < steps:
        seq += list(rng.permutation(len(tiles)))
    ign = np.array([c + 1 for c in ignore], dtype=np.int64)
    hist, tot, cnt, t0, ok_grad = [], 0.0, 0, time.time(), None
    for step, i in enumerate(seq[:steps]):
        bo = get_bo(tiles[i])
        gt = np.array(get_gt(tiles[i]), copy=True)
        if len(ign):
            gt[np.isin(gt, ign)] = 0
        opt.zero_grad(set_to_none=True)
        for q in range(nq):
            if q in skip:
                continue
            P = score_q(bo, R, q)
            g = torch.as_tensor(pc.nearest(gt, tuple(P.shape)), device=P.device)
            m = g > 0
            if not bool(m.any()):
                continue
            y = (g == int(qidx[q]) + 1).float()
            loss = torch.nn.functional.binary_cross_entropy(P.float().clamp(1e-6, 1 - 1e-6)[m], y[m])
            loss.backward()
            tot += float(loss)
            cnt += 1
        if step == 0:
            gd = R.delta.grad
            ok_grad = gd is not None and bool(torch.isfinite(gd).all()) and float(gd.abs().sum()) > 0 \
                and float(R.shared.grad.abs().sum()) > 0
            if not ok_grad:
                raise SystemExit('⛔ G-grad: no finite, nonzero gradient reaches the residual')
        if skip and R.delta.grad is not None:
            R.delta.grad[list(skip)] = 0
        opt.step()
        if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
            hist.append(tot / max(cnt, 1))
            tot, cnt = 0.0, 0
            if log:
                log('      step %d/%d: mean BCE %.5f (%.0f s)' % (step + 1, steps, hist[-1], time.time() - t0))
    with torch.no_grad():
        for q in skip:
            R.delta[q].zero_()
    return R, dict(loss=hist, steps=steps, s_per_step=(time.time() - t0) / max(steps, 1))


class GPU:
    """The published segmentor, the wrapped text path and the training copy, for one dataset config."""

    def __init__(self, ds, config):
        import torch
        sys.path.insert(0, os.getcwd())
        try:
            import segearthov3_segmentor  # noqa: F401
            import custom_datasets        # noqa: F401
            import custom_transforms      # noqa: F401
        except ImportError as e:
            raise SystemExit('⛔ run from inside ~/SegEarth-OV-3 (%s)' % e)
        from mmseg.apis import init_model, inference_model
        from torchvision.transforms import v2
        import context_pad as cp
        self.names = [str(n).lower() for n in cp.class_names(config)]
        self.ms = pc.MAX_SIDE.get(ds, 0)
        self.model = init_model(config, device='cuda', cfg_options={'model.max_side': self.ms} if self.ms else None)
        if not hasattr(self.model, 'last_fused') or int(getattr(self.model, 'max_side', 0) or 0) != self.ms:
            raise SystemExit('⛔ not the instrumented segmentor, or max_side != %d' % self.ms)
        self.inference_model, self.v2, self.torch = inference_model, v2, torch
        self.sam, self.proc = self.model.processor.model, self.model.processor
        self.words = list(self.model.query_words)
        self.qidx = self.model.query_idx.cpu().numpy()
        self.conf_thr = float(self.proc.confidence_threshold)
        for p in self.sam.parameters():
            p.requires_grad_(False)
        self.patch = pc.TextPatch(self.sam.backbone, self.words)
        self.dev = torch.device('cuda')
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            self.txt = [{k: v.detach() for k, v in self.patch.orig([w], device=self.dev).items()} for w in self.words]

    def check_cls(self, S):
        if self.names != [str(c).lower() for c in S['rec']['classes']] or int(self.model.bg_idx) != S['bg'] \
                or abs(float(self.model.prob_thd) - S['tau']) > 1e-9:
            raise SystemExit('⛔ G-cls: config classes %s bg %s tau %s; record %s bg %s tau %s'
                             % (self.names, self.model.bg_idx, self.model.prob_thd, S['rec']['classes'], S['bg'], S['tau']))

    def exact(self, path, grid, R):
        torch = self.torch
        self.patch.R = R
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = self.inference_model(self.model, str(path))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        self.patch.R = None
        return r.seg_logits.data.float()[:, ::grid, ::grid].cpu().numpy(), dt

    def backbone(self, path):
        torch = self.torch
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x = self.proc.transform(self.v2.functional.to_image(pc.load_image(path, self.ms)).to(self.dev)).unsqueeze(0)
            return self.sam.backbone.forward_image(x)

    def score_q(self, bo, R, q):
        with self.torch.autocast(device_type='cuda', dtype=self.torch.bfloat16):
            return pc.surrogate(self.sam, self.proc.find_stage, bo, self.txt[q], R, q, self.conf_thr)


def img_of(s, d):
    for e in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'):
        if (Path(d) / (s + e)).is_file():
            return Path(d) / (s + e)
    raise SystemExit('⛔ no image for %s under %s' % (s, d))


def cmd_train(a):
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('log_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = GPU(a.dataset, a.config)
    torch = G.torch
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    todo = DRAWS if a.draws is None else [int(x) for x in a.draws.split(',')]
    for d in todo:
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        nc, bg, real = S['nc'], S['bg'], S['real']
        G.check_cls(S)
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        tau_pub = np.full(nc, S['tau'])
        if d == todo[0]:                  # G-init once per run: the wrapper at zero residual is the published path
            R0 = pc.make_residual(len(G.words)).to(G.dev)
            agree, lab_n, mx = 0, 0, 0.0
            for s in S['ev300'][:5]:
                L, _ = G.exact(img_of(s, img_ev), S['cs'], R0)
                L = L.astype(np.float16).astype(np.float32)
                z = np.load(S['files_ev'][s])
                m = z['gt'] > 0
                agree += int((L.argmax(0)[m] == z['logits'].astype(np.float32).argmax(0)[m]).sum())
                lab_n += int(m.sum())
                mx = max(mx, float(np.abs(L - z['logits'].astype(np.float32)).max()))
            log('  %s G-init: agreement %.5f, max |delta| %.4f' % (a.dataset, agree / max(lab_n, 1), mx))
            if agree / max(lab_n, 1) < pc.INIT_AGREE or mx > pc.INIT_MAXABS:
                raise SystemExit('⛔ G-init failed')
        cache_gt = lambda s: load_tile(S['files_cal'][s], 1)[1]  # noqa: E731
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        units = [(n, 'n%d' % n) for n in BUDGETS] + [(200, 'U')]
        for ui, (n, tag) in enumerate(units):
            f = out / ('L_%s_d%d_%s.npz' % (a.dataset, d, tag))
            if f.exists() and not a.limit:
                log('  %s draw %d %s: done before' % (a.dataset, d, tag))
                continue
            cn = cal_subset(S, n)[:a.limit] if a.limit else cal_subset(S, n)
            U = unseen_classes(real) if tag == 'U' else []
            skip = [q for q in range(len(G.words)) if int(G.qidx[q]) in U]
            steps = 3 if a.limit else STEPS[n]
            log('  %s draw %d %s: %d tiles, %d steps%s' % (a.dataset, d, tag, len(cn), steps,
                                                         (', unseen %s' % [S['rec']['classes'][c] for c in U]) if U else ''))
            torch.cuda.reset_peak_memory_stats()
            R, info = train_residual(len(G.words), cn, lambda s: G.backbone(img_of(s, img_cal)), cache_gt, G.score_q,
                                     G.qidx, steps, G.dev, seed=SEED * 1000 + d * 10 + ui,
                                     ignore=U, skip=skip, log=log)
            info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            Hc = np.zeros((nc, nc, NB), np.int64)
            for s in cn:
                L, _ = G.exact(img_of(s, img_cal), S['grid'], R)
                _, gt = load_tile(S['files_cal'][s], kc)
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: calibration tile %s scores %s, gt %s' % (s, L.shape, gt.shape))
                Hc += pc.hist_of(L, gt)
            if U:
                tau_L = pc.fit(zero_rows(Hc, U), bg)
                tau_L[U] = S['tau']
            else:
                tau_L = pc.fit(Hc, bg)
            confB, confA, sec = [], [], []
            for s in ev:
                L, dt = G.exact(img_of(s, img_ev), S['grid'], R)
                sec.append(dt)
                _, gt = load_tile(S['files_ev'][s], S['k'])
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
                H = pc.hist_of(L, gt)
                confB.append(conf_of(H, tau_L, bg))
                confA.append(conf_of(H, tau_pub, bg))
            info['exact_s_per_tile'] = float(np.mean(sec))
            info['skip_rows_zero'] = bool(all(float(R.delta[q].abs().sum()) == 0 for q in skip))
            if skip and not info['skip_rows_zero']:
                raise SystemExit('⛔ G-unseen: an unseen query received a residual')
            lB = land_of(np.sum(confB, 0), real)
            log('    %s draw %d %s: L_B %.2f, L_A %.2f (EV %d tiles)' % (a.dataset, d, tag, lB,
                                                                      land_of(np.sum(confA, 0), real), len(ev)))
            if a.limit:
                log('  smoke: s/step %.2f, exact s/tile %.2f, peak %.0f MB' % (info['s_per_step'], info['exact_s_per_tile'],
                                                                              info['peak_mb']))
                n_steps = sum(STEPS[n_] for n_, _ in units)
                n_pass = len(units) * len(S['ev300']) + sum(n_ for n_, _ in units)
                log('  ETA for %s: per draw %d training steps x %.2f s + %d scoring passes x %.2f s = %.1f h; '
                    'x %d draws = %.1f h (other datasets scale with their number of query words)'
                    % (a.dataset, n_steps, info['s_per_step'], n_pass, info['exact_s_per_tile'],
                       (n_steps * info['s_per_step'] + n_pass * info['exact_s_per_tile']) / 3600, len(DRAWS),
                       len(DRAWS) * (n_steps * info['s_per_step'] + n_pass * info['exact_s_per_tile']) / 3600))
                return
            torch.save(R.state_dict(), out / ('R_%s_d%d_%s.pt' % (a.dataset, d, tag)))
            np.savez_compressed(f, ev=np.array(ev), L_B=np.stack(confB), L_A=np.stack(confA),
                                meta=json.dumps(dict(info=info, tau=list(map(float, tau_L)), cal=cn, unseen=U,
                                                     words=G.words)))
    log('TRAIN %s DONE' % a.dataset)


def cmd_cross(a):
    """Prompts learned on --src (draw d, n = 200) scored on --tgt's EV300 of draw d at the published tau."""
    from fair_eval import load_tile
    import torch
    out = Path(a.out).expanduser()
    G = GPU(a.tgt, a.config)
    img_ev = Path(a.img_ev).expanduser()
    for d in DRAWS:
        f = out / ('X_%s_to_%s_d%d.npz' % (a.src, a.tgt, d))
        if f.exists():
            continue
        src_meta = json.loads(str(np.load(out / ('L_%s_d%d_n200.npz' % (a.src, d)))['meta']))
        if src_meta['words'] != G.words:
            raise SystemExit('⛔ G-xwords: %s and %s use different query words' % (a.src, a.tgt))
        R = pc.make_residual(len(G.words)).to(G.dev)
        R.load_state_dict(torch.load(out / ('R_%s_d%d_n200.pt' % (a.src, d)), map_location=G.dev))
        S = pc.selection(a.tgt, a.fair_dir, a.alt_root, draw=d)
        G.check_cls(S)
        tau_pub = np.full(S['nc'], S['tau'])
        conf = []
        for s in S['ev300']:
            L, _ = G.exact(img_of(s, img_ev), S['grid'], R)
            _, gt = load_tile(S['files_ev'][s], S['k'])
            if L.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
            conf.append(conf_of(pc.hist_of(L, gt), tau_pub, S['bg']))
        np.savez_compressed(f, ev=np.array(S['ev300']), L_X=np.stack(conf))
        print('  %s -> %s draw %d: L_X %.2f' % (a.src, a.tgt, d, land_of(np.sum(conf, 0), S['real'])), flush=True)
    print('CROSS %s -> %s DONE' % (a.src, a.tgt))


# ============================================================================ score
def load_units(d):
    d = Path(d).expanduser()
    R = {}
    for ds in DATASETS:
        pubs = [d / ('pub_%s_d%d.npz' % (ds, k)) for k in DRAWS]
        if not all(p.is_file() for p in pubs):
            continue
        draws = []
        for k, p in zip(DRAWS, pubs):
            z = dict(np.load(p))
            meta = json.loads(str(z.pop('meta')))
            unit = dict(pub=z, meta=meta, L={})
            for tag in ['n%d' % n for n in BUDGETS] + ['U']:
                f = d / ('L_%s_d%d_%s.npz' % (ds, k, tag))
                if f.is_file():
                    zz = dict(np.load(f))
                    if list(zz['ev']) != list(z['ev']):
                        raise SystemExit('⛔ %s draw %d %s: evaluation tiles differ from the published arms' % (ds, k, tag))
                    unit['L'][tag] = zz
            for src, tgt in CROSS:
                f = d / ('X_%s_to_%s_d%d.npz' % (src, tgt, k))
                if tgt == ds and f.is_file():
                    unit['X_' + src] = dict(np.load(f))
            draws.append(unit)
        R[ds] = draws
    return R


def diff_ci(ds, draws, arm_a, arm_b, classes):
    """Mean over draws of land(arm_a) - land(arm_b) over `classes`, and a 95% scene-bootstrap interval (draw-paired)."""
    est, boots = [], []
    for k, u in enumerate(draws):
        A, Bm = arm_a(u), arm_b(u)
        if A is None or Bm is None:
            return None
        ev = list(u['pub']['ev'])
        W = boot_weights(scene_keys(ds, ev), DRAWS[k])
        ca = np.einsum('bt,tij->bij', W, A.astype(float))
        cb = np.einsum('bt,tij->bij', W, Bm.astype(float))
        da = np.nanmean(iou_batch(ca)[:, classes], 1) - np.nanmean(iou_batch(cb)[:, classes], 1)
        est.append(da[0])
        boots.append(da)
    bt = np.mean(boots, 0)
    return float(np.mean(est)), float(np.percentile(bt[1:], 2.5)), float(np.percentile(bt[1:], 97.5))


def cmd_score(a):
    R = load_units(a.dir)
    res = {}
    for ds, draws in R.items():
        real = draws[0]['meta']['real']
        U = unseen_classes(real)
        seen = [c for c in real if c not in U]
        r = dict(curve={}, full={})
        for n in BUDGETS:
            t = 'n%d' % n
            g = lambda key: (lambda u: u['L'][t][key] if t in u['L'] else None)  # noqa: E731
            r['curve'][n] = dict(
                LB_PB=diff_ci(ds, draws, g('L_B'), lambda u: u['pub']['P_B_%d' % n], real),
                LB_PC=diff_ci(ds, draws, g('L_B'), lambda u: u['pub']['P_C_%d' % n], real),
                PB_PA=diff_ci(ds, draws, lambda u: u['pub']['P_B_%d' % n], lambda u: u['pub']['P_A'], real),
                LA_PA=diff_ci(ds, draws, g('L_A'), lambda u: u['pub']['P_A'], real),
                LB=float(np.mean([land_of(u['L'][t]['L_B'].sum(0), real) for u in draws])) if all(t in u['L'] for u in draws) else None,
                PB=float(np.mean([land_of(u['pub']['P_B_%d' % n].sum(0), real) for u in draws])),
                PC=float(np.mean([land_of(u['pub']['P_C_%d' % n].sum(0), real) for u in draws])))
            allc = list(range(draws[0]['meta']['nc']))
            r['full'][n] = diff_ci(ds, draws, g('L_B'), lambda u: u['pub']['P_C_%d' % n], allc)
        gu = lambda u: u['L']['U']['L_B'] if 'U' in u['L'] else None  # noqa: E731
        r['unseen'] = dict(classes=[draws[0]['meta']['classes'][c] for c in U],
                           unseen=diff_ci(ds, draws, gu, lambda u: u['pub']['P_U'], U),
                           seen=diff_ci(ds, draws, gu, lambda u: u['pub']['P_U'], seen))
        for src, tgt in CROSS:
            if tgt == ds:
                r['cross_from_' + src] = diff_ci(ds, draws, lambda u: u.get('X_' + src, {}).get('L_X'),
                                                 lambda u: u['pub']['P_A'], real)
        r['per_class'] = {}
        for n in (25, 200):
            t = 'n%d' % n
            r['per_class']['LB_PC_%d' % n] = per_class(
                draws, lambda u: u['L'][t]['L_B'] if t in u['L'] else None, lambda u: u['pub']['P_C_%d' % n])
        r['per_class']['U'] = per_class(draws, gu, lambda u: u['pub']['P_U'])
        cost = [json.loads(str(u['L'][t]['meta']))['info'] for u in draws for t in u['L']
                if 'info' in json.loads(str(u['L'][t]['meta']))]
        r['cost'] = dict(s_per_step=float(np.mean([c['s_per_step'] for c in cost])) if cost else None,
                         exact_s_per_tile=float(np.mean([c['exact_s_per_tile'] for c in cost])) if cost else None,
                         peak_mb=float(np.max([c['peak_mb'] for c in cost])) if cost else None, units=len(cost))
        r['classes'] = draws[0]['meta']['classes']
        r['unseen_idx'] = U
        r['real'] = real
        res[ds] = r
    P = predictions(res)
    write_scorecard(res, P, a.md)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=st, prediction=p, measured=m,
                                                                           ok=o) for k, st, p, m, o in P]), indent=1))


def predictions(res):
    ds = [d for d in DATASETS if d in res]
    def ci_pos(x): return x is not None and x[1] > 0  # noqa: E704
    c25 = {d: res[d]['curve'][25]['LB_PC'] for d in ds}
    c200 = {d: res[d]['curve'][200]['LB_PC'] for d in ds}
    c5 = {d: res[d]['curve'][5]['LB_PB'] for d in ds}
    un = {d: res[d]['unseen']['unseen'] for d in ds}
    fmt = lambda v: ', '.join('%s %s' % (d, ('%+.2f [%+.2f, %+.2f]' % x) if x else 'missing') for d, x in v.items())  # noqa: E731
    xs = {'%s→%s' % (s, t): res[t].get('cross_from_' + s) for s, t in CROSS if t in res}
    return [
        ('B1', '⭐', 'with 25 labelled tiles, learned prompts + τ beat both levers fitted on the same 25: L_B − P_C > 0 with '
         'its scene interval > 0 on ≥ 3 of 5', fmt(c25), sum(ci_pos(x) for x in c25.values()) >= 3),
        ('B2', '', 'with 5 tiles they do no harm: L_B − P_B ≥ 0 on ≥ 3 of 5', fmt(c5),
         sum(x is not None and x[0] >= 0 for x in c5.values()) >= 3),
        ('B3', '⭐', 'the open vocabulary survives: on classes never labelled, L − P ≥ %.1f on ≥ 4 of 5' % UNSEEN_HARM,
         fmt(un), sum(x is not None and x[0] >= UNSEEN_HARM for x in un.values()) >= 4),
        ('B4', '', 'Stage A replicates over three draws: at 200 tiles L_B − P_C > 0 with interval > 0 on ≥ 3 of 5', fmt(c200),
         sum(ci_pos(x) for x in c200.values()) >= 3),
        ('X', '', 'zero target labels across domains (Potsdam ↔ Vaihingen): prompts learned on one beat the published prompts '
         'on the other at the published τ, both directions', fmt(xs), all(x is not None and x[0] > 0 for x in xs.values())
         and len(xs) == 2)]


def branch(ok):
    lines = []
    if ok['B1']:
        lines.append('B1 ✅: learned prompts pay with 25 labelled tiles, beyond both levers. Next (Stage C, its own '
                     'pre-registration): a supervised student and student fusion at equal labels on the same tiles, '
                     'then the method write-up.')
    elif ok['B4']:
        lines.append('B1 ⛔ B4 ✅: the gain needs about 200 labelled tiles, where a supervised student is already stronger '
                     '(STUDENT_RESULTS.md). Reported as a section of the audit (what labels buy when spent on prompts), '
                     'not as a method paper; Stage C is not built.')
    else:
        lines.append('B1 ⛔ B4 ⛔: Stage A\'s 200-tile gain does not hold over three draws with intervals. Reported as '
                     'failed; learned concept prompts are CLOSED (no other parameterisation, schedule or loss is tried).')
    lines.append('B3 %s: %s' % ('✅' if ok['B3'] else '⛔', 'classes never labelled are not harmed; the method keeps its open '
                 'vocabulary.' if ok['B3'] else 'learned prompts harm classes that were never labelled; any write-up is '
                 'closed-vocabulary and says so.'))
    lines.append('X %s: %s' % ('✅' if ok['X'] else '⛔', 'prompts transfer across the ISPRS pair (zero target labels).'
                               if ok['X'] else 'prompts must be learned on the target domain (as S2 and the word rule '
                               'predicted); reported as the cross-domain arm, with no transfer claim.'))
    return lines


def per_class(draws, arm_a, arm_b):
    """Mean over draws of per-class IoU(arm_a) - IoU(arm_b), point estimates (NaN where a class is absent)."""
    rows = []
    for u in draws:
        A, Bm = arm_a(u), arm_b(u)
        if A is None or Bm is None:
            return None
        rows.append(iou_batch(A.sum(0)[None])[0] - iou_batch(Bm.sum(0)[None])[0])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # a class absent from every draw: NaN -> None
        m = np.nanmean(np.array(rows), 0)
    return [float(x) if np.isfinite(x) else None for x in m]


def write_scorecard(res, P, md):
    ok = {k: o for k, _, _, _, o in P}
    L = ['# Learned concept prompts, Stage B: scorecard (prereg/predict_prompt_stageb.md)', '',
         'Generated by `scripts/prompt_stageb.py score`. Land-cover (real-class) mIoU differences, mean of three recorded '
         'draws, 95%% scene-bootstrap intervals (draw-paired, %d resamples). P = published prompts, L = learned prompts; '
         '_B: per-class τ fitted on the n labelled tiles; _C: per-class scale + τ fitted on the same tiles; _A: published τ.'
         % B_BOOT, '', '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, '✅' if o else '⛔') for k, st, p, m, o in P]
    L += ['', '**Branches:**', ''] + ['- ' + b for b in branch(ok)]
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % x) if x else '—'  # noqa: E731
    for ds, r in res.items():
        L += ['', '## %s' % ds, '', '| n | P_B | P_C | L_B | L_B − P_B | L_B − P_C | full: L_B − P_C | P_B − P_A | L_A − P_A |',
              '|---|---|---|---|---|---|---|---|---|']
        for n in BUDGETS:
            c = r['curve'][n]
            L.append('| %d | %.2f | %.2f | %s | %s | %s | %s | %s | %s |' % (
                n, c['PB'], c['PC'], ('%.2f' % c['LB']) if c['LB'] is not None else '—', f(c['LB_PB']), f(c['LB_PC']),
                f(r['full'][n]), f(c['PB_PA']), f(c['LA_PA'])))
        u = r['unseen']
        L += ['', 'Unseen classes (%s), n = 200, published τ on them: L − P unseen %s; seen %s.'
              % (', '.join(u['classes']), f(u['unseen']), f(u['seen']))]
        for k, v in r.items():
            if k.startswith('cross_from_'):
                L.append('Cross-domain from %s (zero %s labels, published τ): L − P %s.' % (k[11:], ds, f(v)))
        pcl = r['per_class']
        g = lambda v, c: ('%+.2f' % v[c]) if v is not None and v[c] is not None else '—'  # noqa: E731
        L += ['', 'Per-class IoU differences (mean of three draws; * = catch-all, † = unseen class in the unseen unit):', '',
              '| class | L_B − P_C, n = 25 | L_B − P_C, n = 200 | unseen unit: L − P |', '|---|---|---|---|']
        for c, name in enumerate(r['classes']):
            mark = ('*' if c not in r['real'] else '') + ('†' if c in r['unseen_idx'] else '')
            L.append('| %s%s | %s | %s | %s |' % (name, mark, g(pcl['LB_PC_25'], c), g(pcl['LB_PC_200'], c), g(pcl['U'], c)))
        co = r['cost']
        if co['units']:
            L += ['', 'Cost (%d trained units): %.2f s per training step, %.2f s per tile scored (published pipeline), '
                  'peak %.0f MB.' % (co['units'], co['s_per_step'], co['exact_s_per_tile'], co['peak_mb'])]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if md:
        Path(md).parent.mkdir(parents=True, exist_ok=True)
        Path(md).write_text(txt)


# ============================================================================ self-test (CPU)
def selftest(a):
    import subprocess
    import torch
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    check(unseen_classes([1, 2, 3, 4, 5, 6]) == [2, 5] and unseen_classes([0, 1, 2, 3, 4]) == [1, 4]
          and unseen_classes(list(range(17))) == [1, 4, 7, 10, 13, 16],
          'unseen classes: every third real class from the second (LoveDA road, forest; ISPRS building, car)')
    rng = np.random.default_rng(0)
    # confusions are additive over tiles; iou_batch equals tau_oracle.per_class_iou
    from tau_oracle import confusion_at, per_class_iou
    Hs = [rng.integers(0, 30, (4, 4, NB)) for _ in range(5)]
    taus = rng.uniform(0, 0.5, 4)
    Cs = [conf_of(h, taus, 0) for h in Hs]
    Ct = confusion_at(np.sum(Hs, 0).astype(np.int64), taus, 0, NB)
    check(np.array_equal(np.sum(Cs, 0), Ct) and np.allclose(iou_batch(Ct[None])[0], per_class_iou(Ct), equal_nan=True),
          'per-tile confusions add up to the confusion of the summed histogram; batched IoU = per_class_iou')
    # bootstrap: row 0 is the point estimate; scenes resampled as units
    W = boot_weights(['a', 'a', 'b', 'c'], 0, B=200)
    check(np.all(W[0] == 1) and np.all(W[:, 0] == W[:, 1]) and abs(W.sum(1).mean() - 4) < 0.6,
          'scene bootstrap: identity first, tiles of one scene move together')
    # fair_eval itself on fake caches -> our published arms reproduce its lever 1 and 2 at n = 200 exactly
    from stage0_ceiling import synth_records
    tmp = Path(tempfile.mkdtemp(prefix='promptb_'))
    keep = (pc.N_EV, pc.N_PEEK)
    try:
        pc.N_EV, pc.N_PEEK = 20, 10
        fair0 = synth_records(tmp, np.random.default_rng(5), 1.0, tiles=60)
        fair = tmp / 'fair_fe'
        fair.mkdir()
        rec0 = json.loads((Path(fair0) / 'd1_SegEarth-OV3.json').read_text())
        for f in sorted(Path(rec0['cache']).glob('d1_t*.npz')):         # unequal class scales, so that w != 1
            z = dict(np.load(f))
            z['logits'] = (z['logits'].astype(np.float32) * np.array([1.0, 0.55, 1.0, 1.6])[:, None, None]).clip(0, 1) \
                .astype(np.float16)
            np.savez_compressed(f, **z)
        global BUDGETS, STEPS
        keepb = (BUDGETS, STEPS)
        BUDGETS, STEPS = [5, 25], {5: 3, 25: 3}           # the fake record calibrates on 25 tiles: 25 stands for 200
        cmd = [sys.executable, str(REPO / 'scripts' / 'fair_eval.py'), '--cache', rec0['cache'], '--name', 'SegEarth-OV3',
               '--dataset', 'd1', '--tau', '0.3', '--grid-stride', '2', '--calib', '25', '--json',
               str(fair / 'd1_SegEarth-OV3.json')]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
        check(r.returncode == 0, 'fair_eval.py runs on the fake caches (it writes the record)')
        rec = json.loads((fair / 'd1_SegEarth-OV3.json').read_text())
        rec['real'] = rec0['real']
        (fair / 'd1_SegEarth-OV3.json').write_text(json.dumps(rec))
        S = pc.selection('d1', str(fair), None, draw=0)
        check(len(S['cal']) == 25 and len(cal_subset(S, 5)) == 5 and set(cal_subset(S, 5)) <= set(cal_subset(S, 25))
              and not set(S['cal']) & set(S['ev300']), 'nested calibration subsets (5 inside 25), disjoint from EV300')
        S1 = pc.selection('d1', str(fair), None, draw=1)
        check(cal_subset(S1, 5) != cal_subset(S, 5) and S1['ev300'] != S['ev300'],
              'draws 0 and 1 give different subsets and evaluation tiles')
        ws, lev = [], []
        for d in DRAWS:
            try:
                arrs, meta = published_draw('d1', d, str(fair), None, log=lambda *x: None)
                lev.append(all(meta['gates']['lev'].values()))
                ws.append(meta['params'][25]['w'])
                shapes_ok = all(arrs[k].shape == (len(arrs['ev']), S['nc'], S['nc'])
                                for k in arrs if k != 'ev')
            except SystemExit as e:
                print('   ', e)
                lev.append(False)
                shapes_ok = False
        check(all(lev) and shapes_ok and any(abs(x - 1) > 0.05 for w_ in ws for x in w_),
              'G-lev: published_draw reproduces fair_eval\'s tau_b, w and tau_c exactly on all three draws '
              '(w %s)' % [np.round(w_, 2).tolist() for w_ in ws])
        rec_bad = json.loads((fair / 'd1_SegEarth-OV3.json').read_text())
        rec_bad['seeds'][1]['w'] = [x * 1.1 for x in rec_bad['seeds'][1]['w']]
        (fair / 'd1_SegEarth-OV3.json').write_text(json.dumps(rec_bad))
        try:
            published_draw('d1', 1, str(fair), None, log=lambda *x: None)
            caught = False
        except SystemExit as e:
            caught = 'G-lev' in str(e)
        check(caught, 'G-lev stops a draw whose recorded scale differs')
    finally:
        BUDGETS, STEPS = keepb
        pc.N_EV, pc.N_PEEK = keep
        shutil.rmtree(tmp, ignore_errors=True)
    # training loop with a stand-in model: skipped queries stay zero, ignored pixels carry no loss, loss falls
    Wm = torch.randn(pc.D_FEAT, 16) / 16

    class Mock:
        def forward_grounding(self, backbone_out, find_input, find_target, geometric_prompt):
            lf = backbone_out['language_features']
            v = backbone_out['language_mask'].bool().logical_not().reshape(-1)
            t = lf[:, 0][v].mean(0) @ Wm
            sem = torch.einsum('c,chw->hw', t, backbone_out['img'])[None, None]
            return dict(presence_logit_dec=t[:1].reshape(1, 1) * 0 + 3.0, pred_logits=torch.full((1, 200, 1), -9.0),
                        semantic_seg=sem, pred_masks=torch.zeros(1, 200, 8, 8))

        def _get_dummy_prompt(self):
            return None
    mask = torch.zeros(1, pc.T_TOKENS, dtype=torch.bool)
    mask[0, 4:] = True
    txt = [dict(language_features=torch.randn(pc.T_TOKENS, 1, pc.D_FEAT), language_mask=mask,
                language_embeds=torch.zeros(pc.T_TOKENS, 1, 1024)) for _ in range(3)]
    imgs = {i: torch.randn(16, 8, 8) for i in range(6)}
    gts = {i: rng.integers(1, 4, (8, 8)) for i in range(6)}
    mock = Mock()
    sq = lambda bo, R, q: pc.surrogate(mock, None, dict(img=bo), txt[q], R, q, 0.5)  # noqa: E731
    R1, info1 = train_residual(3, list(range(6)), lambda i: imgs[i], lambda i: gts[i], sq, np.array([0, 1, 2]), 120,
                               torch.device('cpu'), seed=1, ignore=[2], skip=[2])
    check(float(R1.delta[2].abs().sum()) == 0 and float(R1.delta[0].abs().sum()) > 0,
          'unseen query: its residual stays exactly zero while the others learn')
    check(info1['loss'][-1] < info1['loss'][0], 'training lowers the loss (%.3f -> %.3f)' % (info1['loss'][0], info1['loss'][-1]))
    R2, _ = train_residual(3, list(range(6)), lambda i: imgs[i], lambda i: gts[i], sq, np.array([0, 1, 2]), 5,
                           torch.device('cpu'), seed=1)
    R3, _ = train_residual(3, list(range(6)), lambda i: imgs[i], lambda i: gts[i], sq, np.array([0, 1, 2]), 5,
                           torch.device('cpu'), seed=1)
    check(torch.equal(R2.delta, R3.delta), 'training is deterministic for a fixed seed (CPU)')
    # the scorer on synthetic units
    tmp = Path(tempfile.mkdtemp(prefix='promptbs_'))
    try:
        nc, bg = 4, 0
        real = [1, 2, 3]
        meta = dict(params={}, gates={}, real=real, bg=bg, nc=nc, classes=['bg', 'a', 'b', 'c'], tau=0.3)

        def confs(level, seed):
            r_ = np.random.default_rng(seed)
            out = np.zeros((12, nc, nc), np.int64)
            for t in range(12):
                for c in range(nc):
                    out[t, c, c] = 100 + level
                    out[t, c, (c + 1) % nc] = 20 + r_.integers(0, 5)
            return out
        ev = np.array(['potsdam_t%02d' % t for t in range(12)])
        for ds in DATASETS:
            for k in DRAWS:
                pubd = dict(ev=ev, P_A=confs(0, k), P_U=confs(0, k))
                for n in BUDGETS:
                    pubd['P_B_%d' % n] = confs(5, k)
                    pubd['P_C_%d' % n] = confs(10, k)
                np.savez_compressed(tmp / ('pub_%s_d%d.npz' % (ds, k)), meta=json.dumps(meta), **pubd)
                for n in BUDGETS:
                    np.savez_compressed(tmp / ('L_%s_d%d_n%d.npz' % (ds, k, n)), ev=ev, L_B=confs(40 if n >= 25 else 3, k),
                                        L_A=confs(30, k), meta=json.dumps(dict(info=dict(
                                            s_per_step=1.0, exact_s_per_tile=0.5, peak_mb=100.0 + n))))
                np.savez_compressed(tmp / ('L_%s_d%d_U.npz' % (ds, k)), ev=ev, L_B=confs(1, k), L_A=confs(1, k), meta='{}')
        for k in DRAWS:
            np.savez_compressed(tmp / ('X_potsdam_to_vaihingen_d%d.npz' % k), ev=ev, L_X=confs(-30, k))
            np.savez_compressed(tmp / ('X_vaihingen_to_potsdam_d%d.npz' % k), ev=ev, L_X=confs(8, k))
        SCENE_keep = dict(SCENE)
        for ds in DATASETS:
            SCENE[ds] = dict(scene_re=r'(t\d)')
        cmd_score(argparse.Namespace(dir=str(tmp), md=str(tmp / 'S.md'), json=str(tmp / 'S.json')))
        SCENE.update(SCENE_keep)
        txt = (tmp / 'S.md').read_text()
        row = lambda k: [ln for ln in txt.splitlines() if ln.startswith('| %s |' % k)][0]  # noqa: E731
        check(row('B1').rstrip().endswith('✅ |') and row('B2').rstrip().endswith('⛔ |') and
              row('B3').rstrip().endswith('✅ |') and row('X').rstrip().endswith('⛔ |'),
              'scorer: B1 ✅ (learned > scale at 25), B2 ⛔ (below lever 1 at 5), B3 ✅ (unseen +), X ⛔ (one direction loses)')
        check('| a | +' in txt and 'Cost (15 trained units): 1.00 s per training step, 0.50 s per tile' in txt
              and 'peak 300 MB' in txt and txt.count('B1 ✅: learned prompts pay with 25') == 1,
              'scorer: per-class table, cost line and the generated branch')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('PROMPT-STAGEB-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('published')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--out', required=True)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sub.add_parser('train')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--draws', default=None)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sub.add_parser('cross')
    p.add_argument('--src', required=True)
    p.add_argument('--tgt', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sub.add_parser('score')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    {'selftest': selftest, 'published': cmd_published, 'train': cmd_train, 'cross': cmd_cross, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
