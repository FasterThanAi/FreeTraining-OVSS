"""Fine-tuned SAM 3 at equal labels (prereg/predict_sam3_finetune.md).

The reviewer's question: instead of fusing a small student, why not fine-tune SAM 3 itself on the same labelled tiles?
Builds on Stage B / C (scripts/prompt_stageb.py, prompt_stagec.py): the same draws, the same nested calibration
subsets (Stage B's cal_subset), the same EV300 evaluation tiles, the same tile order in training, the same objective
(BCE of each query's fused score against its class mask, labelled pixels), the same step budget and the same tau refit.
Only WHAT is trained changes: Stage B trained ~8k prompt numbers; here SAM 3's own weights are trained.

Arms (per dataset, recorded draw d in 0-2):
  FT(n)    n = 5 / 25 / 200 (then 50 / 100): every weight after the two encoders is trained -- the vision neck, the
           fusion encoder, the decoder, the segmentation head, the scoring head, the geometry encoder (40.5M of
           SAM 3's 840.5M parameters). The ViT trunk (446M) and the text encoder (354M) stay frozen: full fine-tuning
           with AdamW needs ~14 GB for weights, gradients and optimiser state alone, more than the 16 GB card leaves.
  FTE(25)  FT plus the top 8 of the 32 ViT blocks, with SAM 3's layer-wise learning-rate decay (0.9 per block).
  FTU      n = 200 with a fixed third of the real classes never labelled (Stage B's unseen unit): what fine-tuning
           does to classes nobody labelled (the open vocabulary).
  H        draw 0, n = 25, descriptive hindsight: learning rate x0.25 and x4, and 4x the steps; the best is chosen
           on the evaluation tiles (peeking), an upper bound for "a better-tuned fine-tune".
Recipe = SAM 3's released few-shot fine-tuning config (sam3/train/configs/roboflow_v100/
roboflow_v100_full_ft_100_images.yaml): AdamW, lr 8e-5 for everything outside the backbone, 2.5e-5 for the vision
backbone (here: neck, and the top blocks scaled by 0.9^(31 - block)), weight decay 0.1 (0 on biases and norms),
inverse-square-root schedule with warmup 20, cooldown 20, timescale 20 (InverseSquareRootParamScheduler), gradient
clip 0.1, bf16 autocast, dropout 0.1 / drop-path 0.1 active in the trained modules. Their DETR matching losses are
not used: the segmentor decides from the fused per-class score, and the objective is Stage B's on that score, so
FT and the learned prompts differ only in what is trained. The model stays in eval mode structurally (no one-to-many
queries or auxiliary outputs), with dropout switched on in the trained modules only.

SCORING never uses the training copy: the published segmentor runs end to end (mmseg inference_model) with the
fine-tuned weights in place. After every unit the original weights are copied back and checked (G-restore).

    python scripts/sam3_finetune.py selftest                                                     # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3_finetune.py timing --dataset loveda \\
        --config configs/cfg_loveda.py --img-cal CAL                                  # GPU, calibration tiles only
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3_finetune.py train --dataset loveda --units n25 \\
        --config configs/cfg_loveda.py --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft    # GPU
    python scripts/sam3_finetune.py card --dir ~/fable_outputs/sam3ft --md results/sam3ft/SCORECARD.md --json ...
"""
import argparse
import contextlib
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc  # noqa: E402
import prompt_stageb as sb   # noqa: E402

REPO = pc.REPO
DATASETS = pc.DATASETS
DRAWS = [0, 1, 2]
SEED = 0
# ---- SAM 3's released few-shot fine-tuning recipe (roboflow_v100_full_ft_100_images.yaml, lr_scale 0.1)
LR_T, LR_V, WD, CLIP = 8e-5, 2.5e-5, 0.1, 0.1
WARM, COOL, TSCALE = 20, 20, 20
LRD, DEPTH, TOP = 0.9, 32, 8
# ---- Stage B's step budget and unit order (the tile order of a unit uses Stage B's seed for the same unit)
STEPS = dict(sb.STEPS)                    # 5: 250, 25: 250, 50: 500, 100: 1000, 200: 1000
SB_UNITS = ['n%d' % n for n in sb.BUDGETS] + ['U']
HIND = {'Hlr025': (0.25, None), 'Hlr4': (4.0, None), 'Hs1000': (1.0, 1000)}
MAIN, CURVE = [5, 25, 200], [50, 100]
UNSEEN_HARM = -0.5
TRAINED = ['backbone.vision_backbone.convs', 'transformer', 'segmentation_head', 'dot_prod_scoring',
           'geometry_encoder']
PCD = Path('~/outputs/promptc').expanduser()
SEED_OFFSET = int(os.environ.get('SAM3FT_SEED_OFFSET', '0'))   # 0 = the recorded seeds (prereg/predict_seed2.md)
PBD = Path('~/outputs/promptb').expanduser()
LCD = Path('~/fable_outputs/label_curve').expanduser()


# ============================================================================ pure pieces
def sched(step, total):
    """SAM 3's InverseSquareRootParamScheduler (sam3/train/optim/schedulers.py) as a multiplier of the base lr, for
    optimiser step `step` = 1..total (their step count, shifted by one so the first update is not zero)."""
    s = float(step)
    f = 1.0
    if WARM < s:
        f = f / math.sqrt((s + TSCALE - WARM) / TSCALE)
    if WARM:
        f = f * min(1.0, s / WARM)
    if COOL:
        f = f * min(1.0, (total + 1 - s) / COOL)
    return f


def unit_spec(tag):
    """tag -> (n, steps, lr multiplier, top blocks trained, unseen unit, Stage B unit whose tile order is used)."""
    if tag.startswith('n'):
        n = int(tag[1:])
        return dict(n=n, steps=STEPS[n], lr=1.0, top=0, unseen=False, sb_unit='n%d' % n)
    if tag == 'U':
        return dict(n=200, steps=STEPS[200], lr=1.0, top=0, unseen=True, sb_unit='U')
    if tag == 'U25':    # prereg/predict_sam3ft_anchor25.md: FT(25)'s tiles, order and seed, a third never labelled
        return dict(n=25, steps=STEPS[25], lr=1.0, top=0, unseen=True, sb_unit='n25')
    if tag == 'E25':
        return dict(n=25, steps=STEPS[25], lr=1.0, top=TOP, unseen=False, sb_unit='n25')
    if tag in HIND:
        m, st = HIND[tag]
        return dict(n=25, steps=st or STEPS[25], lr=m, top=0, unseen=False, sb_unit='n25')
    raise SystemExit('⛔ unknown unit %s' % tag)


def tile_seq(n_tiles, steps, seed):
    """Stage B's training order (train_residual): permutations of the tiles, concatenated, cut at `steps`."""
    rng = np.random.default_rng(seed)
    seq = []
    while len(seq) < steps:
        seq += list(rng.permutation(n_tiles))
    return seq[:steps]


def sb_seed(d, sb_unit):
    return SEED * 1000 + d * 10 + SB_UNITS.index(sb_unit)


def is_no_decay(name, mod_cls):
    return name.endswith('.bias') or 'Norm' in mod_cls


def block_scale(b):
    """SAM 3's layer_decay_param_modifier for trunk block b: layer id b + 1, scale 0.9 ** (32 - (b + 1))."""
    return LRD ** (DEPTH - (b + 1))


# ============================================================================ torch pieces
def param_groups(sam, top):
    """AdamW groups: (lr, weight decay) per SAM 3's recipe. Returns the groups and the list of trained parameters."""
    owner = {}
    for mn, m in sam.named_modules():
        for pn, _ in m.named_parameters(recurse=False):
            owner[(mn + '.' + pn) if mn else pn] = type(m).__name__
    groups, trained = {}, []
    blocks = {'backbone.vision_backbone.trunk.blocks.%d.' % b: b for b in range(DEPTH - top, DEPTH)}
    for name, p in sam.named_parameters():
        lr = None
        if any(name.startswith(t + '.') for t in TRAINED):
            lr = LR_V if name.startswith('backbone.') else LR_T
        else:
            for pre, b in blocks.items():
                if name.startswith(pre):
                    lr = LR_V * block_scale(b)
        if lr is None:
            continue
        wd = 0.0 if is_no_decay(name, owner.get(name, '')) else WD
        groups.setdefault((lr, wd), []).append(p)
        trained.append((name, p))
    return [dict(params=v, lr=k[0], base=k[0], weight_decay=k[1]) for k, v in sorted(groups.items())], trained


def set_dropout(sam, top, on):
    """Dropout / drop-path on in the trained modules only (the model stays in eval mode structurally)."""
    pre = tuple(t + '.' for t in TRAINED) + tuple('backbone.vision_backbone.trunk.blocks.%d.' % b
                                                   for b in range(DEPTH - top, DEPTH))
    k = 0
    for name, m in sam.named_modules():
        if type(m).__name__ in ('Dropout', 'DropPath') and (name + '.').startswith(pre):
            m.train(on)
            k += 1
    return k


def leafify(x, leaves, roots):
    """Replace every tensor that carries a gradient path by a detached leaf (so each query's backward stops at the
    backbone output); `roots` / `leaves` collect the pairs for one backward through the backbone afterwards."""
    import torch
    if torch.is_tensor(x):
        if x.requires_grad:
            lf = x.detach().requires_grad_(True)
            roots.append(x)
            leaves.append(lf)
            return lf
        return x
    if isinstance(x, dict):
        return {k: leafify(v, leaves, roots) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(leafify(v, leaves, roots) for v in x)
    return x


def backbone_backward(leaves, roots):
    import torch
    pairs = [(r, lf.grad) for r, lf in zip(roots, leaves) if lf.grad is not None]
    if pairs:
        torch.autograd.backward([r for r, _ in pairs], [g.to(r.dtype) for r, g in pairs])
    return len(pairs)


def snapshot(trained):
    return {n: p.detach().to('cpu', copy=True) for n, p in trained}


def restore(trained, snap):
    import torch
    with torch.no_grad():
        for n, p in trained:
            p.copy_(snap[n].to(p.device))
    return all(bool(torch.equal(p.detach().cpu(), snap[n])) for n, p in trained)


def train_ft(G, tiles, img_dir, get_gt, spec, seed, ignore=(), skip=(), log=None, steps=None):
    """Fine-tune SAM 3 in place on `tiles`. Stage B's loop (one optimiser step per tile, every query's BCE on its
    fused score, labelled pixels) with SAM 3's optimiser, schedule and clip."""
    import torch
    sam = G.sam
    groups, trained = param_groups(sam, spec['top'])
    for _, p in trained:
        p.requires_grad_(True)
    nd = set_dropout(sam, spec['top'], True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    torch.manual_seed(seed)
    steps = steps or spec['steps']
    seq = tile_seq(len(tiles), steps, seed)
    ign = np.array([c + 1 for c in ignore], dtype=np.int64)
    R0 = pc.make_residual(len(G.words)).to(G.dev)
    for p in R0.parameters():
        p.requires_grad_(False)
    qs = [q for q in range(len(G.words)) if q not in skip]
    hist, tot, cnt, t0, gnorms = [], 0.0, 0, time.time(), []
    first, n_empty = None, 0
    try:
        for step, i in enumerate(seq):
            f = sched(step + 1, steps)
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
            bol = leafify(bo, leaves, roots)
            nq = 0
            for q in qs:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    P = pc.surrogate(sam, G.proc.find_stage, bol, G.txt[q], R0, q, G.conf_thr)
                g_ = torch.as_tensor(pc.nearest(gt, tuple(P.shape)), device=P.device)
                m = g_ > 0
                if not bool(m.any()):
                    P = None    # no backward will free this query's graph: release it before the next query (memory
                    continue    # only; OpenEarthMap partition 1 OOM, 23 Dec, DECISIONS row 64)
                y = (g_ == int(G.qidx[q]) + 1).float()
                loss = torch.nn.functional.binary_cross_entropy(P.float().clamp(1e-6, 1 - 1e-6)[m], y[m])
                (loss / len(qs)).backward()
                tot += float(loss)
                cnt += 1
                nq += 1
            nb = backbone_backward(leaves, roots)
            n_empty += int(nq == 0)
            if nq == 0:    # nothing was backpropagated, so this step's graph is still held: release it before the next
                del bo, bol, leaves, roots, P    # forward (memory only; LoRA DLRSD U25 OOM, 5 Dec, DECISIONS row 25)
            if first is None and nq > 0:    # G-grad on the first step with a labelled pixel (anchor25 amendment A3:
                # with never-labelled classes ignored, a tile can hold no labelled pixel; such a step is a no-op)
                parts = {}
                for name, p in trained:
                    key = 'trunk' if '.trunk.' in name else name.split('.')[0] if not name.startswith('backbone.') else 'neck'
                    ok = p.grad is None or bool(torch.isfinite(p.grad).all())    # no gradient is not a non-finite one
                    parts.setdefault(key, []).append((ok, float(p.grad.abs().sum()) if p.grad is not None else 0.0))
                first = {k: dict(finite=all(o for o, _ in v), nonzero=sum(1 for _, s in v if s > 0), n=len(v))
                         for k, v in parts.items()}
                need = ['transformer', 'segmentation_head', 'neck'] + (['trunk'] if spec['top'] else [])
                bad = [k for k in need if k not in first or not first[k]['finite'] or first[k]['nonzero'] == 0]
                if bad or nb == 0:
                    raise SystemExit('⛔ G-grad: no finite, nonzero gradient reaches %s (backbone leaves %d): %s'
                                     % (bad, nb, first))
            gnorms.append(float(torch.nn.utils.clip_grad_norm_([p for _, p in trained], CLIP)))
            opt.step()
            if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
                hist.append(tot / max(cnt, 1))
                tot, cnt = 0.0, 0
                if log:
                    log('      step %d/%d: mean BCE %.5f, grad norm %.3f, lr x%.3f (%.0f s)'
                        % (step + 1, steps, hist[-1], gnorms[-1], f, time.time() - t0))
        if first is None:
            raise SystemExit('⛔ G-grad: no training step had a labelled pixel')
    finally:
        for _, p in trained:
            p.requires_grad_(False)
            p.grad = None
        set_dropout(sam, spec['top'], False)
        del opt
    return trained, dict(loss=hist, steps=steps, s_per_step=(time.time() - t0) / max(steps, 1), first_grad=first,
                         empty_steps=n_empty, n_trained=int(sum(p.numel() for _, p in trained)), dropout_modules=nd,
                         grad_norm_median=float(np.median(gnorms)) if gnorms else None)


# ============================================================================ GPU commands
def gate_init(G, S, img_ev, log, tag):
    """The published path (original weights, no residual) reproduces the cache on 5 evaluation tiles."""
    agree, lab_n, mx = 0, 0, 0.0
    for s in S['ev300'][:5]:
        L, _ = G.exact(sb.img_of(s, img_ev), S['cs'], None)
        L = L.astype(np.float16).astype(np.float32)
        z = np.load(S['files_ev'][s])
        m = z['gt'] > 0
        agree += int((L.argmax(0)[m] == z['logits'].astype(np.float32).argmax(0)[m]).sum())
        lab_n += int(m.sum())
        mx = max(mx, float(np.abs(L - z['logits'].astype(np.float32)).max()))
    ok = agree / max(lab_n, 1) >= pc.INIT_AGREE and mx <= pc.INIT_MAXABS
    log('  %s %s: agreement %.5f, max |delta| %.4f %s' % (S['ds'], tag, agree / max(lab_n, 1), mx, '✅' if ok else '⛔'))
    if not ok:
        raise SystemExit('⛔ %s failed' % tag)
    return dict(agree=agree / max(lab_n, 1), maxabs=mx)


def cmd_timing(a):
    """Feasibility only: fine-tuning steps on calibration tiles of draw 0 (no evaluation tile is touched)."""
    import torch
    from fair_eval import load_tile
    G = sb.GPU(a.dataset, a.config)
    S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=0)
    G.check_cls(S)
    img_cal = Path(a.img_cal).expanduser()
    cn = sb.cal_subset(S, 25)
    snap = None
    for tag in ('n25', 'E25'):
        spec = unit_spec(tag)
        _, trained = param_groups(G.sam, spec['top'])
        print('  %s: parameter dtypes %s' % (tag, sorted({str(p.dtype) for _, p in trained})))
        snap = snapshot(trained)
        torch.cuda.reset_peak_memory_stats()
        _, info = train_ft(G, cn, lambda s: sb.img_of(s, img_cal), lambda s: load_tile(S['files_cal'][s], 1)[1], spec,
                           seed=1, log=print, steps=a.steps)
        ok = restore(trained, snap)
        t0 = time.time()
        G.exact(sb.img_of(cn[0], img_cal), S['grid'], None)
        print('TIMING %s %s: %d trained parameters, %.2f s/step, peak %.0f MB, exact pass %.2f s, restore %s, '
              'loss %s' % (a.dataset, tag, info['n_trained'], info['s_per_step'], torch.cuda.max_memory_allocated() / 2 ** 20,
                           time.time() - t0, ok, ['%.4f' % x for x in info['loss']]))


def cmd_train(a):
    import torch
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('log_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    draws = DRAWS if a.draws is None else [int(x) for x in a.draws.split(',')]
    tags = a.units.split(',')
    init_done = False
    for d in draws:
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        nc, bg, real = S['nc'], S['bg'], S['real']
        G.check_cls(S)
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        tau_pub = np.full(nc, S['tau'])
        pub = np.load(PBD / ('pub_%s_d%d.npz' % (a.dataset, d)))
        if list(pub['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: Stage B evaluation tiles differ from this selection')
        if not init_done:
            gate_init(G, S, img_ev, log, 'G-init')
            init_done = True
        for tag in tags:
            if tag in HIND and d != 0:
                continue
            f = out / ('F_%s_d%d_%s.npz' % (a.dataset, d, tag))
            if f.exists() and not a.limit:
                log('  %s draw %d %s: done before' % (a.dataset, d, tag))
                continue
            spec = unit_spec(tag)
            cn = sb.cal_subset(S, spec['n'])
            lb = np.load(PBD / ('L_%s_d%d_%s.npz' % (a.dataset, d, spec['sb_unit'])))
            if sb.subset_override(S, spec['n']) is not None:
                log('  G-sub not applicable: tile subset from %s (G-override passed)' % sb.SUBSET_FILE)
            elif sorted(json.loads(str(lb['meta']))['cal']) != sorted(cn):
                raise SystemExit('⛔ G-sub: calibration subset differs from Stage B (%s draw %d %s)' % (a.dataset, d, tag))
            if a.limit:
                cn = cn[:a.limit]
            U = sb.unseen_classes(real) if spec['unseen'] else []
            skip = [q for q in range(len(G.words)) if int(G.qidx[q]) in U]
            steps = 3 if a.limit else spec['steps']
            log('  %s draw %d %s: %d tiles, %d steps, lr x%g, top blocks %d%s' % (
                a.dataset, d, tag, len(cn), steps, spec['lr'], spec['top'],
                (', unseen %s' % [S['rec']['classes'][c] for c in U]) if U else ''))
            _, trained = param_groups(G.sam, spec['top'])
            snap = snapshot(trained)
            torch.cuda.reset_peak_memory_stats()
            cache_gt = lambda s: load_tile(S['files_cal'][s], 1)[1]  # noqa: E731
            _, info = train_ft(G, cn, lambda s: sb.img_of(s, img_cal), cache_gt, spec, seed=sb_seed(d, spec['sb_unit']) + SEED_OFFSET,
                               ignore=U, skip=skip, log=log, steps=steps)
            info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            lo = info['loss']
            info['loss_fell'] = bool(len(lo) >= 2 and lo[-1] < lo[0])
            if not a.limit and not info['loss_fell']:
                restore(trained, snap)
                raise SystemExit('⛔ G-loss: the training loss did not fall (%s): an optimisation fault, not a result' % lo)
            # ---- tau refitted on the same n tiles (Stage B's rule), then the evaluation tiles
            Hc = np.zeros((nc, nc, pc.NB), np.int64)
            for s in cn:
                L, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
                _, gt = load_tile(S['files_cal'][s], kc)
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: calibration tile %s scores %s, gt %s' % (s, L.shape, gt.shape))
                Hc += pc.hist_of(L, gt)
            if U:
                tau_F = pc.fit(sb.zero_rows(Hc, U), bg)
                tau_F[U] = S['tau']
            else:
                tau_F = pc.fit(Hc, bg)
            ev = S['ev300'][:a.limit] if a.limit else S['ev300']
            confB, confA, sec = [], [], []
            for s in ev:
                L, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
                sec.append(dt)
                _, gt = load_tile(S['files_ev'][s], S['k'])
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
                H = pc.hist_of(L, gt)
                confB.append(sb.conf_of(H, tau_F, bg))
                confA.append(sb.conf_of(H, tau_pub, bg))
            info['exact_s_per_tile'] = float(np.mean(sec))
            if a.save_weights and tag == 'n25' and not a.limit:
                torch.save({n: p.detach().to('cpu', torch.bfloat16) for n, p in trained},
                           out / ('W_%s_d%d_%s.pt' % (a.dataset, d, tag)))
            # ---- restore the published weights, check them (G-restore)
            info['restored_exact'] = restore(trained, snap)
            if not info['restored_exact']:
                raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
            info['restore_gate'] = gate_init(G, S, img_ev, log, 'G-restore')
            fB = sb.land_of(np.sum(confB, 0), real)
            log('    %s draw %d %s: FT_B %.2f, FT_A %.2f (EV %d tiles); %.2f s/step, peak %.0f MB'
                % (a.dataset, d, tag, fB, sb.land_of(np.sum(confA, 0), real), len(ev), info['s_per_step'], info['peak_mb']))
            if a.limit:
                log('  smoke: s/step %.2f, exact s/tile %.2f, peak %.0f MB' % (info['s_per_step'], info['exact_s_per_tile'],
                                                                              info['peak_mb']))
                return
            np.savez_compressed(f, ev=np.array(ev), FT_B=np.stack(confB), FT_A=np.stack(confA),
                                meta=json.dumps(dict(info=info, tau=list(map(float, tau_F)), cal=cn, unseen=U, spec=spec,
                                                     words=G.words, real=real, bg=bg, nc=nc,
                                                     classes=S['rec']['classes'])))
    log('TRAIN %s %s DONE' % (a.dataset, a.units))


# ============================================================================ scorecard (CPU)
def load_all(d, ds, fdir=None):
    """Per draw: our units plus the recorded arms on the same EV300 tiles (Stage B pub / L, Stage C C, G1 G)."""
    d = Path(d).expanduser()
    out = []
    for k in DRAWS:
        u = dict(F={}, C={}, G={}, L={})
        p = (fdir or PBD) / ('pub_%s_d%d.npz' % (ds, k))
        if not p.is_file():
            return None
        z = dict(np.load(p))
        meta = json.loads(str(z.pop('meta')))
        ev = list(z['ev'])
        u['pub'] = z
        u['meta'] = meta
        for f in sorted(d.glob('F_%s_d%d_*.npz' % (ds, k))):
            tag = f.stem.split('_d%d_' % k, 1)[1]
            zz = dict(np.load(f))
            if list(zz['ev']) != ev:
                raise SystemExit('⛔ %s draw %d %s: evaluation tiles differ from Stage B' % (ds, k, tag))
            zz['meta'] = json.loads(str(zz['meta']))
            u['F'][tag] = zz
        for n in MAIN:
            f = PCD / ('C_%s_d%d_n%d.npz' % (ds, k, n))
            if f.is_file():
                zz = dict(np.load(f))
                if list(zz['ev']) != ev:
                    raise SystemExit('⛔ %s draw %d n%d: Stage C evaluation tiles differ' % (ds, k, n))
                u['C'][n] = zz
        for n in CURVE:
            f = LCD / ('G_%s_d%d_n%d.npz' % (ds, k, n))
            if f.is_file():
                zz = dict(np.load(f))
                if list(zz['ev']) != ev:
                    raise SystemExit('⛔ %s draw %d n%d: G1 evaluation tiles differ' % (ds, k, n))
                u['G'][n] = zz
        for tag in SB_UNITS:
            f = PBD / ('L_%s_d%d_%s.npz' % (ds, k, tag))
            if f.is_file():
                u['L'][tag] = dict(np.load(f))
        out.append(u)
    return out


def fs_of(u, n):
    if n in u['C']:
        return u['C'][n]['FS']
    return u['G'][n]['FS'] if n in u['G'] else None


def get(path):
    """Accessor for diff_ci: path = ('F', tag, key) / ('C', n, key) / ('pub', key) / ('L', tag, key) / ('FS', n)."""
    def f(u):
        try:
            if path[0] == 'FS':
                return fs_of(u, path[1])
            if path[0] == 'pub':
                return u['pub'][path[1]]
            return u[path[0]][path[1]][path[2]]
        except KeyError:
            return None
    return f


def score_ds(ds, draws):
    real = draws[0]['meta']['real'] if 'real' in draws[0]['meta'] else None
    anyF = next((v for v in draws[0]['F'].values()), None)
    if anyF is None:
        return None
    real = anyF['meta']['real']
    nc = anyF['meta']['nc']
    allc = list(range(nc))
    D = lambda a_, b_, cls=real: sb.diff_ci(ds, draws, get(a_), get(b_), cls)  # noqa: E731
    land = lambda a_: (float(np.mean([sb.land_of(get(a_)(u).sum(0), real) for u in draws]))  # noqa: E731
                       if all(get(a_)(u) is not None for u in draws) else None)
    r = dict(curve={}, classes=anyF['meta']['classes'], real=real)
    for n in MAIN + CURVE:
        t = 'n%d' % n
        if not all(t in u['F'] for u in draws):
            continue
        FT = ('F', t, 'FT_B')
        r['curve'][n] = dict(
            FS_FT=D(('FS', n), FT), full_FS_FT=D(('FS', n), FT, allc),
            FT_PC=D(FT, ('pub', 'P_C_%d' % n)), FT_PA=D(FT, ('pub', 'P_A')), FT_LB=D(FT, ('L', t, 'L_B')),
            FT_SS=D(FT, ('C', n, 'SS')) if n in MAIN else None, FTA_PA=D(('F', t, 'FT_A'), ('pub', 'P_A')),
            land=dict(P_A=land(('pub', 'P_A')), P_C=land(('pub', 'P_C_%d' % n)), L_B=land(('L', t, 'L_B')),
                      SS=land(('C', n, 'SS')) if n in MAIN else None, FS=land(('FS', n)), FT=land(FT),
                      FT_A=land(('F', t, 'FT_A'))),
            per_class=sb.per_class(draws, get(('FS', n)), get(FT)),
            cost=dict(s_per_step=float(np.mean([u['F'][t]['meta']['info']['s_per_step'] for u in draws])),
                      peak_mb=float(np.max([u['F'][t]['meta']['info']['peak_mb'] for u in draws])),
                      exact=float(np.mean([u['F'][t]['meta']['info']['exact_s_per_tile'] for u in draws])),
                      n_trained=draws[0]['F'][t]['meta']['info']['n_trained']))
    if all('E25' in u['F'] for u in draws):
        E = ('F', 'E25', 'FT_B')
        r['E25'] = dict(FTE_FT=D(E, ('F', 'n25', 'FT_B')), FS_FTE=D(('FS', 25), E), FTE_PC=D(E, ('pub', 'P_C_25')),
                        land=land(E),
                        cost=dict(s_per_step=float(np.mean([u['F']['E25']['meta']['info']['s_per_step'] for u in draws])),
                                  peak_mb=float(np.max([u['F']['E25']['meta']['info']['peak_mb'] for u in draws])),
                                  n_trained=draws[0]['F']['E25']['meta']['info']['n_trained']))
    if all('U' in u['F'] for u in draws):
        U = draws[0]['F']['U']['meta']['unseen']
        seen = [c for c in real if c not in U]
        r['U'] = dict(classes=[r['classes'][c] for c in U],
                      FTU_PU_unseen=D(('F', 'U', 'FT_B'), ('pub', 'P_U'), U),
                      FTU_PU_seen=D(('F', 'U', 'FT_B'), ('pub', 'P_U'), seen),
                      LU_PU_unseen=D(('L', 'U', 'L_B'), ('pub', 'P_U'), U),
                      FTU_LU_unseen=D(('F', 'U', 'FT_B'), ('L', 'U', 'L_B'), U),
                      per_class=sb.per_class(draws, get(('F', 'U', 'FT_B')), get(('pub', 'P_U'))))
    h0 = draws[0]
    if all(t in h0['F'] for t in HIND) and 'n25' in h0['F'] and 25 in h0['C']:
        cfg = {t: sb.land_of(h0['F'][t]['FT_B'].sum(0), real) for t in list(HIND) + ['n25']}
        best = max(cfg, key=cfg.get)
        r['H'] = dict(configs=cfg, best=best, FS=sb.land_of(h0['C'][25]['FS'].sum(0), real),
                      FS_best=sb.land_of(h0['C'][25]['FS'].sum(0), real) - cfg[best])
    return r


def predictions(res):
    ds = [d for d in DATASETS if d in res]

    def ci_pos(x):
        return x is not None and x[1] > 0
    g = lambda fn: {d: fn(res[d]) for d in ds}  # noqa: E731
    cv = lambda n, k: (lambda r: r['curve'].get(n, {}).get(k))  # noqa: E731
    fmt = lambda v: ', '.join('%s %s' % (d, ('%+.2f [%+.2f, %+.2f]' % x) if x else 'missing') for d, x in v.items())  # noqa: E731
    f1, f2, f3, f4, f5 = g(cv(25, 'FS_FT')), g(cv(200, 'FS_FT')), g(cv(25, 'FT_PC')), g(cv(25, 'FT_LB')), g(cv(5, 'FT_PA'))
    f6 = g(lambda r: r.get('U', {}).get('FTU_PU_unseen'))
    f7 = g(lambda r: r.get('E25', {}).get('FTE_FT'))
    f8 = g(lambda r: r.get('E25', {}).get('FS_FTE'))
    hh = {d: res[d].get('H') for d in ds}
    fh = ', '.join('%s %s' % (d, ('%+.2f (best %s)' % (h['FS_best'], h['best'])) if h else 'missing') for d, h in hh.items())
    P = [
        ('F1', '⭐', 'with 25 labelled tiles, the fused student beats SAM 3 fine-tuned on the same 25: FS − FT > 0 with its '
         'scene interval > 0 on ≥ 3 of 5', fmt(f1), sum(ci_pos(x) for x in f1.values()) >= 3),
        ('F2', '', 'the same with 200 tiles: FS − FT > 0 with interval > 0 on ≥ 3 of 5', fmt(f2),
         sum(ci_pos(x) for x in f2.values()) >= 3),
        ('F3', '', 'fine-tuning is a real competitor: with 25 tiles FT − P_C > 0 with interval > 0 on ≥ 3 of 5', fmt(f3),
         sum(ci_pos(x) for x in f3.values()) >= 3),
        ('F4', '', 'training the weights beats training the prompt: with 25 tiles FT − L_B > 0 with interval > 0 on ≥ 3 of 5',
         fmt(f4), sum(ci_pos(x) for x in f4.values()) >= 3),
        ('F5', '', 'with 5 tiles fine-tuning does no harm: FT − P_A ≥ 0 on ≥ 3 of 5', fmt(f5),
         sum(x is not None and x[0] >= 0 for x in f5.values()) >= 3),
        ('F6', '⭐', 'fine-tuning costs the open vocabulary: on classes never labelled (200 tiles), FT_U − P_U < %.1f on '
         '≥ 3 of 5 (Stage B: learned prompts did not, B3)' % UNSEEN_HARM, fmt(f6),
         sum(x is not None and x[0] < UNSEEN_HARM for x in f6.values()) >= 3),
        ('F7', '', 'training the top 8 ViT blocks adds: with 25 tiles FTE − FT > 0 with interval > 0 on ≥ 3 of 5 '
         '(predicted to fail)', fmt(f7), sum(ci_pos(x) for x in f7.values()) >= 3),
        ('F8', '⭐', 'the fused student also beats the deeper fine-tune: with 25 tiles FS − FTE > 0 with interval > 0 on '
         '≥ 3 of 5', fmt(f8), sum(ci_pos(x) for x in f8.values()) >= 3),
        ('F9', '', 'tuning does not change F1: draw 0, 25 tiles, FS − (best of four fine-tuning settings, chosen on the '
         'evaluation tiles) > 0 on ≥ 3 of 5 (point estimates; hindsight)', fh,
         sum(h is not None and h['FS_best'] > 0 for h in hh.values()) >= 3)]
    # a prediction whose phase has not run on every dataset is pending (None), not failed
    return [(k, st, p, m, None if ('missing' in m or len(ds) < len(DATASETS)) else o) for k, st, p, m, o in P]


def mark(o):
    return '⏳ pending' if o is None else ('✅' if o else '⛔')


def branch(ok):
    if any(ok.get(k) is None for k in ('F1', 'F6', 'F8')):
        return ['Pending: the phases that score F1, F6 and F8 have not all run; no branch is taken yet.']
    b = []
    if ok['F1'] and ok['F8']:
        b.append('F1 ✅ F8 ✅: the fused student stays the best use of 25 labelled tiles, also against fine-tuning SAM 3 '
                 'itself (decoder side and with the top encoder blocks). The paper adds fine-tuned SAM 3 as an arm of the '
                 'equal-label comparison; the recommendation is unchanged.')
    elif ok['F1'] or ok['F8']:
        b.append('Only one of F1 / F8 holds: the recommendation holds against one form of fine-tuning only. The paper says '
                 'which, with both numbers; no claim of "beats fine-tuning" without the qualifier.')
    else:
        b.append('F1 ⛔ F8 ⛔: fine-tuned SAM 3 matches or beats the fused student with 25 tiles. The recommendation changes: '
                 'the paper says so in the abstract. A follow-up (fine-tuned SAM 3 fused with the student) needs its own '
                 'amendment before any run.')
    b.append('F6 %s: %s' % ('✅' if ok['F6'] else '⛔', 'fine-tuning harms classes nobody labelled; the fused student does '
                           'not change SAM 3 (reported next to F1 as the cost of fine-tuning).' if ok['F6'] else
                           'fine-tuning does not harm classes nobody labelled at this budget (reported as measured).'))
    return b


def cmd_card(a):
    res = {}
    for ds in DATASETS:
        dr = load_all(a.dir, ds)
        if dr is None:
            continue
        r = score_ds(ds, dr)
        if r:
            res[ds] = r
    P = predictions(res)
    ok = {k: o for k, _, _, _, o in P}
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % x) if x else '—'  # noqa: E731
    fl = lambda x: ('%.2f' % x) if x is not None else '—'  # noqa: E731
    L = ['# Fine-tuned SAM 3 at equal labels: scorecard (prereg/predict_sam3_finetune.md)', '',
         'Generated by `scripts/sam3_finetune.py card`. Land-cover (real-class) mIoU, mean of three recorded draws; '
         'differences with 95%% scene-bootstrap intervals (draw-paired, %d resamples), all arms on the same EV300 tiles. '
         'FT = SAM 3 fine-tuned on the n tiles (everything after the two encoders), τ refitted on the same tiles; '
         'FTE = FT plus the top 8 ViT blocks; FS = published SAM 3 fused with the cross-fitted students (Stage C; '
         'G1 at 50 / 100); P_C = both levers; L_B = learned prompts + τ; SS = the student alone.' % sb.B_BOOT, '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, mark(o)) for k, st, p, m, o in P]
    L += ['', '**Branches:**', ''] + ['- ' + b for b in branch(ok)]
    for ds, r in res.items():
        L += ['', '## %s' % ds, '', '| n | P_A | P_C | L_B | SS | FS | FT | FS − FT | full: FS − FT | FT − P_C | FT − L_B | '
              'FT − SS | FT (published τ) − P_A |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for n in sorted(r['curve']):
            c = r['curve'][n]
            la = c['land']
            L.append('| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                n, fl(la['P_A']), fl(la['P_C']), fl(la['L_B']), fl(la['SS']), fl(la['FS']), fl(la['FT']), f(c['FS_FT']),
                f(c['full_FS_FT']), f(c['FT_PC']), f(c['FT_LB']), f(c['FT_SS']), f(c['FTA_PA'])))
        if 'E25' in r:
            e = r['E25']
            L += ['', 'Top 8 ViT blocks also trained (25 tiles): FTE %s; FTE − FT %s; FS − FTE %s; FTE − P_C %s; '
                  '%d trained parameters, %.2f s/step, peak %.0f MB.' % (fl(e['land']), f(e['FTE_FT']), f(e['FS_FTE']),
                                                                          f(e['FTE_PC']), e['cost']['n_trained'],
                                                                          e['cost']['s_per_step'], e['cost']['peak_mb'])]
        if 'U' in r:
            u = r['U']
            L += ['', 'Classes never labelled (200 tiles; unseen: %s): FT_U − P_U on them %s (seen classes %s); learned '
                  'prompts L_U − P_U %s; FT_U − L_U %s.' % (', '.join(u['classes']), f(u['FTU_PU_unseen']),
                                                           f(u['FTU_PU_seen']), f(u['LU_PU_unseen']), f(u['FTU_LU_unseen']))]
        if 'H' in r:
            h = r['H']
            L += ['', 'Hindsight (draw 0, 25 tiles; chosen on the evaluation tiles): %s; best %s; FS %.2f; FS − best %+.2f.'
                  % (', '.join('%s %.2f' % kv for kv in h['configs'].items()), h['best'], h['FS'], h['FS_best'])]
        if 25 in r['curve'] and r['curve'][25]['per_class']:
            pcl = r['curve'][25]['per_class']
            L += ['', 'Per-class IoU, FS − FT at 25 tiles (mean of three draws; * = catch-all):', '',
                  '| class | FS − FT |', '|---|---|']
            for i, name in enumerate(r['classes']):
                L.append('| %s%s | %s |' % (name, '' if i in r['real'] else '*',
                                            ('%+.2f' % pcl[i]) if pcl[i] is not None else '—'))
        co = [r['curve'][n]['cost'] for n in r['curve']]
        if co:
            L += ['', 'Cost: %d trained parameters; %.2f s per training step (one tile, all queries); peak %.0f MB; '
                  '%.2f s per tile scored.' % (co[0]['n_trained'], np.mean([c['s_per_step'] for c in co]),
                                              max(c['peak_mb'] for c in co), np.mean([c['exact'] for c in co]))]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per={ds: {k: ({str(n): v for n, v in x.items()} if k == 'curve' else x)
                                                          for k, x in r.items()} for ds, r in res.items()},
                                                predictions=[dict(id=k, star=s_, prediction=p, measured=m, ok=o)
                                                             for k, s_, p, m, o in P]), indent=1, default=str))


# ============================================================================ self-test (CPU)
def selftest(_a):
    import torch
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    # 1 the schedule equals SAM 3's InverseSquareRootParamScheduler (their formula, step + 1, total + 1)
    def theirs(step, where, base=1.0):
        lr = base
        if where > 0:
            total_steps = step / where
        else:
            total_steps = 1
        shift = TSCALE - WARM
        if WARM < step:
            lr = lr / math.sqrt((step + shift) / TSCALE)
        if WARM:
            lr = lr * min(1.0, step / WARM)
        if COOL:
            lr = lr * min(1.0, (total_steps - step) / COOL)
        return lr
    T = 250
    mine = [sched(s, T) for s in range(1, T + 1)]
    ref = [theirs(s, s / (T + 1)) for s in range(1, T + 1)]
    check(np.allclose(mine, ref), 'schedule = SAM 3 InverseSquareRootParamScheduler (max |diff| %.1e)'
          % float(np.max(np.abs(np.array(mine) - ref))))
    check(mine[0] > 0 and mine[-1] > 0 and abs(max(mine) - 1.0) < 1e-9 and mine[-1] < mine[100],
          'first and last steps update; peak 1.0 at the end of warmup; cooldown at the end')
    # 2 the tile order equals Stage B's train_residual order
    seq = tile_seq(25, 250, sb_seed(1, 'n25'))
    rng = np.random.default_rng(sb_seed(1, 'n25'))
    s2 = []
    while len(s2) < 250:
        s2 += list(rng.permutation(25))
    check(seq == s2[:250] and sb_seed(1, 'n25') == SEED * 1000 + 10 + 1 and sb_seed(2, 'U') == 25,
          'tile order and seeds = Stage B (n25 index 1, U index 5)')
    check(unit_spec('E25')['sb_unit'] == 'n25' and unit_spec('U')['unseen'] and unit_spec('n200')['steps'] == 1000
          and unit_spec('Hs1000')['steps'] == 1000 and unit_spec('Hlr4')['lr'] == 4.0, 'unit specs')
    check(abs(block_scale(31) - 1.0) < 1e-12 and abs(block_scale(24) - 0.9 ** 7) < 1e-12, 'layer decay: block 31 x1, 24 x0.9^7')

    # 3 parameter groups, dropout switch, snapshot / restore on a toy SAM-shaped model
    class Blk(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.lin, s.norm, s.drop = torch.nn.Linear(4, 4), torch.nn.LayerNorm(4), torch.nn.Dropout(0.1)

    class Trunk(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.blocks = torch.nn.ModuleList([Blk() for _ in range(DEPTH)])

    class VB(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.trunk, s.convs = Trunk(), torch.nn.ModuleList([torch.nn.Conv2d(4, 4, 1)])

    class BB(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.vision_backbone, s.language_backbone = VB(), torch.nn.Linear(4, 4)

    class Toy(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.backbone, s.transformer, s.segmentation_head = BB(), Blk(), torch.nn.Linear(4, 4)
            s.dot_prod_scoring, s.geometry_encoder = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    toy = Toy().eval()
    gr, tr = param_groups(toy, 0)
    names = [n for n, _ in tr]
    check(not any('trunk' in n or 'language' in n for n in names) and any(n.startswith('backbone.vision_backbone.convs')
                                                                          for n in names)
          and any(n.startswith('transformer.') for n in names), 'FT trains neck + heads, not trunk or text encoder')
    lrwd = {(g['lr'], g['weight_decay']) for g in gr}
    check((LR_T, WD) in lrwd and (LR_T, 0.0) in lrwd and (LR_V, WD) in lrwd and (LR_V, 0.0) in lrwd,
          'groups: lr 8e-5 / 2.5e-5, weight decay 0.1 and 0 (bias, norm)')
    nd_names = [n for g in gr if g['weight_decay'] == 0 for n, p in tr if any(p is q for q in g['params'])]
    check(all(n.endswith('.bias') or '.norm.' in n for n in nd_names), 'no decay only on biases and norms')
    gr8, tr8 = param_groups(toy, TOP)
    t8 = [n for n, _ in tr8 if '.trunk.' in n]
    check(len({n.split('.blocks.')[1].split('.')[0] for n in t8}) == TOP and all(int(n.split('.blocks.')[1].split('.')[0])
                                                                                  >= DEPTH - TOP for n in t8),
          'FTE adds exactly the top 8 blocks')
    check(any(abs(g['lr'] - LR_V * 0.9 ** 7) < 1e-15 for g in gr8), 'block 24 lr = 2.5e-5 x 0.9^7')
    k = set_dropout(toy, 0, True)
    on = [n for n, m in toy.named_modules() if isinstance(m, torch.nn.Dropout) and m.training]
    check(k == 1 and on == ['transformer.drop'] and not toy.training, 'dropout on in trained modules only; model stays eval')
    set_dropout(toy, 0, False)
    check(not any(m.training for m in toy.modules()), 'dropout off again')
    snap = snapshot(tr)
    with torch.no_grad():
        for _, p in tr:
            p.add_(1.0)
    check(restore(tr, snap), 'restore: weights back bit for bit')
    # 4 leaf trick: per-query backward through leaves, then one backbone backward = direct gradients
    torch.manual_seed(0)
    neck = torch.nn.Linear(3, 3)
    heads = [torch.nn.Linear(3, 1) for _ in range(3)]
    x = torch.randn(5, 3)
    feat = neck(x)
    loss = sum(h(feat).pow(2).mean() for h in heads)
    gd = torch.autograd.grad(loss, [neck.weight] + [h.weight for h in heads])
    neck.zero_grad()
    for h in heads:
        h.zero_grad()
    leaves, roots = [], []
    bo = leafify({'f': neck(x), 'pos': [torch.zeros(2)]}, leaves, roots)
    for h in heads:
        h(bo['f']).pow(2).mean().backward()
    nb = backbone_backward(leaves, roots)
    check(nb == 1 and torch.allclose(neck.weight.grad, gd[0]) and all(torch.allclose(h.weight.grad, g)
                                                                      for h, g in zip(heads, gd[1:])),
          'leaf trick gives the direct gradients (neck and heads)')
    # 5 scorecard on fake units: pairing, prediction logic
    rng = np.random.default_rng(1)

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 4)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    old = sb.SCENE.get('selftest')
    sb.SCENE['selftest'] = dict(scene_re=r'^(\d+)_')
    draws = []
    for k in DRAWS:
        meta = dict(info=dict(s_per_step=1.0, peak_mb=1.0, exact_s_per_tile=1.0, n_trained=10), real=[0, 1, 2], nc=3,
                    classes=['a', 'b', 'c'], unseen=[1])
        u = dict(pub=dict(ev=ev, P_A=conf(0), P_U=conf(0), **{'P_C_%d' % n: conf(20) for n in MAIN + CURVE}),
                 meta={}, F={'n25': dict(ev=ev, FT_B=conf(60), FT_A=conf(40), meta=meta),
                             'E25': dict(ev=ev, FT_B=conf(70), FT_A=conf(40), meta=meta),
                             'U': dict(ev=ev, FT_B=conf(-80), FT_A=conf(0), meta=meta)},
                 C={25: dict(FS=conf(200), SS=conf(100))}, G={}, L={'n25': dict(L_B=conf(30)), 'U': dict(L_B=conf(0))})
        draws.append(u)
    r = score_ds('selftest', draws)
    c = r['curve'][25]
    check(c['FS_FT'][0] > 0 and c['FS_FT'][1] > 0 and c['FT_PC'][0] > 0 and c['FT_LB'][0] > 0 and c['FT_SS'][0] < 0,
          'pairing: FS − FT %+.2f, FT − P_C %+.2f, FT − L_B %+.2f, FT − SS %+.2f' % (c['FS_FT'][0], c['FT_PC'][0],
                                                                                 c['FT_LB'][0], c['FT_SS'][0]))
    check(r['U']['FTU_PU_unseen'][0] < UNSEEN_HARM and r['E25']['FTE_FT'][0] > 0, 'unseen and FTE units scored')
    res = {d: r for d in DATASETS}
    P = predictions(res)
    okd = {kk: o for kk, _, _, _, o in P}
    check(okd['F1'] and okd['F6'] and okd['F8'] and okd['F2'] is None and okd['F9'] is None,
          'predictions: F1 F6 F8 pass; F2 (no 200 units) and F9 (no hindsight) pending, not failed')
    check(len(branch(okd)) == 2, 'branch sentences')
    P3 = predictions({d: r for d in DATASETS[:3]})
    check(all(o is None for *_, o in P3) and 'Pending' in branch({k: o for k, _, _, _, o in P3})[0],
          'fewer than five datasets: everything pending')
    if old is None:
        sb.SCENE.pop('selftest')
    print('SAM3-FINETUNE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    for c in ('timing', 'train'):
        p = sp.add_parser(c)
        p.add_argument('--dataset', required=True)
        p.add_argument('--config', required=True)
        p.add_argument('--img-cal')
        p.add_argument('--fair-dir', default=str(pc.FAIR))
        p.add_argument('--alt-root', default='~/outputs/resolve_hist')
        if c == 'timing':
            p.add_argument('--steps', type=int, default=12)
        else:
            p.add_argument('--img-ev', required=True)
            p.add_argument('--out', required=True)
            p.add_argument('--units', default='n25')
            p.add_argument('--draws')
            p.add_argument('--limit', type=int, default=0)
            p.add_argument('--save-weights', action='store_true')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'timing': cmd_timing, 'train': cmd_train, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        main()
