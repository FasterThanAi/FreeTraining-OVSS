#!/usr/bin/env python3
"""Stage D: Heo & Park's textual inversion (released code, unmodified) on Stage B's tiles, at equal labels.

Pre-registration: prereg/predict_heo_audit.md. Three stages, two environments:

  plan   (our Python)   the recorded draws, Stage B's nested n-tile subsets and evaluation tiles -> plan.json
  run    (their venv)   their TextualInversion fitted on our n labelled tiles; zero-shot and learned-token score
                        volumes on our tiles through their scorer; per-tile (gt, pred, bin) histograms on our grid
  score  (our Python)   their pipeline (Z = zero-shot, H = learned tokens) against the levers of the record (P) on the
                        same evaluation tiles, paired by tile; Stage B/C means for learned prompts and the student

  python scripts/heo_audit.py selftest
  python scripts/heo_audit.py plan --out ~/fable_outputs/heo/plan.json
  (cd ~/fable_ext/FewShot-OVRS-TI && .venv/bin/python ~/fable-ovss/scripts/heo_audit.py run --plan ... --dataset potsdam)
  python scripts/heo_audit.py score --dir ~/fable_outputs/heo --md results/heo/SCORECARD.md --json results/heo/heo.json

The `run` stage imports nothing from this repository (numpy 2 / torch 2.10 there); it reads ground truth from the
recorded caches so the labelled pixels are the record's.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
NB = 200
SEED = 2026
DRAWS = [0, 1, 2]
DATASETS = ['loveda', 'potsdam', 'vaihingen']
NS = [5, 25]
K_MAX = 5                        # their five-mask setting (ten do not fit a 16 GB card: smoke test)
MIN_PX, MIN_REL = 50, 0.01       # their support filter (configs/fewshot/base.yaml)
IMG = {'loveda': ('~/data/loveda/img_dir/val', '~/data/loveda/ann_dir/val', None, None),
       'potsdam': ('~/data/potsdam/img_dir/val', '~/data/potsdam/ann_dir/val', None, None),
       'vaihingen': ('~/data/vaihingen/img_dir/val', '~/data/vaihingen/ann_dir/val',
                     '~/data/vaihingen/img_dir/train', '~/data/vaihingen/ann_dir/train')}
B_BOOT = 1000
TOL_REC = 0.005
# bars (prereg section 5)
D1_MARGIN, D2_MARGIN, D6_BAND = 1.0, -1.0, 1.5


# ============================================================================ shared numpy helpers (no repo imports)
def tile_hist_np(vol, gt):
    """(gt, pred, bin) histogram, the rule of resolve_test.tile_hist: scores rounded to float16, argmax, raw
    confidence binned. vol (C, H, W) float; gt (H, W) with 0 = ignore and i + 1 = class i."""
    L = np.asarray(vol).astype(np.float16).astype(np.float32)
    nc = L.shape[0]
    g = np.asarray(gt).astype(np.int64)
    m = g > 0
    H = np.zeros((nc, nc, NB), np.int64)
    if not m.any():
        return H
    S = L[:, m].T
    pred = S.argmax(1)
    conf = S[np.arange(len(pred)), pred]
    b = np.clip((conf * NB).astype(np.int64), 0, NB - 1)
    np.add.at(H, (g[m] - 1, pred, b), 1)
    return H


def tree_map(x, fn):
    import torch
    if torch.is_tensor(x):
        return fn(x)
    if isinstance(x, list):
        return [tree_map(v, fn) for v in x]
    if isinstance(x, tuple):
        return tuple(tree_map(v, fn) for v in x)
    if isinstance(x, dict):
        return {k: tree_map(v, fn) for k, v in x.items()}
    return x


_OFFLOADED = []


def offload_features():
    """Memory only (prereg/predict_revision_gpu2.md, part T10): their trainer keeps every encoded support image (eight
    variants each) and the negative pool on the GPU. Keep them in CPU memory and move each step's batch to the GPU
    where their code concatenates it (cat_tree). Values are copied exactly; the maths is unchanged. Gate: with five
    support tiles the result must reproduce the record."""
    if _OFFLOADED:
        return
    import fewshot_ti.methods._textual as TX
    enc, cat = TX.TextualTrainer.encode_image, TX.cat_tree

    def encode_cpu(self, image):
        return tree_map(enc(self, image), lambda t: t.to('cpu'))

    def cat_dev(items):
        return tree_map(cat(items), lambda t: t.to('cuda', non_blocking=False))
    TX.TextualTrainer.encode_image = encode_cpu
    TX.cat_tree = cat_dev
    _OFFLOADED.append(True)


_CHUNKED = []


def chunk_loss(agg, pres, gidx, k, n_neg, m_pos, m_neg, present, lam_dice, lam_pres, lam_neg):
    """Their step loss restricted to the batch items with global indices gidx (positives are 0..k-1, negatives k..),
    each per-sample mean term weighted by its share of the samples, so the chunk losses SUM to their loss exactly:
    BCE / BCE-with-logits over equal-size samples and dice_loss's per-sample mean are all means over samples.
    Returns (loss, bce, dice, pres, neg) of this chunk (weighted parts, for their log line)."""
    import torch
    import torch.nn.functional as F
    from_pos = [j for j, g in enumerate(gidx) if g < k]
    from_neg = [j for j, g in enumerate(gidx) if g >= k]
    z = agg.new_zeros(())
    bce = dice = pr = neg = z
    if from_pos:
        gp = [gidx[j] for j in from_pos]
        a, t = agg[from_pos], m_pos[gp]
        w = len(gp) / k
        bce = F.binary_cross_entropy(a, t) * w
        num = 2 * (a * t).sum((-2, -1)) + 1.0          # their dice_loss (eps 1.0), per-sample mean
        den = a.sum((-2, -1)) + t.sum((-2, -1)) + 1.0
        dice = (1 - num / den).mean() * w
        pr = F.binary_cross_entropy_with_logits(pres[from_pos], torch.ones_like(pres[from_pos])) * w
    if from_neg and n_neg:
        gn = [gidx[j] - k for j in from_neg]
        w = len(gn) / n_neg
        neg = (F.binary_cross_entropy(agg[from_neg], m_neg[gn])
               + F.binary_cross_entropy_with_logits(pres[from_neg], present[gn])) * w
    return bce + lam_dice * dice + lam_pres * pr + lam_neg * neg, bce, dice, pr, neg


def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def chunk_grad(tr, TX, learnable, word, bos, order, k, n_neg, m_pos, m_neg, present, chunk, fp32=False):
    """Gradient (w.r.t. the learned tokens) and loss of chunk_loss summed over `order` (global batch indices) in
    chunks of `chunk`; chunk >= len(order) is one batch. fp32=True runs SAM 3 without their bf16 autocast."""
    import torch
    lf, lm = tr.enc.encode(learnable, word, tr.form)
    g, L = torch.zeros_like(learnable), 0.0
    for s0 in range(0, len(order), chunk):
        gidx = order[s0:s0 + chunk]
        bo = TX.cat_tree([bos[i] for i in gidx])
        if fp32:
            with torch.autocast(device_type='cuda', enabled=False):
                bo = tree_map(bo, lambda t: t.float() if t.is_floating_point() else t)
                out = _ground32(tr, bo, lf.float(), lm, len(gidx))
        else:
            out = tr._ground(bo, lf, lm, len(gidx))
        agg, pr, _ = tr._agg_soft(out)
        loss = chunk_loss(agg, pr, gidx, k, n_neg, m_pos, m_neg, present,
                          tr.lambda_dice, tr.lambda_pres, tr.lambda_neg)[0]
        gi, = torch.autograd.grad(loss, learnable, retain_graph=True)
        g += gi
        L += float(loss)
        del out, agg, pr, loss
    return g, L


def _ground32(tr, bo, lf, lm, P):
    """Their _ground without autocast (diagnostic only)."""
    import torch
    from sam3.model.data_misc import FindStage
    bo = dict(bo)
    bo["language_features"], bo["language_mask"] = lf, lm
    fi = FindStage(img_ids=torch.arange(P, dtype=torch.long, device=tr.device),
                   text_ids=torch.zeros(P, dtype=torch.long, device=tr.device),
                   input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                   input_points=None, input_points_mask=None)
    return tr.model.forward_grounding(backbone_out=bo, find_input=fi,
                                      geometric_prompt=tr.model._get_dummy_prompt(num_prompts=P), find_target=None)


def chunk_diag(tr, TX, learnable, word, bos, k, n_neg, m_pos, m_neg, present, chunk):
    """Cause analysis of gate G-chunk (prereg/predict_revision_gpu2.md amendment A3). Same step-0 inputs:
    bf16 (their setting): one batch vs itself (repeat), vs its reversed order (same maths), vs chunks;
    fp32 on a sub-batch: one batch vs chunks (is the split exact?), and bf16 vs fp32 on that sub-batch."""
    import torch
    n = len(bos)
    full = list(range(n))
    gA, LA = chunk_grad(tr, TX, learnable, word, bos, full, k, n_neg, m_pos, m_neg, present, n)
    gB, _ = chunk_grad(tr, TX, learnable, word, bos, full, k, n_neg, m_pos, m_neg, present, n)
    gP, _ = chunk_grad(tr, TX, learnable, word, bos, full[::-1], k, n_neg, m_pos, m_neg, present, n)
    gC, LC = chunk_grad(tr, TX, learnable, word, bos, full, k, n_neg, m_pos, m_neg, present, chunk)
    msg = (f"CHUNK-DIAG [{word}] n {n} bf16: repeat {_rel(gB, gA):.2e} reversed {_rel(gP, gA):.2e} "
           f"chunked {_rel(gC, gA):.2e} | loss {LA:.6f} {LC:.6f} | |g| {float(gA.norm()):.3e}")
    sub = min(int(os.environ.get('HEO_DIAG_SUB', '4')), n)
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    if os.environ.get('HEO_DIAG_NO_TF32'):          # SAM 3's model_builder turns TF32 on; true fp32 for this check
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        msg += ' || TF32 off'
    while sub >= 2:
        order = list(range(min(sub - 1, k))) + list(range(k, k + min(1, n_neg)))
        order = (order + [i for i in full if i not in order])[:sub]
        try:
            f1, L1 = chunk_grad(tr, TX, learnable, word, bos, order, k, n_neg, m_pos, m_neg, present, sub, True)
            f2, _ = chunk_grad(tr, TX, learnable, word, bos, order, k, n_neg, m_pos, m_neg, present, sub, True)
            fc, L2 = chunk_grad(tr, TX, learnable, word, bos, order, k, n_neg, m_pos, m_neg, present, sub // 2, True)
            b1, _ = chunk_grad(tr, TX, learnable, word, bos, order, k, n_neg, m_pos, m_neg, present, sub)
            bc, _ = chunk_grad(tr, TX, learnable, word, bos, order, k, n_neg, m_pos, m_neg, present, sub // 2)
            msg += (f" || sub {sub} fp32: repeat {_rel(f2, f1):.2e} chunked {_rel(fc, f1):.2e} "
                    f"loss {L1:.7f} {L2:.7f} | bf16: chunked {_rel(bc, b1):.2e} bf16-vs-fp32 {_rel(b1, f1):.2e} "
                    f"| vs fp32 one batch: bf16 one-batch {_rel(b1, f1):.2e} bf16 chunked {_rel(bc, f1):.2e} "
                    f"fp32 chunked {_rel(fc, f1):.2e}")
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            sub //= 2
    else:
        msg += " || fp32 sub-batch did not fit"
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    print(msg, flush=True)
    torch.cuda.empty_cache()


def chunk_steps(chunk):
    """Memory only (prereg/predict_revision_gpu2.md amendment A2, T10 ten support tiles): their training step sends
    all support variants plus the step's negatives through SAM 3 as ONE batch (10 + 2 images do not fit 16 GB; the
    recorded 5 + 2 do). This replaces TextualTrainer.train_class by their own code with the forward/backward of each
    step split into chunks of at most `chunk` images and the gradients summed (chunk_loss: the chunk losses sum to
    their loss). Random draws (variants, negatives), optimiser, schedule, EMA, logging and fits are theirs, in their
    order. With chunk >= the batch it is their step exactly."""
    if _CHUNKED:
        return
    import fewshot_ti.methods._textual as TX
    import numpy as np_
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def train_class(self, support, word, negatives=None, init_word=None):
        pos = self._precompute_pos(support)
        lf_t, lm_t = self.text_features(word)
        fit0 = self.fit_iou(pos, lf_t, lm_t)
        print(f"    [{word}] text-prompt support fit IoU = {np_.mean(fit0):.3f} "
              f"({', '.join(f'{x:.2f}' for x in fit0)})", flush=True)
        learnable = nn.Parameter(self.enc.init_random(self.M, word=word) if self.init == "random"
                                 else self.enc.init_token(init_word or word, self.M))
        ema = learnable.detach().clone()
        opt = torch.optim.Adam([learnable], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps)
        rng = random.Random(0)
        negatives = negatives or []
        use_neg = self.lambda_neg > 0 and self.neg_per_step > 0 and negatives
        k = len(pos)
        for step in range(self.steps):
            opt.zero_grad()
            ts = [rng.randrange(len(p["variants"])) for p in pos]
            bos = [p["variants"][t] for p, t in zip(pos, ts)]
            negs = rng.sample(negatives, min(self.neg_per_step, len(negatives))) if use_neg else []
            bos += [n["bo"] for n in negs]
            lf, lm = self.enc.encode(learnable, word, self.form)
            m_pos = m_neg = present = None
            tot = [0.0] * 5
            starts = list(range(0, len(bos), chunk))
            for ci, s0 in enumerate(starts):
                gidx = list(range(s0, min(s0 + chunk, len(bos))))
                out = self._ground(TX.cat_tree([bos[g] for g in gidx]), lf, lm, len(gidx))
                agg, pres_logit, hw = self._agg_soft(out)
                if not self._asserted:
                    assert agg.requires_grad, "no gradient reaches the aggregation"
                    self._asserted = True
                if m_pos is None:
                    m_pos = torch.stack([F.interpolate(p["masks"][t][None, None], hw, mode="nearest")[0, 0]
                                         for p, t in zip(pos, ts)])
                    if negs:
                        m_neg = torch.stack([F.interpolate(n["target"][None, None], hw, mode="nearest")[0, 0]
                                             for n in negs])
                        present = (m_neg.flatten(1).amax(1, keepdim=True) > 0).float()
                parts = chunk_loss(agg, pres_logit, gidx, k, len(negs), m_pos, m_neg, present,
                                   self.lambda_dice, self.lambda_pres, self.lambda_neg)
                parts[0].backward(retain_graph=ci < len(starts) - 1)     # lf's graph is shared by the chunks
                for i_, v in enumerate(parts):
                    tot[i_] += float(v.detach())
                del out, agg, pres_logit, parts
            if os.environ.get('HEO_CHUNK_CHECK') and step == 0:     # gate G-chunk (GPU): one-batch step, same inputs
                g_ch = learnable.grad.detach().clone()
                lf2, lm2 = self.enc.encode(learnable, word, self.form)
                a2, p2, _ = self._agg_soft(self._ground(TX.cat_tree(bos), lf2, lm2, len(bos)))
                full = chunk_loss(a2, p2, list(range(len(bos))), k, len(negs), m_pos, m_neg, present,
                                  self.lambda_dice, self.lambda_pres, self.lambda_neg)[0]
                g_full, = torch.autograd.grad(full, learnable)
                print(f"CHUNK-CHECK [{word}] loss one-batch {float(full):.6f} chunked {tot[0]:.6f} "
                      f"rel-grad-diff {float((g_ch - g_full).norm() / g_full.norm().clamp_min(1e-12)):.2e} "
                      f"chunks {len(starts)}", flush=True)
                del a2, p2, full, g_full
            if os.environ.get('HEO_CHUNK_DIAG') and step == 0:      # G-chunk cause analysis (amendment A3), no training
                chunk_diag(self, TX, learnable, word, bos, k, len(negs), m_pos, m_neg, present, chunk)
                return lf.detach(), lm.detach(), 0.0
            opt.step()
            sched.step()
            with torch.no_grad():
                ema.mul_(self.ema_decay).add_(learnable.detach(), alpha=1 - self.ema_decay)
            if step == 0 or (step + 1) % self.log_every == 0:
                g = learnable.grad.norm().item() if learnable.grad is not None else 0.0
                msg = (f"    [{word}] step {step+1}/{self.steps} L={tot[0]:.4f} "
                       f"(bce {tot[1]:.3f} dice {tot[2]:.3f} pres {tot[3]:.3f} neg {tot[4]:.3f}) |g|={g:.3f}"
                       f" chunks={len(starts)}")
                if step == 0 or (step + 1) % self.fit_every == 0:
                    with torch.no_grad():
                        lf_c, lm_c = self.enc.encode(learnable, word, self.form)
                    msg += f" fit={np_.mean(self.fit_iou(pos, lf_c, lm_c)):.3f}"
                print(msg, flush=True)
        with torch.no_grad():
            lf, lm = self.enc.encode(ema, word, self.form)
            fit_e = self.fit_iou(pos, lf, lm)
        print(f"    [{word}] final EMA support fit IoU = {np_.mean(fit_e):.3f} "
              f"({', '.join(f'{x:.2f}' for x in fit_e)})", flush=True)
        return lf.detach(), lm.detach(), float(np_.mean(fit_e))
    TX.TextualTrainer.train_class = train_class
    _CHUNKED.append(chunk)


def support_seed_of(draw, n, c, support_seed=0):
    """Seed of the support pick. support_seed 0 is the recorded formula (prereg/predict_heo_audit.md); other values
    give further support draws (prereg/predict_revision_gpu.md G2), as their runner's --seed does."""
    return SEED * 1000 + draw * 100 + n * 10 + c + 100000 * support_seed


def pick_support(areas, n_px, seed, k_max=K_MAX, min_px=MIN_PX, min_rel=MIN_REL):
    """areas: tile -> labelled pixels of the class. Their filter (>= min_px; prefer >= min_rel of the tile), then a
    seeded sample of at most k_max tiles."""
    cands = sorted(t for t, a in areas.items() if a >= min_px)
    big = [t for t in cands if areas[t] >= min_rel * n_px[t]]
    if big:
        cands = big
    if len(cands) > k_max:
        cands = sorted(random.Random(seed).sample(cands, k_max))
    return cands


# ============================================================================ plan
def cmd_plan(a):
    sys.path.insert(0, str(REPO / 'scripts'))
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import cache_stride
    plan = {}
    for ds in DATASETS:
        Ss = [pc.selection(ds, a.fair_dir, a.alt_root, draw=d) for d in DRAWS]
        S0 = Ss[0]
        rec = S0['rec']
        kc = S0['k'] if not S0['sep'] else int(rec['grid_stride']) // cache_stride(S0['cal_cache'])
        img_ev, ann_ev, img_cal, ann_cal = [None if x is None else str(Path(x).expanduser()) for x in IMG[ds]]
        if not S0['sep']:
            img_cal, ann_cal = img_ev, ann_ev
        draws = []
        for S in Ss:
            draws.append(dict(draw=S['draw'], ev=sorted(S['ev']),
                              cal={str(n): sb.cal_subset(S, n) for n in NS}))
        files = {}
        for S in Ss:
            for s in S['ev']:
                files[s] = dict(cache=str(S['files_ev'][s]), k=int(S['k']), img=img_ev, ann=ann_ev)
            for n in NS:
                for s in sb.cal_subset(S, n):
                    files['cal:' + s] = dict(cache=str(S['files_cal'][s]), k=int(kc), img=img_cal, ann=ann_cal)
        for key, f in files.items():
            stem = key.split(':', 1)[-1]
            for d_ in (f['img'], f['ann']):
                if not (Path(d_) / (stem + '.png')).is_file():
                    raise SystemExit('⛔ plan: %s has no %s.png' % (d_, stem))
        plan[ds] = dict(classes=rec['classes'], bg=int(S0['bg']), real=list(S0['real']), tau=float(S0['tau']),
                        grid=int(S0['grid']), draws=draws, files=files)
        print('%s: %d evaluation tiles in the union, %d calibration tiles, grid stride %d, tau %.2f'
              % (ds, sum(1 for k_ in files if not k_.startswith('cal:')),
                 sum(1 for k_ in files if k_.startswith('cal:')), S0['grid'], S0['tau']))
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan))
    print('wrote', out)


# ============================================================================ run (their venv, cwd = their repo)
def cmd_run(a):
    import torch
    from PIL import Image
    root = Path.cwd()
    if not (root / 'fewshot_ti').is_dir():
        raise SystemExit('⛔ run this stage from the FewShot-OVRS-TI checkout')
    sys.path[:0] = [str(root / 'fewshot_ti' / 'mmseg_shim'), str(root)]
    from fewshot_ti import datasets as gd
    from fewshot_ti.base import SupportExample
    from fewshot_ti.config import get, load_config
    from fewshot_ti.methods import build_method
    from fewshot_ti.protocol import SegEarthScorer
    from fewshot_ti.runner_generic import _primary, _text_spec

    ds = a.dataset
    P = json.loads(Path(a.plan).expanduser().read_text())[ds]
    out = Path(a.out).expanduser() / ds
    out.mkdir(parents=True, exist_ok=True)
    R = gd.REGISTRY[ds]
    names, prompts = list(R['display']), [list(p) for p in R['prompts']]
    nc = len(names)
    if nc != len(P['classes']):
        raise SystemExit('⛔ G-cls: %d classes in their registry, %d in the record' % (nc, len(P['classes'])))
    gt_loader = gd.make_gt_loader(R['reduce_zero'])
    cfg = load_config('configs/fewshot/ti.yaml', [])
    k_grid = P['grid']

    def build():
        sc = SegEarthScorer(confidence_threshold=R['conf_thd'], device='cuda',
                            use_sem_seg=get(cfg, 'eval.use_sem_seg', True),
                            use_presence_score=get(cfg, 'eval.use_presence_score', True),
                            use_transformer_decoder=get(cfg, 'eval.use_transformer_decoder', True),
                            checkpoint_path=None).build()
        return sc

    # Memory only (16 GB card): their trainer keeps every cached backbone output on the GPU (8 symmetries per support
    # tile plus the negative pool). We keep those caches on the CPU and move each training batch to the GPU when it
    # is concatenated. Their files are not edited and no value changes.
    from fewshot_ti.methods import _textual as _tx

    def _move(x, dev):
        if torch.is_tensor(x):
            return x.to(dev)
        if isinstance(x, list):
            return [_move(v, dev) for v in x]
        if isinstance(x, tuple):
            return tuple(_move(v, dev) for v in x)
        if isinstance(x, dict):
            return {k_: _move(v, dev) for k_, v in x.items()}
        return x

    _enc0, _cat0 = _tx.TextualTrainer.encode_image, _tx.cat_tree
    _tx.TextualTrainer.encode_image = lambda self, image: _move(_enc0(self, image), 'cpu')
    _tx.cat_tree = lambda items: _move(_cat0(items), 'cuda')

    scorer = build()
    gchunk = max(16, get(cfg, 'eval.ground_chunk', 64))

    def paths(key):
        f = P['files'][key]
        stem = key.split(':', 1)[-1]
        return stem, f, os.path.join(f['img'], stem + '.png'), os.path.join(f['ann'], stem + '.png')

    gt_ok = {}

    def gt_of(key):
        """Ground truth on the record's grid, from the recorded cache; checked once against their loader."""
        stem, f, _, ann = paths(key)
        with np.load(f['cache']) as z:
            g = np.asarray(z['gt'])[::f['k'], ::f['k']].astype(np.int32)
        if key not in gt_ok:
            theirs = gt_loader(ann).astype(np.int32)
            theirs = np.where(theirs == 255, 0, theirs + 1)[::k_grid, ::k_grid]
            if theirs.shape != g.shape or not np.array_equal(theirs, g):
                raise SystemExit('⛔ G-gt: %s: their label loader and the recorded cache disagree' % key)
            gt_ok[key] = True
        return g

    def volume(key, specs):
        _, _, img, _ = paths(key)
        image = Image.open(img).convert('RGB')
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            scorer.set_image_batch([image])
            v = scorer.score_volume_multi(specs, ground_chunk=gchunk)[0]
        return v[:, ::k_grid, ::k_grid].float().cpu().numpy()

    def hists(keys, specs, path, label):
        if path.is_file():
            return
        t0 = time.time()
        H = np.zeros((len(keys), nc, nc, NB), np.int32)
        for i, key in enumerate(keys):
            g = gt_of(key)
            v = volume(key, specs)
            if v.shape[1:] != g.shape:
                raise SystemExit('⛔ G-shape: %s: scores %s, labels %s' % (key, v.shape, g.shape))
            H[i] = tile_hist_np(v, g)
            if int(H[i].sum()) != int((g > 0).sum()):
                raise SystemExit('⛔ G-count: %s' % key)
            if (i + 1) % 200 == 0:
                print('    %s %d/%d (%.2f s/tile)' % (label, i + 1, len(keys), (time.time() - t0) / (i + 1)), flush=True)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, keys=np.array(keys), H=H, seconds=time.time() - t0)
        os.replace(tmp, path)
        print('  %s: %d tiles, %.2f s/tile' % (label, len(keys), (time.time() - t0) / max(1, len(keys))), flush=True)

    zs_specs = [_text_spec(prompts[c]) for c in range(nc)]
    draws = P['draws'] if a.draws is None else [d for d in P['draws'] if d['draw'] in a.draws]
    ns = NS if a.ns is None else a.ns
    all_ev = sorted(set().union(*[set(d['ev']) for d in draws]))
    all_cal = sorted(set('cal:' + s for d in draws for n in ns for s in d['cal'][str(n)]))
    if a.limit:
        all_ev = all_ev[:a.limit]
    # determinism of their zero-shot path, on the first tile
    v1, v2 = volume(all_ev[0], zs_specs), volume(all_ev[0], zs_specs)
    if float(np.abs(v1 - v2).max()) > 1e-3:
        raise SystemExit('⛔ G-det: the zero-shot volume is not repeatable (max difference %.4f)' % np.abs(v1 - v2).max())
    hists(all_ev, zs_specs, out / 'zs_ev.npz', 'zero-shot, evaluation tiles')
    hists(all_cal, zs_specs, out / 'zs_cal.npz', 'zero-shot, calibration tiles')
    if a.zs_only:
        return

    for d in draws:
        for n in ns:
            tag = ('d%d_n%d' % (d['draw'], n) + ('_s%d' % a.support_seed if a.support_seed else '')
                   + ('_k%d' % a.k_max if a.k_max != K_MAX else '') + ('_off' if a.offload and a.k_max == K_MAX else '') + ('_c%d' % a.chunk if a.chunk and a.k_max == K_MAX else ''))
            done = out / ('ti_%s_ev.npz' % tag)
            if done.is_file() and (out / ('ti_%s.json' % tag)).is_file():
                print('  %s: done before' % tag)
                continue
            cal = ['cal:' + s for s in d['cal'][str(n)]]
            gts, npx = {}, {}
            for key in cal:
                _, _, _, ann = paths(key)
                gts[key] = gt_loader(ann)
                npx[key] = gts[key].size
            support, picked = {}, {}
            for c in range(1, nc):                               # index 0 stays on its name, as in their runner
                areas = {key: int((gts[key] == c).sum()) for key in cal}
                keys = pick_support(areas, npx, seed=support_seed_of(d['draw'], n, c, a.support_seed), k_max=a.k_max)
                picked[names[c]] = [k_.split(':', 1)[-1] for k_ in keys]
                if not keys:
                    print('  %s: %s has no support tile, left on its name' % (tag, names[c]))
                    continue
                exs = []
                for key in keys:
                    stem, _, img, ann = paths(key)
                    exs.append(SupportExample(image=Image.open(img).convert('RGB'),
                                              mask=(gts[key] == c).astype(np.uint8), class_name=names[c],
                                              patch_id=stem, gt_path=ann))
                support[names[c]] = exs
            if a.offload:
                offload_features()
            if a.chunk:
                chunk_steps(a.chunk)
            method = build_method('ti', cfg)
            method.build(scorer=scorer, device='cuda')
            method.cls_meta = {names[c]: (c, _primary(prompts[c])) for c in range(nc)}
            method.gt_loader = gt_loader
            method.token_cache = str(out / ('tokens_%s.pt' % tag))
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            method.train(support, [names[c] for c in range(1, nc) if names[c] in support])
            t_train = time.time() - t0
            missing = [c for c in support if c not in method.tokens]
            if missing:
                raise SystemExit('⛔ G-tok: no token for %s' % missing)
            ti_specs = [method.unseen_spec(names[c], _primary(prompts[c]), c) if names[c] in method.tokens
                        else _text_spec(prompts[c]) for c in range(nc)]
            ev = d['ev'][:a.limit] if a.limit else d['ev']
            if a.ev_sub:                       # prereg/predict_revision_gpu.md G2: score Stage B's 300 tiles only
                sub = set(str(x) for x in np.load(Path(a.ev_sub).expanduser() / ('pub_%s_d%d.npz' % (ds, d['draw'])))['ev'])
                ev = [s for s in ev if s in sub]
                if len(ev) != len(sub):
                    raise SystemExit('⛔ G-sub: %d of Stage B\'s %d tiles are among the evaluation tiles' % (len(ev), len(sub)))
            hists(cal, ti_specs, out / ('ti_%s_cal.npz' % tag), 'tokens %s, its calibration tiles' % tag)
            hists(ev, ti_specs, done, 'tokens %s, evaluation tiles' % tag)
            (out / ('ti_%s.json' % tag)).write_text(json.dumps(dict(
                draw=d['draw'], n=n, support=picked, fits={k_: float(v) for k_, v in method.fits.items()},
                train_seconds=t_train, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                steps=get(cfg, 'train.steps'), lr=get(cfg, 'train.lr'), k_max=a.k_max, offload=bool(a.offload), chunk=a.chunk,
                support_seed=a.support_seed)))
            print('  %s: trained in %.0f s, peak %.1f GB, support fit %s' % (
                tag, t_train, torch.cuda.max_memory_allocated() / 2 ** 30,
                ', '.join('%s %.2f' % kv for kv in method.fits.items())), flush=True)
            del method
            torch.cuda.empty_cache()
    print('RUN %s DONE' % ds, flush=True)


# ============================================================================ score
def conf_tiles(H, taus, bg):
    """Per-tile confusion (T, nc, ncp) from per-tile histograms under per-class thresholds (tau_oracle's rule)."""
    T, nc = H.shape[0], H.shape[1]
    ncp = max(nc, bg + 1)
    e = np.clip(np.rint(np.asarray(taus, float) * NB).astype(int), 0, NB)
    C = np.zeros((T, nc, ncp), np.float64)
    for p in range(nc):
        if p == bg:
            C[:, :, bg] += H[:, :, p, :].sum(-1)
            continue
        keep = H[:, :, p, e[p]:].sum(-1)
        C[:, :, p] += keep
        C[:, :, bg] += H[:, :, p, :].sum(-1) - keep
    return C


def land_full(C, real):
    C = np.asarray(C, np.float64)
    nc = C.shape[-2]
    tp = C[..., np.arange(nc), np.arange(nc)]
    den = C.sum(-1) + C.sum(-2)[..., :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(den > 0, 100.0 * tp / den, np.nan)
        return np.nanmean(v[..., real], -1), np.nanmean(v, -1), v


def score_dataset(d, ds, plan, fair_dir, alt_root, pb_dir, stagec, workers, sb_dir):
    sys.path.insert(0, str(REPO / 'scripts'))
    import multiprocessing as mp
    import point_budget as pb
    import prompt_ceiling as pc
    P = plan[ds]
    bg, real, tau, nc = P['bg'], P['real'], P['tau'], len(P['classes'])
    ncp = max(nc, bg + 1)
    z = np.load(d / ds / 'zs_ev.npz')
    zkeys, ZH = [str(k) for k in z['keys']], z['H']
    zpos = {k: i for i, k in enumerate(zkeys)}
    zc = np.load(d / ds / 'zs_cal.npz')
    zcpos = {str(k): i for i, k in enumerate(zc['keys'])}
    pbm = json.loads((Path(pb_dir) / ('pb_%s.json' % ds)).read_text())
    res = dict(dataset=ds, classes=P['classes'], real=real, cells={}, cells_all={}, gates=[], cost=[], n_sub=[])
    for dr in P['draws']:
        draw, ev = dr['draw'], dr['ev']
        S = pc.selection(ds, fair_dir, alt_root, draw=draw)
        keys = pb.scene_keys_of(ds, ev)
        sub300 = [str(k) for k in np.load(Path(sb_dir).expanduser() / ('pub_%s_d%d.npz' % (ds, draw)))['ev']]
        if not set(sub300) <= set(ev):
            raise SystemExit('⛔ G-sub: %s draw %d: Stage B\'s tiles are not among the evaluation tiles' % (ds, draw))
        in300 = np.array([s in set(sub300) for s in ev])
        res['n_sub'].append(int(in300.sum()))

        def cells_of(arms, mask, salt):                      # amendment A1: the same arms on a subset of the tiles
            kk = [k for k, m_ in zip(keys, mask) if m_]
            uniq = sorted(set(kk))
            g = np.array([uniq.index(k) for k in kk])
            rb = np.random.default_rng([SEED, draw, salt])
            Wb = np.ones((B_BOOT, len(uniq)))
            for b in range(1, B_BOOT):
                Wb[b] = np.bincount(rb.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
            out = {}
            for k, C in arms.items():
                Cs = np.zeros((len(uniq),) + C.shape[1:])
                np.add.at(Cs, g, C[mask])
                lf = land_full(Cs.sum(0), real)
                out[k] = dict(land=float(lf[0]), full=float(lf[1]), per_class=[float(x) for x in lf[2]],
                              boot=land_full((Wb @ Cs.reshape(len(uniq), -1)).reshape((B_BOOT,) + Cs.shape[1:]),
                                             real)[0])
            return out

        scenes = lambda C: C                                 # arms are kept per tile; scenes are formed in cells_of

        Hz = ZH[[zpos[s] for s in ev]]
        pub = np.full(nc, tau)
        arms = {'Z_A': scenes(conf_tiles(Hz, pub, bg))}
        # the record's pipeline on the same tiles: A, and scale + thresholds fitted on the same n tiles
        prm = [x for x in pbm['draws'] if x['draw'] == draw][0]['params']
        Wm = np.stack([np.ones(nc)] + [np.array(prm['D%d' % n]['w']) for n in NS])
        EC = np.stack([pb.edges_of(pub)] + [pb.edges_of(prm['D%d' % n]['tau_c']) for n in NS])
        pb._G.update(nc=nc, bg=bg, EB=np.stack([pb.edges_of(pub)]), W=Wm, EC=EC)
        jobs = [(s, S['files_ev'][s], S['k']) for s in ev]
        CC = np.zeros((len(ev), len(Wm), nc, ncp))
        pos = {s: i for i, s in enumerate(ev)}
        with mp.get_context('fork').Pool(workers) as pool:
            for s, cb, cc in pool.imap_unordered(pb._eval_tile, jobs, chunksize=4):
                CC[pos[s]] = cc
        arms['P_A'] = scenes(CC[:, 0])
        for j, n in enumerate(NS):
            arms['P_C%d' % n] = scenes(CC[:, 1 + j])
        for n in NS:
            tag = 'd%d_n%d' % (draw, n)
            t = np.load(d / ds / ('ti_%s_ev.npz' % tag))
            if [str(k) for k in t['keys']] != ev:
                raise SystemExit('⛔ G-tiles: %s %s was scored on other tiles' % (ds, tag))
            Ht = t['H']
            arms['H_A%d' % n] = scenes(conf_tiles(Ht, pub, bg))
            tc = np.load(d / ds / ('ti_%s_cal.npz' % tag))
            tb, _ = pb.fit_tau_fast(tc['H'].astype(np.int64).sum(0), bg)
            arms['H_B%d' % n] = scenes(conf_tiles(Ht, tb, bg))
            cal = ['cal:' + s for s in dr['cal'][str(n)]]
            zb, _ = pb.fit_tau_fast(zc['H'][[zcpos[k] for k in cal]].astype(np.int64).sum(0), bg)
            arms['Z_B%d' % n] = scenes(conf_tiles(Hz, zb, bg))
            m = json.loads((d / ds / ('ti_%s.json' % tag)).read_text())
            res['cost'].append(dict(draw=draw, n=n, train_seconds=m['train_seconds'], peak_gb=m['peak_gb'],
                                    s_per_tile=float(t['seconds']) / len(ev), fits=m['fits'],
                                    k={c: len(v) for c, v in m['support'].items()}))
        res['gates'].append(dict(draw=draw, Z_A=float(land_full(arms['Z_A'].sum(0), real)[0]),
                                 P_A=float(land_full(arms['P_A'].sum(0), real)[0]), rec_A=S['s0']['A_land']))
        if abs(res['gates'][-1]['P_A'] - S['s0']['A_land']) > TOL_REC:
            raise SystemExit('⛔ G-A: %s draw %d: %.3f, the record says %.3f' % (ds, draw, res['gates'][-1]['P_A'],
                                                                                 S['s0']['A_land']))
        res['cells'][draw] = cells_of(arms, in300, 77)
        res['cells_all'][draw] = cells_of(arms, np.ones(len(ev), bool), 78)
    sc = stagec['per'][ds]
    res['stagec'] = {str(n): sc[str(n)]['land'] for n in NS}
    for n in NS:
        for arm, key in (('P_C%d' % n, 'P_C'), ('P_A', 'P_A')):
            mine = np.mean([res['cells'][dr['draw']][arm]['land'] for dr in P['draws']])
            if abs(mine - sc[str(n)]['land'][key]) > 0.02:
                raise SystemExit('⛔ G-rec: %s n=%d: %s %.3f here, Stage C recorded %.3f' % (ds, n, key, mine,
                                                                                         sc[str(n)]['land'][key]))
    return res


def stat(res, expr, cells='cells'):
    """expr: list of (sign, arm). Mean over draws of the signed sum; 95% scene bootstrap, paired across arms."""
    acc = []
    for cell in res[cells].values():
        acc.append(sum(sg * cell[a]['boot'] for sg, a in expr))
    v = np.mean(acc, 0)
    return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]


def mean_arm(res, arm, key='land', cells='cells'):
    return float(np.mean([c[arm][key] for c in res[cells].values()]))


def need_of(k, n):
    return k if n >= 3 else max(1, math.ceil(k * n / 3))


def predictions(R):
    dss = list(R)
    P = []

    def add(pid, text, cells, k, need, star=False):
        P.append(dict(id=pid, text=text, cells=cells, passed=int(k), need=int(need), ok=bool(k >= need), star=star))

    fmt = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)
    # D1: the fused student against textual inversion, each over its own base, 25 tiles
    c = {}
    for ds in dss:
        h = stat(R[ds], [(1, 'H_A25'), (-1, 'Z_A')])[0]
        fs = R[ds]['stagec']['25']['FS'] - R[ds]['stagec']['25']['P_A']
        c[ds] = fs - h
    add('D1', 'with 25 labelled tiles the fused student gains more over its base than textual inversion does over '
        'its own: (FS − P_A) − (H_A − Z_A) >= %+.1f on >= 2 of 3' % D1_MARGIN,
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(v >= D1_MARGIN for v in c.values()), need_of(2, len(dss)), star=True)
    c = {ds: stat(R[ds], [(1, 'P_C25'), (-1, 'P_A'), (-1, 'H_A25'), (1, 'Z_A')]) for ds in dss}
    add('D2', 'with 25 tiles, scale + thresholds are not clearly behind textual inversion: (P_C − P_A) − (H_A − Z_A), '
        'interval not wholly below %+.1f, on >= 2 of 3' % D2_MARGIN,
        {ds: fmt(c[ds]) for ds in dss}, sum(v[2] >= D2_MARGIN for v in c.values()), need_of(2, len(dss)), star=True)
    c = {ds: stat(R[ds], [(1, 'H_A5'), (-1, 'Z_A')]) for ds in dss if ds == 'loveda'}
    add('D3', 'on LoveDA with 5 tiles textual inversion is below zero-shot (interval below 0), as its paper reports',
        {ds: fmt(c[ds]) for ds in c}, sum(v[2] < 0 for v in c.values()), 1 if c else 0)
    c = {ds: stat(R[ds], [(1, 'H_B25'), (-1, 'H_A25')]) for ds in dss}
    add('D4', 'refitting the per-class thresholds on the same 25 tiles adds to textual inversion (interval above 0), '
        'on >= 2 of 3', {ds: fmt(c[ds]) for ds in dss}, sum(v[1] > 0 for v in c.values()), need_of(2, len(dss)))
    c = {ds: stat(R[ds], [(1, 'H_A5'), (-1, 'Z_A'), (-1, 'P_C5'), (1, 'P_A')]) for ds in dss}
    add('D5', 'with 5 tiles textual inversion beats scale + thresholds (interval above 0), on >= 2 of 3',
        {ds: fmt(c[ds]) for ds in dss}, sum(v[1] > 0 for v in c.values()), need_of(2, len(dss)))
    c = {}
    for ds in dss:
        h = stat(R[ds], [(1, 'H_B25'), (-1, 'Z_A')])[0]
        c[ds] = h - (R[ds]['stagec']['25']['L_B'] - R[ds]['stagec']['25']['P_A'])
    add('D6', 'input-token inversion and our output-side learned prompts, both with thresholds refitted, gain the '
        'same within %.1f at 25 tiles: (H_B − Z_A) − (L_B − P_A), on >= 2 of 3' % D6_BAND,
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(abs(v) <= D6_BAND for v in c.values()), need_of(2, len(dss)))
    return P


def branch(P):
    ok = {p['id']: p['ok'] for p in P}
    if ok['D1'] and ok['D2']:
        return ('D1 and D2 hold: on the same labelled tiles textual inversion is matched by per-class scale and '
                'thresholds and passed by the fused student. It enters the equal-label comparison as an absorbed step.')
    if ok['D1']:
        return ('D1 holds, D2 fails: textual inversion beats scale and thresholds on the same tiles but not the fused '
                'student. It is the strongest label-only use of a frozen SAM 3 here and is reported as such.')
    return ('D1 fails: textual inversion keeps up with the fused student at 25 tiles. The paper\'s claim that the '
            'student is the best use of 25 tiles is withdrawn for these datasets and the result is reported.')


def cmd_score(a):
    d = Path(a.dir).expanduser()
    plan = json.loads((d / 'plan.json').read_text())
    stagec = json.loads(Path(a.stagec).expanduser().read_text())
    R = {}
    for ds in DATASETS:
        if (d / ds / ('ti_d%d_n%d_ev.npz' % (DRAWS[-1], NS[-1]))).is_file():
            R[ds] = score_dataset(d, ds, plan, a.fair_dir, a.alt_root, a.pb_dir, stagec, a.workers, a.sb_dir)
    P = predictions(R)
    L = ['# Stage D: textual inversion (Heo & Park, released code) at equal labels: scorecard', '',
         'Generated by `scripts/heo_audit.py score`. Pre-registration: `prereg/predict_heo_audit.md`.',
         'Land-cover mIoU (catch-all excluded) on Stage B\'s 300 evaluation tiles per draw (amendment A1; the '
         'tiles Stage B and C were scored on), mean of %d draws, the record\'s '
         'scoring rule for every arm. Z = their zero-shot pipeline, H = their learned tokens (A: published '
         'threshold, B: thresholds refitted on the same tiles). P = the record\'s SegEarth-OV3 (A: published, '
         'C: scale + thresholds on the same tiles). L_B, SS, FS: Stage B/C records, same tiles.' % len(DRAWS), '',
         '## Predictions', '', '| | prediction | ' + ' | '.join(R) + ' | passed | verdict |',
         '|---|---|' + '---|' * (len(R) + 2)]
    for p in P:
        L.append('| %s%s | %s | %s | %d (need %d) | %s |' % (
            p['id'], ' ⭐' if p['star'] else '', p['text'], ' | '.join(p['cells'].get(ds, 'n/a') for ds in R),
            p['passed'], p['need'], '✅' if p['ok'] else '⛔'))
    L += ['', '**Branch:** ' + branch(P), '']
    for n in NS:
        L += ['## %d labelled tiles' % n, '',
              '| dataset | Z_A | H_A | H_B | H_A − Z_A [95%] | H_B − Z_A | P_A | P_C | P_C − P_A [95%] | '
              'L_B − P_A | SS − P_A | FS − P_A |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for ds, r in R.items():
            s = r['stagec'][str(n)]
            L.append('| %s | %.2f | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | %+.2f | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | '
                     '%+.2f | %+.2f | %+.2f |' % (
                         ds, mean_arm(r, 'Z_A'), mean_arm(r, 'H_A%d' % n), mean_arm(r, 'H_B%d' % n),
                         *stat(r, [(1, 'H_A%d' % n), (-1, 'Z_A')]), stat(r, [(1, 'H_B%d' % n), (-1, 'Z_A')])[0],
                         mean_arm(r, 'P_A'), mean_arm(r, 'P_C%d' % n), *stat(r, [(1, 'P_C%d' % n), (-1, 'P_A')]),
                         s['L_B'] - s['P_A'], s['SS'] - s['P_A'], s['FS'] - s['P_A']))
        L += ['', 'Full mIoU: ' + '; '.join('%s Z_A %.2f, H_A %.2f, P_A %.2f, P_C %.2f' % (
            ds, mean_arm(r, 'Z_A', 'full'), mean_arm(r, 'H_A%d' % n, 'full'), mean_arm(r, 'P_A', 'full'),
            mean_arm(r, 'P_C%d' % n, 'full')) for ds, r in R.items()), '']
    L += ['## All evaluation tiles (descriptive, amendment A1; no verdict is read from this table)', '',
          '| dataset | tiles | n | Z_A | H_A | H_B | H_A − Z_A [95%] | P_A | P_C | P_C − P_A [95%] | '
          '(P_C − P_A) − (H_A − Z_A) [95%] |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        for n in NS:
            ca = dict(cells='cells_all')
            L.append('| %s | %d | %d | %.2f | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | %.2f | %.2f | %+.2f [%+.2f, %+.2f] '
                     '| %+.2f [%+.2f, %+.2f] |' % (
                         ds, len(plan[ds]['draws'][0]['ev']), n, mean_arm(r, 'Z_A', **ca),
                         mean_arm(r, 'H_A%d' % n, **ca), mean_arm(r, 'H_B%d' % n, **ca),
                         *stat(r, [(1, 'H_A%d' % n), (-1, 'Z_A')], **ca), mean_arm(r, 'P_A', **ca),
                         mean_arm(r, 'P_C%d' % n, **ca), *stat(r, [(1, 'P_C%d' % n), (-1, 'P_A')], **ca),
                         *stat(r, [(1, 'P_C%d' % n), (-1, 'P_A'), (-1, 'H_A%d' % n), (1, 'Z_A')], **ca)))
    L += ['', '## Per class, 25 tiles (IoU, mean of draws)', '', '| dataset | class | Z_A | H_A | H_B | P_A | P_C |',
          '|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        for c in r['real']:
            pc_ = lambda arm: float(np.nanmean([cell[arm]['per_class'][c] for cell in r['cells'].values()]))
            L.append('| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f |' % (ds, r['classes'][c], pc_('Z_A'), pc_('H_A25'),
                                                                        pc_('H_B25'), pc_('P_A'), pc_('P_C25')))
    L += ['', '## The two pipelines at zero labels (their zero-shot scorer against the record)', '']
    for ds, r in R.items():
        L.append('- %s: ' % ds + '; '.join('draw %d Z_A %.2f, record A %.2f' % (g['draw'], g['Z_A'], g['rec_A'])
                                           for g in r['gates']))
    L += ['', '## Cost and support', '', '| dataset | draw | n | support tiles per class | support fit IoU | '
          'training (min) | s/tile | peak GB |', '|---|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        for c in r['cost']:
            L.append('| %s | %d | %d | %s | %s | %.1f | %.2f | %.1f |' % (
                ds, c['draw'], c['n'], ', '.join('%s %d' % kv for kv in c['k'].items()),
                ', '.join('%s %.2f' % kv for kv in c['fits'].items()), c['train_seconds'] / 60, c['s_per_tile'],
                c['peak_gb']))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        for r in R.values():
            for cell in list(r['cells'].values()) + list(r['cells_all'].values()):
                for v in cell.values():
                    v.pop('boot')
        Path(a.json).write_text(json.dumps(dict(results=R, predictions=P, branch=branch(P)), indent=1))


# ============================================================================ self-test (our Python, CPU)
def selftest(a):
    sys.path.insert(0, str(REPO / 'scripts'))
    from argmax_reorder import hist_at
    from tau_oracle import confusion_at
    ok = True

    def check(c, msg):
        nonlocal ok
        print('  %s %s' % ('✅' if c else '⛔', msg))
        ok = ok and bool(c)

    rng = np.random.default_rng(0)
    nc = 5
    vol = rng.random((nc, 24, 32)).astype(np.float32)
    gt = rng.integers(0, nc + 1, (24, 32))
    H = tile_hist_np(vol, gt)
    L16 = vol.astype(np.float16).astype(np.float32)
    m = gt > 0
    ref = hist_at(L16[:, m].T, gt[m], np.ones(nc), nc, NB)
    check(np.array_equal(H, np.asarray(ref).reshape(H.shape)), 'the histogram equals argmax_reorder.hist_at')
    taus = np.array([0.5, 0.3, 0.7, 0.2, 0.6])
    for bg in (0, 4):
        mine = conf_tiles(H[None], taus, bg)[0]
        check(np.array_equal(mine, confusion_at(H, taus, bg, NB)[:, :mine.shape[1]]),
              'per-tile confusion equals tau_oracle.confusion_at (catch-all %d)' % bg)
    npx = {t: 10000 for t in 'abcdefghijklmnop'}
    areas = {t: (i + 1) * 30 for i, t in enumerate('abcdefghijklmnop')}
    check(all(support_seed_of(d_, n_, c_) == SEED * 1000 + d_ * 100 + n_ * 10 + c_ for d_ in (0, 1, 2) for n_ in (5, 25)
              for c_ in range(1, 8)) and support_seed_of(0, 25, 1, 1) != support_seed_of(0, 25, 1),
          'support seed 0 is the recorded formula; other support seeds differ')
    s = pick_support(areas, npx, seed=1)
    check(len(s) == K_MAX and all(areas[t] >= 100 for t in s) and s == pick_support(areas, npx, seed=1),
          'support: at most %d tiles, each >= 1%% of the tile, seeded' % K_MAX)
    check(pick_support({'a': 60, 'b': 10}, {'a': 10000, 'b': 10000}, seed=1) == ['a']
          and pick_support({'a': 10}, {'a': 10000}, seed=1) == [], 'support: small masks fall back, tiny ones are dropped')
    # amendment A2: chunked step == their one-batch step (gradient and logged loss), float64 on CPU
    try:
        import torch
        import torch.nn.functional as F
        tg = torch.Generator().manual_seed(0)
        for k_, nn_ in ((10, 2), (5, 2), (10, 0)):
            B_, Hh, Ww = k_ + nn_, 6, 7
            theta = torch.randn(3, dtype=torch.float64, generator=tg, requires_grad=True)
            X = torch.randn(B_, 3, Hh, Ww, dtype=torch.float64, generator=tg)
            Xp = torch.randn(B_, 3, 4, dtype=torch.float64, generator=tg)
            mp = (torch.rand(k_, Hh, Ww, generator=tg) > 0.5).double()
            mn = (torch.rand(nn_, Hh, Ww, generator=tg) > 0.7).double() if nn_ else None
            pres_t = (mn.flatten(1).amax(1, keepdim=True) > 0).double() if nn_ else None
            fwd = lambda ix: (torch.sigmoid(torch.einsum('bchw,c->bhw', X[ix], theta)).clamp(1e-4, 1 - 1e-4),  # noqa: E731
                              torch.einsum('bcq,c->bq', Xp[ix], theta)[:, :1])
            agg, pres = fwd(list(range(B_)))                    # their step, one batch (their loss, verbatim)
            loss = F.binary_cross_entropy(agg[:k_], mp)
            num = 2 * (agg[:k_] * mp).sum((-2, -1)) + 1.0
            den = agg[:k_].sum((-2, -1)) + mp.sum((-2, -1)) + 1.0
            loss = loss + 1.0 * (1 - num / den).mean() + 0.5 * F.binary_cross_entropy_with_logits(
                pres[:k_], torch.ones_like(pres[:k_]))
            if nn_:
                loss = loss + 0.5 * (F.binary_cross_entropy(agg[k_:], mn) + F.binary_cross_entropy_with_logits(pres[k_:], pres_t))
            g_full, = torch.autograd.grad(loss, theta)
            for ch in (1, 3, 5, 7, 12):
                g_sum, l_sum = torch.zeros(3, dtype=torch.float64), 0.0
                for s0 in range(0, B_, ch):
                    gi = list(range(s0, min(s0 + ch, B_)))
                    a_, p_ = fwd(gi)
                    lc = chunk_loss(a_, p_, gi, k_, nn_, mp, mn, pres_t, 1.0, 0.5, 0.5)[0]
                    g_sum += torch.autograd.grad(lc, theta)[0]
                    l_sum += float(lc)
                ok_c = torch.allclose(g_sum, g_full, rtol=1e-10, atol=1e-12) and abs(l_sum - float(loss)) < 1e-10
                if not ok_c:
                    check(False, 'chunked step equals the one-batch step (k %d, neg %d, chunk %d)' % (k_, nn_, ch))
        check(True, 'chunked step equals their one-batch step: gradient and loss, k 10/5, neg 2/0, chunks 1-12')

        # amendment A3: chunk_grad (the G-chunk cause analysis) on a toy trainer, float64: any order, any chunk -> same
        class _Enc:
            def encode(self, w, word, form):
                return w * 2.0, None

        class _Tr:
            enc, form, lambda_dice, lambda_pres, lambda_neg = _Enc(), None, 1.0, 0.5, 1.0

            def _ground(self, bo, lf, lm, P):
                return dict(x=torch.sigmoid(torch.einsum('bhwd,d->bhw', bo['f'], lf)), p=bo['f'].mean((1, 2)) @ lf)

            def _agg_soft(self, out):
                return out['x'].clamp(1e-6, 1 - 1e-6), out['p'][:, None], out['x'].shape[-2:]

        class _TX:
            cat_tree = staticmethod(lambda items: dict(f=torch.cat([b['f'] for b in items])))
        g64 = torch.Generator().manual_seed(1)
        k_, nn_ = 5, 2
        bos_ = [dict(f=torch.randn(1, 6, 6, 4, generator=g64, dtype=torch.float64)) for _ in range(k_ + nn_)]
        mp = (torch.rand(k_, 6, 6, generator=g64) > 0.5).double()
        mn = (torch.rand(nn_, 6, 6, generator=g64) > 0.7).double()
        prs = (mn.flatten(1).amax(1, keepdim=True) > 0).double()
        w_ = torch.randn(4, dtype=torch.float64, requires_grad=True)
        ref, Lr = chunk_grad(_Tr(), _TX, w_, 'x', bos_, list(range(7)), k_, nn_, mp, mn, prs, 7)
        ok_d = True
        for order in (list(range(7)), list(range(7))[::-1], [3, 6, 0, 5, 1, 4, 2]):
            for ch in (1, 2, 4, 7):
                gg, Lg = chunk_grad(_Tr(), _TX, w_, 'x', bos_, order, k_, nn_, mp, mn, prs, ch)
                ok_d &= _rel(gg, ref) < 1e-12 and abs(Lg - Lr) < 1e-12
        check(ok_d, 'diagnostic chunk_grad: reversed / shuffled order and chunks 1-7 equal one batch (float64)')
    except ImportError:
        check(False, 'torch needed for the chunk check')
    T = 12

    def fake(base, gain):
        cells = {}
        for d in DRAWS:
            mk = lambda v: dict(land=v, full=v, per_class=[v] * 3, boot=np.full(B_BOOT, v) + rng.normal(0, 0.01, B_BOOT))
            cells[d] = {'Z_A': mk(base), 'P_A': mk(base + 1), 'H_A5': mk(base + gain['h5']), 'H_A25': mk(base + gain['h25']),
                        'H_B25': mk(base + gain['h25'] + gain['hb']), 'H_B5': mk(base), 'Z_B5': mk(base), 'Z_B25': mk(base),
                        'P_C5': mk(base + 1 + gain['p5']), 'P_C25': mk(base + 1 + gain['p25'])}
        return dict(cells=cells, stagec={'5': dict(P_A=base + 1, L_B=base + 2, SS=base, FS=base + 2),
                                         '25': dict(P_A=base + 1, L_B=base + 1 + gain['l'], SS=base + 4, FS=base + 1 + gain['fs'])})
    g = dict(h5=-2.0, h25=3.0, hb=1.0, p5=-1.0, p25=2.5, l=4.2, fs=6.0)
    R = {'loveda': fake(47, g), 'potsdam': fake(66, g), 'vaihingen': fake(71, g)}
    v = {p['id']: p['ok'] for p in predictions(R)}
    check(v == dict(D1=True, D2=True, D3=True, D4=True, D5=False, D6=True), 'verdicts follow the bars (%s)' % v)
    g2 = dict(g, fs=3.5, p25=0.5)
    R2 = {ds: fake(50, g2) for ds in DATASETS}
    v2 = {p['id']: p['ok'] for p in predictions(R2)}
    check(not v2['D1'] and not v2['D2'] and 'withdrawn' in branch(predictions(R2)), 'D1 failing withdraws the claim')
    print('HEO-AUDIT-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('plan')
    r = sp.add_parser('run')
    s = sp.add_parser('score')
    for q in (p, s):
        q.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
        q.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p.add_argument('--out', required=True)
    r.add_argument('--plan', required=True)
    r.add_argument('--dataset', required=True, choices=DATASETS)
    r.add_argument('--out', required=True)
    r.add_argument('--draws', type=int, nargs='*', default=None)
    r.add_argument('--ns', type=int, nargs='*', default=None)
    r.add_argument('--limit', type=int, default=0, help='smoke test: only the first N evaluation tiles')
    r.add_argument('--zs-only', action='store_true')
    r.add_argument('--support-seed', type=int, default=0, help='0 = the recorded support pick')
    r.add_argument('--k-max', type=int, default=K_MAX, help='support tiles per class (recorded: 5)')
    r.add_argument('--offload', action='store_true', help='keep encoded support features in CPU memory (memory only)')
    r.add_argument('--chunk', type=int, default=0, help='split each training step into chunks of at most this many images (memory only; amendment A2)')
    r.add_argument('--ev-sub', default=None, help="Stage B's outputs: score only its 300 evaluation tiles per draw")
    s.add_argument('--dir', required=True)
    s.add_argument('--pb-dir', default=str(REPO / 'results' / 'pointbudget'))
    s.add_argument('--stagec', default='~/FreeTraining-OVSS/results/promptc/stagec.json')
    s.add_argument('--sb-dir', default='~/outputs/promptb', help="Stage B's outputs (its 300 evaluation tiles)")
    s.add_argument('--workers', type=int, default=16)
    s.add_argument('--md', default=None)
    s.add_argument('--json', default=None)
    a = ap.parse_args()
    {'selftest': selftest, 'plan': cmd_plan, 'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
