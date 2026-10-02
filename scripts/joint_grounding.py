"""Joint (competitive) grounding: ground the WHOLE vocabulary in ONE SAM 3 pass and read, from
SAM 3's own image->text cross-attention, which concept each pixel attends to.

Pre-registration: prereg/predict_joint_grounding.md

Why. SAM 3 grounds ONE noun phrase per pass: the fusion encoder conditions the image on that
phrase's tokens, and a FIXED, prompt-independent 1x1 conv (`semantic_seg_head`) reads "is this
pixel the prompt?". Nothing inside the model ever compares two concepts; SegEarth-OV3 compares
independently-normalised scores at an argmax, which is why a per-class scale (lever 2) is worth
+4.9 to +5.9 mIoU on three datasets and why every SAM 3 input we tried (words, views, boxes) is
absorbed by it. Here every class's tokens are given to the fusion encoder TOGETHER. Its
cross-attention is a softmax over the prompt tokens, so at each pixel the classes COMPETE for
attention mass inside the model. That competition is read out, per pixel, as

    pi_c(x) = mass of class c's tokens / mass of all class tokens

averaged over heads. No labels, no training, one extra pass per tile for any vocabulary size.

Two sources are recorded: `head` (the segmentation head's prompt cross-attention, the layer the
semantic map is read from) and `enc` (mean over the six fusion-encoder layers). Three token
reductions: `mean` (mean over a class's tokens after the start token -- the PRIMARY readout,
fixed in the pre-registration), `sum`, and `eot` (end token only). Stored on the 72x72 token grid.

    # GPU, in ~/SegEarth-OV-3, the same tiles as an existing --cache-full cache:
    python ~/FreeTraining-OVSS/scripts/joint_grounding.py run --config configs/cfg_potsdam.py \\
        --like ~/outputs/potsdam_full/cache --out ~/outputs/joint_potsdam --limit 300
    # CPU:
    python ~/FreeTraining-OVSS/scripts/joint_grounding.py analyze --pi ~/outputs/joint_potsdam \\
        --cache ~/outputs/potsdam_full/cache --tau 0.1 --md results/joint/potsdam.md
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SOURCES = ('head', 'enc')
MODES = ('mean', 'sum', 'eot')
PRIMARY = ('head', 'mean')


# ------------------------------------------------------------------ the joint prompt (torch)
def joint_text(backbone, query_words, query_idx, device):
    """Encode every query word, keep each one's VALID tokens, concatenate them into ONE prompt.
    Returns (features (T,1,d), mask (1,T) all False, embeds (T,1,D), token_class (T,),
    token_pos (T,) position inside its phrase, token_last (T,) bool end token)."""
    import torch
    out = backbone.forward_text(list(query_words), device=device)
    lf, lm, le = out['language_features'], out['language_mask'], out['language_embeds']
    feats, embs, cls, pos, last = [], [], [], [], []
    for q in range(len(query_words)):
        idx = torch.nonzero(~lm[q]).flatten()             # mask True = padding
        if idx.numel() == 0:
            raise SystemExit(f'⛔ prompt {query_words[q]!r} has no valid tokens')
        feats.append(lf[idx, q])
        embs.append(le[idx, q])
        n = idx.numel()
        cls += [int(query_idx[q])] * n
        pos += list(range(n))
        last += [False] * (n - 1) + [True]
    f = torch.cat(feats)[:, None]
    e = torch.cat(embs)[:, None]
    m = torch.zeros((1, f.shape[0]), dtype=torch.bool, device=f.device)
    return f, m, e, np.array(cls), np.array(pos), np.array(last)


class AttnRecorder:
    """Forward hooks on nn.MultiheadAttention modules that RECOMPUTE their attention weights
    (SAM 3's wrapper forces need_weights=False). Observation only: the module output is not
    touched. weights[name] = (Lq, Lk) mean over heads, batch item 0."""

    def __init__(self, modules):
        self.weights, self.handles = {}, []
        for name, mod in modules.items():
            self.handles.append(mod.register_forward_hook(self._hook(name), with_kwargs=True))

    def _hook(self, name):
        def fn(mod, args, kwargs, output):
            import torch
            q = kwargs.get('query', args[0] if len(args) > 0 else None)
            k = kwargs.get('key', args[1] if len(args) > 1 else None)
            kpm = kwargs.get('key_padding_mask', args[3] if len(args) > 3 else None)
            am = kwargs.get('attn_mask', None)
            self.weights[name] = attn_weights(mod, q, k, kpm, am)[0].float().cpu()
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


def attn_weights(mod, query, key, key_padding_mask=None, attn_mask=None):
    """nn.MultiheadAttention's softmax(QK^T/sqrt(d)) recomputed, mean over heads -> (B, Lq, Lk)."""
    import torch
    E, H = mod.embed_dim, mod.num_heads
    if not mod._qkv_same_embed_dim:
        raise SystemExit('⛔ separate q/k/v projections are not supported')
    W, b = mod.in_proj_weight, mod.in_proj_bias
    if not mod.batch_first:                               # (L, B, E) -> (B, L, E)
        query, key = query.transpose(0, 1), key.transpose(0, 1)
    q = torch.nn.functional.linear(query.float(), W[:E].float(), None if b is None else b[:E].float())
    k = torch.nn.functional.linear(key.float(), W[E:2 * E].float(),
                                   None if b is None else b[E:2 * E].float())
    B, Lq, Lk = q.shape[0], q.shape[1], k.shape[1]
    q = q.view(B, Lq, H, E // H).transpose(1, 2)
    k = k.view(B, Lk, H, E // H).transpose(1, 2)
    logits = q @ k.transpose(-1, -2) / math.sqrt(E // H)
    if attn_mask is not None:
        am = attn_mask.view(-1, H, Lq, Lk) if attn_mask.dim() == 3 else attn_mask
        logits = logits.masked_fill(am, float('-inf')) if am.dtype == torch.bool else logits + am
    if key_padding_mask is not None:
        logits = logits.masked_fill(key_padding_mask.view(B, 1, 1, Lk).bool(), float('-inf'))
    return logits.softmax(-1).mean(1)


def target_modules(model):
    mods = {f'enc{i}': layer.cross_attn_image
            for i, layer in enumerate(model.transformer.encoder.layers)}
    head = getattr(model.segmentation_head, 'cross_attend_prompt', None)
    if head is None:
        raise SystemExit('⛔ this SAM 3 build has no segmentation-head prompt cross-attention')
    mods['head'] = head
    return mods


def readout(W, token_class, token_pos, token_last, nc):
    """W (Lq, Lk) attention over the prompt; the first T keys are class tokens (any extra keys,
    e.g. geometry tokens, belong to no class). Returns {mode: (nc, Lq)} normalised over classes."""
    T = len(token_class)
    A = W[:, :T].numpy().astype(np.float64)
    out = {}
    for mode in MODES:
        M = np.zeros((nc, A.shape[0]))
        for c in range(nc):
            if mode == 'eot':
                sel = (token_class == c) & token_last
            else:
                sel = (token_class == c) & (token_pos > 0)
                if not sel.any():                         # a one-token phrase
                    sel = token_class == c
            if not sel.any():
                raise SystemExit(f'⛔ class {c} has no tokens in the joint prompt')
            M[c] = A[:, sel].mean(1) if mode == 'mean' else A[:, sel].sum(1)
        s = M.sum(0, keepdims=True)                       # no class mass -> no information
        out[mode] = np.where(s > 0, M / np.where(s > 0, s, 1), 1.0 / nc)
    return out


def joint_pass(processor, state, query_words, query_idx, nc, mods):
    """One grounding pass with every class's tokens in the prompt. Returns
    ({(source, mode): (nc, gh, gw)}, union semantic map (H, W), joint presence)."""
    import torch
    model = processor.model
    f, m, e, tc, tp, tl = joint_text(model.backbone, query_words, query_idx, processor.device)
    processor.reset_all_prompts(state)
    state['backbone_out'].update(language_features=f, language_mask=m, language_embeds=e)
    state['geometric_prompt'] = model._get_dummy_prompt()
    rec = AttnRecorder(mods)
    try:
        state = processor._forward_grounding(state)
    finally:
        rec.close()
    Lq = rec.weights['head'].shape[0]
    g = int(round(math.sqrt(Lq)))
    if g * g != Lq:
        raise SystemExit(f'⛔ {Lq} image tokens is not a square grid')
    res = {}
    rh = readout(rec.weights['head'], tc, tp, tl, nc)
    encs = [readout(rec.weights[k], tc, tp, tl, nc) for k in rec.weights if k.startswith('enc')]
    for mode in MODES:
        res[('head', mode)] = rh[mode].reshape(nc, g, g)
        res[('enc', mode)] = np.mean([r[mode] for r in encs], 0).reshape(nc, g, g)
    union = state['semantic_mask_logits'].float().squeeze().cpu().numpy()
    return res, union, float(state['presence_score'].float().cpu())


def single_check(processor, state, word, query_idx_one, mods):
    """Gate J0: the joint machinery given ONE phrase must reproduce the standard path."""
    import torch
    processor.reset_all_prompts(state)
    s1 = processor.set_text_prompt(state=state, prompt=word)
    a = s1['semantic_mask_logits'].float().cpu().clone()
    p1 = float(s1['presence_score'].float().cpu())
    _, union, p2 = joint_pass(processor, state, [word], [0], 1, mods)
    return float((a.squeeze().numpy() - union).__abs__().max()), abs(p1 - p2)


# ------------------------------------------------------------------ GPU run
def cmd_run(args):
    sys.path.insert(0, os.getcwd())
    import torch
    import segearthov3_segmentor  # noqa: F401
    import custom_datasets        # noqa: F401
    import custom_transforms      # noqa: F401
    from PIL import Image
    from mmseg.apis import init_model
    import context_pad as cp

    seg = init_model(args.config, device='cuda')
    proc = seg.processor
    words = list(seg.query_words)
    qidx = [int(v) for v in seg.query_idx.cpu().tolist()]
    nc = max(qidx) + 1
    classes = cp.class_names(args.config)
    stems, img_dir, _, ext, _, _ = cp.dataset(args.config)
    like = Path(args.like).expanduser() if args.like else None
    if like:
        keep = {p.stem for p in like.glob('*.npz')}
        stems = [s for s in stems if s in keep]
    if args.split:
        keep = set(Path(args.split).expanduser().read_text().split())
        stems = [s for s in stems if s in keep]
    if args.limit:
        rng = np.random.default_rng(args.seed)
        stems = sorted(rng.choice(stems, min(args.limit, len(stems)), replace=False).tolist())
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    mods = target_modules(proc.model)
    max_side = int(getattr(seg, 'max_side', 0) or 0)
    print(f'{len(stems)} tiles, {nc} classes {classes}, {len(words)} query words, '
          f'{len(mods)} attention modules, max_side {max_side}')
    def load(s):
        img = Image.open(img_dir / f'{s}{ext}').convert('RGB')
        if max_side and max(img.size) > max_side:
            sc = max_side / float(max(img.size))
            img = img.resize((max(1, int(round(img.size[0] * sc))),
                              max(1, int(round(img.size[1] * sc)))), Image.BILINEAR)
        return img

    # ---- gate J0 (amendment A1): a LOGIC check, so it runs in fp32, every query word, before
    # any output is written. The bf16 differences are printed for information only.
    gate, gate16 = [], []
    for s in stems[:args.gate_tiles]:
        img = load(s)
        with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
            st = proc.set_image(img)
            gate += [single_check(proc, st, w, 0, mods) for w in words]
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            st = proc.set_image(img)
            gate16 += [single_check(proc, st, w, 0, mods) for w in words]
    d_sem, d_pres = max(g[0] for g in gate), max(g[1] for g in gate)
    print(f'  GATE J0 (fp32, {len(gate)} phrase checks): max |Δ semantic| {d_sem:.2e}, '
          f'max |Δ presence| {d_pres:.2e}   [bf16, information only: '
          f'{max(g[0] for g in gate16):.2e} / {max(g[1] for g in gate16):.2e}]')
    if d_sem > args.gate_tol or d_pres > args.gate_tol:
        raise SystemExit('⛔ GATE J0 FAILED: the joint path does not reproduce SAM 3')
    if args.gate_only:
        return
    t0 = time.time()
    for i, s in enumerate(stems, 1):
        img = load(s)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = proc.set_image(img)
            res, union, pres = joint_pass(proc, state, words, qidx, nc, mods)
        np.savez_compressed(out / f'{s}.npz', union=union[::4, ::4].astype(np.float16),
                            presence=np.float32(pres),
                            **{f'{a}_{b}': v.astype(np.float16) for (a, b), v in res.items()})
        if i % 50 == 0 or i == len(stems):
            print(f'  {i}/{len(stems)}  {(time.time() - t0) / i:.2f} s/tile')
    (out / '_meta.json').write_text(json.dumps(dict(
        classes=classes, query_words=words, query_idx=qidx, config=args.config,
        n=len(stems), primary=list(PRIMARY), gate_J0=dict(
            precision='fp32', sem=d_sem, pres=d_pres,
            bf16_sem=max(g[0] for g in gate16), bf16_pres=max(g[1] for g in gate16))), indent=1))
    print('done. Next: joint_grounding.py analyze --pi', out)


# ------------------------------------------------------------------ CPU analysis
def up(P, h, w):
    """(nc, g, g) -> (nc, h, w), bilinear, half-pixel centres (align_corners=False)."""
    nc, g, _ = P.shape
    y = np.clip((np.arange(h) + 0.5) * g / h - 0.5, 0, g - 1)
    x = np.clip((np.arange(w) + 0.5) * g / w - 0.5, 0, g - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, g - 1), np.minimum(x0 + 1, g - 1)
    wy, wx = (y - y0)[None, :, None], (x - x0)[None, None, :]
    return ((1 - wy) * (1 - wx) * P[:, y0][:, :, x0] + (1 - wy) * wx * P[:, y0][:, :, x1]
            + wy * (1 - wx) * P[:, y1][:, :, x0] + wy * wx * P[:, y1][:, :, x1])


def decide(S, logpi, w, tau, bg, alpha=1.0):
    z = np.log(w.reshape(-1, 1, 1) * S + 1e-6)
    if logpi is not None:
        z = z + alpha * logpi
    pred = z.argmax(0)
    keep = np.take_along_axis(S, pred[None], 0)[0] >= tau[pred]
    pred[~keep] = bg
    return pred


def confusion(gt0, pred, nc):
    m = gt0 > 0
    g = gt0[m].astype(np.int64) - 1
    return np.bincount(nc * g + pred[m], minlength=nc * nc).reshape(nc, nc)


def ious(conf):
    tp = np.diag(conf).astype(float)
    un = conf.sum(0) + conf.sum(1) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(un > 0, 100 * tp / un, np.nan)


def auc_pair(si, sj, gi, gj, nb=400, lo=-12, hi=12):
    """AUC that the score difference ranks class-i pixels above class-j pixels."""
    hi_ = lambda v: np.bincount(np.clip(((v - lo) / (hi - lo) * nb).astype(int), 0, nb - 1),
                                minlength=nb)
    pos, neg = hi_(si), hi_(sj)
    n1, n0 = pos.sum(), neg.sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (n1 * n0))


def analyze(pi_dir, cache, tau, bg, classes, levers=None, alpha=1.0, seed=0, log=print,
            split=None):
    stems = sorted(p.stem for p in pi_dir.glob('*.npz'))
    if split is not None:
        keep = set(split)
        stems = [s for s in stems if s in keep]
    if not stems:
        raise SystemExit('⛔ no tiles to analyse (check --pi / --split)')
    missing = [s for s in stems if not (cache / f'{s}.npz').exists()]
    if missing:
        raise SystemExit(f'⛔ {len(missing)} tiles have a readout but no cache entry, e.g. {missing[0]}')
    nc = len(classes)
    one, tv = np.ones(nc), np.full(nc, tau)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nc)
    while nc > 1 and (perm == np.arange(nc)).any():
        perm = rng.permutation(nc)
    arms = {'A': (one, tv, None)}
    for src in SOURCES:
        for mode in MODES:
            arms[f'A+{src}-{mode}'] = (one, tv, (src, mode))
    arms['A+head-mean SHUFFLED'] = (one, tv, ('head', 'mean', 'shuffle'))
    arms['pi only (head-mean)'] = (None, tv, ('head', 'mean'))
    if levers is not None:
        w, tl = levers
        tl = tv if tl is None else tl
        arms['C'] = (w, tl, None)
        arms['C+head-mean'] = (w, tl, ('head', 'mean'))
        arms['C+head-mean SHUFFLED'] = (w, tl, ('head', 'mean', 'shuffle'))
    conf = {k: np.zeros((nc, nc), np.int64) for k in arms}
    real = [c for c in range(nc) if c != bg]
    pairs = [(i, j) for i in real for j in real if i < j]
    pd = {('score',) + p: [[], []] for p in pairs}
    pd.update({('pi',) + p: [[], []] for p in pairs})
    scored = 0
    for k, s in enumerate(stems, 1):
        z = np.load(cache / f'{s}.npz')
        S = z['logits'].astype(np.float32)
        g = z['gt']
        zp = np.load(pi_dir / f'{s}.npz')
        h, w_ = g.shape
        logs = {}
        for src in SOURCES:
            for mode in MODES:
                logs[(src, mode)] = np.log(np.clip(up(zp[f'{src}_{mode}'].astype(np.float64), h, w_),
                                                   1e-6, None))
        scored += int((g > 0).sum())
        for name, (wv, tvec, key) in arms.items():
            if key is None:
                lp = None
            else:
                lp = logs[key[:2]]
                if len(key) == 3:
                    lp = lp[perm]
            if wv is None:                               # the readout alone: argmax pi
                pred = lp.argmax(0)
            else:
                pred = decide(S, lp, wv, tvec, bg, alpha)
            conf[name] += confusion(g, pred, nc)
        gg = g.astype(np.int64) - 1
        lps = logs[PRIMARY]
        sub = (slice(None, None, 4), slice(None, None, 4))
        for (i, j) in pairs:
            m = ((gg == i) | (gg == j))[sub]
            if not m.any():
                continue
            lab = gg[sub][m]
            ds = (np.log(S[i][sub][m] + 1e-6) - np.log(S[j][sub][m] + 1e-6))
            dp = (lps[i][sub][m] - lps[j][sub][m])
            for key, d in ((('score', i, j), ds), (('pi', i, j), dp)):
                pd[key][0].append(d[lab == i])
                pd[key][1].append(d[lab == j])
        if k % 100 == 0:
            log(f'  {k}/{len(stems)}')
    for name, cm in conf.items():
        if int(cm.sum()) != scored:
            raise SystemExit(f'⛔ arm {name} scored {int(cm.sum())} px, expected {scored}')
    auc = {}
    for (kind, i, j), (a, b) in pd.items():
        if a and b:
            auc[(kind, i, j)] = auc_pair(np.concatenate(a), np.concatenate(b), None, None)
    return dict(conf=conf, auc=auc, pairs=pairs, scored=scored, n=len(stems), perm=perm)


def report(R, classes, bg, tau):
    out = []
    log = out.append
    nc = len(classes)
    real = [c for c in range(nc) if c != bg]
    m = {k: (float(np.nanmean(ious(c))), float(np.nanmean(ious(c)[real]))) for k, c in R['conf'].items()}
    log('# Joint grounding — kill test\n')
    log(f"{R['n']} tiles, τ {tau}, catch-all `{classes[bg]}`, {R['scored']:,} labelled px scored in "
        f"every arm (asserted). Primary readout: `{PRIMARY[0]}-{PRIMARY[1]}`, α = 1, no labels.\n")
    log('## J1 — does the competition separate the confused pairs better than SAM 3\'s scores?\n')
    log('| pair | AUC scores | AUC joint attention (primary) |')
    log('|---|---|---|')
    for (i, j) in R['pairs']:
        a1, a2 = R['auc'].get(('score', i, j)), R['auc'].get(('pi', i, j))
        if a1 is None:
            continue
        log(f'| {classes[i]} / {classes[j]} | {a1:.3f} | {a2:.3f} |')
    log('\n## The arms\n')
    log('| arm | mIoU | Δ vs A | excl. catch-all | Δ |')
    log('|---|---|---|---|---|')
    for k in R['conf']:
        log(f"| {k} | {m[k][0]:.2f} | {m[k][0] - m['A'][0]:+.2f} | {m[k][1]:.2f} | "
            f"{m[k][1] - m['A'][1]:+.2f} |")
    if 'C' in m:
        log(f"\n- **C+head-mean − C = {m['C+head-mean'][0] - m['C'][0]:+.2f}** "
            f"(excl. {m['C+head-mean'][1] - m['C'][1]:+.2f})")
    log('\n⚠️ Only `A+head-mean` (and its C row) is the pre-registered method. The other '
        'source/mode rows are printed so nobody has to ask, and are NOT a selection. '
        '`SHUFFLED` gives each class another class\'s readout (the control).\n')
    log('## Per class IoU\n')
    ks = list(R['conf'])
    log('| class | ' + ' | '.join(ks) + ' |')
    log('|---' * (len(ks) + 1) + '|')
    iu = {k: ious(R['conf'][k]) for k in ks}
    for c in range(nc):
        log(f'| {classes[c]} | ' + ' | '.join(f'{iu[k][c]:.2f}' for k in ks) + ' |')
    return '\n'.join(out), dict(miou=m, iou={k: v.tolist() for k, v in iu.items()},
                                auc={f'{a}:{classes[i]}/{classes[j]}': v
                                     for (a, i, j), v in R['auc'].items()})


def cmd_analyze(args):
    from height_prior import cache_meta, parse_levers
    pi_dir, cache = Path(args.pi).expanduser(), Path(args.cache).expanduser()
    classes, bg = cache_meta(cache, args.bg_idx)
    meta = json.loads((pi_dir / '_meta.json').read_text())
    if [c.lower() for c in meta['classes']] != [c.split(',')[0].lower() for c in classes]:
        print(f"⚠️ class names differ: joint {meta['classes']} vs cache {classes} -- check the order")
    levers = parse_levers(args.levers_cfg, len(classes)) if args.levers_cfg else None
    split = Path(args.split).expanduser().read_text().split() if args.split else None
    R = analyze(pi_dir, cache, args.tau, bg, classes, levers, args.alpha, split=split)
    text, res = report(R, classes, bg, args.tau)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text + '\n')
        Path(args.md).with_suffix('.json').write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--like', default=None, help='only tiles present in this cache')
    r.add_argument('--split', default=None)
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--gate-tiles', type=int, default=3)
    r.add_argument('--gate-tol', type=float, default=1e-3, help='fp32 (amendment A1)')
    r.add_argument('--gate-only', action='store_true', help='run gate J0 and stop')
    a = sp.add_parser('analyze')
    a.add_argument('--pi', required=True)
    a.add_argument('--cache', required=True)
    a.add_argument('--tau', type=float, required=True)
    a.add_argument('--bg-idx', type=int, default=None)
    a.add_argument('--levers-cfg', default=None)
    a.add_argument('--alpha', type=float, default=1.0)
    a.add_argument('--split', default=None, help='score only these tiles (held-out list)')
    a.add_argument('--md', default=None)
    args = ap.parse_args()
    cmd_run(args) if args.cmd == 'run' else cmd_analyze(args)


if __name__ == '__main__':
    main()
