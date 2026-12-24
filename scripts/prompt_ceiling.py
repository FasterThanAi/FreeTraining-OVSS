"""Stage A: is there room for LEARNED CONCEPT PROMPTS on frozen SAM 3? (prereg/predict_prompt_ceiling.md)

SAM 3 conditions its fusion encoder, decoder and segmentation head on the text prompt's token features
(`language_features`, 32 x 1 x 256; `language_mask` True on padding). We add a learned residual to those features:
one per query word and token (`delta`), plus one shared vector (`shared`), on the real (non-padding) tokens only.
Nothing else changes: the image backbone, every weight and the decision rule stay as published.

Two measurements per dataset, on the SegEarth-OV3 fair record's seed-0 draw:
  A1 (ceiling)    prompts trained on 150 evaluation tiles (PEEK) and scored on the same tiles, both arms with
                  per-class thresholds fitted on PEEK (hindsight): learned minus published.
  A2 (few-label)  prompts trained on the draw's 200 calibration tiles (CAL), thresholds refitted on CAL, scored on
                  300 evaluation tiles (EV300): against the published prompts with lever 1 (record tau_b) and with
                  levers 1 + 2 (record tau_c, w), fitted on the same 200 tiles.

Training uses a differentiable copy of the segmentor's per-query fusion at SAM 3's mask resolution (`fuse`).
SCORING never uses that copy: it runs the published segmentor end to end (mmseg inference_model), with
`forward_text` wrapped to add the residual. With a zero residual the wrapper is the identity (gate G-init).

    python scripts/prompt_ceiling.py selftest                                    # CPU, needs torch
    python scripts/prompt_ceiling.py selftest --real --sam3-root ~/SegEarth-OV-3 --device cuda   # real SAM 3 code
    cd ~/SegEarth-OV-3 && python ~/FreeTraining-OVSS/scripts/prompt_ceiling.py run --dataset loveda \\
        --config configs/cfg_loveda.py --img-ev EVDIR [--img-cal CALDIR] --out ~/outputs/prompt/loveda
    python scripts/prompt_ceiling.py score --dir results/prompt --md results/prompt/SCORECARD.md
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parent.parent
FAIR = REPO / 'results' / 'fair'
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
METHOD = 'SegEarth-OV3'
SEED = 0
N_EV, N_PEEK = 300, 150
LR = 1e-3
EPOCHS_PEEK, EPOCHS_FEW = 10, 5
NB = 200
MAX_SIDE = {'uavid': 1008}          # the recorded UAVid cache (UAVID_RESULTS.md, 56.86)
INIT_AGREE = 0.999                  # G-init: argmax agreement with the cache, labelled pixels
INIT_MAXABS = 0.02                  # G-init: max |score - cached score| (cache is float16)
SURR_AGREE = 0.95                   # G-surr: the training copy's argmax vs the cache's, at mask resolution
A1_BAR, A2_BAR = 2.0, 1.0
T_TOKENS, D_FEAT = 32, 256


# ============================================================================ the learned prompt (torch)
def make_residual(n_queries):
    import torch

    class PromptResidual(torch.nn.Module):
        """language_features (T, 1, D) + (delta[q] + shared) on the non-padding tokens. Zero-initialised."""

        def __init__(self, nq):
            super().__init__()
            self.delta = torch.nn.Parameter(torch.zeros(nq, T_TOKENS, D_FEAT))
            self.shared = torch.nn.Parameter(torch.zeros(D_FEAT))

        def apply(self, q, lf, mask):
            valid = (~mask.bool()).reshape(-1)[:lf.shape[0]].to(lf.device)          # (T,) True on real tokens
            r = (self.delta[q][:lf.shape[0]] + self.shared).to(lf.device)        # (T, D)
            return lf + (r * valid[:, None].to(r.dtype))[:, None, :]
    return PromptResidual(n_queries)


class TextPatch:
    """Wraps backbone.forward_text so the published pipeline sees prompt + residual. R None = identity."""

    def __init__(self, backbone, words):
        if len(set(words)) != len(words):
            raise SystemExit('⛔ duplicate query words: the residual cannot be addressed by word')
        self.orig = backbone.forward_text
        self.w2q = {w: i for i, w in enumerate(words)}
        self.R = None
        backbone.forward_text = self

    def __call__(self, captions, *args, **kw):
        out = self.orig(captions, *args, **kw)
        if self.R is None:
            return out
        if len(captions) != 1 or captions[0] not in self.w2q:
            raise SystemExit('⛔ TextPatch: unexpected caption %r' % (captions,))
        lf = out['language_features']
        out = dict(out)
        out['language_features'] = self.R.apply(self.w2q[captions[0]], lf, out['language_mask']).to(lf.dtype)
        return out


def fuse(out, conf_thr):
    """The segmentor's per-query score at mask resolution: max(0, kept instance masks x their score, semantic map)
    x presence. Differentiable except for the keep decision (as published: score > confidence_threshold)."""
    import torch
    pres = out['presence_logit_dec'].sigmoid().reshape(-1)[0]
    probs = out['pred_logits'].sigmoid().reshape(-1) * pres
    sem = out['semantic_seg'][0, 0].sigmoid()
    masks = out['pred_masks'][0]
    if masks.shape[-2:] != sem.shape:
        masks = torch.nn.functional.interpolate(masks[None], size=sem.shape, mode='bilinear', align_corners=False)[0]
    masks = masks.sigmoid()
    keep = (probs > conf_thr).detach()
    if bool(keep.any()):
        inst = (masks[keep] * probs[keep][:, None, None]).max(0).values
    else:
        inst = torch.zeros_like(sem)
    fused = torch.maximum(torch.maximum(inst, sem), torch.zeros_like(sem))
    return fused * pres


def surrogate(sam, find_stage, bo, txt, R, q, conf_thr):
    lf = R.apply(q, txt['language_features'], txt['language_mask'])
    bo2 = dict(bo)
    bo2.update(language_features=lf, language_mask=txt['language_mask'], language_embeds=txt['language_embeds'])
    out = sam.forward_grounding(backbone_out=bo2, find_input=find_stage, find_target=None,
                                geometric_prompt=sam._get_dummy_prompt())
    return fuse(out, conf_thr)


def nearest(gt, shape):
    """Nearest-neighbour resize of a label grid (both cover the full image extent)."""
    H, W = gt.shape
    r = np.minimum(((np.arange(shape[0]) + 0.5) * H / shape[0]).astype(int), H - 1)
    c = np.minimum(((np.arange(shape[1]) + 0.5) * W / shape[1]).astype(int), W - 1)
    return gt[r][:, c]


def load_image(path, max_side):
    """As the segmentor's predict(): re-open the file, RGB, optional bilinear max-side downscale."""
    from PIL import Image
    img = Image.open(path).convert('RGB')
    if max_side and max(img.size) > max_side:
        sc = max_side / float(max(img.size))
        img = img.resize((max(1, int(round(img.size[0] * sc))), max(1, int(round(img.size[1] * sc)))),
                         Image.BILINEAR)
    return img


# ============================================================================ data and published arms (numpy)
def resolve(path, alt_root, ds, train=False):
    p = Path(path).expanduser()
    if not p.is_dir() and alt_root:
        for root in str(alt_root).split(':'):
            q = Path(root).expanduser() / ('%s_%s%s' % (ds, METHOD, '_train' if train else '')) / 'cache'
            if q.is_dir():
                return q
    if not p.is_dir():
        raise SystemExit('⛔ no cache at %s' % path)
    return p


def selection(ds, fair_dir=FAIR, alt_root='~/outputs/resolve_hist', draw=0):
    from fair_eval import cache_stride, digest, draw_split, stems_of
    import labels
    rec = json.loads((Path(fair_dir) / ('%s_%s.json' % (ds, METHOD))).read_text())
    sep = bool(rec['split'].get('separate_cal'))
    ev_cache = resolve(rec['cache'], alt_root, ds)
    cal_cache = resolve(rec['cal_cache'], alt_root, ds, True) if sep else ev_cache
    ex = rec['split'].get('exclude_re')
    fe, fc = stems_of(str(ev_cache), ex), (stems_of(str(cal_cache), ex) if sep else None)
    fc = fc if sep else fe
    sp = SimpleNamespace(calib=rec['calib'], **{k: rec['split'].get(k) for k in ('stratify_re', 'group_re', 'group_block')})
    sp.group_block = sp.group_block or 0
    s0 = rec['seeds'][draw]
    cal, ev, _ = draw_split({s: None for s in fc}, {s: None for s in fe}, not sep, sp, s0['seed'])
    if digest(cal) != s0['cal_digest'] or digest(ev) != s0['ev_digest']:
        raise SystemExit('⛔ V0: %s seed %d does not reproduce the recorded draw' % (ds, s0['seed']))
    rng = np.random.default_rng(SEED) if draw == 0 else np.random.default_rng([SEED, draw])   # draw 0 = Stage A
    perm = [str(x) for x in rng.permutation(sorted(ev))]
    LB = labels.from_cache(str(ev_cache))
    cs = cache_stride(str(ev_cache))
    return dict(ds=ds, rec=rec, nc=LB.n, bg=LB.bg - 1, real=list(rec['real']), tau=float(rec['tau']),
                cs=cs, k=rec['grid_stride'] // cs, grid=int(rec['grid_stride']), cal=list(cal), ev=list(ev),
                ev300=sorted(perm[:N_EV]), peek=sorted(perm[:N_PEEK]), files_ev=fe, files_cal=fc, sep=sep,
                s0=s0, draw=draw, ev_cache=str(ev_cache), cal_cache=str(cal_cache))


def hist_of(L, gt, w=None):
    """(gt, pred, bin) histogram of one tile on the grid: tile_hist for w None, hist_at with a per-class scale."""
    from resolve_test import tile_hist
    if w is None:
        return tile_hist(L, gt)[0]
    from argmax_reorder import hist_at
    L16 = np.asarray(L).astype(np.float16).astype(np.float32)
    m = gt > 0
    return hist_at(L16[:, m].T, gt[m], np.asarray(w, float), L16.shape[0], NB)


def land_full(H, taus, bg, real):
    from tau_oracle import confusion_at, per_class_iou
    v = per_class_iou(confusion_at(H.astype(np.int64), np.asarray(taus, float), bg, NB))
    return float(np.nanmean(v[real])), float(np.nanmean(v)), v.tolist()


def fit(H, bg):
    from tau_cv import fit as fit_tau
    return fit_tau(H.astype(np.int64), bg, NB, rounds=3, objective='real')


def published_arms(S, log=print):
    """Cache-only arms and the gates that the cache path reproduces the record (G-A, G-B, G-C)."""
    from fair_eval import load_tile
    nc, bg, real, s0 = S['nc'], S['bg'], S['real'], S['s0']
    tau_pub = np.full(nc, S['tau'])
    Hs, Hw = {}, {}
    for s in S['ev']:
        L, gt = load_tile(S['files_ev'][s], S['k'])
        Hs[s] = hist_of(L, gt)
        Hw[s] = hist_of(L, gt, s0['w'])
    sumH = lambda D, tiles: sum((D[t] for t in tiles), np.zeros((nc, nc, NB), np.int64))  # noqa: E731
    gA = land_full(sumH(Hs, S['ev']), tau_pub, bg, real)[0]
    gB = land_full(sumH(Hs, S['ev']), s0['tau_b'], bg, real)[0]
    gC = land_full(sumH(Hw, S['ev']), s0['tau_c'], bg, real)[0]
    gates = dict(A=[gA, s0['A_land']], B=[gB, s0['B_land']], C=[gC, s0['C_land']])
    log('  %s cache vs record (all %d evaluation tiles of seed 0): A %.3f/%.3f  B %.3f/%.3f  C %.3f/%.3f'
        % (S['ds'], len(S['ev']), gA, s0['A_land'], gB, s0['B_land'], gC, s0['C_land']))
    if abs(gA - s0['A_land']) > 0.02 or abs(gB - s0['B_land']) > 0.02 or abs(gC - s0['C_land']) > 0.05:
        raise SystemExit('⛔ G-A/B/C: the cache path does not reproduce the record on %s' % S['ds'])
    e3, pk = S['ev300'], S['peek']
    rest = sorted(set(e3) - set(pk))
    Hpk = sumH(Hs, pk)
    t_peek = fit(Hpk, bg)
    arms = dict(P_A=land_full(sumH(Hs, e3), tau_pub, bg, real), P_B=land_full(sumH(Hs, e3), s0['tau_b'], bg, real),
                P_C=land_full(sumH(Hw, e3), s0['tau_c'], bg, real), P_O=land_full(Hpk, t_peek, bg, real),
                P_split=land_full(sumH(Hs, rest), t_peek, bg, real) if rest else None)
    return arms, gates


# ============================================================================ GPU run
def cmd_run(a):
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
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / 'result.json'
    if res_path.exists() and not a.limit:
        print('  %s: done before (%s)' % (a.dataset, res_path))
        return
    logf = open(out / 'log.txt', 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    S = selection(a.dataset, a.fair_dir, a.alt_root)
    names = cp.class_names(a.config)
    if [n.lower() for n in names] != [str(c).lower() for c in S['rec']['classes']]:
        raise SystemExit('⛔ G-cls: config classes %s, record %s' % (names, S['rec']['classes']))
    arms, gates = published_arms(S, log)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()

    def img_of(s, d):
        for e in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'):
            if (d / (s + e)).is_file():
                return d / (s + e)
        raise SystemExit('⛔ no image for %s under %s' % (s, d))
    from fair_eval import load_tile
    ms = MAX_SIDE.get(a.dataset, 0)
    model = init_model(a.config, device='cuda', cfg_options={'model.max_side': ms} if ms else None)
    if not hasattr(model, 'last_fused') or int(getattr(model, 'max_side', 0) or 0) != ms:
        raise SystemExit('⛔ not the instrumented segmentor, or max_side != %d' % ms)
    if int(model.bg_idx) != S['bg'] or abs(float(model.prob_thd) - S['tau']) > 1e-9:
        raise SystemExit('⛔ G-cls: model bg %s tau %s, record %s %s' % (model.bg_idx, model.prob_thd, S['bg'], S['tau']))
    sam, proc = model.processor.model, model.processor
    words = list(model.query_words)
    qidx = model.query_idx.cpu().numpy()
    conf_thr = float(proc.confidence_threshold)
    for p in sam.parameters():
        p.requires_grad_(False)
    patch = TextPatch(sam.backbone, words)
    dev = torch.device('cuda')
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        txt = [{k: v.detach() for k, v in patch.orig([w], device=dev).items()} for w in words]
    log('  %s: %d classes, %d query words, conf_thr %.2f, max_side %d, grid %d, CAL %d, EV300 %d, PEEK %d'
        % (a.dataset, S['nc'], len(words), conf_thr, ms, S['grid'], len(S['cal']), len(S['ev300']), len(S['peek'])))
    lim = (lambda t: t[:a.limit]) if a.limit else (lambda t: t)  # noqa: E731

    def exact(tiles, d, files, R):
        """Published segmentor end to end with the residual R (None = published prompts). Histograms per tile."""
        patch.R = R
        H, sec = {}, []
        for s in tiles:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = inference_model(model, str(img_of(s, d)))
            torch.cuda.synchronize()
            sec.append(time.perf_counter() - t0)
            L = r.seg_logits.data.float()[:, ::S['grid'], ::S['grid']].cpu().numpy()
            _, gt = load_tile(files[s], S['k'])
            if L.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
            H[s] = hist_of(L, gt)
        patch.R = None
        return H, sec

    # ---- G-init: the patched pipeline at zero residual reproduces the cache (published prompts)
    R0 = make_residual(len(words)).to(dev)
    agree, lab_n, mx = 0, 0, 0.0
    patch.R = R0
    for s in S['ev300'][:5]:
        r = inference_model(model, str(img_of(s, img_ev)))
        L = r.seg_logits.data.float()[:, ::S['cs'], ::S['cs']].cpu().numpy().astype(np.float16).astype(np.float32)
        z = np.load(S['files_ev'][s])
        Lc, g = z['logits'].astype(np.float32), z['gt']
        m = g > 0
        agree += int((L.argmax(0)[m] == Lc.argmax(0)[m]).sum())
        lab_n += int(m.sum())
        mx = max(mx, float(np.abs(L - Lc).max()))
    patch.R = None
    gates['init'] = [agree / max(lab_n, 1), mx]
    log('  G-init: argmax agreement %.5f, max |delta| %.4f (bars >= %.3f, <= %.2f)' % (agree / max(lab_n, 1), mx,
                                                                                      INIT_AGREE, INIT_MAXABS))
    if agree / max(lab_n, 1) < INIT_AGREE or mx > INIT_MAXABS:
        raise SystemExit('⛔ G-init failed: the patched pipeline does not reproduce the cache')

    def backbone(img):
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x = proc.transform(v2.functional.to_image(img).to(dev)).unsqueeze(0)
            return sam.backbone.forward_image(x)

    def class_scores(bo, R):
        """Training copy, class level (max over synonyms), at mask resolution. No grad."""
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            P = torch.stack([surrogate(sam, proc.find_stage, bo, txt[q], R, q, conf_thr).float()
                             for q in range(len(words))])
        out_ = torch.full((S['nc'],) + P.shape[1:], -1.0, device=dev)
        for q in range(len(words)):
            out_[qidx[q]] = torch.maximum(out_[qidx[q]], P[q])
        return out_.cpu().numpy()

    # ---- G-surr: the training copy agrees with the cache at mask resolution (zero residual)
    ag, nn_ = 0, 0
    for s in S['peek'][:3]:
        Cs = class_scores(backbone(load_image(img_of(s, img_ev), ms)), R0)
        z = np.load(S['files_ev'][s])
        a_c = nearest(z['logits'].astype(np.float32).argmax(0), Cs.shape[1:])
        g = nearest(z['gt'], Cs.shape[1:])
        m = g > 0
        ag += int((Cs.argmax(0)[m] == a_c[m]).sum())
        nn_ += int(m.sum())
    gates['surr'] = ag / max(nn_, 1)
    log('  G-surr: training copy vs cache argmax at mask resolution %.4f (bar >= %.2f)' % (gates['surr'], SURR_AGREE))
    if gates['surr'] < SURR_AGREE:
        raise SystemExit('⛔ G-surr failed: the training copy is not the segmentor')

    def train(tiles, d, files, epochs, tag):
        R = make_residual(len(words)).to(dev)
        rp = out / ('residual_%s.pt' % tag)
        if rp.exists() and not a.limit:
            R.load_state_dict(torch.load(rp, map_location=dev))
            log('  %s: residual loaded from %s' % (tag, rp))
            return R, json.loads((out / ('train_%s.json' % tag)).read_text())
        opt = torch.optim.Adam(R.parameters(), lr=LR)
        rng = np.random.default_rng(SEED)
        torch.manual_seed(SEED)
        hist, steps, t0 = [], 0, time.time()
        torch.cuda.reset_peak_memory_stats()
        for ep in range(epochs):
            tot, cnt = 0.0, 0
            for i in rng.permutation(len(tiles)):
                s = tiles[i]
                bo = backbone(load_image(img_of(s, d), ms))
                _, gt = load_tile(files[s], 1)
                opt.zero_grad(set_to_none=True)
                for q in range(len(words)):
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        P = surrogate(sam, proc.find_stage, bo, txt[q], R, q, conf_thr)
                    g = torch.as_tensor(nearest(gt, tuple(P.shape)), device=dev)
                    m = g > 0
                    if not bool(m.any()):
                        continue
                    y = (g == int(qidx[q]) + 1).float()
                    loss = torch.nn.functional.binary_cross_entropy(P.float().clamp(1e-6, 1 - 1e-6)[m], y[m])
                    loss.backward()
                    tot += float(loss)
                    cnt += 1
                if steps == 0:
                    gn = [float(R.delta.grad[q].abs().sum()) for q in range(len(words))] if R.delta.grad is not None else []
                    ok = R.delta.grad is not None and all(math.isfinite(x) for x in gn) and sum(x > 0 for x in gn) >= 1 \
                        and float(R.shared.grad.abs().sum()) > 0
                    gates.setdefault('grad', {})[tag] = ok
                    if not ok:
                        raise SystemExit('⛔ G-grad: no finite, nonzero gradient reaches the residual')
                opt.step()
                steps += 1
            hist.append(tot / max(cnt, 1))
            log('    %s epoch %d/%d: mean BCE %.5f (%.0f s)' % (tag, ep + 1, epochs, hist[-1], time.time() - t0))
        info = dict(loss=hist, steps=steps, s_per_step=(time.time() - t0) / max(steps, 1),
                    peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
        if not a.limit:
            torch.save(R.state_dict(), rp)
            (out / ('train_%s.json' % tag)).write_text(json.dumps(info))
        return R, info

    nc, bg, real = S['nc'], S['bg'], S['real']
    tau_pub = np.full(nc, S['tau'])
    sumH = lambda D: sum(D.values(), np.zeros((nc, nc, NB), np.int64))  # noqa: E731
    # ---- A1: the peeking ceiling
    R_pk, info_pk = train(lim(S['peek']), img_ev, S['files_ev'], 1 if a.limit else EPOCHS_PEEK, 'peek')
    Hpk, sec_pk = exact(lim(S['peek']), img_ev, S['files_ev'], R_pk)
    t_pk = fit(sumH(Hpk), bg)
    arms['L_O'] = land_full(sumH(Hpk), t_pk, bg, real)
    rest = sorted(set(S['ev300']) - set(S['peek']))
    if rest and not a.limit:
        Hrest, _ = exact(rest, img_ev, S['files_ev'], R_pk)
        arms['L_split'] = land_full(sumH(Hrest), t_pk, bg, real)
    # ---- A2: few labels (the draw's 200 calibration tiles)
    R_fw, info_fw = train(lim(S['cal']), img_cal, S['files_cal'], 1 if a.limit else EPOCHS_FEW, 'few')
    Hcal, _ = exact(lim(S['cal']), img_cal, S['files_cal'], R_fw)
    t_fw = fit(sumH(Hcal), bg)
    Hev, sec_ev = exact(lim(S['ev300']), img_ev, S['files_ev'], R_fw)
    arms['L_B'] = land_full(sumH(Hev), t_fw, bg, real)
    arms['L_A'] = land_full(sumH(Hev), tau_pub, bg, real)
    res = dict(dataset=a.dataset, classes=S['rec']['classes'], real=real, bg=bg, gates=gates, arms=arms,
               train=dict(peek=info_pk, few=info_fw), tau=dict(peek=list(map(float, t_pk)), few=list(map(float, t_fw))),
               n=dict(cal=len(S['cal']), ev300=len(S['ev300']), peek=len(S['peek'])),
               exact_s_per_tile=float(np.mean(sec_pk + sec_ev)) if (sec_pk + sec_ev) else None,
               residual_norm=dict(peek=float(R_pk.delta.norm()), few=float(R_fw.delta.norm())),
               settings=dict(lr=LR, epochs_peek=EPOCHS_PEEK, epochs_few=EPOCHS_FEW, seed=SEED, max_side=ms,
                             conf_thr=conf_thr, limit=a.limit))
    if a.limit:
        log('  smoke (%d tiles): %s' % (a.limit, json.dumps({k: (v[0] if isinstance(v, (list, tuple)) else v)
                                                              for k, v in arms.items() if v is not None})))
        log('  s/step peek %.2f, peak %.0f MB' % (info_pk['s_per_step'], info_pk['peak_mb']))
        ex = float(np.mean(sec_pk + sec_ev)) if (sec_pk + sec_ev) else 1.0
        steps = len(S['peek']) * EPOCHS_PEEK + len(S['cal']) * EPOCHS_FEW
        passes = len(S['peek']) + max(len(S['ev300']) - len(S['peek']), 0) + len(S['cal']) + len(S['ev300'])
        log('  ETA for %s: %d training steps x %.2f s + %d scoring passes x %.2f s = %.1f h (other datasets scale '
            'with their number of query words)' % (a.dataset, steps, info_pk['s_per_step'], passes, ex,
                                                   (steps * info_pk['s_per_step'] + passes * ex) / 3600))
        return
    res_path.write_text(json.dumps(res, indent=1))
    log('PROMPT-CEILING %s DONE' % a.dataset)


# ============================================================================ score (from the prediction list)
def predictions(R):
    ds = [d for d in DATASETS if d in R]
    a1 = {d: R[d]['arms']['L_O'][0] - R[d]['arms']['P_O'][0] for d in ds}
    a2b = {d: R[d]['arms']['L_B'][0] - R[d]['arms']['P_B'][0] for d in ds}
    a2c = {d: R[d]['arms']['L_B'][0] - R[d]['arms']['P_C'][0] for d in ds}
    fmt = lambda v: ', '.join('%s %+.2f' % (d, x) for d, x in v.items())  # noqa: E731
    return [('A1', '⭐', 'room for learned prompts: hindsight ceiling L_O − P_O ≥ +%.1f on ≥ 3 of 5' % A1_BAR, fmt(a1),
             sum(v >= A1_BAR for v in a1.values()) >= 3),
            ('A2', '⭐', 'with the same 200 labelled tiles, learned prompts + thresholds beat published prompts + '
             'thresholds by ≥ +%.1f on ≥ 3 of 5, AND beat published prompts + thresholds + scale on ≥ 3 of 5' % A2_BAR,
             'vs thresholds: %s; vs thresholds + scale: %s' % (fmt(a2b), fmt(a2c)),
             sum(v >= A2_BAR for v in a2b.values()) >= 3 and sum(v > 0 for v in a2c.values()) >= 3)]


def branch(ok):
    if not ok['A1']:
        return ('A1 ⛔: even with hindsight, learned prompts add < %.1f over the published prompts with hindsight '
                'thresholds. Learned concept prompts on frozen SAM 3 are CLOSED; no other parameterisation, learning '
                'rate or loss is tried.' % A1_BAR)
    if not ok['A2']:
        return ('A1 ✅ A2 ⛔: the room exists but 200 labelled tiles do not reach it beyond the levers. Reported; '
                'Stage B is not built.')
    return ('A1 ✅ A2 ✅: Stage B under its own pre-registration: label curve (5/25/50/100/200), unseen classes, '
            'cross-domain arm, a student at equal labels, cost.')


def cmd_score(a):
    d = Path(a.dir)
    R = {}
    for ds in DATASETS:
        p = d / ('%s.json' % ds)
        if p.is_file():
            R[ds] = json.loads(p.read_text())
    P = predictions(R)
    ok = {k: o for k, _, _, _, o in P}
    L = ['# Learned concept prompts on frozen SAM 3, Stage A: scorecard (prereg/predict_prompt_ceiling.md)', '',
         'Generated by `scripts/prompt_ceiling.py score`. Land-cover (real-class) mIoU; full mIoU in the second table. '
         'P = published prompts, L = learned prompts. _O: thresholds fitted with hindsight on the 150 PEEK tiles, '
         'scored there; _A/_B/_C: on 300 evaluation tiles with the published tau / lever 1 / levers 1 + 2, all fitted '
         'on the draw\'s 200 calibration tiles. Datasets present: %s.' % ', '.join(R), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, '✅' if o else '⛔') for k, st, p, m, o in P]
    L += ['', '**Branch:** ' + branch(ok), '',
          '| dataset | P_O | L_O | P_A | L_A | P_B | P_C | L_B | P split-half | L split-half |', '|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        A = r['arms']
        g = lambda k, i=0: ('%.2f' % A[k][i]) if A.get(k) else '—'  # noqa: E731
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (ds, g('P_O'), g('L_O'), g('P_A'), g('L_A'),
                                                                         g('P_B'), g('P_C'), g('L_B'), g('P_split'),
                                                                         g('L_split')))
    L += ['', 'Full mIoU (catch-all included):', '', '| dataset | P_O | L_O | P_B | P_C | L_B |', '|---|---|---|---|---|---|']
    for ds, r in R.items():
        A = r['arms']
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f |' % (ds, A['P_O'][1], A['L_O'][1], A['P_B'][1], A['P_C'][1],
                                                               A['L_B'][1]))
    L += ['', '| dataset | class | P_O | L_O | P_B | L_B |', '|---|---|---|---|---|---|']
    for ds, r in R.items():
        A = r['arms']
        for c in r['real']:
            L.append('| %s | %s | %.2f | %.2f | %.2f | %.2f |' % (ds, r['classes'][c], A['P_O'][2][c], A['L_O'][2][c],
                                                                 A['P_B'][2][c], A['L_B'][2][c]))
    L += ['', '| dataset | gates (A/B/C cache vs record, init, surr) | train loss peek (first → last) | few | s/step | '
          'exact s/tile | peak MB |', '|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        G, T = r['gates'], r['train']
        L.append('| %s | A %.3f/%.3f B %.3f/%.3f C %.3f/%.3f; init %.5f / %.4f; surr %.4f | %.4f → %.4f | %.4f → %.4f '
                 '| %.2f | %.2f | %.0f |' % (ds, *G['A'], *G['B'], *G['C'], *G['init'], G['surr'], T['peek']['loss'][0],
                                            T['peek']['loss'][-1], T['few']['loss'][0], T['few']['loss'][-1],
                                            T['peek']['s_per_step'], r['exact_s_per_tile'] or float('nan'),
                                            max(T['peek']['peak_mb'], T['few']['peak_mb'])))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)


# ============================================================================ self-test
def selftest(a):
    global N_EV, N_PEEK
    import torch
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    torch.manual_seed(0)
    # residual: identity at zero, padding untouched, real tokens shifted
    R = make_residual(3)
    lf = torch.randn(T_TOKENS, 1, D_FEAT)
    mask = torch.zeros(1, T_TOKENS, dtype=torch.bool)
    mask[0, 5:] = True                                        # 5 real tokens, 27 padding
    check(torch.equal(R.apply(1, lf, mask), lf), 'zero residual is the identity')
    with torch.no_grad():
        R.delta[1].fill_(0.5)
        R.shared.fill_(0.25)
    o = R.apply(1, lf, mask)
    check(torch.allclose(o[:5], lf[:5] + 0.75) and torch.equal(o[5:], lf[5:]),
          'the residual moves the 5 real tokens by delta + shared and leaves the 27 padding tokens untouched')
    # fuse = the segmentor's per-query rule (numpy reference of _inference_single_view's arithmetic)
    rng = np.random.default_rng(1)
    out = dict(presence_logit_dec=torch.tensor([[0.3]]), pred_logits=torch.tensor(rng.normal(0, 2, (1, 200, 1)), dtype=torch.float32),
               semantic_seg=torch.tensor(rng.normal(0, 1, (1, 1, 12, 12)), dtype=torch.float32),
               pred_masks=torch.tensor(rng.normal(0, 1, (1, 200, 12, 12)), dtype=torch.float32))
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    pres = sig(0.3)
    probs = sig(out['pred_logits'].numpy().reshape(-1)) * pres
    keep = probs > 0.5
    ref = np.zeros((12, 12))
    for i in np.flatnonzero(keep):
        ref = np.maximum(ref, sig(out['pred_masks'][0, i].numpy()) * probs[i])
    ref = np.maximum(ref, sig(out['semantic_seg'][0, 0].numpy())) * pres
    check(np.allclose(fuse(out, 0.5).numpy(), ref, atol=1e-6) and keep.sum() > 0,
          'fuse equals the segmentor\'s rule: max(0, kept masks x score, semantic) x presence (%d kept)' % keep.sum())
    check(np.allclose(fuse(out, 2.0).numpy(), sig(out['semantic_seg'][0, 0].numpy()) * pres, atol=1e-6),
          'with no instance kept, fuse is the semantic map x presence')
    # gradients reach the residual through a stand-in for forward_grounding, and training lowers the loss
    W = torch.randn(D_FEAT, 64) / 16

    class Mock:
        def forward_grounding(self, backbone_out, find_input, find_target, geometric_prompt):
            lf_ = backbone_out['language_features']
            v = backbone_out['language_mask'].bool().logical_not().reshape(-1)
            t = (lf_[:, 0][v].mean(0) @ W)                                      # (64,)
            img = backbone_out['img']                                           # (64, 8, 8)
            sem = torch.einsum('c,chw->hw', t, img)[None, None]
            return dict(presence_logit_dec=t[:1].reshape(1, 1), pred_logits=torch.full((1, 200, 1), -9.0),
                        semantic_seg=sem, pred_masks=torch.zeros(1, 200, 8, 8))

        def _get_dummy_prompt(self):
            return None
    mock, R = Mock(), make_residual(2)
    imgs = [torch.randn(64, 8, 8) for _ in range(4)]
    gts = [rng.integers(1, 3, (8, 8)) for _ in range(4)]
    txt = [dict(language_features=torch.randn(T_TOKENS, 1, D_FEAT), language_mask=mask,
                language_embeds=torch.zeros(T_TOKENS, 1, 1024)) for _ in range(2)]
    opt = torch.optim.Adam(R.parameters(), lr=0.05)

    def epoch(step=True):
        tot = 0.0
        for im, g in zip(imgs, gts):
            opt.zero_grad()
            for q in range(2):
                P = surrogate(mock, None, dict(img=im), txt[q], R, q, 0.5)
                y = torch.as_tensor(g == q + 1, dtype=torch.float32)
                loss = torch.nn.functional.binary_cross_entropy(P.clamp(1e-6, 1 - 1e-6).reshape(-1), y.reshape(-1))
                loss.backward()
                tot += float(loss)
            if step:
                opt.step()
        return tot
    l0 = epoch(False)
    g_ok = R.delta.grad is not None and float(R.delta.grad[:, :5].abs().sum()) > 0 \
        and float(R.delta.grad[:, 5:].abs().sum()) == 0
    for _ in range(60):
        epoch()
    l1 = epoch(False)
    check(g_ok, 'gradients reach the residual on real tokens only')
    check(l1 < 0.8 * l0, 'training through the stand-in lowers the loss (%.3f -> %.3f)' % (l0, l1))
    # TextPatch: identity when off; adds the residual for the right word when on
    class BB:
        def forward_text(self, captions, device=None):
            return dict(language_features=torch.ones(T_TOKENS, 1, D_FEAT), language_mask=mask,
                        language_embeds=torch.zeros(T_TOKENS, 1, 1024))
    bb = BB()
    tp = TextPatch(bb, ['building', 'road'])
    o0 = bb.forward_text(['road'])
    R2 = make_residual(2)
    with torch.no_grad():
        R2.delta[1, :, 0] = 3.0
    tp.R = R2
    o1 = bb.forward_text(['road'])
    o2 = bb.forward_text(['building'])
    check(torch.equal(o0['language_features'], torch.ones(T_TOKENS, 1, D_FEAT))
          and float(o1['language_features'][0, 0, 0]) == 4.0 and float(o1['language_features'][6, 0, 0]) == 1.0
          and float(o2['language_features'][0, 0, 0]) == 1.0,
          'TextPatch: identity when off; adds the residual of the right word, on real tokens, when on')
    try:
        TextPatch(BB(), ['a', 'a'])
        dup = False
    except SystemExit:
        dup = True
    check(dup, 'duplicate query words stop the run')
    g = np.arange(12).reshape(3, 4)
    check(np.array_equal(nearest(g, (6, 8)), np.repeat(np.repeat(g, 2, 0), 2, 1)) and
          np.array_equal(nearest(np.repeat(np.repeat(g, 2, 0), 2, 1), (3, 4)), g), 'nearest resize up and down')
    # selection + published arms + gates G-A/B/C on fake caches and records (the run's CPU half)
    import shutil
    import tempfile
    from stage0_ceiling import synth_records
    tmp = Path(tempfile.mkdtemp(prefix='promptc_'))
    try:
        keep_n = (N_EV, N_PEEK)
        N_EV, N_PEEK = 20, 10
        fair = synth_records(tmp, np.random.default_rng(3), 1.0)
        from fair_eval import load_tile
        rp = Path(fair) / 'd1_SegEarth-OV3.json'
        rec = json.loads(rp.read_text())
        S0 = selection('d1', fair, None)
        nc_, bg_, real_ = S0['nc'], S0['bg'], S0['real']
        H1 = lambda tiles, w=None: sum((hist_of(*load_tile(S0['files_ev'][t], S0['k']), w) for t in tiles),  # noqa: E731
                                       np.zeros((nc_, nc_, NB), np.int64))
        w = [1.0, 1.3, 0.8, 1.1]
        tb = fit(H1(S0['cal']), bg_)
        tc = fit(H1(S0['cal'], w), bg_)
        sd = rec['seeds'][0]
        sd.update(tau_b=list(map(float, tb)), tau_c=list(map(float, tc)), w=w,
                  B_land=land_full(H1(S0['ev']), tb, bg_, real_)[0], C_land=land_full(H1(S0['ev'], w), tc, bg_, real_)[0])
        rp.write_text(json.dumps(rec))
        S1 = selection('d1', fair, None)
        arms, gates = published_arms(S1, log=lambda *x: None)
        check(len(S1['ev300']) == 20 and len(S1['peek']) == 10 and set(S1['peek']) <= set(S1['ev300'])
              and not set(S1['cal']) & set(S1['ev']),
              'tile sets: EV300 from the evaluation tiles, PEEK inside it, CAL disjoint (V0 digests checked)')
        check(abs(gates['A'][0] - gates['A'][1]) < 1e-9 and abs(gates['B'][0] - gates['B'][1]) < 1e-9
              and abs(gates['C'][0] - gates['C'][1]) < 1e-9,
              'G-A/B/C: the cache path reproduces the record\'s A, B and C exactly')
        check(abs(arms['P_B'][0] - land_full(H1(S1['ev300']), tb, bg_, real_)[0]) < 1e-9
              and arms['P_O'][0] >= land_full(H1(S1['peek']), np.full(nc_, S1['tau']), bg_, real_)[0] - 1e-9,
              'arms: P_B uses the record\'s tau_b on EV300; P_O (hindsight tau) is at least the published tau on PEEK')
        sd['B_land'] += 0.5
        rp.write_text(json.dumps(rec))
        try:
            published_arms(selection('d1', fair, None), log=lambda *x: None)
            gb = False
        except SystemExit:
            gb = True
        check(gb, 'G-B stops when the record and the cache disagree')
    finally:
        N_EV, N_PEEK = keep_n
        shutil.rmtree(tmp, ignore_errors=True)
    # the scorer on synthetic results: A1 passes on 3 of 5, A2 fails its second half
    tmp = Path(tempfile.mkdtemp(prefix='promptsc_'))
    try:
        for i, ds in enumerate(DATASETS):
            up = 3.0 if i < 3 else 0.5
            arm = lambda x: [x, x - 5, [x] * 3]  # noqa: E731
            res = dict(dataset=ds, classes=['bg', 'a', 'b'], real=[1, 2], bg=0,
                       gates=dict(A=[50, 50], B=[51, 51], C=[52, 52], init=[1.0, 0.0], surr=0.99),
                       arms=dict(P_O=arm(50), L_O=arm(50 + up), P_A=arm(48), L_A=arm(49), P_B=arm(50), P_C=arm(53),
                                 L_B=arm(51.5), P_split=None, L_split=arm(50)),
                       train=dict(peek=dict(loss=[0.5, 0.3], s_per_step=2.0, peak_mb=5000.0),
                                  few=dict(loss=[0.5, 0.4], s_per_step=2.0, peak_mb=5000.0)), exact_s_per_tile=0.9)
            (tmp / ('%s.json' % ds)).write_text(json.dumps(res))
        cmd_score(argparse.Namespace(dir=str(tmp), md=str(tmp / 'S.md')))
        txt = (tmp / 'S.md').read_text()
        row = lambda k: [ln for ln in txt.splitlines() if ln.startswith('| %s |' % k)][0]  # noqa: E731
        check(row('A1').rstrip().endswith('✅ |') and row('A2').rstrip().endswith('⛔ |') and '| loveda | 50.00 |' in txt,
              'scorer: A1 ✅ (3 of 5 at +3.0), A2 ⛔ (learned prompts below the scale arm), tables filled')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if a.real:
        real_test(a, check)
    print('PROMPT-CEILING-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def real_test(a, check):
    """SAM 3's own code (random weights): the patch is exact, the training copy matches the published path, and
    gradients reach the residual through the real fusion encoder, decoder and heads."""
    import torch
    from PIL import Image
    root = Path(a.sam3_root).expanduser()
    sys.path.insert(0, str(root))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from torchvision.transforms import v2
    dev = torch.device(a.device)
    if a.device == 'cpu':                     # SAM 3 hardcodes device="cuda" in places; CPU test only
        import functools
        for fn in ('zeros', 'ones', 'empty', 'full', 'arange', 'tensor', 'randn', 'rand', 'linspace', 'as_tensor'):
            orig = getattr(torch, fn)

            def wrap(*args, _o=orig, **kw):
                if str(kw.get('device', '')).startswith('cuda'):
                    kw['device'] = 'cpu'
                return _o(*args, **kw)
            setattr(torch, fn, functools.wraps(orig)(wrap))
        torch.Tensor.cuda = lambda self, *x, **k: self
        torch.Tensor.pin_memory = lambda self, *x, **k: self
        _to = torch.Tensor.to

        def to_(self, *args, **kw):
            args = tuple('cpu' if (isinstance(x, str) and x.startswith('cuda')) or
                         (isinstance(x, torch.device) and x.type == 'cuda') else x for x in args)
            if str(kw.get('device', '')).startswith('cuda'):
                kw['device'] = 'cpu'
            return _to(self, *args, **kw)
        torch.Tensor.to = to_
    torch.manual_seed(0)
    t0 = time.time()
    sam = build_sam3_image_model(bpe_path=str(root / 'sam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'),
                                 device=a.device, checkpoint_path=None, load_from_HF=False)
    nbad = 0
    with torch.no_grad():                      # without a checkpoint some tensors are uninitialised (torch.empty)
        g = torch.Generator().manual_seed(0)
        for t in list(sam.parameters()) + list(sam.buffers()):
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                t.copy_(torch.randn(t.shape, generator=g) * 0.02)
                nbad += 1
            elif t.is_floating_point() and t.dim() > 1 and float(t.abs().max()) > 1e3:
                t.copy_(torch.randn(t.shape, generator=g) * 0.02)
                nbad += 1
    print('  real test: re-initialised %d non-finite or huge tensors of the random model' % nbad)
    for p in sam.parameters():
        p.requires_grad_(False)
    conf = 0.5
    proc = Sam3Processor(sam, confidence_threshold=conf, device=a.device)
    words = ['building', 'low vegetation']
    patch = TextPatch(sam.backbone, words)
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 240, 3), dtype=np.uint8))
    state = proc.set_image(img)

    def published(R):
        """The segmentor's per-query score at image size, from the processor's own outputs."""
        patch.R = R
        res = []
        for w in words:
            proc.reset_all_prompts(state)
            st = proc.set_text_prompt(state=state, prompt=w)
            sem = st['semantic_mask_logits'].reshape(st['semantic_mask_logits'].shape[-2:]).float()
            f = torch.zeros_like(sem)
            for i in range(st['masks_logits'].shape[0]):
                f = torch.maximum(f, st['masks_logits'][i].reshape(sem.shape).float() * st['object_score'][i].float())
            f = torch.maximum(f, sem) * st['presence_score'].float()
            res.append(f.clone())
        patch.R = None
        return res
    base = published(None)
    print('  real test: published scores finite: %s' % [bool(torch.isfinite(x).all()) for x in base])
    R0 = make_residual(2).to(dev)
    zero = published(R0)
    print('  real test: zero-residual max |delta| %s' % [float((x - y).abs().max()) for x, y in zip(base, zero)])
    check(all(torch.equal(x, y) for x, y in zip(base, zero)),
          'real SAM 3: the patched pipeline at zero residual is bit-identical to the published one')
    R1 = make_residual(2).to(dev)
    with torch.no_grad():
        R1.delta.normal_(0, 0.5)
    moved = published(R1)
    check(any(not torch.allclose(x, y) for x, y in zip(base, moved)),
          'real SAM 3: a nonzero residual changes the published output')
    with torch.no_grad():
        x = proc.transform(v2.functional.to_image(img).to(dev)).unsqueeze(0)
        bo = sam.backbone.forward_image(x)
        txt = [{k: v.detach() for k, v in patch.orig([w], device=dev).items()} for w in words]
        for q, w in enumerate(words):
            P = surrogate(sam, proc.find_stage, bo, txt[q], R0, q, conf)
            Pu = torch.nn.functional.interpolate(P[None, None].float(), size=base[q].shape, mode='bilinear',
                                                 align_corners=False)[0, 0]
            diff = float((Pu - base[q]).abs().mean())
            check(diff < 0.02, 'real SAM 3, "%s": the training copy matches the published score at image size '
                  '(mean |delta| %.4f; it applies the sigmoid before, not after, the upsample)' % (w, diff))
    R2 = make_residual(2).to(dev)
    P = surrogate(sam, proc.find_stage, bo, txt[1], R2, 1, 0.0)
    P.sum().backward()
    v = (~txt[1]['language_mask'].bool()).reshape(-1)
    gd = R2.delta.grad[1]
    check(R2.delta.grad is not None and bool(torch.isfinite(gd).all()) and float(gd[v].abs().sum()) > 0
          and float(gd[~v].abs().sum()) == 0 and float(R2.shared.grad.abs().sum()) > 0,
          'real SAM 3: gradients reach the residual through encoder, decoder and heads (real tokens only), %.0f s'
          % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('selftest')
    p.add_argument('--real', action='store_true')
    p.add_argument('--sam3-root', default='~/SegEarth-OV-3')
    p.add_argument('--device', default='cpu')
    p = sub.add_parser('run')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--fair-dir', default=str(FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p.add_argument('--limit', type=int, default=0, help='smoke test: this many tiles per set, one epoch, nothing saved')
    p = sub.add_parser('score')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    a = ap.parse_args()
    {'selftest': selftest, 'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
