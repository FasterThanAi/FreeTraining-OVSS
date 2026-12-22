"""The second base model: SegEarth-OV (CLIP ViT-B/16) adapted on the same labelled tiles (prereg/predict_clip_base.md).

  FT   the whole image encoder, AdamW, layer decay          LR   LoRA in every block of the image encoder (r = 16)
  LW   learned words: a correction to each query's text feature (image encoder frozen)

The published SegEarth-OV repository is never edited. Its upsampler (SimFeatUp, 121 kernel offsets on 512 channels) takes
most of the time and is linear in the features, with weights that depend on the image only. So each window's upsampling
matrix (224*224 x 196 patch tokens) is built once by running the published upsampler on the identity, and every model of a
dataset-draw is trained and scored with it. Gates: G-fwd (window logits against the published forward_feature), G-rec (the
zero-label model against the recorded per-tile confusions, every tile), G-pub (an adapted model against the published
segmentor run end to end with the adapted weights copied in).

    python scripts/clip_adapt.py selftest                                                         # CPU
    cd ~/SegEarth-OV && python ~/fable-ovss/scripts/clip_adapt.py timing --dataset loveda
    ... dev     --dataset potsdam            # learning-rate choice on pool tiles, never evaluation tiles
    ... pick / devedge                       # the choice, with one pre-registered step past an edge of the grid
    ... draw    --dataset potsdam --draws 0,1,2 --student-weights W        # every arm of one dataset
    ... region                                                             # LoveDA, labels from one region
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import prompt_stagec as sc    # noqa: E402
import sam3_finetune as ft    # noqa: E402
import fusion_ext as fx       # noqa: E402
import sam3ft_scope as zs     # noqa: E402

DATASETS = pc.DATASETS
DRAWS = [0, 1, 2]
BUDGETS = [5, 25, 200]
STEPS = {5: 250, 25: 250, 200: 1000}                       # the SAM 3 runs' step budget
ARMS = ['FT', 'LR', 'LW']
R, ALPHA = 16, 16                                          # the SAM 3 LoRA's rank and scale
LRD, WD = 0.9, 0.1                                         # layer decay and weight decay of the SAM 3 recipe
CLIP_NORM = 1.0
GRID = {'FT': [3e-6, 1e-5, 3e-5], 'LR': [5e-5, 2e-4, 8e-4], 'LW': [3e-4, 1e-3, 3e-3]}
GRID_NEXT = {'FT': {0: 1e-6, 2: 1e-4}, 'LR': {0: 1.25e-5, 2: 3.2e-3}, 'LW': {0: 1e-4, 2: 1e-2}}  # one step past an edge
N_DEV = 30
CROP, STRIDE = 224, 112
CFG = {'loveda': 'configs/cfg_loveda.py', 'potsdam': 'configs/cfg_potsdam.py', 'vaihingen': 'configs/cfg_vaihingen.py',
       'uavid': 'configs/cfg_uavid.py', 'dlrsd': 'configs/cfg_dlrsd_segearthov.py'}
D3 = Path('~/SegEarth-OV-3/data').expanduser()
UAV, UAVT = Path('~/data/uavid/img_dir/val').expanduser(), Path('~/data/uavid_train_real/img').expanduser()
IMG = {'loveda': (D3 / 'LoveDA/img_dir/val',) * 2, 'potsdam': (D3 / 'Potsdam/img_dir/val',) * 2,
       'vaihingen': (D3 / 'Vaihingen/img_dir/val', D3 / 'Vaihingen/img_dir/train'), 'uavid': (UAV, UAVT),
       'dlrsd': (D3 / 'DLRSD/img_dir/val',) * 2}            # (evaluation, labelled), the recorded runners' folders
REC_K = Path('~/fable_outputs/fusion_ext').expanduser()
TOL_OBJ = 0.25                                             # points of the fit's objective on the labelled tiles (A3)
TOL_A, TOL_C, MOVED = 0.10, 0.50, 0.02     # points, points, share of a tile's labelled pixels
FWD_AGREE, PUB_AGREE = 0.98, 0.98
ALIAS = {'road': 'impervious_surface', 'grass': 'low_vegetation'}   # the two ISPRS records name these classes differently


# ============================================================================ pure pieces
def windows(H, W, crop=CROP, stride=STRIDE):
    """The published forward_slide's windows (y1, y2, x1, x2)."""
    out = []
    for i in range(max(H - crop + stride - 1, 0) // stride + 1):
        for j in range(max(W - crop + stride - 1, 0) // stride + 1):
            y2, x2 = min(i * stride + crop, H), min(j * stride + crop, W)
            out.append((max(y2 - crop, 0), y2, max(x2 - crop, 0), x2))
    return out


def dev_split(ds, S_all):
    """Learning-rate tiles: draw 0's 25 labelled tiles train; N_DEV other tiles of draw 0's pool score. Dev tiles are in
    no draw's evaluation set and in no draw's 25-tile set."""
    S0 = S_all[0]
    tr = sb.cal_subset(S0, 25)
    ban = set(tr)
    for S in S_all:
        ban |= set(sb.cal_subset(S, 25))
        if S['ev_cache'] == S['cal_cache']:
            ban |= set(S['ev300'])
    left = sorted(set(S0['cal']) - ban)
    rng = np.random.default_rng([0, 5150])
    return tr, sorted(str(x) for x in rng.permutation(left)[:N_DEV])


def pick_lr(table, grid):
    """table {lr: mean gain over datasets}: the best lr of the tried grid; ties to the smaller."""
    lrs = sorted(float(x) for x in grid)
    return max(lrs, key=lambda x: (round(table[x], 6), -x))


def cal_index(gts, tiles, d, n):
    """Stage C's calibration pixels of the n-tile subset (same generator, same tile order): {tile: flat indices}."""
    rng = np.random.default_rng([sc.SEED, d, n, 17])
    out = {}
    for s in tiles:
        idx = np.flatnonzero(gts[s].ravel() > 0)
        if len(idx):
            out[s] = rng.choice(idx, min(sc.PX, len(idx)), replace=False)
    return out


# ============================================================================ torch pieces
def conv_loop(x, f):
    """SimFeatUp's adaptive convolution (coninfer_cache_conv.adaptive_conv_offsets) without a temporary per offset."""
    import torch
    k, (h, w) = f.shape[3], f.shape[1:3]
    out = torch.zeros((x.shape[0], x.shape[1], h, w), device=x.device, dtype=x.dtype)
    for i in range(k):
        for j in range(k):
            out.addcmul_(x[:, :, i:i + h, j:j + w], f[:, :, :, i, j].unsqueeze(1))
    return out


def lora_targets(visual):
    """2-D weights of every block: the fused q/k/v projection, the attention output and both MLP layers."""
    return [n for n, p in visual.named_parameters() if '.resblocks.' in n and p.dim() == 2
            and n.endswith(('attn.in_proj_weight', 'attn.out_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight'))]


def make_lora(visual, seed, dev):
    import math
    import torch
    g = torch.Generator().manual_seed(seed)
    P = dict(visual.named_parameters())
    out = {}
    for n in lora_targets(visual):
        o, i = P[n].shape
        A = (torch.rand(R, i, generator=g) * 2 - 1) / math.sqrt(i)
        out[n] = (torch.nn.Parameter(A.to(dev)), torch.nn.Parameter(torch.zeros(o, R, device=dev)))
    return out


def lora_weights(visual, ad):
    P = dict(visual.named_parameters())
    return {n: P[n].detach() + (B @ A) * (ALPHA / R) for n, (A, B) in ad.items()}


def ft_groups(visual, lr):
    """AdamW groups: SAM 3's layer decay on CLIP's 12 blocks (0.9 per block below the top), no decay on biases and norms."""
    depth = len(visual.transformer.resblocks)
    owner = {(mn + '.' + pn if mn else pn): type(m).__name__ for mn, m in visual.named_modules()
             for pn, _ in m.named_parameters(recurse=False)}
    G = {}
    for n, p in visual.named_parameters():
        if '.resblocks.' in n:
            lid = int(n.split('.resblocks.')[1].split('.')[0]) + 1
        else:
            lid = depth + 1 if n.startswith(('ln_post', 'proj')) else 0
        wd = 0.0 if n.endswith('bias') or 'Norm' in owner[n] or p.dim() < 2 else WD
        G.setdefault((lr * LRD ** (depth + 1 - lid), wd), []).append(p)
    return [dict(params=v, lr=k[0], base=k[0], weight_decay=k[1]) for k, v in sorted(G.items())]


def tile_loss(cos, y, qidx, keep, scale):
    """Sum over labelled pixels of -log max_{q in class} softmax_q(scale * cos) over the kept queries: the class score the
    published rule compares. cos (B, nq, h, w); y (B, h, w) 1-based labels, 0 = unlabelled. Returns (sum, count)."""
    import torch
    m = y > 0
    if not bool(m.any()):
        return None, 0
    lg = cos.permute(0, 2, 3, 1)[m][:, keep].float() * scale
    lp = torch.log_softmax(lg, 1)
    qc = qidx[keep]
    own = qc[None] == (y[m] - 1)[:, None]
    if not bool(own.any(1).all()):
        raise SystemExit('⛔ a labelled pixel has no trained query of its class')
    return -lp.masked_fill(~own, float('-inf')).max(1).values.sum(), int(m.sum())


class Clip:
    """The published SegEarth-OV segmentor for one dataset, a float32 copy of its image encoder, and the shared operator."""
    batch = 3

    def __init__(self, ds):
        import torch
        sys.path.insert(0, os.getcwd())
        import coninfer_cache_conv as cc
        cc.install()                                  # the recorded runs' torch fallback of SimFeatUp's CUDA op
        import segearth_segmentor                     # noqa: F401
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmseg.apis import inference_model
        from mmseg.registry import MODELS
        import mmseg.datasets.transforms              # noqa: F401
        init_default_scope('mmseg')
        self.torch, self.ds, self.infer = torch, ds, inference_model
        cfg = Config.fromfile(CFG[ds])                # init_model would pass `pretrained`, which this class does not take
        self.model = MODELS.build(cfg.model).to('cuda').eval()
        self.model.cfg = cfg
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dev = torch.device('cuda')
        self.qidx = self.model.query_idx
        self.nq = int(self.model.num_queries)
        self.scale = float(self.model.logit_scale)
        self.args = (self.model.model_type, self.model.ignore_residual, self.model.output_cls_token)
        if not self.model.output_cls_token or not self.model.feature_up or tuple(self.model.patch_size) != (16, 16):
            raise SystemExit('⛔ G-cls: not the published SegEarth-OV configuration')
        self.half = self.model.net.visual
        self.pub = {n: p.detach().clone() for n, p in self.half.named_parameters()}
        self.q0 = self.model.query_features.detach().clone()
        self.base = copy.deepcopy(self.half).float().eval()
        self.up = copy.deepcopy(self.model.upsampler).float().eval()
        for m in (self.base, self.up):
            for p in m.parameters():
                p.requires_grad_(False)
        fx_ = self.up.fixup_proj[1]
        self.W, self.b = fx_.weight[:, :, 0, 0], fx_.bias

    # ---- images and the shared operator
    def tile(self, path):
        """The published test pipeline's normalised input (1, 3, h, w), float32, and the original size."""
        from mmseg.apis.inference import _preprare_data
        data, _ = _preprare_data(str(path), self.model)
        o = self.model.data_preprocessor(data, False)
        return o['inputs'].float(), tuple(o['data_samples'][0].metainfo['ori_shape'][:2])

    def crops(self, x):
        W = windows(*x.shape[2:])
        xb = self.torch.cat([x[:, :, a:b, c:d] for a, b, c, d in W])
        if tuple(xb.shape[2:]) != (CROP, CROP):
            raise SystemExit('⛔ a window is not %d x %d' % (CROP, CROP))
        return xb, W

    def operator(self, xb):
        """(windows, 224*224, 196): the published upsampler applied to the identity over the 14 x 14 patch tokens."""
        import simfeatup_dev.upsamplers as ups
        torch = self.torch

        class A:
            apply = staticmethod(conv_loop)
        old, ups.AdaptiveConv = ups.AdaptiveConv, A
        out = []
        try:
            with torch.no_grad():
                for x in xb.split(1):
                    s = torch.eye(196, device=self.dev).view(1, 196, 14, 14)
                    for _ in range(4):
                        s = self.up.upsample(s, x, self.up.up)
                    out.append(s.flatten(2).transpose(1, 2))
        finally:
            ups.AdaptiveConv = old
        return torch.cat(out)

    def cos(self, out, S, Q):
        """Window logits before the scale, (B, nq, 224, 224), from the encoder's (class token, patch tokens)."""
        torch = self.torch
        F = torch.nn.functional
        cls, f = out[0].float(), out[1].float()
        f = S @ (f + .1 * (f @ self.W.T)) + .1 * self.b
        lg = F.normalize(f, dim=-1) @ Q.T + (F.normalize(cls, dim=-1) @ Q.T)[:, None] * self.model.cls_token_lambda
        return lg.transpose(1, 2).reshape(len(f), -1, CROP, CROP)

    # ---- training
    def train_group(self, specs, tiles, img, get_gt, steps, seed, log=None, cache=None, search=False):
        """Models that share labelled tiles, order and steps, trained side by side. specs {name: (arm, lr, ignore)}.
        One optimiser step per model and tile (Stage B's order), all of the tile's published windows, log-loss of the class
        score. `ignore`: classes never labelled: their pixels are unlabelled and their queries leave the softmax."""
        torch = self.torch
        Q0 = self.q0.float()
        N = {}
        for name, (arm, lr, ignore) in specs.items():
            m = dict(arm=arm, lr=lr, ign=np.array([c + 1 for c in ignore], np.int64), hist=[], tot=0.0, cnt=0, empty=0, ok=None)
            m['keep'] = torch.tensor([q for q in range(self.nq) if int(self.qidx[q]) not in ignore], device=self.dev)
            if arm == 'FT':
                m['v'] = copy.deepcopy(self.base)
                for p in m['v'].parameters():
                    p.requires_grad_(True)
                groups = ft_groups(m['v'], lr)
            elif arm == 'LR':
                m['ad'] = make_lora(self.base, 7000 + seed, self.dev)
                groups = [dict(params=[p for ab in m['ad'].values() for p in ab], lr=lr, base=lr, weight_decay=0.0)]
            elif arm == 'LW':
                m['delta'] = torch.nn.Parameter(torch.zeros(self.nq + 1, Q0.shape[1], device=self.dev))   # last row: shared
                m['mask'] = torch.ones(self.nq, 1, device=self.dev)
                m['mask'][[q for q in range(self.nq) if int(self.qidx[q]) in ignore]] = 0
                groups = [dict(params=[m['delta']], lr=lr, base=lr, weight_decay=0.0)]
            else:
                raise SystemExit('unknown arm %s' % arm)
            m['params'] = [p for g in groups for p in g['params']]
            m['opt'] = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
            N[name] = m

        def words(m):
            return Q0 if m['arm'] != 'LW' else torch.nn.functional.normalize(Q0 + m['delta'][:-1] * m['mask'] + m['delta'][-1:], dim=1)

        def encode(m, xb):
            if m['arm'] == 'FT':
                return m['v'](xb, *self.args)
            if m['arm'] == 'LR':
                return torch.func.functional_call(self.base, lora_weights(self.base, m['ad']), (xb, *self.args))
            with torch.no_grad():
                return self.base(xb, *self.args)
        cache = {} if cache is None else cache
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        for step, i in enumerate(ft.tile_seq(len(tiles), steps, seed)):
            f, s = ft.sched(step + 1, steps), tiles[i]
            if s not in cache:
                x, _ = self.tile(img(s))
                xb, W = self.crops(x)
                it = (xb, W, self.operator(xb), pc.nearest(get_gt(s), tuple(x.shape[2:])))
                if len(tiles) <= 25:                           # 4.5 GB of host memory at most; more tiles are rebuilt
                    cache[s] = (xb, W, it[2].half().cpu(), it[3])
            else:
                it = cache[s]
            xb, W, S, gt0 = it
            S = S.to(self.dev).float()
            for m in N.values():
                for g in m['opt'].param_groups:
                    g['lr'] = g['base'] * f
                gt = np.array(gt0, copy=True)
                if len(m['ign']):
                    gt[np.isin(gt, m['ign'])] = 0
                y = torch.as_tensor(gt.astype(np.int64), device=self.dev)
                Y = torch.stack([y[a:b, c:d] for a, b, c, d in W])
                total = int((Y > 0).sum())
                m['opt'].zero_grad(set_to_none=True)
                if total == 0:
                    m['empty'] += 1
                    continue
                for b0 in range(0, len(W), self.batch):
                    sl = slice(b0, b0 + self.batch)
                    loss, k = tile_loss(self.cos(encode(m, xb[sl]), S[sl], words(m)), Y[sl], self.qidx, m['keep'], self.scale)
                    if k:
                        (loss / total).backward()
                        m['tot'] += float(loss)
                        m['cnt'] += k
                if m['ok'] is None:
                    gs = [p.grad for p in m['params'] if p.grad is not None]
                    m['ok'] = bool(gs) and all(bool(torch.isfinite(g).all()) for g in gs) and any(bool(g.any()) for g in gs)
                    if not m['ok']:
                        raise SystemExit('⛔ G-grad: no finite, nonzero gradient reaches %s' % m['arm'])
                torch.nn.utils.clip_grad_norm_(m['params'], CLIP_NORM)
                m['opt'].step()
            if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
                for m in N.values():
                    m['hist'].append(m['tot'] / max(m['cnt'], 1))
                    m['tot'], m['cnt'] = 0.0, 0
        res, info = {}, {}
        dt = (time.time() - t0) / steps
        for name, m in N.items():
            if m['ok'] is None:
                raise SystemExit('⛔ G-grad: no training step of %s had a labelled pixel' % name)
            if steps >= 50 and not m['hist'][-1] < m['hist'][0] and search and log:
                log('        %s: the loss did not fall (%s): a losing rate, still scored (amendment A1)' % (name, m['hist']))
            elif steps >= 50 and not m['hist'][-1] < m['hist'][0]:
                raise SystemExit('⛔ G-loss: the training loss of %s did not fall (%s)' % (name, m['hist']))
            with torch.no_grad():
                par = {n: p for n, p in m['v'].named_parameters()} if m['arm'] == 'FT' else \
                    lora_weights(self.base, m['ad']) if m['arm'] == 'LR' else {}
                bad = [n for n, p in par.items() if not bool(torch.isfinite(p).all())]
                if bad:
                    raise SystemExit('⛔ non-finite weights in %s: %s' % (name, bad[:3]))
                res[name] = dict(params={n: p.detach().half().cpu() for n, p in par.items()}, q=words(m).detach().clone())
            info[name] = dict(arm=m['arm'], lr=m['lr'], steps=steps, seed=seed, loss=m['hist'], empty=m['empty'],
                              n_trained=sum(p.numel() for p in m['params']), group=len(N), group_s_per_step=dt)
        if log:
            log('      trained %s: %d steps, %.2f s/step for the group, peak %.0f MB' % (
                ' '.join(N), steps, dt, torch.cuda.max_memory_allocated() / 2 ** 20))
            log('        first -> last loss: ' + '  '.join('%s %.3f -> %.3f' % (k, v['loss'][0], v['loss'][-1]) for k, v in info.items()))
        del N
        torch.cuda.empty_cache()
        return res, info

    # ---- scoring
    def score(self, path, grid, models):
        """{name: (classes, h, w) float16 scores on the grid}: forward_slide + postprocess_result with the shared operator.
        models {name: None (published) or train_group's result}; encoders run in float16, as published."""
        torch = self.torch
        with torch.no_grad():
            x, ori = self.tile(path)
            xb, W = self.crops(x)
            S = self.operator(xb)
            xh, out, pub = xb.half(), {}, None
            for name, m in models.items():
                Q = (self.q0 if m is None else m['q']).float()
                if m is None or not m['params']:
                    pub = self.half(xh, *self.args) if pub is None else pub
                    enc = pub
                else:
                    P = {n: p.to(self.dev, self.pub[n].dtype) for n, p in m['params'].items()}
                    enc = torch.func.functional_call(self.half, P, (xh, *self.args))
                acc = torch.zeros((1, self.nq) + tuple(x.shape[2:]), device=self.dev)
                cnt = torch.zeros((1, 1) + tuple(x.shape[2:]), device=self.dev)
                lg = self.cos(enc, S, Q)
                for k, (a, b, c, d) in enumerate(W):
                    acc[:, :, a:b, c:d] += lg[k]
                    cnt[:, :, a:b, c:d] += 1
                p = torch.nn.functional.interpolate(acc / cnt, size=ori, mode='bilinear')[0]
                p = (p * self.scale).softmax(0)[:, ::grid, ::grid]
                nc = int(self.model.num_classes)
                if nc != self.nq:
                    p = torch.stack([p[self.qidx == c].max(0).values for c in range(nc)])
                out[name] = p.cpu().numpy().astype(np.float16)
        return out

    def published(self, path, grid, m=None):
        """The published segmentor end to end (mmseg inference_model), optionally with a model's weights copied in."""
        torch = self.torch
        try:
            if m is not None:
                with torch.no_grad():
                    for n, p in self.half.named_parameters():
                        if n in m['params']:
                            p.copy_(m['params'][n].to(p.dtype))
                self.model.query_features = m['q'].to(self.q0.dtype)
            r = self.infer(self.model, str(path)).seg_logits.data.float()[:, ::grid, ::grid].cpu().numpy().astype(np.float16)
        finally:
            with torch.no_grad():
                for n, p in self.half.named_parameters():
                    p.copy_(self.pub[n])
            self.model.query_features = self.q0
        if not all(bool(torch.equal(p, self.pub[n])) for n, p in self.half.named_parameters()):
            raise SystemExit('⛔ G-restore: the published weights did not come back bit for bit')
        return r

    def gate_pub(self, path, grid, models, log, tag):
        """G-pub: this file's scoring against the published segmentor run with the same weights."""
        R = self.score(path, grid, models)
        for k, m in models.items():
            p = self.published(path, grid, m)
            ag, mx = float((R[k].argmax(0) == p.argmax(0)).mean()), float(np.abs(R[k].astype(float) - p).max())
            log('    %s %s: argmax agreement %.4f, mean |difference| %.5f, largest %.3f' % (
                tag, k, ag, float(np.abs(R[k].astype(float) - p).mean()), mx))
            if ag < PUB_AGREE:
                raise SystemExit('⛔ G-pub: %s: scoring agrees with the published segmentor on %.4f of pixels' % (k, ag))

    def gate_fwd(self, path, log):
        """G-fwd: the float32 training forward (published weights) against the published forward_feature."""
        torch = self.torch
        with torch.no_grad():
            x, _ = self.tile(path)
            xb, _ = self.crops(x)
            a = self.cos(self.base(xb[:4], *self.args), self.operator(xb[:4]), self.q0.float())
            b = torch.cat([self.model.forward_feature(c.half()).float() for c in xb[:4].split(1)])
        ag = float((a.argmax(1) == b.argmax(1)).float().mean())
        log('  %s G-fwd: agreement %.4f, largest difference %.5f' % (self.ds, ag, float((a - b).abs().max())))
        if ag < FWD_AGREE:
            raise SystemExit('⛔ G-fwd: training forward agrees with the published one on %.4f of pixels' % ag)


# ============================================================================ GPU commands
def setup(a, ds):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('log_%s_%s.txt' % (a.cmd, ds)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    return out, log


def draw_sel(ds, d, M):
    """The SAM 3 record's tiles and ground truth, with CLIP's published threshold (checked against its own record)."""
    S = pc.selection(ds, draw=d)
    rec = json.loads((Path(pc.FAIR) / ('%s_SegEarth-OV.json' % ds)).read_text())
    if abs(float(M.model.prob_thd) - float(rec['tau'])) > 1e-9 or int(M.model.bg_idx) != S['bg'] \
            or int(M.model.num_classes) != S['nc'] or list(rec['real']) != list(S['real']) \
            or len(rec['classes']) != len(S['rec']['classes']) or any(
                x != y and not (ds in ('potsdam', 'vaihingen') and ALIAS.get(y) == x)
                for x, y in zip(rec['classes'], S['rec']['classes'])):
        raise SystemExit('⛔ G-cls: %s: CLIP configuration differs from the record or from SAM 3\'s classes' % ds)
    from fair_eval import cache_stride
    S['tauK'] = float(rec['tau'])
    S['kc'] = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
    return S


def gt_of(S, s, cal=False):
    from fair_eval import load_tile
    return load_tile(S['files_cal'][s] if cal else S['files_ev'][s], S['kc'] if cal else S['k'])[1]


def img_fn(ds, cal):
    return lambda s: sb.img_of(s, IMG[ds][1 if cal else 0])


def full_gt(S):
    from fair_eval import load_tile
    return lambda s: load_tile(S['files_cal'][s], 1)[1]


def check(L, gt, s):
    if L.shape[1:] != gt.shape:
        raise SystemExit('⛔ G-gt: tile %s scores %s, gt %s' % (s, L.shape, gt.shape))


def conf(L, gt, tau, bg):
    return sb.conf_of(pc.hist_of(L, gt), tau, bg)


def fused(L, gt, lp, opt, bg, nc):
    m = gt > 0
    return sc.fused_conf(L.astype(np.float32)[:, m].T, None if lp is None else lp[:, m].T.astype(np.float32),
                         gt[m].astype(np.int64), opt, bg, nc)


def lrs(a):
    t = json.loads(Path(a.lr_file).expanduser().read_text())
    if any(v not in t['mean'][k] for k, v in {k: '%g' % v for k, v in t['edge'].items()}.items()):
        raise SystemExit('⛔ the pre-registered edge step has not been run')
    return {k: float(v) for k, v in t['chosen'].items()}


def cmd_timing(a):
    out, log = setup(a, a.dataset)
    M = Clip(a.dataset)
    S = draw_sel(a.dataset, 0, M)
    cn = sb.cal_subset(S, 25)
    im = img_fn(a.dataset, True)
    M.gate_fwd(im(cn[0]), log)
    specs = {k: (k, GRID[k][1], ()) for k in ARMS}
    U = [c for i, c in enumerate(S['real']) if i % 3 == 1]
    specs.update({'U_' + k: (k, GRID[k][1], U) for k in ('FT', 'LR')})
    res, _ = M.train_group(specs, cn[:4], im, full_gt(S), 12, 1, log)
    t = time.time()
    M.score(im(cn[0]), S['grid'], {'P': None})
    t1 = time.time()
    M.score(im(cn[0]), S['grid'], dict(res, P=None))
    log('  %s: scoring one tile %.2f s with one model, %.2f s with six' % (a.dataset, t1 - t, time.time() - t1))
    M.gate_pub(im(cn[1]), S['grid'], dict(P=None, FT=res['FT'], LR=res['LR'], LW=res['LW']), log, 'G-pub')
    log('TIMING %s DONE' % a.dataset)


def dev_run(M, S, tr, dv, specs, log):
    """Land-cover mIoU on the dev tiles, tau refitted on the training tiles, for every spec; and the zero-label score."""
    im = img_fn(S['ds'], True)
    res, _ = M.train_group(specs, tr, im, full_gt(S), STEPS[25], ft.sb_seed(0, 'n25'), log, search=True)
    H = {k: 0 for k in res}
    for s in tr:
        gt = gt_of(S, s, True)
        for k, L in M.score(im(s), S['grid'], res).items():
            check(L, gt, s)
            H[k] = H[k] + pc.hist_of(L, gt)
    tau = {k: np.asarray(pc.fit(h, S['bg']), float) for k, h in H.items()}
    tau['zero'] = np.full(S['nc'], S['tauK'])
    C = {k: 0 for k in tau}
    for s in dv:
        gt = gt_of(S, s, True)
        for k, L in M.score(im(s), S['grid'], dict(res, zero=None)).items():
            C[k] = C[k] + conf(L, gt, tau[k], S['bg'])
    return {k: sb.land_of(c, S['real']) for k, c in C.items()}


def cmd_dev(a):
    """Learning rate per arm, on pool tiles only."""
    out, log = setup(a, a.dataset)
    f = out / ('dev_%s.json' % a.dataset)
    if f.exists():
        return log('  dev %s: done before\nDEV %s DONE' % (a.dataset, a.dataset))
    M = Clip(a.dataset)
    SA = [draw_sel(a.dataset, d, M) for d in DRAWS]
    tr, dv = dev_split(a.dataset, SA)
    log('  %s dev: %d training tiles, %d dev tiles' % (a.dataset, len(tr), len(dv)))
    M.gate_fwd(img_fn(a.dataset, True)(tr[0]), log)
    v = dev_run(M, SA[0], tr, dv, {'%s|%g' % (k, x): (k, x, ()) for k in ARMS for x in GRID[k]}, log)
    T = {k: {'%g' % x: v['%s|%g' % (k, x)] - v['zero'] for x in GRID[k]} for k in ARMS}
    for k in ARMS:
        log('    dev %s %s: ' % (a.dataset, k) + '  '.join('%s %+.2f' % kv for kv in T[k].items()) + '  (zero labels %.2f)' % v['zero'])
    f.write_text(json.dumps(dict(dataset=a.dataset, base=v['zero'], train=tr, dev=dv, gain=T), indent=1))
    log('DEV %s DONE' % a.dataset)


def cmd_devedge(a):
    """The pre-registered edge step: one more learning rate for an arm whose best mean is at an edge of the grid."""
    out, log = setup(a, a.dataset)
    want = json.loads(Path(a.lr_file).expanduser().read_text()).get('edge', {})
    f = out / ('dev_%s.json' % a.dataset)
    j = json.loads(f.read_text())
    want = {arm: lr for arm, lr in want.items() if '%g' % lr not in j['gain'][arm]}
    if want:
        M = Clip(a.dataset)
        S = draw_sel(a.dataset, 0, M)
        v = dev_run(M, S, j['train'], j['dev'], {k: (k, x, ()) for k, x in want.items()}, log)
        if abs(v['zero'] - j['base']) > 1e-6:
            raise SystemExit('⛔ the zero-label dev score changed: %s, %s' % (v['zero'], j['base']))
        for k, x in want.items():
            j['gain'][k]['%g' % x] = v[k] - v['zero']
            log('    dev %s %s lr %g (edge): %+.2f' % (a.dataset, k, x, v[k] - v['zero']))
        f.write_text(json.dumps(j, indent=1))
    log('DEVEDGE %s DONE' % a.dataset)


def cmd_pick(a):
    """CPU. Mean dev gain over the datasets for each learning rate; first call names the edge steps, second one chooses."""
    out = Path(a.out).expanduser()
    J = [json.loads((out / ('dev_%s.json' % d)).read_text()) for d in DATASETS]
    chosen, edge, mean = {}, {}, {}
    for arm in ARMS:
        tried = sorted(float(x) for x in set.intersection(*(set(j['gain'][arm]) for j in J)))     # run on every dataset
        mean[arm] = {x: float(np.mean([j['gain'][arm]['%g' % x] for j in J])) for x in tried}
        chosen[arm] = pick_lr(mean[arm], tried)
        i3 = {x: i for i, x in enumerate(GRID[arm])}
        first = pick_lr({x: mean[arm][x] for x in GRID[arm]}, GRID[arm])
        if i3[first] in (0, 2):                        # the first choice was at an edge: one more rate is owed
            edge[arm] = GRID_NEXT[arm][i3[first]]
    f = Path(a.lr_file).expanduser()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(chosen=chosen, edge=edge, mean={k: {'%g' % x: y for x, y in v.items()} for k, v in mean.items()},
                                 per={j['dataset']: j['gain'] for j in J}, base={j['dataset']: j['base'] for j in J}), indent=1))
    print('  chosen', chosen, 'edge steps', edge)
    print('PICK DONE')


class kept_tiles:
    """student_distill re-reads its tiles from disk for every sample (about 100 ms per LoveDA tile, 16000 samples). Inside this
    context each loaded image is kept, read-only, so the training sees the same arrays and any in-place change would fail."""

    def __enter__(self):
        import student_distill as sd
        self.sd, self.old, keep = sd, sd.load_img, {}

        def load(path, shape=None):
            k = (str(path), None if shape is None else tuple(shape))
            if k not in keep:
                keep[k] = self.old(path, shape)
                keep[k].setflags(write=False)
            return keep[k]
        sd.load_img = load

    def __exit__(self, *_):
        self.sd.load_img = self.old


def kept_label(fn):
    box = []

    def f():
        if not box:
            box.append(fn())
            box[0].setflags(write=False)
        return box[0]
    return f


def rec_fit(ds, d):
    """The recorded CLIP fusion fit of a draw: (chosen alpha, objective of the tuned rule on the 25 tiles), from its log."""
    import re
    t = (REC_K / ('score_K_%s.txt' % ds)).read_text()
    m = re.findall(r'%s part K draw %d fit K: alpha ([\d.]+), objective ([\d.]+)' % (ds, d), t)
    if not m:
        raise SystemExit('⛔ no recorded fit for %s draw %d' % (ds, d))
    return float(m[-1][0]), float(m[-1][1])


def gate_fails(pairs, absent, ob_now, ob_rec, al_now, al_rec):
    """The gates against the record that fail. Amendment A3: when a class has no labelled pixel, its scale is not determined
    by the fit, so the evaluation score of the tuned rule need not repeat; the objective on the labelled tiles must. Fusion
    with alpha 0 on both sides IS the tuned rule and follows it."""
    bad = [k for k, tol in (('G-rec', TOL_A), ('G-tuned', TOL_C), ('G-fuse', fx.REP_TOL)) if k in pairs
           and abs(pairs[k][0] - pairs[k][1]) > tol]
    same_fit = bool(absent) and abs(ob_now - ob_rec) <= TOL_OBJ
    if same_fit and 'G-tuned' in bad:
        bad.remove('G-tuned')
    if same_fit and 'G-fuse' in bad and al_now == 0 and al_rec == 0:
        bad.remove('G-fuse')
    return bad


def cmd_draw(a):
    """Every arm of one dataset, one draw at a time (module docstring; prereg section 3)."""
    from student_distill import fit_rule, predict_logp
    out, log = setup(a, a.dataset)
    LR = lrs(a)
    M = Clip(a.dataset)
    torch, ds = M.torch, a.dataset
    ic, ie = img_fn(ds, True), img_fn(ds, False)
    core = a.stage == 1                                     # stage 1: 5 and 25 tiles, networks, never labelled; stage 2: 200
    BS = [5, 25] if core else [200]
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('D%s_%s_d%d.npz' % ('' if core else '200', ds, d))
        if f.exists():
            log('  %s draw %d: done before' % (ds, d))
            continue
        t_all = time.time()
        S = draw_sel(ds, d, M)
        nc, bg, real, grid = S['nc'], S['bg'], S['real'], S['grid']
        ncp = max(nc, bg + 1)
        ev = S['ev300'][:a.limit or None]
        z = np.load(REC_K / ('K_%s_d%d.npz' % (ds, d)))
        if [str(e) for e in z['ev']][:len(ev)] != list(ev):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from the recorded CLIP run')
        CN = {n: sb.cal_subset(S, n) for n in BUDGETS}
        if not set(CN[5]) <= set(CN[25]) <= set(CN[200]):
            raise SystemExit('⛔ the labelled subsets are not nested')
        top = CN[max(BS)]
        ha, hb = sc.halves(CN[25], d, 25)
        parts = {p: [c for i, c in enumerate(real) if i % 3 == p] for p in (0, 1, 2)} if core else {}
        st = (lambda n: 60) if a.limit else (lambda n: STEPS[n])
        # ---- the two networks (Stage C's recipe, seeds and halves)
        stu = {}
        for part, tiles in ((('a', ha), ('b', hb)) if core else ()):
            ck = out / ('stu_%s_d%d_%s%s.pt' % (ds, d, part, '_smoke' if a.limit else ''))
            if not ck.exists():
                items = [(ic(s), kept_label(fx.label_fn(S['files_cal'][s], []))) for s in tiles]
                t0 = time.time()
                with kept_tiles():
                    m, _ = sc.train_one(items, nc, sc.student_seed(d, 25, part),
                                        sc.student_args(a.student_weights, iters=20 if a.limit else None), lambda *x: None)
                torch.save(m.state_dict(), ck)
                log('    network %s draw %d %s: %.0f s' % (ds, d, part, time.time() - t0))
                del m
                torch.cuda.empty_cache()
            stu[part] = ck
        # ---- the adapted models
        models, info, cache = {}, {}, {}
        gt_full = full_gt(S)

        def group(specs, tiles, n, seed, cache_=None):
            r, i = M.train_group(specs, tiles, ic, gt_full, st(n), seed, log, cache_)
            models.update(r)
            info.update(i)
        M.gate_fwd(ic(CN[25][0]), log)
        if core:
            group({'%s_25' % k: (k, LR[k], ()) for k in ARMS}, CN[25], 25, ft.sb_seed(d, 'n25'), cache)
            for p, U in parts.items():
                group({'U%d_%s' % (p, k): (k, LR[k], U) for k in ('FT', 'LR')}, CN[25], 25, ft.sb_seed(d, 'n25'), cache)
            group({'%s_5' % k: (k, LR[k], ()) for k in ARMS}, CN[5], 5, ft.sb_seed(d, 'n5'), cache)
            for j, (p, tiles) in enumerate((('a', ha), ('b', hb))):
                group({'%sh%s' % (k, p): (k, LR[k], ()) for k in ('FT', 'LR')}, tiles, 25, 9000 + 100 * d + j, cache)
            cache.clear()
        else:
            group({'%s_200' % k: (k, LR[k], ()) for k in ARMS}, CN[200], 200, ft.sb_seed(d, 'n200'))
        M.gate_pub(ic(CN[25][0]), grid, {k: models[k] for k in ('%s_%d' % (q, max(BS)) for q in ARMS)}, log, 'G-pub %s draw %d' % (ds, d))
        # ---- labelled tiles: histograms for tau, calibration pixels for the scale and fusion fits
        nets = {p: sc.load_student(ck, nc, torch) for p, ck in stu.items()}

        def lp(p, s, cal):
            fl = (S['files_cal'] if cal else S['files_ev'])[s]
            k = S['kc'] if cal else S['k']
            return predict_logp(nets[p], (ic if cal else ie)(s), torch, np.load(fl)['gt'].shape)[:, ::k, ::k]
        G = {s: gt_of(S, s, True) for s in top}
        idx = {n: cal_index(G, CN[n], d, n) for n in BS}
        H, HP, HS = {}, {p: 0 for p in parts}, {}
        px, gs = {}, {n: [G[s].ravel()[idx[n][s]] for s in CN[n] if s in idx[n]] for n in BS}
        keep = lambda tag, L, n, s: px.setdefault(tag, []).append(L.reshape(nc, -1)[:, idx[n][s]].T.astype(np.float32))  # noqa: E731
        for s in top:
            need = {'P': None}
            if not core:
                need.update({'%s_200' % k: models['%s_200' % k] for k in ARMS})
            if core and s in CN[25]:
                need.update({k: v for k, v in models.items() if k.endswith('_25') or k[0] == 'U'})
                need.update({k: models[k] for k in (('FThb', 'LRhb') if s in ha else ('FTha', 'LRha'))})   # the unseen half
            if core and s in CN[5]:
                need.update({'%s_5' % k: models['%s_5' % k] for k in ARMS})
            R_ = M.score(ic(s), grid, need)
            check(R_['P'], G[s], s)
            for n in BS:
                if s in idx[n]:
                    keep('P|%d' % n, R_['P'], n, s)
            for k, L in R_.items():
                if k == 'P':
                    if s in CN[25]:
                        h = pc.hist_of(L, G[s])
                        for p in parts:
                            HP[p] = HP[p] + h
                    continue
                key = k[:3] if k[2:3] == 'h' else k                                   # FTha, FThb -> FTh
                H[key] = H.get(key, 0) + pc.hist_of(L, G[s])
                if key in ('FTh', 'LRh') and s in idx[25]:
                    keep(key, L, 25, s)
                if k[0] == 'U':
                    HS[k] = HS.get(k, 0) + pc.hist_of(zs.mix_rows(L, R_['P'], parts[int(k[1])]), G[s])
            if core and s in idx[25]:
                keep('net', lp('b' if s in ha else 'a', s, True), 25, s)
        cat = lambda x: np.concatenate(x)  # noqa: E731
        g_ = {n: cat(gs[n]).astype(np.int32) for n in BS}
        tau = {k: zs.fit_u(h, parts[int(k[1])], bg, S['tauK']) if k[0] == 'U' else np.asarray(pc.fit(h, bg), float) for k, h in H.items()}
        tauS = {k: zs.fit_u(h, parts[int(k[1])], bg, S['tauK']) for k, h in HS.items()}
        tauP = {p: zs.fit_u(h, parts[p], bg, S['tauK']) for p, h in HP.items()}
        tuned = {n: (0.0,) + tuple(fit_rule(cat(px['P|%d' % n]), None, g_[n], 0.0, bg, nc)) for n in BS}
        fits, alpha = {}, {}
        for tag, src in ((('FS', 'P|25'), ('FTS', 'FTh'), ('LRS', 'LRh')) if core else ()):
            opts, best = sc.fit_fusion(cat(px[src]), cat(px['net']), g_[25], bg, nc)
            fits[tag], alpha[tag] = opts[best], opts[best][0]
        # ---- evaluation tiles
        A, pub_t = {}, np.full(nc, S['tauK'])
        add = lambda k, c: A.setdefault(k, []).append(c)  # noqa: E731
        t0 = time.time()
        for s in ev:
            gt = gt_of(S, s)
            R_ = M.score(ie(s), grid, dict(models, P=None))
            check(R_['P'], gt, s)
            P = R_['P']
            add('P_A', conf(P, gt, pub_t, bg))
            for n in BS:
                add('P_C_%d' % n, fused(P, gt, None, tuned[n], bg, nc))
                for k in ARMS:
                    add('%s_%d' % (k, n), conf(R_['%s_%d' % (k, n)], gt, tau['%s_%d' % (k, n)], bg))
                    add('%sA_%d' % (k, n), conf(R_['%s_%d' % (k, n)], gt, pub_t, bg))
            if not core:
                continue
            le = sc_mean([lp(p, s, False) for p in 'ab'])
            add('FS', fused(P, gt, le, fits['FS'], bg, nc))
            for k in ('FT', 'LR'):
                mean = ((R_[k + 'ha'].astype(np.float32) + R_[k + 'hb']) / 2).astype(np.float16)
                add(k + 'S', fused(mean, gt, le, fits[k + 'S'], bg, nc))
                add(k + 'h', conf(mean, gt, tau[k + 'h'], bg))
            m, g = zs.labelled(gt)
            for p, U in parts.items():
                dP = zs.decide_grid(P, tauP[p], bg)[m]
                add('U%d_P' % p, zs.conf_from(g, dP, nc, ncp))
                for k in ('FT', 'LR'):
                    q = 'U%d_%s' % (p, k)
                    add(q + '_X', zs.conf_from(g, zs.decide_grid(R_[q], tau[q], bg)[m], nc, ncp))
                    dS = zs.decide_grid(zs.mix_rows(R_[q], P, U), tauS[q], bg)[m]
                    add(q + '_SX', zs.conf_from(g, dS, nc, ncp))
                    add(q + '_DX', zs.conf_from(g, np.where(np.isin(dP, U), dP, dS), nc, ncp))
        ev_s = (time.time() - t0) / len(ev)
        arr = {k: np.stack(v) for k, v in A.items()}
        del nets
        torch.cuda.empty_cache()
        # ---- gates against the record
        land = lambda C: sb.land_of(C.sum(0), real)  # noqa: E731
        recK = {k: z[k][:len(ev)] for k in ('K_A', 'K_C', 'K_FS')}
        mv = np.abs(arr['P_A'] - recK['K_A']).sum((1, 2)) / 2 / np.maximum(recK['K_A'].sum((1, 2)), 1)
        pairs = {k: (land(arr[x]), land(recK[y])) for k, x, y in (('G-rec', 'P_A', 'K_A'), ('G-tuned', 'P_C_25', 'K_C'),
                                                                  ('G-fuse', 'FS', 'K_FS')) if x in arr}
        log('  %s draw %d ' % (ds, d) + '  '.join('%s %.2f (record %.2f)' % (k, *v) for k, v in pairs.items())
            + '; pixels moved, zero labels: mean %.3f%%, largest tile %.3f%%' % (100 * mv.mean(), 100 * mv.max()))
        fails, absent = [], []
        if not a.limit:
            if core:
                absent = [c for c in real if not (g_[25] == c + 1).any()]
                al_rec, ob_rec = rec_fit(ds, d)
                ob_now = tuned[25][3]
                log('    fit on the 25 tiles: objective %.2f (record %.2f), fusion alpha %s (record %s), classes without a labelled pixel: %s' % (
                    ob_now, ob_rec, alpha['FS'], al_rec, [S['rec']['classes'][c] for c in absent]))
                fails = gate_fails(pairs, absent, ob_now, ob_rec, alpha['FS'], al_rec)
            else:
                fails = gate_fails(pairs, [], 0, 0, 0, 0)
        if mv.max() > MOVED:
            fails.append('G-rec (one tile, %.2f%% of pixels)' % (100 * mv.max()))
        if fails:
            np.savez_compressed(out / ('held_%s_s%d_d%d.npz' % (ds, a.stage, d)), ev=np.array(ev), **arr)     # kept for the diagnosis
            raise SystemExit('⛔ %s: %s' % (' '.join(fails), {k: '%.3f against %.3f' % v for k, v in pairs.items()}))
        for n in BS:
            log('    n%-3d zero %.2f  tuned %.2f  ' % (n, land(arr['P_A']), land(arr['P_C_%d' % n])) + '  '.join(
                '%s %.2f' % (k, land(arr['%s_%d' % (k, n)])) for k in ARMS))
        if core:
            log('    n25 fused: ' + '  '.join('%s %.2f' % (k, land(arr[k])) for k in ('FS', 'FTS', 'LRS', 'FTh', 'LRh')) + '  alpha %s' % alpha)
        for p, U in parts.items():
            seen = [c for c in real if c not in U]
            mm = {k: zs.metrics(arr['U%d_%s' % (p, k)].sum(0), U, seen, real) for k in ('P', 'FT_X', 'FT_DX', 'LR_X', 'LR_DX')}
            log('    never labelled, partition %d (U / Lab): ' % p + '  '.join('%s %.1f/%.1f' % (k, v['U'], v['Lab']) for k, v in mm.items()))
        log('    %.2f s per evaluation tile for %d models; draw took %.0f min' % (ev_s, len(models) + 1, (time.time() - t_all) / 60))
        if a.limit:
            for ck in stu.values():
                ck.unlink()
            log('SMOKE %s DONE' % ds)
            return
        meta = dict(real=real, bg=bg, nc=nc, classes=S['rec']['classes'], lr=LR, info=info, alpha=alpha, gates=pairs, parts=parts,
                    moved=[float(mv.mean()), float(mv.max())], tau={k: list(map(float, v)) for k, v in tau.items()},
                    cal={n: CN[n] for n in BS}, ev_s=ev_s, stage=a.stage, absent=absent)
        np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(meta), **arr)
        for ck in stu.values():
            ck.unlink()
    log('DRAW%d %s DONE' % (a.stage, ds))


def sc_mean(L):
    return np.log(np.maximum((np.exp(L[0]) + np.exp(L[1])) / 2, 1e-12)).astype(np.float32)


def cmd_region(a):
    """LoveDA, 25 labelled tiles from one region, evaluation outside it (label_curve's tiles)."""
    import label_curve as lc
    from student_distill import fit_rule
    out, log = setup(a, 'loveda')
    LR = lrs(a)
    M = Clip('loveda')
    im = img_fn('loveda', True)
    for d in DRAWS:
        f = out / ('R_loveda_d%d.npz' % d)
        if f.exists():
            log('  region draw %d: done before' % d)
            continue
        S = draw_sel('loveda', 0, M)
        Rg = lc.region_sel(d)
        S.update(cal=Rg['cal'], ev300=Rg['ev300'], draw=d)
        cn = lc.subset('region', S, 25)
        old = np.load(Path('~/fable_outputs/label_curve').expanduser() / ('R_loveda_d%d_n25.npz' % d))
        if [str(e) for e in old['ev']] != list(S['ev300']):
            raise SystemExit('⛔ G-sub: region evaluation tiles differ from the record')
        nc, bg, real = S['nc'], S['bg'], S['real']
        res, info = M.train_group({k: (k, LR[k], ()) for k in ARMS}, cn, im, full_gt(S), STEPS[25], 9700 + 100 * d, log)
        G = {s: gt_of(S, s, True) for s in cn}
        idx, H, px = cal_index(G, cn, d, 25), {k: 0 for k in ARMS}, []
        for s in cn:
            R_ = M.score(im(s), S['grid'], dict(res, P=None))
            if s in idx:
                px.append(R_['P'].reshape(nc, -1)[:, idx[s]].T.astype(np.float32))
            for k in ARMS:
                H[k] = H[k] + pc.hist_of(R_[k], G[s])
        tau = {k: np.asarray(pc.fit(h, bg), float) for k, h in H.items()}
        tuned = (0.0,) + tuple(fit_rule(np.concatenate(px), None, np.concatenate([G[s].ravel()[idx[s]] for s in cn if s in idx]).astype(
            np.int32), 0.0, bg, nc))
        A = {k: [] for k in ('P_A', 'P_C', *ARMS)}
        for s in S['ev300']:
            gt = gt_of(S, s)
            R_ = M.score(im(s), S['grid'], dict(res, P=None))
            check(R_['P'], gt, s)
            A['P_A'].append(conf(R_['P'], gt, np.full(nc, S['tauK']), bg))
            A['P_C'].append(fused(R_['P'], gt, None, tuned, bg, nc))
            for k in ARMS:
                A[k].append(conf(R_[k], gt, tau[k], bg))
        arr = {k: np.stack(v) for k, v in A.items()}
        arr['SS'] = old['SS']
        log('    region draw %d: ' % d + '  '.join('%s %.2f' % (k, sb.land_of(v.sum(0), real)) for k, v in arr.items()))
        np.savez_compressed(f, ev=np.array(S['ev300']), meta=json.dumps(dict(real=real, bg=bg, nc=nc, info=info,
                                                                             region=Rg['region'])), **arr)
    log('REGION loveda DONE')


# ============================================================================ self-test (CPU)
def selftest(_a):
    import torch
    import coninfer_cache_conv as cc
    n = [0]

    def ok(c, m):
        n[0] += 1
        if not c:
            raise SystemExit('⛔ self-test: %s' % m)
    # windows: the published loop, reimplemented literally
    for H, W in ((448, 448), (252, 448), (300, 224), (224, 224), (448, 390)):
        ref = []
        hg, wg = max(H - 224 + 111, 0) // 112 + 1, max(W - 224 + 111, 0) // 112 + 1
        for i in range(hg):
            for j in range(wg):
                y1, x1 = i * 112, j * 112
                y2, x2 = min(y1 + 224, H), min(x1 + 224, W)
                ref.append((max(y2 - 224, 0), y2, max(x2 - 224, 0), x2))
        ok(windows(H, W) == ref, 'windows %s' % ((H, W),))
        cov = np.zeros((H, W))
        for a, b, c, d in ref:
            cov[a:b, c:d] += 1
        ok(cov.min() > 0, 'coverage')
    # the adaptive convolution equals the recorded fallback; the upsampler's linearity, on a stand-in with its algebra
    torch.manual_seed(0)
    x, f = torch.randn(2, 5, 12, 11), torch.randn(2, 8, 7, 5, 5)
    ok(torch.allclose(conv_loop(x, f), cc.adaptive_conv_offsets(x, f), atol=1e-5), 'conv is the recorded fallback')
    eye = torch.eye(12 * 11).view(1, 132, 12, 11).expand(2, -1, -1, -1)
    op = conv_loop(eye, f).flatten(2).transpose(1, 2)
    ok(torch.allclose((op @ x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(2, 5, 8, 7), conv_loop(x, f), atol=1e-4),
       'operator on the identity')
    # loss: max over a class's queries, skipped queries leave the softmax, unlabelled pixels do not count
    cos = torch.randn(2, 4, 3, 3, requires_grad=True)
    qi = torch.tensor([0, 1, 1, 2])
    lab = torch.randint(0, 3, (2, 3, 3))
    keep = torch.tensor([0, 1, 2])                                     # class 2 never labelled
    l1, k = tile_loss(cos, lab, qi, keep, 50.0)
    exp, cnt = 0.0, 0
    for b in range(2):
        for i in range(3):
            for j in range(3):
                if lab[b, i, j] > 0:
                    p = torch.softmax(cos[b, :3, i, j].detach().double() * 50.0, 0)
                    c = int(lab[b, i, j]) - 1
                    exp = exp - torch.log(max(p[q] for q in range(3) if int(qi[q]) == c))
                    cnt += 1
    ok(k == cnt and abs(float(l1) - float(exp)) < 1e-3 * max(1, abs(float(exp))), 'loss')
    l1.backward()
    ok(float(cos.grad[:, 3].abs().sum()) == 0 and float(cos.grad.permute(0, 2, 3, 1)[lab == 0].abs().sum()) == 0, 'loss support')
    try:
        tile_loss(cos.detach(), torch.full((2, 3, 3), 3), qi, keep, 50.0)
        ok(False, 'a pixel of an untrained class must stop')
    except SystemExit:
        ok(True, '')
    ok(tile_loss(cos.detach(), torch.zeros(2, 3, 3, dtype=torch.long), qi, keep, 50.0) == (None, 0), 'empty tile')

    # LoRA and layer decay on a stand-in with CLIP's parameter names
    class Blk(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.ln_1 = torch.nn.LayerNorm(8)
            s.attn = torch.nn.MultiheadAttention(8, 2)
            s.mlp = torch.nn.Sequential()
            s.mlp.add_module('c_fc', torch.nn.Linear(8, 16))
            s.mlp.add_module('c_proj', torch.nn.Linear(16, 8))

        def forward(s, x):
            return x + s.mlp(x + s.attn(s.ln_1(x), s.ln_1(x), s.ln_1(x), need_weights=False)[0])

    class Vis(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.conv1 = torch.nn.Conv2d(3, 8, 2)
            s.class_embedding = torch.nn.Parameter(torch.randn(8))
            s.transformer = torch.nn.Module()
            s.transformer.resblocks = torch.nn.ModuleList([Blk(), Blk()])
            s.ln_post = torch.nn.LayerNorm(8)
            s.proj = torch.nn.Parameter(torch.randn(8, 4))

        def forward(s, x):
            for b in s.transformer.resblocks:
                x = b(x)
            return s.ln_post(x) @ s.proj
    v = Vis().eval()
    for p in v.parameters():
        p.requires_grad_(False)
    ok(len(lora_targets(v)) == 8, 'four adapted weights per block')
    ad = make_lora(v, 0, 'cpu')
    z = torch.randn(5, 1, 8)
    ok(torch.allclose(torch.func.functional_call(v, lora_weights(v, ad), (z,)), v(z)), 'LoRA starts at the published model')
    torch.func.functional_call(v, lora_weights(v, ad), (z,)).square().sum().backward()
    ok(all(float(B.grad.abs().sum()) > 0 for _, B in ad.values()), 'LoRA gradient reaches every adapted weight')
    with torch.no_grad():
        for A, B in ad.values():
            B.add_(torch.randn_like(B) * .1)
    merged = lora_weights(v, ad)
    y1 = torch.func.functional_call(v, merged, (z,))
    v2 = copy.deepcopy(v)
    with torch.no_grad():
        for nme, p in v2.named_parameters():
            if nme in merged:
                p.copy_(merged[nme])
    ok(torch.allclose(y1, v2(z)) and not torch.allclose(y1, v(z)), 'merged weights equal the adapted model')
    gr = ft_groups(v, 1.0)
    lr_of = {id(p): (g_['lr'], g_['weight_decay']) for g_ in gr for p in g_['params']}
    P = dict(v.named_parameters())
    ok(sum(len(g_['params']) for g_ in gr) == len(P), 'every weight in one group')
    ok(abs(lr_of[id(P['proj'])][0] - 1.0) < 1e-12 and abs(lr_of[id(P['transformer.resblocks.1.mlp.c_fc.weight'])][0] - .9) < 1e-12
       and abs(lr_of[id(P['transformer.resblocks.0.mlp.c_fc.weight'])][0] - .81) < 1e-12
       and abs(lr_of[id(P['conv1.weight'])][0] - .9 ** 3) < 1e-12, 'layer decay')
    ok(lr_of[id(P['transformer.resblocks.0.ln_1.weight'])][1] == 0 and lr_of[id(P['transformer.resblocks.0.attn.in_proj_bias'])][1] == 0
       and lr_of[id(P['conv1.weight'])][1] == WD, 'weight decay')
    # dev tiles never touch an evaluation tile or a 25-tile set
    T = ['t%03d' % i for i in range(400)]
    SA = []
    for d in DRAWS:
        r = np.random.default_rng(d)
        p = [str(q) for q in r.permutation(T)]
        SA.append(dict(ds='x', draw=d, cal=p[:200], ev300=sorted(p[200:]), ev_cache='c', cal_cache='c', files_cal={}))
    tr, dv = dev_split('x', SA)
    ok(tr == sb.cal_subset(SA[0], 25) and dv and set(dv) <= set(SA[0]['cal']), 'dev tiles come from the pool')
    ok(all(not (set(dv) & (set(S['ev300']) | set(sb.cal_subset(S, 25)))) for S in SA), 'dev tiles are clean')
    ok(pick_lr({1.0: 2.0, 2.0: 3.0, 3.0: 3.0}, [1, 2, 3]) == 2.0, 'ties to the smaller rate')
    # calibration pixels: Stage C's generator, reproduced by its own loop
    gts = {s: np.random.default_rng(i).integers(0, 3, (150, 150)) for i, s in enumerate('abc')}
    r = np.random.default_rng([sc.SEED, 1, 25, 17])
    ref = {s: r.choice(np.flatnonzero(gts[s].ravel() > 0), sc.PX, replace=False) for s in 'abc'}
    got = cal_index(gts, list('abc'), 1, 25)
    ok(all(np.array_equal(got[s], ref[s]) for s in 'abc'), 'calibration pixels')
    # kept tiles: the same arrays as the plain loader, read-only, loader restored afterwards
    import tempfile
    from PIL import Image
    import student_distill as sd
    with tempfile.TemporaryDirectory() as td:
        f_ = str(Path(td) / 'x.png')
        Image.fromarray(np.random.default_rng(3).integers(0, 255, (20, 30, 3), dtype=np.uint8)).save(f_)
        plain, was = sd.load_img(f_, (20, 30)), sd.load_img
        with kept_tiles():
            k1, k2 = sd.load_img(f_, (20, 30)), sd.load_img(f_, (20, 30))
        ok(np.array_equal(plain, k1) and k1 is k2 and not k1.flags.writeable and sd.load_img is was, 'kept tiles')
    # gates against the record (amendment A3)
    P_ = dict({'G-rec': (30.8, 30.8), 'G-tuned': (26.9, 28.5), 'G-fuse': (26.9, 28.5)})
    ok(gate_fails(P_, [13], 45.1, 45.2, 0, 0) == [], 'an unlabelled class explains the miss')
    ok(gate_fails(P_, [], 45.1, 45.2, 0, 0) == ['G-tuned', 'G-fuse'], 'every class labelled: the gate stands')
    ok(gate_fails(P_, [13], 45.1, 45.6, 0, 0) == ['G-tuned', 'G-fuse'], 'another fit: the gate stands')
    ok(gate_fails(P_, [13], 45.1, 45.2, 1.0, 0) == ['G-fuse'] and gate_fails(P_, [13], 45.1, 45.2, 0, 1.0) == ['G-fuse'], 'real fusion keeps its gate')
    ok(gate_fails({'G-rec': (30.8, 31.0)}, [13], 45, 45, 0, 0) == ['G-rec'], 'the scores themselves are never excused')
    # fused mean of two networks
    a, b = np.log(np.array([[.2], [.8]])), np.log(np.array([[.6], [.4]]))
    ok(np.allclose(np.exp(sc_mean([a, b])), [[.4], [.6]]), 'network mean')
    print('  %d checks' % n[0])
    print('CLIP-ADAPT-SELFTEST PASS')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'timing', 'dev', 'devedge', 'pick', 'draw', 'region'])
    ap.add_argument('--dataset', default='loveda', choices=DATASETS)
    ap.add_argument('--out', default='~/fable_outputs/clip_base')
    ap.add_argument('--lr-file', default=str(pc.REPO / 'results/clip_base/dev_lr.json'))
    ap.add_argument('--student-weights', default=None)
    ap.add_argument('--draws', default='0,1,2')
    ap.add_argument('--stage', type=int, default=1, choices=[1, 2])
    ap.add_argument('--limit', type=int, default=0, help='smoke test: evaluation tiles; 60 steps, 20 network iterations')
    a = ap.parse_args()
    dict(selftest=selftest, timing=cmd_timing, dev=cmd_dev, devedge=cmd_devedge, pick=cmd_pick, draw=cmd_draw,
         region=cmd_region)[a.cmd](a)


if __name__ == '__main__':
    main()
