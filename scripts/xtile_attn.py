"""Cross-tile attention for SAM 3, training-free. Pre-registration: prereg/predict_xtile_attn.md.

The published pipeline encodes each benchmark tile alone. Here the tile is still encoded alone, at
its published scale, but in SAM 3's four GLOBAL-attention blocks of the image encoder (ViT blocks 7,
15, 23, 31 in the released model) the tile's tokens also attend to the tokens of its neighbouring
tiles: their keys and values are computed by the same block from the neighbours' own hidden states,
and their 2-D RoPE positions are the neighbours' true offsets on the map. No weight changes, no
training, no labels. Every other layer, the presence head and the decoder see only the tile's own
tokens (now carrying context), and only the tile is scored.

Arms (per tile, all scored on the tile's own pixels):
  a    tile alone (the published protocol); its encoder states are captured for its neighbours
  k    + real neighbours, band of --band tokens around the tile        (primary)
  k12  + real neighbours, band of 12 tokens                            (secondary: shorter RoPE range)
  kf   + FLAT neighbours (the source image's mean colour)              (control: extra keys, no content)
  ke   + neighbours of a tile from ANOTHER source image                (control: content, wrong place)
  c    the real window, as context_pad / context_spill run it          (Potsdam, Vaihingen only)

    python scripts/xtile_attn.py selftest --sam3-root /path/to/repo/containing/sam3   # CPU, torch
    cd ~/SegEarth-OV-3 && python ~/FreeTraining-OVSS/scripts/xtile_attn.py run \\
        --config configs/cfg_potsdam.py --arms a,k,k12,kf,ke,c --out ~/outputs/xtile_potsdam
    python scripts/xtile_attn.py score --run ~/outputs/xtile_potsdam --md ... --json ...
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BAND = 36           # tokens on each side = half a tile = the context the 2x window gives (fixed in the prereg)
BAND2 = 12
GDUP_MIN = 0.995    # gate G-dup: share of pixels whose decision is unchanged when the tile's own keys are duplicated
GREF_MIOU = 0.05    # gate G-ref: arm a vs the recorded run, real-class mIoU


# ============================================================================ the mechanism (torch)
def axial_freqs(head_dim, theta, px, py, scale, device):
    """compute_axial_cis of sam3/sam/rope.py, at arbitrary (possibly fractional or negative) token
    positions px, py (1-D tensors), each multiplied by `scale` as the released code does."""
    import torch
    fr = 1.0 / (theta ** (torch.arange(0, head_dim, 4, device=device)[: head_dim // 4].float() / head_dim))
    ax = torch.outer(px.to(fr.device).float() * scale, fr)        # positions follow the frequencies' device
    ay = torch.outer(py.to(fr.device).float() * scale, fr)
    return torch.cat([torch.polar(torch.ones_like(ax), ax), torch.polar(torch.ones_like(ay), ay)], dim=-1)


def rope_scale(attn):
    if getattr(attn, 'rope_interp', False):
        return attn.rope_pt_size[0] / attn.input_size[0]
    return 1.0


def rotate(x, freqs):
    """x (B, nh, L, hd) rotated by freqs (L, hd/2), as apply_rotary_enc rotates a key."""
    import torch
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs[None, None]).flatten(3).type_as(x)


def find_vit(model):
    """The SAM 3 image-encoder ViT inside whatever wraps it (found by structure, not by path)."""
    hits = [m for m in model.modules() if type(m).__name__ == 'ViT' and hasattr(m, 'full_attn_ids')
            and hasattr(m, 'blocks')]
    if len(hits) != 1:
        raise SystemExit(f'⛔ expected exactly one SAM 3 ViT in the model, found {len(hits)}')
    return hits[0]


class CrossTile:
    """Installs, on the ViT's global-attention blocks, (1) a pre-hook that captures each block's input
    while `capturing` is set, and (2) an attention forward that, when `ctx` is set, appends neighbour
    keys/values. With ctx None the ORIGINAL forward runs, so arm a is the published pipeline exactly."""

    def __init__(self, vit):
        import torch
        self.vit, self.gids = vit, list(vit.full_attn_ids)
        self.capturing, self.ctx, self.bias = None, None, 0.0
        self.orig = {}
        for g in self.gids:
            blk = vit.blocks[g]
            at = blk.attn
            for need in ('qkv', 'proj', 'num_heads', '_apply_rope', 'input_size'):
                if not hasattr(at, need):
                    raise SystemExit(f'⛔ block {g} attention has no `{need}`: this sam3 differs from the one '
                                     f'the script was written for; refusing')
            if getattr(at, 'use_rel_pos', False) or getattr(at, 'cls_token', False):
                raise SystemExit(f'⛔ block {g}: rel-pos or cls token in a global block; refusing')
            if getattr(blk, 'window_size', 0):
                raise SystemExit(f'⛔ block {g} is listed as global but has window_size {blk.window_size}')
            if getattr(at, 'use_rope', False) and getattr(at, 'freqs_cis', None) is None and \
                    not hasattr(at, 'freqs_cis_real'):
                raise SystemExit(f'⛔ block {g}: RoPE without stored freqs; refusing')
            blk.register_forward_pre_hook(self._hook(g))
            self.orig[g] = at.forward
            at.forward = self._attn(g, at, blk)
        self.torch = torch

    def _hook(self, g):
        def hook(mod, args):
            if self.capturing is not None:
                self.capturing[g] = args[0].detach()          # (1, H, W, C) block input, pre-norm
        return hook

    def check_rope(self):
        """Gate G-rope: our frequencies at the tile's own grid equal the block's stored ones."""
        torch = self.torch
        worst = 0.0
        for g in self.gids:
            at = self.vit.blocks[g].attn
            if not getattr(at, 'use_rope', False):
                continue
            H, W = at.input_size
            yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
            f = axial_freqs(at.head_dim if hasattr(at, 'head_dim') else at.qkv.out_features // 3 // at.num_heads,
                            getattr(at, 'rope_theta', 10000.0), xx.flatten(), yy.flatten(), rope_scale(at),
                            device=at.freqs_cis.device if getattr(at, 'freqs_cis', None) is not None else 'cpu')
            ref = at.freqs_cis if getattr(at, 'freqs_cis', None) is not None else \
                torch.complex(at.freqs_cis_real, at.freqs_cis_imag)
            worst = max(worst, float((f.to(ref.device) - ref).abs().max()))
        return worst

    def _attn(self, g, at, blk):
        F = __import__('torch.nn.functional', fromlist=['scaled_dot_product_attention'])
        torch = __import__('torch')

        def forward(x):
            if self.ctx is None or g not in self.ctx or self.ctx[g][0].shape[0] == 0:
                return self.orig[g](x)
            xn, px, py = self.ctx[g]                           # (N, C) raw neighbour block inputs, positions
            B, H, W, C = x.shape
            L, nh = H * W, at.num_heads
            qkv = at.qkv(x).reshape(B, L, 3, nh, -1)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)      # (B, nh, L, hd)
            q, k = at._apply_rope(q, k)
            nb = at.qkv(blk.norm1(xn.to(x.dtype))[None]).reshape(1, xn.shape[0], 3, nh, -1)
            _, kn, vn = nb.permute(2, 0, 3, 1, 4).unbind(0)     # (1, nh, N, hd)
            if getattr(at, 'use_rope', False):
                fr = axial_freqs(kn.shape[-1], getattr(at, 'rope_theta', 10000.0), px, py, rope_scale(at),
                                 device=kn.device)
                kn = rotate(kn, fr)
            kk, vv = torch.cat([k, kn.to(k.dtype)], 2), torch.cat([v, vn.to(v.dtype)], 2)
            mask = None
            if self.bias:
                mask = torch.zeros(L, kk.shape[2], dtype=q.dtype, device=q.device)
                mask[:, L:] = self.bias
            o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask)
            o = o.view(B, nh, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
            return at.proj(o)
        return forward


def neighbour_tokens(states, offsets, band, H, W, claimed_order=True):
    """Assemble one block's neighbour keys input. states: list of (S (1,H,W,C) tensor, dx_tok, dy_tok),
    dx/dy the neighbour's origin in the tile's token frame. Keeps tokens whose centre lies within
    `band` tokens of the tile and outside it, and outside any neighbour placed before (no duplicates).
    Returns (N, C), px, py."""
    import torch
    xs, pxs, pys = [], [], []
    taken = []                                          # boxes (x0, y0, x1, y1) already used
    for S, dx, dy in states:
        yy, xx = torch.meshgrid(torch.arange(H, device=S.device), torch.arange(W, device=S.device), indexing='ij')
        cx, cy = xx.flatten().float() + dx, yy.flatten().float() + dy
        keep = (cx >= -band) & (cx < W + band) & (cy >= -band) & (cy < H + band)
        keep &= ~((cx >= 0) & (cx < W) & (cy >= 0) & (cy < H))
        for (x0, y0, x1, y1) in taken:
            keep &= ~((cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1))
        taken.append((dx, dy, dx + W, dy + H))
        if keep.any():
            xs.append(S[0].reshape(-1, S.shape[-1])[keep])
            pxs.append(cx[keep])
            pys.append(cy[keep])
    if not xs:
        z = torch.zeros(0)
        return torch.zeros(0, states[0][0].shape[-1] if states else 1), z, z
    return torch.cat(xs), torch.cat(pxs), torch.cat(pys)


# ============================================================================ self-test (CPU)
def selftest(a):
    import torch
    sys.path.insert(0, str(Path(a.sam3_root).expanduser()))
    from sam3.model.vitdet import ViT
    torch.manual_seed(0)
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    # a small ViT with the released structure: windowed blocks, global blocks, interpolated 2-D RoPE,
    # tiled absolute position embedding
    vit = ViT(img_size=96, pretrain_img_size=48, patch_size=8, embed_dim=64, depth=4, num_heads=4,
              mlp_ratio=2.0, global_att_blocks=(1, 3), rel_pos_blocks=(), use_rope=True, use_interp_rope=True,
              window_size=4, use_abs_pos=True, tile_abs_pos=True, pretrain_use_cls_token=True,
              retain_cls_token=False, ln_pre=True, use_act_checkpoint=False, bias_patch_embed=False).eval()
    img = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        ref = vit(img)[-1].clone()
    xt = CrossTile(vit)
    check(xt.check_rope() < 1e-5, f'G-rope: our frequencies equal the stored ones (max {xt.check_rope():.1e})')
    with torch.no_grad():
        out0 = vit(img)[-1]
    check(torch.equal(out0, ref), 'G0: with no context the patched model is bit-identical')
    # capture
    xt.capturing = {}
    with torch.no_grad():
        vit(img)
    cap, xt.capturing = xt.capturing, None
    check(set(cap) == set(xt.gids) and all(v.shape == (1, 12, 12, 64) for v in cap.values()),
          'capture stores every global block input')
    # exactness 1: neighbours that are exact copies of the tile at the tile's own positions duplicate
    # every key/value once; softmax over duplicated keys gives the SAME output
    H = W = 12
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    xt.ctx = {g: (cap[g][0].reshape(-1, 64), xx.flatten().float(), yy.flatten().float()) for g in xt.gids}
    # ctx changes block 1's output, so the block-3 input differs from cap[3]; test block by block
    with torch.no_grad():
        blk = vit.blocks[1]
        xin = cap[1]
        o_ref = xt.orig[1](blk.norm1(xin))
        o_dup = blk.attn.forward(blk.norm1(xin))
    check(torch.allclose(o_ref, o_dup, atol=1e-5),
          f'E1: duplicated keys at identical positions leave the attention output unchanged '
          f'(max {float((o_ref - o_dup).abs().max()):.1e})')
    # exactness 2: RoPE is relative, so shifting the neighbour positions AND (implicitly) nothing else
    # changes the output; shifting both own and neighbour positions together cannot be tested without
    # touching the stored freqs, so instead test that a neighbour block at a 1000-token distance with
    # masked-out content (huge negative bias) is a no-op
    xt.ctx = {1: (torch.randn(50, 64), torch.full((50,), 30.0), torch.arange(50).float())}
    xt.bias = -1e4
    with torch.no_grad():
        o_mask = blk.attn.forward(blk.norm1(xin))
    xt.bias = 0.0
    check(torch.allclose(o_ref, o_mask, atol=1e-5), 'E2: neighbour keys with a -1e4 bias are a no-op')
    with torch.no_grad():
        o_real = blk.attn.forward(blk.norm1(xin))
    check(not torch.allclose(o_ref, o_real, atol=1e-4), 'E3: real neighbour keys do change the output')
    # E4: equivalence with a direct computation of attention over the concatenated, rotated keys
    with torch.no_grad():
        at = blk.attn
        x = blk.norm1(xin)
        B, L, nh = 1, H * W, at.num_heads
        qkv = at.qkv(x).reshape(B, L, 3, nh, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        hd = q.shape[-1]
        fo = axial_freqs(hd, 10000.0, xx.flatten(), yy.flatten(), rope_scale(at), 'cpu')
        xn, px, py = xt.ctx[1]
        kn_, vn_ = at.qkv(blk.norm1(xn)[None]).reshape(1, 50, 3, nh, -1).permute(2, 0, 3, 1, 4)[1:]
        fn = axial_freqs(hd, 10000.0, px, py, rope_scale(at), 'cpu')
        qr, kr, knr = rotate(q, fo), rotate(k, fo), rotate(kn_, fn)
        att = torch.softmax(qr @ torch.cat([kr, knr], 2).transpose(-1, -2) / math.sqrt(hd), -1)
        o_dir = at.proj((att @ torch.cat([v, vn_], 2)).view(B, nh, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1))
    check(torch.allclose(o_dir, o_real, atol=1e-4),
          f'E4: the patched block equals attention computed by hand over own + neighbour keys '
          f'(max {float((o_dir - o_real).abs().max()):.1e})')
    # E5 (the GPU gate G-dup, end to end): every global block gets the tile's own captured states at
    # its own positions; the whole encoder's output must be unchanged
    xt.ctx = {g: (cap[g][0].reshape(-1, 64), xx.flatten().float(), yy.flatten().float()) for g in xt.gids}
    with torch.no_grad():
        o5 = vit(img)[-1]
    check(torch.allclose(o5, ref, atol=1e-4), f'E5: whole encoder with duplicated own keys equals the original '
          f'(max {float((o5 - ref).abs().max()):.1e})')
    xt.ctx = None
    # neighbour_tokens: band and no duplicates
    S = torch.randn(1, H, W, 8)
    st = [(S, W, 0), (S, W, H), (S, 0, H)]               # right, down-right, down
    xn, px, py = neighbour_tokens(st, None, 3, H, W)
    inside = bool(((px >= 0) & (px < W) & (py >= 0) & (py < H)).any())
    dup = len(set(zip(px.tolist(), py.tolist()))) != len(px)
    want = 3 * H + 3 * 3 + 3 * W                       # right strip, corner, bottom strip
    check(not inside and not dup and xn.shape[0] == want and float(px.max()) < W + 3 and float(py.max()) < H + 3,
          f'band selection: {xn.shape[0]} tokens (expected {want}), none inside the tile, no duplicates')
    # an overlapping neighbour (shifted edge tile, as on Potsdam): only its part outside the tile is kept
    xn, px, py = neighbour_tokens([(S, 7.5, 0)], None, 3, H, W)
    check(xn.shape[0] == 3 * H and float(px.min()) >= W, f'overlapping neighbour: {xn.shape[0]} tokens kept '
          f'(expected {3 * H}), all outside the tile')
    print('XTILE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


# ============================================================================ run (GPU, segov3)
def neighbours_of(s, boxes, th, tw):
    """{(di, dj): stem} for the eight directions, nearest tile per direction in the same area."""
    a, b = boxes[s]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    best = {}
    for t, (a2, b2) in boxes.items():
        if t == s or a2 != a:
            continue
        ox, oy = (b2[0] + b2[2]) / 2 - cx, (b2[1] + b2[3]) / 2 - cy
        if abs(ox) >= 1.5 * tw or abs(oy) >= 1.5 * th:
            continue
        d = (int(np.sign(round(ox / tw))), int(np.sign(round(oy / th))))
        if d == (0, 0):
            continue
        dist = ox * ox + oy * oy
        if d not in best or dist < best[d][1]:
            best[d] = (t, dist, b2[0] - b[0], b2[1] - b[1])
    return {d: (v[0], v[2], v[3]) for d, v in best.items()}


def cmd_run(a):
    sys.path.insert(0, os.getcwd())
    try:
        import segearthov3_segmentor  # noqa: F401
        import custom_datasets        # noqa: F401
        import custom_transforms      # noqa: F401
    except ImportError as e:
        raise SystemExit(f'⛔ run from inside ~/SegEarth-OV-3 ({e})')
    import torch
    from PIL import Image
    from mmseg.apis import init_model, inference_model
    import context_pad as cp
    import context_spill as cs

    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    names = cp.class_names(a.config)
    nc = len(names)
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}').convert('RGB'))  # noqa: E731
    load_raw = lambda s: np.array(Image.open(ann_dir / f'{s}{aext}'))                # noqa: E731
    th, tw = load_img(stems[0]).shape[:2]
    if a.layout:
        boxes, unplaced, sha = cs.load_layout(a.layout, stems, th, tw)
        tiles = cs.interior_layout(boxes, a.eligible_window, th, tw)
        print(f'  layout {a.layout}: {len(boxes)} placed, {len(tiles)} with a full window of {a.eligible_window}')
    else:
        order = cp.choose_order(stems, load_img, print)
        boxes = cp.boxes_for(stems, order)
        tiles = sorted(stems)
    all_tiles = list(tiles)                              # donors for arm ke come from the full set
    if a.limit:
        tiles = tiles[:a.limit]
    areas = {}
    for s, (ar, b) in boxes.items():
        areas.setdefault(ar, []).append((s, b))
    model = init_model(a.config, device='cuda')
    if not hasattr(model, 'last_fused') or not hasattr(model, 'last_presence'):
        raise SystemExit('⛔ not the instrumented segmentor: cp ~/FreeTraining-OVSS/reference/segearthov3_segmentor.py .')
    bg = int(model.bg_idx)
    tau = model.prob_thd_vec.cpu().numpy() if model.prob_thd_vec is not None else np.float32(model.prob_thd)
    qidx = model.query_idx.cpu().numpy()
    real = [c for c in range(nc) if c != bg]
    vit = find_vit(model.processor.model)               # the SAM 3 model is held by the processor, not registered
    xt = CrossTile(vit)
    gr = xt.check_rope()
    print(f'  SAM 3 ViT: {len(vit.blocks)} blocks, global {xt.gids}; G-rope max |Δ| {gr:.1e}')
    if gr > 1e-4:
        raise SystemExit('⛔ G-rope failed: our RoPE frequencies do not reproduce the stored ones')
    tmpd = Path(tempfile.mkdtemp(prefix='xtile_'))
    tmp = tmpd / f'tile{ext if ext != ".jpg" else ".png"}'
    H = W = int(vit.blocks[xt.gids[0]].attn.input_size[0])
    tok = W / tw                                         # tokens per pixel (72 / tile side)

    cache = OrderedDict()                                # stem -> {g: (1,H,W,C) state}, on GPU, LRU

    enc_t = []

    def encode_states(img):
        xt.capturing = {}
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            model.processor.set_image(Image.fromarray(img))
        torch.cuda.synchronize()
        enc_t.append(time.perf_counter() - t1)
        st, xt.capturing = xt.capturing, None
        if set(st) != set(xt.gids):
            raise SystemExit('⛔ capture missed a global block')
        return st

    def states_of(s):
        if s in cache:
            cache.move_to_end(s)
            return cache[s]
        st = {g: v.to(torch.bfloat16) for g, v in encode_states(load_img(s)).items()}   # half the GPU memory
        cache[s] = st
        while len(cache) > a.keep:
            cache.popitem(last=False)
        return st

    flat_states, canvas = {}, {}

    def canvas_of(area):                                 # one source image at a time (tiles run area by area)
        if area not in canvas:
            canvas.clear()
            pc = cp.paste(sorted(areas[area]), load_img)
            if pc is None:
                raise SystemExit(f'⛔ {area}: tiles do not paste into one canvas')
            canvas[area] = pc[0]
        return canvas[area]

    def flat_of(area):
        if area not in flat_states:
            if a.layout:
                mean = cs.LayoutCanvas(sorted(areas[area]), load_img, th, tw).pixel_mean()
            else:                                        # as context_pad's arm f: the source image's mean colour
                cv = canvas_of(area)
                mean = cv.reshape(-1, cv.shape[-1]).mean(0)
            flat_states[area] = {g: v.to(torch.bfloat16) for g, v in
                                 encode_states(np.full((th, tw, 3), np.round(mean), np.uint8)).items()}
        return flat_states[area]

    def infer(img, ctx, arm=None):
        Image.fromarray(img).save(tmp)
        xt.ctx = ctx
        try:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            r = inference_model(model, str(tmp))
            torch.cuda.synchronize()
            if arm:
                timing.setdefault(arm, []).append(time.perf_counter() - t1)
        finally:
            xt.ctx = None
        pred = r.pred_sem_seg.data[0].cpu().numpy()
        fused = model.last_fused.float().cpu().numpy()
        pres = np.asarray(model.last_presence, np.float32)[0]
        return pred, fused, pres

    def ctx_from(nbrs, band):
        """nbrs: list of (states dict, dx_px, dy_px)."""
        out = {}
        for g in xt.gids:
            xn, px, py = neighbour_tokens([(st[g], dx * tok, dy * tok) for st, dx, dy in nbrs], None, band, H, W)
            out[g] = (xn, px.to(xn.device), py.to(xn.device))
        return out

    # donor for ke: a tile at a DIFFERENT area with the same set of neighbour directions (seeded)
    rng = np.random.default_rng(a.seed)
    nb_all = {s: neighbours_of(s, boxes, th, tw) for s in all_tiles}
    pool = [s for s in all_tiles if len(nb_all[s]) == 8]
    donor, donors = {}, {}
    out = Path(a.out).expanduser()
    (out / 'tiles').mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(',')
    if 'c' in arms and a.layout:
        raise SystemExit('⛔ arm c on a layout dataset is the recorded LoveDA run; pass --ref-run instead')
    (out / 'meta.json').write_text(json.dumps(dict(config=a.config, arms=arms, band=a.band, band2=BAND2,
                                                   window=a.window, layout=a.layout, n_tiles=len(tiles),
                                                   classes=names, bg=bg, real=real, tau=np.asarray(tau).tolist(),
                                                   rope_gate=gr, gids=xt.gids, seed=a.seed), indent=1))
    gdup, nbcount, timing = [], {}, {}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    order_t = sorted(tiles, key=lambda s: (boxes[s][0], boxes[s][1][1], boxes[s][1][0]))
    gd = out / 'gate_dup.json'
    if not gd.exists():                                  # gate G-dup, before any tile is recorded
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        pos = (xx.flatten().float().cuda(), yy.flatten().float().cuda())
        for s in order_t[:a.gate_tiles]:
            tile = load_img(s)
            xt.capturing = {}
            pa = infer(tile, None)[0]
            st_a, xt.capturing = xt.capturing, None
            pd_ = infer(tile, {g: (st_a[g][0].reshape(-1, st_a[g].shape[-1]), *pos) for g in xt.gids})[0]
            gdup.append((int((pd_ == pa).sum()), int(pd_.size)))
            print(f'  G-dup {s}: {gdup[-1][0] / gdup[-1][1]:.6f} of pixels agree with arm a', flush=True)
        agree = sum(x for x, _ in gdup) / sum(y for _, y in gdup)
        gd.write_text(json.dumps(dict(tiles=len(gdup), agree=agree, per_tile=gdup, min=GDUP_MIN)))
        if agree < GDUP_MIN:
            raise SystemExit(f'⛔ G-dup failed: {agree:.6f} < {GDUP_MIN}. Duplicating the tile\'s own keys should '
                             f'not change the prediction; the patch is not doing what it claims.')
        print(f'  G-dup ✅ {agree:.6f}', flush=True)
    for n, s in enumerate(order_t):
        dst = out / 'tiles' / f'{s}.npz'
        if dst.exists():
            continue
        area, b = boxes[s]
        tile, gt = load_img(s), cp.gt_from_raw(load_raw(s), rzl, nc)
        frames = {}
        # arm a: the published protocol, its states captured on the way
        xt.capturing = {}
        frames['a'] = infer(tile, None, 'a')
        st_a, xt.capturing = xt.capturing, None
        if set(st_a) != set(xt.gids):
            raise SystemExit('⛔ arm a: capture missed a global block')
        cache[s] = {g: v.to(torch.bfloat16) for g, v in st_a.items()}
        nb = nb_all[s]
        real_nb = [(states_of(t), dx, dy) for (t, dx, dy) in nb.values()]
        if 'k' in arms:
            frames['k'] = infer(tile, ctx_from(real_nb, a.band), 'k')
        if 'k12' in arms:
            frames['k12'] = infer(tile, ctx_from(real_nb, BAND2), 'k12')
        if 'kf' in arms:
            fs = flat_of(area)
            frames['kf'] = infer(tile, ctx_from([(fs, dx, dy) for (_, dx, dy) in nb.values()], a.band), 'kf')
        if 'ke' in arms:
            # as context_pad's arm e: ONE donor per source image, a tile of another source image with all
            # eight neighbours (seeded); its neighbours' states are encoded once and reused for the area
            if donor.get('area') != area:
                cands = [t for t in pool if boxes[t][0] != area]
                if not cands:
                    raise SystemExit(f'⛔ {area}: no donor tile with eight neighbours in another source image')
                d = cands[int(rng.integers(len(cands)))]
                donor.clear()
                donor.update(area=area, stem=d, st={dd: {g: v.to(torch.bfloat16) for g, v in
                                                          encode_states(load_img(t)).items()}
                                                     for dd, (t, _, _) in nb_all[d].items()})
                donors[area] = d
            ke = [(donor['st'][dd], dx, dy) for dd, (_, dx, dy) in nb.items()]
            frames['ke'] = infer(tile, ctx_from(ke, a.band), 'ke')
        if 'c' in arms:
            cv = canvas_of(area)
            win = cp.window(b, cv.shape[:2], a.window)
            wx0, wy0, ww, wh, ox, oy = win
            p, f, pr = infer(cp.arm_image('c', tile, cv, win), None, 'c')
            frames['c'] = (p[oy:oy + th, ox:ox + tw], f[:, oy:oy + th, ox:ox + tw], pr)
        for k_, (p, f, pr) in frames.items():
            if p.shape != gt.shape:
                raise SystemExit(f'⛔ {s} arm {k_}: prediction {p.shape} vs label {gt.shape}')
        rec = cs.tile_record(gt, frames, qidx, nc, tau, bg, real, 128 if th >= 512 else th // 4)
        cs.save_record(dst, rec, {k_: np.full(nc, np.nan) for k_ in frames}, area)
        nbcount[s] = len(nb)
        if (n + 1) % 10 == 0 or n + 1 == len(order_t):
            print(f'  [{n + 1}/{len(order_t)}] {(time.time() - t0) / 60:.1f} min, gate {rec["gate_diff"] / max(rec["gate_px"], 1):.1e}, '
                  f'cache {len(cache)}', flush=True)
    tmp.unlink(missing_ok=True)
    tmpd.rmdir()
    (out / 'neighbours.json').write_text(json.dumps(dict(n=nbcount, donors=donors)))
    # inference time per arm (CUDA-synchronised, image I/O included as for every arm; neighbour encodes are
    # extra and counted once per tile in 'encode'), and the run's peak allocated GPU memory
    (out / 'timing.json').write_text(json.dumps(dict(
        s_per_tile={k_: float(np.median(v)) for k_, v in timing.items()}, n={k_: len(v) for k_, v in timing.items()},
        encode_s=float(np.median(enc_t)) if enc_t else None, encodes=len(enc_t),
        peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, gpu=torch.cuda.get_device_name(0)), indent=1))
    (out / '_done').write_text('ok\n')
    print('done')


# ============================================================================ score
def miou(C, keep):
    I = np.diag(C).astype(float)
    U = C.sum(0) + C.sum(1) - np.diag(C)
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = 100 * I / U
    return float(np.nanmean(iou[keep]))


def cmd_score(a):
    import context_spill as cs
    out = Path(a.run).expanduser()
    meta = json.loads((out / 'meta.json').read_text())
    recs = cs.load_records(out / 'tiles')
    if a.block and meta.get('layout'):                   # LoveDA: 4x4-tile blocks of the layout grid
        lay = json.loads(Path(meta['layout']).expanduser().read_text())
        g = {Path(k).stem: v for k, v in lay.items()}
        for r in recs:
            v = g[r['stem']]
            r['area'] = f"{v['component']}_{int(v['gx']) // a.block}_{int(v['gy']) // a.block}"
    ref = {}
    if a.dataset == 'loveda' and not a.ref_run:
        raise SystemExit('⛔ LoveDA needs --ref-run (the recorded 2048-window run supplies arms c and f)')
    if a.ref_run:                                       # the recorded window run on the same tiles (LoveDA)
        for r in cs.load_records(Path(a.ref_run).expanduser() / 'tiles'):
            ref[r['stem']] = r
        miss = [r['stem'] for r in recs if r['stem'] not in ref]
        if miss:
            raise SystemExit(f'⛔ {len(miss)} tiles not in the reference run')
        bad = [r['stem'] for r in recs if not np.array_equal(r['conf']['a'], ref[r['stem']]['conf']['a'])]
        print(f'  arm a equals the recorded run exactly on {len(recs) - len(bad)} of {len(recs)} tiles')
        ref_a = miou(sum(ref[r['stem']]['conf']['a'] for r in recs), meta['real'])
        for r in recs:
            r['conf']['c'] = ref[r['stem']]['conf']['c']
            r['conf']['f'] = ref[r['stem']]['conf']['f']
    nc = len(meta['classes'])
    real = meta['real']
    allc = list(range(nc))
    arms = [x for x in ['a', 'k', 'k12', 'kf', 'ke', 'c', 'f'] if all(x in r['conf'] for r in recs)]
    res = dict(n_tiles=len(recs), n_groups=len({r['area'] for r in recs}), arms=arms, mIoU={}, diff={},
               dataset=a.dataset, gates={})
    iou = {}
    for x in arms:
        C = cs.pooled(recs, x)
        res['mIoU'][x] = dict(real=miou(C, real), full=miou(C, allc))
        I = np.diag(C).astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            iou[x] = (100 * I / (C.sum(0) + C.sum(1) - I)).tolist()
    res['iou'] = iou
    # gates (prereg/predict_xtile_attn.md)
    G = res['gates']
    G['rope'] = dict(value=meta['rope_gate'], ok=meta['rope_gate'] <= 1e-4)
    gd = out / 'gate_dup.json'
    G['dup'] = dict(value=json.loads(gd.read_text())['agree'] if gd.exists() else None)
    G['dup']['ok'] = G['dup']['value'] is not None and G['dup']['value'] >= GDUP_MIN
    G['complete'] = dict(value=len(recs), ok=len(recs) == meta['n_tiles'])
    if a.ref_run:
        G['ref_a'] = dict(value=[res['mIoU']['a']['real'], ref_a], ok=abs(res['mIoU']['a']['real'] - ref_a) <= GREF_MIOU)
    for kv in (a.ref_miou.split(',') if a.ref_miou else []):  # recorded full-split full mIoU, e.g. a=57.87,c=62.07
        arm, v = kv.split('=')
        G[f'ref_{arm}'] = dict(value=[res['mIoU'][arm]['full'], float(v)],
                               ok=abs(res['mIoU'][arm]['full'] - float(v)) <= GREF_MIOU)
    pairs = [('k', 'a'), ('k', 'kf'), ('k', 'ke'), ('k12', 'a'), ('kf', 'a'), ('ke', 'a'), ('c', 'a'), ('k', 'c'),
             ('c', 'f')]
    for x, y in pairs:
        if x in arms and y in arms:
            for met, keep in (('real', real), ('full', allc)):
                st = lambda rs, x=x, y=y, keep=keep: miou(cs.pooled(rs, x), keep) - miou(cs.pooled(rs, y), keep)  # noqa: E731
                e, se, lo, hi = cs.jackknife(recs, st)
                res['diff'][f'{x}-{y}_{met}'] = dict(est=e, se=se, lo=lo, hi=hi)
    gate = sum(int(r['gate'][1]) for r in recs) / max(sum(int(r['gate'][0]) for r in recs), 1)
    res['decision_gate'] = gate
    G['decision'] = dict(value=gate, ok=gate <= cs.GATE_DISAGREE)
    pres = {x: np.mean([r['pres'][x][real] for r in recs if x in r['pres']], 0).tolist()
            for x in arms if x in recs[0]['pres']}
    res['mean_presence'] = pres
    lines = [f'# Cross-tile attention: {meta["config"]}', '',
             f'{len(recs)} tiles, {res["n_groups"]} jackknife groups, band {meta["band"]} tokens, '
             f'RoPE gate {meta["rope_gate"]:.1e}, decision gate {gate:.1e}', '',
             '| arm | real-class mIoU | full mIoU |', '|---|---|---|']
    lines += [f'| {x} | {v["real"]:.2f} | {v["full"]:.2f} |' for x, v in res['mIoU'].items()]
    lines += ['', '| contrast | real-class [95%] | full [95%] |', '|---|---|---|']
    for x, y in pairs:
        kr, kf_ = f'{x}-{y}_real', f'{x}-{y}_full'
        if kr in res['diff']:
            r1, r2 = res['diff'][kr], res['diff'][kf_]
            lines.append(f'| {x} − {y} | {r1["est"]:+.2f} [{r1["lo"]:+.2f}, {r1["hi"]:+.2f}] | '
                         f'{r2["est"]:+.2f} [{r2["lo"]:+.2f}, {r2["hi"]:+.2f}] |')
    lines += ['', '| gate | value | |', '|---|---|---|']
    lines += [f'| {k} | {v["value"]} | {"✅" if v["ok"] else "⛔"} |' for k, v in G.items()]
    lines += ['', '| class | ' + ' | '.join(arms) + ' |', '|---|' + '---|' * len(arms)]
    for c in range(nc):
        lines.append(f'| {meta["classes"][c]}{" *(catch-all)*" if c == meta["bg"] else ""} | ' +
                     ' | '.join(f'{iou[x][c]:.2f}' for x in arms) + ' |')
    txt = '\n'.join(lines) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(txt)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(res, indent=1))


# ============================================================================ scorecard
def ci_pos(r, key):
    d = r['diff'].get(key)
    return d is not None and d['lo'] > 0


def fmt(r, key):
    d = r['diff'].get(key)
    return 'n/a' if d is None else f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"


def cmd_scorecard(a):
    """The verdict table, generated from the prediction list of prereg/predict_xtile_attn.md."""
    R = {}
    for f in a.json:
        r = json.loads(Path(f).expanduser().read_text())
        R[r['dataset']] = r
    need = ['loveda', 'potsdam', 'vaihingen']
    lines = ['# Cross-tile attention for SAM 3: scorecard (prereg/predict_xtile_attn.md)', '',
             '| dataset | tiles | groups | gates | a | k | k12 | kf | ke | c | (f) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    gates_ok = {}
    for d in need:
        if d not in R:
            lines.append(f'| {d} | ⏳ not run | | | | | | | | | |')
            continue
        r = R[d]
        gates_ok[d] = all(v['ok'] for v in r['gates'].values())
        m = r['mIoU']
        lines.append(f"| {d} | {r['n_tiles']} | {r['n_groups']} | {'✅' if gates_ok[d] else '⛔ ' + ', '.join(k for k, v in r['gates'].items() if not v['ok'])} | "
                     + ' | '.join(f"{m[x]['real']:.2f} / {m[x]['full']:.2f}" if x in m else '' for x in ['a', 'k', 'k12', 'kf', 'ke', 'c', 'f']) + ' |')
    lines += ['', '*(real-class mIoU / full mIoU)*', '']
    have = [d for d in need if d in R and gates_ok.get(d)]
    if len(have) < 3:
        lines.append(f'⏳ Not scored: needs all three datasets with every gate passing ({", ".join(have) or "none"} so far).')
    else:
        L, P, V = R['loveda'], R['potsdam'], R['vaihingen']
        k_kf = [d for d in need if ci_pos(R[d], 'k-kf_real')]
        k_ke = [d for d in need if ci_pos(R[d], 'k-ke_real')]
        lf = L['diff'].get('k-a_full', {}).get('est', float('nan'))
        lcf = L['diff'].get('c-a_full', {}).get('est', float('nan'))
        V_ = [('K1', 'LoveDA k − a > 0, CI > 0 (real-class)', fmt(L, 'k-a_real'), ci_pos(L, 'k-a_real')),
              ('K2', 'k − kf > 0, CI > 0, on ≥ 2 of 3', f'{len(k_kf)} of 3: ' + '; '.join(f'{d} {fmt(R[d], "k-kf_real")}' for d in need), len(k_kf) >= 2),
              ('K3', 'k − ke > 0, CI > 0, on ≥ 2 of 3', f'{len(k_ke)} of 3: ' + '; '.join(f'{d} {fmt(R[d], "k-ke_real")}' for d in need), len(k_ke) >= 2),
              ('K4', 'Potsdam AND Vaihingen k − a > 0, CI > 0', f'Potsdam {fmt(P, "k-a_real")}; Vaihingen {fmt(V, "k-a_real")}',
               ci_pos(P, 'k-a_real') and ci_pos(V, 'k-a_real')),
              ('K5', 'LoveDA k − c > 0, CI > 0 (beats the 2048 window at native scale)', fmt(L, 'k-c_real'), ci_pos(L, 'k-c_real')),
              ('K6', 'LoveDA full mIoU: k − a > c − a', f'{lf:+.2f} vs {lcf:+.2f}', lf > lcf)]
        lines += ['| | prediction | measured | |', '|---|---|---|---|']
        lines += [f'| {k} | {p} | {m} | {"✅" if ok else "⛔"} |' for k, p, m, ok in V_]
        ok = {k: o for k, _, _, o in V_}
        if not ok['K2']:
            br = ('K2 ⛔: neighbour CONTENT does not help beyond extra keys. Training-free cross-tile attention is '
                  'CLOSED; no other band, block set or bias is tried.')
        elif ok['K1']:
            br = ('K1 ✅ K2 ✅: at native scale, attention to the neighbours\' tokens gives LoveDA the context gain the '
                  'window lost to resolution. Next: the spillover hazard under its own pre-registration.')
        else:
            br = ('K2 ✅ K1 ⛔: neighbour content helps but not enough to beat the tile alone on LoveDA. Reported as a '
                  'mechanism result; no tuning.')
        lines += ['', f'**Branch:** {br}']
    txt = '\n'.join(lines) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('selftest')
    p.add_argument('--sam3-root', required=True, help='directory containing the sam3 package')
    p = sub.add_parser('run')
    p.add_argument('--config', required=True)
    p.add_argument('--arms', default='a,k,k12,kf,ke')
    p.add_argument('--band', type=int, default=BAND)
    p.add_argument('--window', type=int, default=1024, help='arm c window (Potsdam/Vaihingen)')
    p.add_argument('--layout', default=None, help='LoveDA layout (results/context_check/loveda_map.json)')
    p.add_argument('--eligible-window', type=int, default=2048)
    p.add_argument('--keep', type=int, default=48, help='tiles of encoder states kept on the GPU')
    p.add_argument('--limit', type=int, default=0, help='smoke test: the first N tiles')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gate-tiles', type=int, default=5, help='tiles on which gate G-dup is run')
    p.add_argument('--out', required=True)
    p = sub.add_parser('score')
    p.add_argument('--run', required=True)
    p.add_argument('--ref-run', default=None, help='recorded window run on the same tiles (LoveDA)')
    p.add_argument('--block', type=int, default=0, help='layout runs: jackknife over block x block tiles')
    p.add_argument('--ref-miou', default='', help='recorded full-split full mIoU per arm, e.g. a=57.87,c=62.07')
    p.add_argument('--dataset', required=True, help='loveda | potsdam | vaihingen')
    p.add_argument('--md')
    p.add_argument('--json')
    p = sub.add_parser('scorecard')
    p.add_argument('--json', nargs='+', required=True)
    p.add_argument('--md')
    a = ap.parse_args()
    {'selftest': selftest, 'run': cmd_run, 'score': cmd_score, 'scorecard': cmd_scorecard}[a.cmd](a)


if __name__ == '__main__':
    main()
