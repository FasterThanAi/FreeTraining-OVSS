#!/usr/bin/env python
"""FSS-SAM3 (Tsai, Lin, Wang, arXiv 2604.05433; code WongKinYiu/FSS-SAM3 @ b82ba83, model/evaluate.py) on our tiles at
equal labels (prereg/predict_fss_sam3.md, V1-V3). Their 1-shot canvas (1008 x 1008, vertical, support on top at 60 %
of the height, no swap) and prompt (class word + one positive box on the support) replace each class word's view in
SegEarth-OV3's scoring; the query part of the canvas is cropped and resized back. Support for class c = the labelled
tile (of FT(25)'s 25) with the most pixels of c; box = bounding box of its largest 8-connected region of c.

    python scripts/fss_sam3.py selftest                                                     # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/fss_sam3.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/fss_sam3                             # GPU
    python scripts/fss_sam3.py card --dir ~/fable_outputs/fss_sam3 --md results/fss_sam3/SCORECARD.md \\
        --json results/fss_sam3/fss_sam3.json
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import sam3_finetune as ft    # noqa: E402

CS, RATIO = 1008, 0.6                       # their canvas size and 1-shot support ratio
SPLIT = int(CS * RATIO)                     # 604: support rows [0, 604), query rows [604, 1008)
N = 25
REC = Path('~/fable_outputs/sam3ft').expanduser()


# ============================================================================ pure pieces (CPU)
def rects():
    """Their create_input, vertical, swap off: (x, y, w, h) of support and query on the canvas."""
    return (0, 0, CS, SPLIT), (0, SPLIT, CS, CS - SPLIT)


def norm_box(box, gt_shape):
    """box (x, y, w, h) in label pixels of the support tile -> their normalised (cx, cy, w, h) on the canvas
    (get_norm_box: the support is resized to fill its rectangle)."""
    x, y, w, h = box
    H, W = gt_shape
    (ox, oy, sw, sh), _ = rects()
    sx, sy = sw / W, sh / H
    px, py = x * sx + ox, y * sy + oy
    return [(px + w * sx / 2) / CS, (py + h * sy / 2) / CS, (w * sx) / CS, (h * sy) / CS]


def largest_region_box(mask):
    """(x, y, w, h) of the largest 8-connected True region (ties: first label), or None."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return None
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == k)
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def choose_supports(tiles, get_gt, classes):
    """For each class c: the tile with the most pixels of c (first in order on ties) and its largest-region box.
    get_gt(s) -> label map (0 no data, c + 1 class c). Returns {c: (tile, box, gt_shape, n_pixels)}."""
    best = {}
    for s in tiles:
        g = get_gt(s)
        for c in classes:
            n = int((g == c + 1).sum())
            if n > 0 and (c not in best or n > best[c][1]):
                best[c] = (s, n)
    out = {}
    for c, (s, n) in best.items():
        g = get_gt(s)
        out[c] = (s, largest_region_box(g == c + 1), g.shape, n)
    return out


def crop_back(x, h, w):
    """x: (..., H', W') logits on the canvas (any resolution) -> the query rectangle resized to (h, w)."""
    import torch.nn.functional as F
    t = x.reshape(1, 1, *x.shape[-2:]).float()
    t = F.interpolate(t, size=(CS, CS), mode='bilinear', align_corners=False)
    _, (qx, qy, qw, qh) = rects()
    t = t[..., qy:qy + qh, qx:qx + qw]
    return F.interpolate(t, size=(h, w), mode='bilinear', align_corners=False).squeeze()


def make_canvas(support_img, view_img):
    from PIL import Image
    canvas = Image.new('RGB', (CS, CS), (0, 0, 0))
    (sx, sy, sw, sh), (qx, qy, qw, qh) = rects()
    canvas.paste(support_img.resize((sw, sh), Image.BILINEAR), (sx, sy))
    canvas.paste(view_img.convert('RGB').resize((qw, qh), Image.BILINEAR), (qx, qy))
    return canvas


# ============================================================================ the patched view (GPU)
def fss_view(self, image):
    """SegEarth-OV3's _inference_single_view (reference/segearthov3_segmentor.py) with one change: a query word whose
    class has a support (self._fss[class] = (PIL support, normalised box)) is scored on FSS-SAM3's canvas. Words
    without a support follow the published code line for line (gate G-pub)."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    if self.proto is not None:
        raise SystemExit('⛔ fss: the prototype head must be off')
    sup = getattr(self, '_fss', {})
    mode = getattr(self, '_fss_mode', 'fss')     # controls (prereg/predict_fss_controls.md): 'small' = the query alone at
    w, h = image.size                            # the canvas's query size; 'empty' = every word on a canvas, black support
    seg_logits = torch.zeros((self.num_queries, h, w), device=self.device)
    fused_logits = torch.zeros((self.num_queries, h, w), device=self.device)
    inst_logits = torch.full((self.num_queries, h, w), float('-inf'), device=self.device)
    sem_logits_all = torch.full((self.num_queries, h, w), float('-inf'), device=self.device)
    view_presence = np.full(self.num_queries, np.nan, dtype=np.float32)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if mode == 'small':
            (_, _, qw, qh) = rects()[1]
            inference_state = self.processor.set_image(image.convert('RGB').resize((qw, qh), Image.BILINEAR))
        else:
            inference_state = self.processor.set_image(image)
        for query_idx, query_word in enumerate(self.query_words):
            c = int(self.query_idx[query_idx])
            canvas = (c in sup) or mode == 'empty'
            if canvas and mode == 'empty':
                sw, sh = rects()[0][2:]
                st = self.processor.set_image(make_canvas(Image.new('RGB', (sw, sh), (0, 0, 0)), image))
                self.processor.reset_all_prompts(st)
                st = self.processor.set_text_prompt(state=st, prompt=query_word)
            elif canvas:
                st = self.processor.set_image(make_canvas(sup[c][0], image))
                self.processor.reset_all_prompts(st)
                st = self.processor.set_text_prompt(state=st, prompt=query_word)
                st = self.processor.add_geometric_prompt(box=sup[c][1], label=True, state=st)
            else:
                self.processor.reset_all_prompts(inference_state)
                inference_state = self.processor.set_text_prompt(state=inference_state, prompt=query_word)
                st = inference_state
            if self.use_transformer_decoder:
                if st['masks_logits'].shape[0] > 0:
                    for inst_id in range(st['masks_logits'].shape[0]):
                        instance_logits = st['masks_logits'][inst_id].squeeze()
                        instance_score = st['object_score'][inst_id]
                        if canvas:
                            instance_logits = crop_back(instance_logits, h, w)
                        elif instance_logits.shape != (h, w):
                            instance_logits = F.interpolate(instance_logits.view(1, 1, *instance_logits.shape),
                                                            size=(h, w), mode='bilinear', align_corners=False).squeeze()
                        seg_logits[query_idx] = torch.max(seg_logits[query_idx], instance_logits * instance_score)
                        inst_logits[query_idx] = torch.max(inst_logits[query_idx], instance_logits * instance_score)
            if self.use_sem_seg:
                semantic_logits = st['semantic_mask_logits']
                if canvas:
                    semantic_logits = crop_back(semantic_logits, h, w)
                elif semantic_logits.shape != (h, w):
                    semantic_logits = F.interpolate(semantic_logits, size=(h, w), mode='bilinear',
                                                    align_corners=False).squeeze()
                seg_logits[query_idx] = torch.max(seg_logits[query_idx], semantic_logits)
                sem_logits_all[query_idx] = semantic_logits
            fused_logits[query_idx] = seg_logits[query_idx]
            if self.use_presence_score:
                presence = st["presence_score"]
                try:
                    view_presence[query_idx] = float(presence)
                except Exception:
                    pass
                seg_logits[query_idx] = seg_logits[query_idx] * presence
    self.presence_log.append(view_presence)
    inst_logits = torch.nan_to_num(inst_logits, neginf=0.0)
    sem_logits_all = torch.nan_to_num(sem_logits_all, neginf=0.0)
    return seg_logits, fused_logits, inst_logits, sem_logits_all


# ============================================================================ GPU run
def cmd_run(a):
    import torch  # noqa: F401
    from PIL import Image
    from fair_eval import load_tile
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('fss_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    G.model._inference_single_view = types.MethodType(fss_view, G.model)
    G.model._fss = {}
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        PRE, KEY = dict(fss=('FSS', 'FSA'), small=('FSSM', 'FSM'), empty=('FSSE', 'FSE'))[a.mode]
        f = out / ('%s_%s_d%d.npz' % (PRE, a.dataset, d))
        if f.exists() and not a.limit:
            log('  %s draw %d: done before' % (a.dataset, d))
            continue
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        G.check_cls(S)
        nc, bg, real = S['nc'], S['bg'], S['real']
        G.model._fss = {}
        G.model._fss_mode = 'fss'
        if first:
            ft.gate_init(G, S, img_ev, log, 'G-pub (patched view, no support)')
            first = False
        cn = sb.cal_subset(S, N)
        zr = np.load(REC / ('F_%s_d%d_n25.npz' % (a.dataset, d)))
        if sorted(json.loads(str(zr['meta']))['cal']) != sorted(cn):
            raise SystemExit('⛔ G-sup: the 25 tiles differ from FT(25)\'s')
        pub = np.load(ft.PBD / ('pub_%s_d%d.npz' % (a.dataset, d)))
        if list(pub['ev']) != list(S['ev300']) or list(zr['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: evaluation tiles differ from Stage B / FT(25)')
        sups = {} if a.mode != 'fss' else choose_supports(cn, lambda s: load_tile(S['files_cal'][s], 1)[1],
                                                           [c for c in range(nc) if c != bg])
        G.model._fss_mode = a.mode
        for c, (s, box, shp, npx) in sups.items():
            if s not in cn or box is None or box[2] <= 0 or box[3] <= 0:
                raise SystemExit('⛔ G-sup: class %d support %s box %s' % (c, s, box))
            G.model._fss[c] = (Image.open(sb.img_of(s, img_cal)).convert('RGB'), norm_box(box, shp))
        log('  %s draw %d: supports %s; text only: %s' % (a.dataset, d, ', '.join(
            '%s<-%s %s' % (S['rec']['classes'][c], s, list(b)) for c, (s, b, _, _) in sups.items()),
            [S['rec']['classes'][c] for c in range(nc) if c != bg and c not in sups]))
        tau_pub = np.full(nc, S['tau'])
        ev = S['ev300'][:a.limit] if a.limit else S['ev300']
        conf, sec = [], []
        for i, s in enumerate(ev):
            L, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
            sec.append(dt)
            Lp, gt = load_tile(S['files_ev'][s], S['k'])
            if L.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
            if not np.array_equal(sb.conf_of(pc.hist_of(Lp, gt), tau_pub, bg), pub['P_A'][i]):
                raise SystemExit('⛔ G-zero: %s: the published decision differs from the recorded P_A' % s)
            conf.append(sb.conf_of(pc.hist_of(L, gt), tau_pub, bg))
        land = sb.land_of(np.sum(conf, 0), real)
        log('    %s draw %d: %s %.2f vs P_A %.2f (EV %d tiles), %.2f s/tile' % (
            a.dataset, d, KEY, land, sb.land_of(pub['P_A'][:len(ev)].sum(0), real), len(ev), float(np.mean(sec))))
        G.model._fss = {}
        G.model._fss_mode = 'fss'
        if a.limit:
            log('  smoke ok')
            return
        w0, h0 = Image.open(sb.img_of(ev[0], img_ev)).size
        np.savez_compressed(f, ev=np.array(ev), **{KEY: np.stack(conf)}, meta=json.dumps(dict(
            mode=a.mode, query_rect=list(rects()[1][2:]), tile_wh=[w0, h0], s_per_tile=float(np.mean(sec)), real=real, bg=bg, nc=nc, cal=cn, classes=S['rec']['classes'],
            supports={int(c): [s, list(b), list(shp), n] for c, (s, b, shp, n) in sups.items()})))
    G.model._fss = {}
    G.model._fss_mode = 'fss'
    ft.gate_init(G, S, img_ev, log, 'G-pub after the run (supports cleared)')
    log('FSS %s DONE' % a.dataset)


# ============================================================================ scorecard (CPU)
def load(d_out, ds):
    draws = []
    for k in ft.DRAWS:
        fs = dict(F=Path(d_out).expanduser() / ('FSS_%s_d%d.npz' % (ds, k)), FT=REC / ('F_%s_d%d_n25.npz' % (ds, k)),
                  C=ft.PCD / ('C_%s_d%d_n25.npz' % (ds, k)))
        if not all(f.is_file() for f in fs.values()):
            return None
        z = {n: dict(np.load(f)) for n, f in fs.items()}
        if any(list(z[n]['ev']) != list(z['C']['ev']) for n in z):
            raise SystemExit('⛔ %s draw %d: evaluation tiles differ between FSS, FT and Stage C' % (ds, k))
        draws.append(dict(pub=dict(ev=z['C']['ev']), meta=json.loads(str(z['F']['meta'])), FSA=z['F']['FSA'],
                          FT=z['FT']['FT_B'], FS=z['C']['FS'], P_C=z['C']['P_C'], P_A=z['C']['P_A']))
    return draws


def card(d_out):
    res = {}
    for ds in ft.DATASETS:
        dr = load(d_out, ds)
        if dr is None:
            continue
        real = dr[0]['meta']['real']
        A = lambda k: (lambda u: u[k])  # noqa: E731
        D = lambda a_, b_: sb.diff_ci(ds, dr, A(a_), A(b_), real)  # noqa: E731
        res[ds] = dict(FSA_PA=D('FSA', 'P_A'), FT_FSA=D('FT', 'FSA'), FS_FSA=D('FS', 'FSA'),
                       land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in dr]))
                             for k in ('P_A', 'P_C', 'FS', 'FT', 'FSA')},
                       s_per_tile=float(np.mean([u['meta']['s_per_tile'] for u in dr])))
    ds_ = list(res)
    pend = len(ds_) < len(ft.DATASETS)
    fmt = lambda k: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(res[d][k])) for d in ds_) or 'missing'  # noqa: E731
    P = [('V1', '', 'example images help the zero-label model: FSA − P_A > 0 with interval > 0 on ≥ 3 of 5',
          fmt('FSA_PA'), sum(res[d]['FSA_PA'][1] > 0 for d in ds_) >= 3),
         ('V2', '⭐', 'the fine-tune beats the example-image method: FT − FSA > 0 with interval > 0 on ≥ 4 of 5',
          fmt('FT_FSA'), sum(res[d]['FT_FSA'][1] > 0 for d in ds_) >= 4),
         ('V3', '', 'the frozen fused model beats it: FS − FSA > 0 with interval > 0 on ≥ 3 of 5', fmt('FS_FSA'),
          sum(res[d]['FS_FSA'][1] > 0 for d in ds_) >= 3)]
    return res, [(k, s, p, m, None if pend else o) for k, s, p, m, o in P]


def cmd_card(a):
    res, P = card(a.dir)
    f = lambda x: '%+.2f [%+.2f, %+.2f]' % tuple(x)  # noqa: E731
    L = ['# FSS-SAM3 (example-image prompts) on our tiles at 25 labelled tiles: scorecard', '',
         'Generated by `scripts/fss_sam3.py card` from `prereg/predict_fss_sam3.md`. Land-cover mIoU, mean of three '
         'draws, 95%% scene-bootstrap intervals (draw-paired, %d resamples). FSA = SegEarth-OV3 with FSS-SAM3\'s 1-shot '
         'canvas per class (support from the draw\'s 25 labelled tiles), published threshold; P_A, P_C, FS, FT = the '
         'records on the same tiles.' % sb.B_BOOT, '', '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, s, p, m, ft.mark(o)) for k, s, p, m, o in P]
    L += ['', '| dataset | P_A | P_C | FS | FT | FSA | FSA − P_A | FT − FSA | FS − FSA | s/tile |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        la = r['land']
        L.append('| %s | %s | %s | %s | %s | %.2f |' % (ds, ' | '.join('%.2f' % la[k] for k in ('P_A', 'P_C', 'FS', 'FT',
                                                                                                'FSA')),
                                                      f(r['FSA_PA']), f(r['FT_FSA']), f(r['FS_FSA']), r['s_per_tile']))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s, prediction=p, measured=m, ok=o)
                                                                      for k, s, p, m, o in P]), indent=1))


# ============================================================================ self-test (CPU)
def selftest(_a):
    import torch
    from PIL import Image
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    (sx, sy, sw, sh), (qx, qy, qw, qh) = rects()
    check((sw, sh, qy, qh) == (1008, 604, 604, 404), 'their vertical 1-shot layout: support 1008 x 604 on top, query below')
    # a box covering the whole support tile maps onto the whole support rectangle
    b = norm_box((0, 0, 200, 100), (100, 200))
    check(np.allclose(b, [0.5, 302 / 1008, 1.0, 604 / 1008]), 'box normalisation (whole tile -> support rectangle) %s' % b)
    b2 = norm_box((50, 25, 100, 50), (100, 200))       # centre of the tile, half its size
    check(np.allclose(b2, [0.5, 302 / 1008, 0.5, 302 / 1008]), 'box normalisation (centre quarter)')
    m = np.zeros((10, 10), bool)
    m[1:3, 1:3] = True
    m[5:9, 4:9] = True
    check(largest_region_box(m) == (4, 5, 5, 4), 'largest 8-connected region box')
    check(largest_region_box(np.zeros((4, 4), bool)) is None, 'no region -> None')
    gts = {'t0': np.array([[1, 1], [2, 0]]), 't1': np.array([[2, 2], [2, 3]]), 't2': np.array([[2, 2], [2, 1]])}
    sp = choose_supports(['t0', 't1', 't2'], gts.get, [0, 1, 2, 3])
    check(sp[0][0] == 't0' and sp[1][0] == 't1' and sp[2][0] == 't1' and 3 not in sp,
          'support = most pixels of the class, first tile on ties, absent classes left out')
    # crop_back: a canvas map that is 1 on the query rectangle and 0 elsewhere comes back as all ones
    x = torch.zeros(CS, CS)
    x[qy:qy + qh, qx:qx + qw] = 1
    y = crop_back(x, 50, 70)
    check(tuple(y.shape) == (50, 70) and bool(torch.allclose(y, torch.ones(50, 70))), 'crop back: the query part only')
    xs = torch.zeros(1, 1, 288, 288)
    xs[..., int(288 * SPLIT / CS) + 2:, :] = 1           # a lower-resolution head output
    y2 = crop_back(xs, 40, 40)
    check(bool(y2[5:].min() > 0.99), 'crop back from a lower-resolution map')
    sup = Image.new('RGB', (200, 100), (255, 0, 0))
    view = Image.new('RGB', (64, 32), (0, 0, 255))
    cv = np.array(make_canvas(sup, view))
    check(cv.shape == (1008, 1008, 3) and (cv[:604, :, 0] == 255).all() and (cv[604:, :, 2] == 255).all(),
          'canvas: support fills the top 604 rows, query the rest')
    print('FSS-SAM3-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal')
    p.add_argument('--out', required=True)
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--mode', default='fss', choices=['fss', 'small', 'empty'], help='fss = as recorded; controls: small, empty (prereg/predict_fss_controls.md)')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
