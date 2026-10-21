"""Can the context protocol be run on iSAID and LoveDA? Two feasibility checks, CPU only, no model.

The context paper needs, for every evaluated tile, the real imagery around it. Potsdam and
Vaihingen give it for free (tile names carry their box in the orthophoto). This script asks the
same of two more benchmarks before any GPU time is spent on them.

isaid   mmseg's iSAID converter (tools/dataset_converters/isaid.py, v1.2.2) cuts every DOTA image
        into 896x896 patches at stride 896-384 = 512 and names them P0003_{y0}_{y1}_{x0}_{x1}.png;
        SegEarth-OV3's cfg_iSAID.py evaluates those patches. So the context is the source image,
        and the question is only how much of it each patch has around it. Answered from the
        full-image masks alone (shapes + the converter's grid, replicated here); if converted
        patches or DOTA images are present they are checked against it too.

jigsaw  LoveDA ships 1024x1024 tiles with no position. If they were cut from larger scenes without
        overlap, a tile's right edge continues its neighbour's left edge. Edge compatibility
        (linear extrapolation of the last two pixel rows/columns, both directions) is scored for
        every ordered pair, and a link A->B is accepted only if it is MUTUAL and its score is below
        RATIO times the second best. The threshold is NOT chosen on LoveDA's real tiles:
          1. quadrant control: a sample of the target tiles is cut into 2x2 quadrants, shuffled
             and matched; precision/recall is known exactly, on the target's own imagery;
          2. optional known control (--known-dir): a dataset whose names carry boxes (Potsdam),
             where true abutments are read from the names.
        Operating ratio = the largest grid value whose precision is >= 0.99 on every control run.
        Fixed here, before the LoveDA tiles are matched:
          FEASIBLE iff >= 50% of target tiles lie in at least one complete 2x2 block of assembled tiles
          (a window of twice the tile side, shifted inward as context_pad does at image edges, then
          fits) AND >= 99% of the 2x2 squares the links close are consistent
          (A-right-B, A-down-C, B-down-D => C-right-D).

    # CPU, anywhere the data are. Runner: scripts/run_context_check.sh
    python scripts/context_dataset_check.py isaid --raw-masks ~/data/isaid_raw/ValidationData/val/Semantic_masks/images/images \\
        --md results/context_check/isaid.md
    python scripts/context_dataset_check.py jigsaw --target ~/data/loveda/img_dir/val \\
        --pool ~/data/loveda/img_dir/train,~/data/loveda/img_dir/test --known-dir <potsdam img_dir/val> \\
        --md results/context_check/loveda.md --mosaic-dir results/context_check/loveda_mosaics

    python scripts/context_dataset_check.py selftest      # synthetic gate, must print SELFTEST PASS
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
IMG_EXTS = ('.png', '.jpg', '.tif', '.bmp')
RATIOS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PREC_BAR = 0.99


def _pil():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None              # DOTA images exceed PIL's bomb guard
    return Image


def list_images(d):
    d = Path(d).expanduser()
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


def write_out(md_path, json_path, lines, obj):
    text = '\n'.join(lines) + '\n'
    print(text)
    for p, payload in ((md_path, text), (json_path, json.dumps(obj, indent=1, default=float))):
        if p:
            p = Path(p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(payload)


# =========================================================== iSAID
ISAID_NAME = re.compile(r'^(P\d+)_(\d+)_(\d+)_(\d+)_(\d+)')


def isaid_grid(H, W, P=896, overlap=384):
    """mmseg v1.2.2 isaid.py slide_crop_*: patch boxes (y0, y1, x0, x1) in the PADDED image, and
    the padded size. Images smaller than P on a side are padded to P there (labels with 255)."""
    Hp, Wp = max(H, P), max(W, P)
    boxes = []
    for x in range(0, Wp, P - overlap):
        for y in range(0, Hp, P - overlap):
            x0, x1 = x, x + P
            if x1 > Wp:
                x0, x1 = x0 - (x1 - Wp), Wp
            y0, y1 = y, y + P
            if y1 > Hp:
                y0, y1 = y0 - (y1 - Hp), Hp
            boxes.append((y0, y1, x0, x1))
    return list(dict.fromkeys(boxes)), Hp, Wp  # a small image repeats one box; mmseg overwrites the file


def context_room(box, H, W, win):
    """For a patch box inside an H x W real image, the window of side `win` centred on the patch and
    shifted to stay inside the image (as context_pad.window does). Returns the fraction of the
    window that is real image OUTSIDE the patch, and whether a full window fits at all."""
    y0, y1, x0, x1 = box
    def span(a0, a1, n):
        c = (a0 + a1) / 2
        s = int(round(c - win / 2))
        s = max(0, min(s, n - win)) if n >= win else 0
        return s, min(s + win, n)
    wy0, wy1 = span(y0, y1, H)
    wx0, wx1 = span(x0, x1, W)
    real = (wy1 - wy0) * (wx1 - wx0)
    inside = max(0, min(y1, H) - max(y0, 0)) * max(0, min(x1, W) - max(x0, 0))
    return (real - inside) / float(win * win), (H >= win and W >= win)


def looks_like_images(paths, n=3):
    """True if the first files are 3-channel photographs: label maps are 'L'/'P' or have identical
    channels and a handful of values. (The runner once took a dir of converted masks for images.)"""
    Image = _pil()
    for p in paths[:n]:
        im = Image.open(p)
        if im.mode not in ('RGB', 'RGBA'):
            return False
        a = np.asarray(im.convert('RGB').resize((256, 256)), np.int16)
        if np.abs(a[..., 0] - a[..., 1]).mean() < 1 and np.abs(a[..., 1] - a[..., 2]).mean() < 1:
            return False
        if len(np.unique(a)) < 32:
            return False
    return True


def mask_to_index(a, lut_keys, lut_vals):
    """RGB colour mask -> class index (isaid_prepare's palette). Unmapped colours -> 255."""
    from isaid_prepare import key
    k = key(a)
    pos = np.clip(np.searchsorted(lut_keys, k), 0, len(lut_keys) - 1)
    hit = lut_keys[pos] == k
    idx = lut_vals[pos].astype(np.uint8)
    idx[~hit] = 255
    return idx, int((~hit).sum())


def cmd_isaid(args):
    from isaid_prepare import PALETTE
    Image = _pil()
    packed = {(r << 16) | (g << 8) | b: i for i, (_, (r, g, b)) in enumerate(PALETTE)}
    lut_keys = np.array(sorted(packed))
    lut_vals = np.array([packed[k] for k in lut_keys], np.uint8)
    wins = [int(w) for w in args.windows.split(',')]
    masks = list_images(args.raw_masks)
    lines = [f'# iSAID context feasibility', '',
             f'Source: `{args.raw_masks}` · mmseg grid {args.patch}px, overlap {args.overlap} '
             f'(stride {args.patch - args.overlap}) · windows {wins}', '']
    out = dict(raw_masks=str(args.raw_masks), patch=args.patch, overlap=args.overlap, windows=wins)
    if not masks:
        lines += [f'⛔ no full-image masks found in `{args.raw_masks}`; nothing can be said.']
        write_out(args.md, args.json, lines, out)
        return 1
    t0 = time.time()
    rows, unmapped = [], 0
    fg_tot = np.zeros(len(wins) + 1)
    px_tot = np.zeros(len(wins) + 1)
    for i, f in enumerate(masks):
        src = f.stem.replace('_instance_color_RGB', '').split('_')[0]
        im = Image.open(f)
        W, H = im.size
        a = np.array(im.convert('RGB'))
        idx, nu = mask_to_index(a, lut_keys, lut_vals)
        unmapped += nu
        boxes, Hp, Wp = isaid_grid(H, W, args.patch, args.overlap)
        for b in boxes:
            y0, y1, x0, x1 = b
            lab = idx[y0:min(y1, H), x0:min(x1, W)]
            valid = lab != 255
            fg = int(((lab > 0) & valid).sum())
            nv = int(valid.sum())
            room = [context_room(b, H, W, w) for w in wins]
            rows.append(dict(src=src, H=H, W=W, box=b, fg=fg, valid=nv,
                             room=[r for r, _ in room], fits=[ok for _, ok in room]))
            fg_tot[0] += fg
            px_tot[0] += nv
            for j, (r, _) in enumerate(room):
                if r >= args.min_room:
                    fg_tot[j + 1] += fg
                    px_tot[j + 1] += nv
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{len(masks)} masks, {len(rows)} patches, {time.time() - t0:.0f}s')
    n = len(rows)
    srcs = sorted({r['src'] for r in rows})
    shapes = np.array([[r['H'], r['W']] for r in {r['src']: r for r in rows}.values()])
    small = int(((shapes[:, 0] <= args.patch) & (shapes[:, 1] <= args.patch)).sum())
    lines += [f'**{len(srcs)} source images → {n} patches** (the converter\'s grid, replicated).', '',
              f'- source sizes: median {int(np.median(shapes[:, 0]))}×{int(np.median(shapes[:, 1]))}, '
              f'max {shapes[:, 0].max()}×{shapes[:, 1].max()}',
              f'- {small} source images fit inside ONE patch (no context exists for them)',
              f'- unmapped mask colours: {unmapped} px ' + ('✅' if unmapped == 0 else '⛔ (set to 255, excluded)'),
              '', '| window | patches with ≥ {:.0%} real context in it | of which a full window fits | '
                  'foreground share in those patches |'.format(args.min_room), '|---|---|---|---|']
    out_w = {}
    for j, w in enumerate(wins):
        ok = [r for r in rows if r['room'][j] >= args.min_room]
        full = sum(r['fits'][j] for r in ok)
        share = fg_tot[j + 1] / max(px_tot[j + 1], 1)
        lines.append(f'| {w} | {len(ok)} / {n} ({len(ok) / n:.1%}) | {full} | {share:.2%} |')
        out_w[w] = dict(n_ok=len(ok), n_full=full, fg_share=share,
                        room_median=float(np.median([r['room'][j] for r in rows])))
    lines += ['', f'Foreground (non-background) share over all patches: **{fg_tot[0] / max(px_tot[0], 1):.2%}** '
                  '(the 97.11% catch-all of `results/isaid/PREDICTION.md` is its complement).']
    out.update(n_sources=len(srcs), n_patches=n, n_small_sources=small, unmapped=unmapped,
               windows_stats=out_w, fg_share=fg_tot[0] / max(px_tot[0], 1))

    # ---- optional: the converted patches and the DOTA images, as SegEarth-OV3 would read them
    pdir = list_images(args.patch_dir) if args.patch_dir else []
    idir = list_images(args.img_dir) if args.img_dir else []
    raw_img = list_images(args.raw_images) if args.raw_images else []
    not_images = ''
    if raw_img and not looks_like_images(raw_img):
        not_images = args.raw_images
        raw_img = []
    if idir and not looks_like_images(idir):
        not_images = not_images or args.img_dir
        idir = []
    lines += ['', '## What is on disk', '',
              f'- converted patches (ann): {len(pdir)} in `{args.patch_dir}`' if args.patch_dir else
              '- converted patches (ann): not given',
              f'- converted patches (img): {len(idir)} in `{args.img_dir}`' if args.img_dir else
              '- converted patches (img): not given',
              f'- DOTA val images: {len(raw_img)} in `{args.raw_images}`' if args.raw_images else
              '- DOTA val images: not given']
    if not_images:
        lines.append(f'- ⛔ `{not_images}` holds label maps (single channel), not images: ignored')
    if pdir:
        want = {(r['src'],) + tuple(r['box']) for r in rows}
        got, bad = set(), 0
        for p in pdir:
            m = ISAID_NAME.match(p.stem)
            if not m:
                bad += 1
                continue
            got.add((m.group(1),) + tuple(int(v) for v in m.groups()[1:]))
        miss, extra = len(want - got), len(got - want)
        verdict = '✅ identical to the replicated grid' if miss == extra == bad == 0 else \
            f'⛔ {miss} missing, {extra} unexpected, {bad} unparsable'
        lines.append(f'- converted names vs replicated grid: {verdict}')
        out.update(patch_names=dict(missing=miss, extra=extra, unparsable=bad))
    if idir:
        # overlapping pixels of two patches of the same source must agree (stride 512 < 896)
        by = {}
        for p in idir:
            m = ISAID_NAME.match(p.stem)
            if m:
                by.setdefault(m.group(1), []).append((p, tuple(int(v) for v in m.groups()[1:])))
        n_ov = n_dis = 0
        for s in sorted(by)[:args.check_sources]:
            tl = by[s]
            Hs = max(b[1] for _, b in tl)
            Ws = max(b[3] for _, b in tl)
            canvas = np.zeros((Hs, Ws, 3), np.uint8)
            cov = np.zeros((Hs, Ws), bool)
            for p, (y0, y1, x0, x1) in tl:
                a = np.array(Image.open(p).convert('RGB'))
                if a.shape[:2] != (y1 - y0, x1 - x0):
                    n_dis += a.size
                    continue
                c, cv = canvas[y0:y1, x0:x1], cov[y0:y1, x0:x1]
                n_ov += int(cv.sum())
                n_dis += int((cv & ~(c == a).all(-1)).sum())
                c[~cv] = a[~cv]
                cv[:] = True
        lines.append(f'- image patches reassemble ({args.check_sources} sources): {n_ov:,} overlapping px, '
                     f'{n_dis:,} disagree ' + ('✅' if n_dis == 0 and n_ov > 0 else '⛔'))
        out.update(reassembly=dict(overlap=n_ov, disagree=n_dis))
    have_imgs = bool(raw_img) or bool(idir)
    feasible = out_w[wins[0]]['n_ok'] / n >= 0.5 and have_imgs
    lines += ['', '## Verdict', '',
              ('✅ ' if feasible else '⚠️ ') +
              (f'{out_w[wins[0]]["n_ok"] / n:.0%} of the evaluated patches have at least {args.min_room:.0%} '
               f'real context inside a {wins[0]} window, read from the source image.') +
              ('' if have_imgs else ' ⛔ But no DOTA images are on disk: download the DOTA-v1.0 val images '
               'before any run.'),
              '', '⚠️ Overlap: patches overlap by 384 px, so part of every "context" is pixels the benchmark '
              'already shows in a neighbouring patch. The context protocol still scores each patch on its own '
              'pixels only.']
    out['feasible'] = bool(feasible)
    write_out(args.md, args.json, lines, out)
    return 0


# =========================================================== jigsaw (LoveDA)
def edges(a):
    """a: (H, W, 3) uint8 -> dict of (n,) float32 vectors, centred. r1/r2 = last two columns
    (r1 outermost), l1/l2 first two columns, b1/b2 last two rows, t1/t2 first two rows."""
    a = a.astype(np.float32) - 128.0
    return dict(r1=a[:, -1].ravel(), r2=a[:, -2].ravel(), l1=a[:, 0].ravel(), l2=a[:, 1].ravel(),
                b1=a[-1].ravel(), b2=a[-2].ravel(), t1=a[0].ravel(), t2=a[1].ravel())


def pair_scores(E, first, second, chunk=2048):
    """Symmetric extrapolation error for A (left/top) next to B (right/bottom), all pairs.
    first='r' (horizontal: A right edge meets B left edge) or 'b' (vertical).
    D[A, B] = (||2A1 - A2 - B1||^2 + ||2B1 - B2 - A1||^2) / (2n), with A1/A2 A's outer/inner edge
    on the shared side and B1/B2 B's."""
    a1, a2 = E[first + '1'], E[first + '2']
    b1, b2 = E[second + '1'], E[second + '2']
    pa = 2 * a1 - a2                           # A's prediction of B's first column
    pb = 2 * b1 - b2                           # B's prediction of A's last column
    n = a1.shape[1]
    N = a1.shape[0]
    D = np.empty((N, N), np.float32)
    sq = lambda x: (x.astype(np.float64) ** 2).sum(1)  # noqa: E731
    pa2, b12, pb2, a12 = sq(pa), sq(b1), sq(pb), sq(a1)
    for s in range(0, N, chunk):
        e = slice(s, s + chunk)
        t1 = pa2[e, None] + b12[None, :] - 2.0 * (pa[e].astype(np.float64) @ b1.T.astype(np.float64))
        t2 = a12[e, None] + pb2[None, :] - 2.0 * (a1[e].astype(np.float64) @ pb.T.astype(np.float64))
        D[e] = ((t1 + t2) / (2 * n)).astype(np.float32)
    np.fill_diagonal(D, np.inf)
    bad = featureless(a1) | featureless(a2)
    badb = featureless(b1) | featureless(b2)
    D[bad, :] = np.inf                         # an edge that is mostly no-data, or flat, matches anything
    D[:, badb] = np.inf                        # flat (two black borders "continue" each other): never link
    return D


NODATA_MAX = 4      # raw value: a pixel whose three channels are all <= this is georeferencing no-data
FLAT_STD = 2.0


def featureless(e):
    """e: (N, n*3) centred edges. True where >= half the edge pixels are no-data or the edge is flat.
    Found on LoveDA: scenes have black no-data corners, and two black edges match perfectly, which glued
    unrelated scenes together."""
    px = e.reshape(e.shape[0], -1, 3)
    nod = (px <= NODATA_MAX - 128.0).all(-1).mean(1) >= 0.5
    return nod | (e.std(1) < FLAT_STD)


def links_at(D, ratio):
    """Mutual best matches with best/second-best < ratio. D[A, B]: A on the left/top of B.
    Returns {A: B}."""
    N = D.shape[0]
    order = np.argsort(D, axis=1)[:, :2]
    best, second = order[:, 0], order[:, 1]
    r = D[np.arange(N), best] / np.maximum(D[np.arange(N), second], 1e-9)
    col_best = np.argmin(D, axis=0)            # for each B, the best A
    out = {}
    for A in range(N):
        B = best[A]
        if r[A] < ratio and col_best[B] == A and np.isfinite(D[A, B]):
            out[A] = int(B)
    return out


def load_edges(paths, size=None):
    Image = _pil()
    keep, E = [], {k: [] for k in ('r1', 'r2', 'l1', 'l2', 'b1', 'b2', 't1', 't2')}
    shape = None
    for i, p in enumerate(paths):
        a = np.array(Image.open(p).convert('RGB'))
        if shape is None:
            shape = a.shape
        if a.shape != shape:
            continue
        for k, v in edges(a).items():
            E[k].append(v)
        keep.append(p)
        if (i + 1) % 500 == 0:
            print(f'  edges: {i + 1}/{len(paths)}')
    return keep, {k: np.stack(v) for k, v in E.items()}, shape


def score_truth(D_h, D_v, truth_h, truth_v, known_only=False):
    """truth_*: {A: B}. Precision/recall of mutual-ratio links per ratio, both directions pooled.
    known_only: count only links leaving an edge whose partner is known (quadrant control: an outer
    quadrant edge may truly abut a neighbouring tile's quadrant, so its truth is unknown)."""
    rows = []
    for ratio in RATIOS:
        lh, lv = links_at(D_h, ratio), links_at(D_v, ratio)
        if known_only:
            lh = {a: b for a, b in lh.items() if a in truth_h}
            lv = {a: b for a, b in lv.items() if a in truth_v}
        acc = len(lh) + len(lv)
        cor = sum(truth_h.get(a) == b for a, b in lh.items()) + sum(truth_v.get(a) == b for a, b in lv.items())
        rows.append(dict(ratio=ratio, accepted=acc, correct=cor, precision=cor / acc if acc else float('nan'),
                         recall=cor / max(len(truth_h) + len(truth_v), 1)))
    return rows


def quadrant_control(paths, n, seed):
    """Cut n random target tiles into 2x2 quadrants; true right/bottom neighbours are known."""
    Image = _pil()
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    E = {k: [] for k in ('r1', 'r2', 'l1', 'l2', 'b1', 'b2', 't1', 't2')}
    ids = []
    for t in pick:
        a = np.array(Image.open(paths[t]).convert('RGB'))
        h, w = a.shape[0] // 2, a.shape[1] // 2
        for qy in (0, 1):
            for qx in (0, 1):
                for k, v in edges(a[qy * h:(qy + 1) * h, qx * w:(qx + 1) * w]).items():
                    E[k].append(v)
                ids.append((int(t), qy, qx))
    E = {k: np.stack(v) for k, v in E.items()}
    perm = rng.permutation(len(ids))           # shuffle so index order carries no information
    E = {k: v[perm] for k, v in E.items()}
    ids = [ids[i] for i in perm]
    where = {v: i for i, v in enumerate(ids)}
    th, tv = {}, {}
    for i, (t, qy, qx) in enumerate(ids):
        if qx == 0:
            th[i] = where[(t, qy, 1)]
        if qy == 0:
            tv[i] = where[(t, 1, qx)]
    return E, th, tv


def known_truth(paths):
    """Tiles whose names end in a 4-integer box (Potsdam): true exact abutments. Both box orders are
    tried; the one under which more pairs abut exactly on a full shared edge is used."""
    import context_pad as cp
    stems = [p.stem for p in paths]
    best = None
    for order in ('xy', 'yx'):
        bx = cp.boxes_for(stems, order)
        at = {(a, b[0], b[1]): i for i, (a, b) in enumerate(bx[s] for s in stems)}
        th, tv = {}, {}
        for i, s in enumerate(stems):
            a, (x0, y0, x1, y1) = bx[s]
            j = at.get((a, x1, y0))
            if j is not None and bx[stems[j]][1][3] == y1:
                th[i] = j
            j = at.get((a, x0, y1))
            if j is not None and bx[stems[j]][1][2] == x1:
                tv[i] = j
        if best is None or len(th) + len(tv) > len(best[1]) + len(best[2]):
            best = (order, th, tv, bx)
    order, th, tv, bx = best
    return order, th, tv, [bx[s] for s in stems]


def border_breakdown(lh, lv, th, tv, boxes):
    """Links leaving an edge with no known partner, split into PLAUSIBLE cross-image abutments (A on its
    image's right/bottom border, B on the left/top border of a different image, same row/column offset)
    and the rest. Potsdam's source images are neighbouring patches of one city mosaic, so a border tile can
    truly continue into the next image: the names cannot say, so such links are reported, not scored."""
    ext = {}
    for a, (x0, y0, x1, y1) in boxes:
        w, h = ext.get(a, (0, 0))
        ext[a] = (max(w, x1), max(h, y1))
    cross = other = 0
    for links, truth, horiz in ((lh, th, True), (lv, tv, False)):
        for i, j in links.items():
            if i in truth:
                continue
            (ai, (x0, y0, x1, y1)), (aj, (u0, v0, u1, v1)) = boxes[i], boxes[j]
            if horiz:
                ok = ai != aj and x1 == ext[ai][0] and u0 == 0 and y0 == v0
            else:
                ok = ai != aj and y1 == ext[ai][1] and v0 == 0 and x0 == u0
            cross += ok
            other += not ok
    return cross, other


def operating_ratio(tables):
    """Largest ratio with precision >= PREC_BAR on every control, and (where a control reports them) at most
    1% as many unscoreable links landing somewhere implausible as there are scored links."""
    def good(t, r):
        x = next(x for x in t if x['ratio'] == r)
        return (x['accepted'] > 0 and x['precision'] >= PREC_BAR
                and x.get('other_unknown', 0) <= 0.01 * x['accepted'])
    ok = [r for r in RATIOS if all(good(t, r) for t in tables)]
    return max(ok) if ok else None


def assemble(lh, lv, N):
    """Place tiles on integer grids by BFS over accepted links; count consistent / conflicting
    squares and placement collisions."""
    nb = {i: [] for i in range(N)}
    for a, b in lh.items():
        nb[a].append((b, 1, 0))
        nb[b].append((a, -1, 0))
    for a, b in lv.items():
        nb[a].append((b, 0, 1))
        nb[b].append((a, 0, -1))
    comp, pos, collisions = {}, {}, 0
    cid = 0
    for s in range(N):
        if s in comp or not nb[s]:
            continue
        comp[s], pos[s] = cid, (0, 0)
        cells = {(0, 0): s}
        q = [s]
        while q:
            u = q.pop()
            for v, dx, dy in nb[u]:
                p = (pos[u][0] + dx, pos[u][1] + dy)
                if v in comp:
                    collisions += int(pos[v] != p)
                    continue
                if p in cells:
                    collisions += 1
                    continue
                comp[v], pos[v], cells[p] = cid, p, v
                q.append(v)
        cid += 1
    sq_ok = sq_bad = 0
    for a, b in lh.items():
        c = lv.get(a)
        d = lv.get(b)
        if c is not None and d is not None:
            if lh.get(c) == d:
                sq_ok += 1
            elif c in lh:
                sq_bad += 1
    return comp, pos, collisions, sq_ok, sq_bad


def cmd_jigsaw(args):
    t0 = time.time()
    target = list_images(args.target)
    if not target:
        raise SystemExit(f'⛔ no images in {args.target}')
    pool = [p for d in (args.pool.split(',') if args.pool else []) for p in list_images(d)]
    lines = ['# LoveDA reassembly by edge matching (context feasibility)', '',
             f'Target `{args.target}`: {len(target)} tiles; pool (other splits, context only): {len(pool)} tiles.',
             f'Accept rule: mutual best match AND best/second-best < ratio; operating ratio = largest with '
             f'precision ≥ {PREC_BAR} on every control (and ≤ 1% implausible unscored links). Feasible iff ≥ 50% of target tiles lie in a complete '
             f'2×2 block and ≥ 99% of closed squares are consistent (fixed in the script before this run).', '']
    out = dict(target=str(args.target), n_target=len(target), n_pool=len(pool))
    tables = []

    # ---- control 1: quadrants of the target's own tiles
    Eq, th, tv = quadrant_control(target, args.quadrants, args.seed)
    tq = score_truth(pair_scores(Eq, 'r', 'l'), pair_scores(Eq, 'b', 't'), th, tv, known_only=True)
    tables.append(tq)
    lines += [f'## Control 1 — {args.quadrants} target tiles cut into 2×2 quadrants, shuffled '
              '(scored on the internal seams, whose partner is known)', '',
              '| ratio | accepted | correct | precision | recall |', '|---|---|---|---|---|']
    lines += [f'| {r["ratio"]} | {r["accepted"]} | {r["correct"]} | {r["precision"]:.3f} | {r["recall"]:.3f} |'
              for r in tq]
    out['quadrant_control'] = tq

    # ---- control 2: a dataset with known boxes
    if args.known_dir:
        kp = list_images(args.known_dir)
        if args.known_limit:
            kp = kp[:args.known_limit]
        kp, Ek, _ = load_edges(kp)
        order, kh, kv, kbox = known_truth(kp)
        Dkh, Dkv = pair_scores(Ek, 'r', 'l'), pair_scores(Ek, 'b', 't')
        tk = score_truth(Dkh, Dkv, kh, kv, known_only=True)
        for r in tk:                           # the links from edges the names cannot score
            r['cross_image'], r['other_unknown'] = border_breakdown(
                links_at(Dkh, r['ratio']), links_at(Dkv, r['ratio']), kh, kv, kbox)
        tables.append(tk)
        lines += ['', f'## Control 2 — `{args.known_dir}`: {len(kp)} tiles, {len(kh) + len(kv)} true abutments '
                      f'(box order {order}); scored on the edges whose partner the names give', '',
                  '| ratio | accepted | correct | precision | recall | other links: plausible cross-image | '
                  'other links: elsewhere |', '|---|---|---|---|---|---|---|']
        lines += [f'| {r["ratio"]} | {r["accepted"]} | {r["correct"]} | {r["precision"]:.3f} | {r["recall"]:.3f} | '
                  f'{r["cross_image"]} | {r["other_unknown"]} |' for r in tk]
        lines += ['', 'Potsdam\'s source images are neighbouring patches of one mosaic, so a border tile may truly '
                  'continue into another image; those links cannot be scored from the names and are counted '
                  'apart. Many "elsewhere" links would mean false matches the precision column cannot see.']
        out['known_control'] = dict(dir=str(args.known_dir), order=order, table=tk)

    ratio = operating_ratio(tables)
    lines += ['', f'**Operating ratio: {ratio}**' if ratio else
              f'⛔ **No ratio reaches precision {PREC_BAR} on every control. Edge matching is not reliable here; '
              'stop.**']
    out['ratio'] = ratio
    if ratio is None:
        out['feasible'] = False
        write_out(args.md, args.json, lines, out)
        return 1

    # ---- the real tiles: target + pool
    paths, E, shape = load_edges(target + pool)
    tgt = set(target)
    nt = sum(1 for p in paths if p in tgt)
    tset = set(range(nt))                      # load_edges keeps order, target first
    Dh, Dv = pair_scores(E, 'r', 'l'), pair_scores(E, 'b', 't')
    lh, lv = links_at(Dh, ratio), links_at(Dv, ratio)
    comp, pos, coll, sq_ok, sq_bad = assemble(lh, lv, len(paths))
    sides = np.zeros(len(paths), int)
    for a, b in lh.items():
        sides[a] += 1
        sides[b] += 1
    for a, b in lv.items():
        sides[a] += 1
        sides[b] += 1
    # full 3x3 neighbourhood: all 8 grid neighbours occupied in the same component
    cells = {(comp[i],) + pos[i]: i for i in comp}
    full8 = [i for i in tset if i in comp and all((comp[i], pos[i][0] + dx, pos[i][1] + dy) in cells
                                                  for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0))]
    four = int((sides[:nt] == 4).sum())
    in2x2 = [i for i in tset if i in comp and any(
        all((comp[i], pos[i][0] + ox + dx, pos[i][1] + oy + dy) in cells for dx in (0, 1) for dy in (0, 1))
        for ox in (-1, 0) for oy in (-1, 0))]
    sq_cons = sq_ok / max(sq_ok + sq_bad, 1)
    is_t = lambda i: i < nt  # noqa: E731
    cross_split = sum(is_t(a) != is_t(b) for a, b in list(lh.items()) + list(lv.items()))
    comp_split = {}
    for i, k in comp.items():
        t, p = comp_split.get(k, (0, 0))
        comp_split[k] = (t + is_t(i), p + (not is_t(i)))
    mixed = sorted(((t, p) for t, p in comp_split.values() if t and p), key=lambda x: -(x[0] + x[1]))
    sizes = sorted((sum(1 for c in comp.values() if c == k) for k in set(comp.values())), reverse=True)
    stem_id = lambda p: int(re.sub(r'\D', '', p.stem) or -1)  # noqa: E731
    dh = [stem_id(paths[b]) - stem_id(paths[a]) for a, b in lh.items()]
    dv = [stem_id(paths[b]) - stem_id(paths[a]) for a, b in lv.items()]
    common = lambda d: ', '.join(f'{k:+d} ×{v}' for k, v in  # noqa: E731
                                 sorted(zip(*np.unique(d, return_counts=True)), key=lambda kv: -kv[1])[:5]) if d else '—'
    feasible = len(in2x2) / nt >= 0.5 and sq_cons >= 0.99
    lines += ['', f'## The real tiles — {len(paths)} loaded ({nt} target), tile shape {shape}', '',
              f'- links accepted: {len(lh)} horizontal, {len(lv)} vertical',
              f'- target tiles by number of side links: ' +
              ', '.join(f'{k}: {int((sides[:nt] == k).sum())}' for k in range(5)),
              f'- ⭐ target tiles inside a complete 2×2 block (a 2× window fits, shifted inward): '
              f'**{len(in2x2)} / {nt} ({len(in2x2) / nt:.1%})**',
              f'- target tiles with all 4 side links: {four} ({four / nt:.1%})',
              f'- target tiles with a full 3×3 neighbourhood (needed for a 3072 window; a 2048 window centred '
              f'on the tile needs it too): **{len(full8)} ({len(full8) / nt:.1%})**',
              f'- closed 2×2 squares: {sq_ok} consistent, {sq_bad} conflicting ({sq_cons:.1%}); placement '
              f'collisions {coll}',
              f'- components: {len(sizes)}; largest {sizes[:8]}',
              f'- links between a target tile and a pool tile: {cross_split}; components mixing both '
              f'(target, pool): {mixed[:8] if mixed else "none"}',
              f'- edges refused as no-data or flat: {int(featureless(E["r1"]).sum() + featureless(E["l1"]).sum() + featureless(E["b1"]).sum() + featureless(E["t1"]).sum())} of {4 * len(paths)}',
              f'- id difference of horizontal links (B − A): {common(dh)}',
              f'- id difference of vertical links: {common(dv)}', '',
              '## Verdict', '',
              ('✅ FEASIBLE: ' if feasible else '⛔ NOT FEASIBLE by the fixed rule: ') +
              f'{len(in2x2) / nt:.0%} of target tiles sit in a complete 2×2 block, squares {sq_cons:.0%} consistent.',
              '', '⚠️ Look at the mosaics before trusting this: a wrong but self-consistent assembly is possible '
              'in repetitive terrain (fields, water).' if args.mosaic_dir else '']
    out.update(n_loaded=len(paths), links_h=len(lh), links_v=len(lv), four_sides=four, full8=len(full8),
               in_2x2=len(in2x2), cross_split_links=cross_split, mixed_components=mixed,
               squares_ok=sq_ok, squares_bad=sq_bad, collisions=coll, components=sizes[:50], feasible=bool(feasible))
    if args.map_out:
        m = {paths[i].name: dict(component=int(comp[i]), gx=int(pos[i][0]), gy=int(pos[i][1]),
                                 split='target' if i < nt else 'pool') for i in comp}
        Path(args.map_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.map_out).write_text(json.dumps(m))
    if args.mosaic_dir:
        Image = _pil()
        md = Path(args.mosaic_dir)
        md.mkdir(parents=True, exist_ok=True)
        big = sorted(set(comp.values()), key=lambda k: -sum(1 for c in comp.values() if c == k))[:args.mosaics]
        for k in big:
            mem = [i for i in comp if comp[i] == k]
            xs = [pos[i][0] for i in mem]
            ys = [pos[i][1] for i in mem]
            s = args.mosaic_px
            canvas = Image.new('RGB', ((max(xs) - min(xs) + 1) * s, (max(ys) - min(ys) + 1) * s), (255, 0, 255))
            for i in mem:
                t = Image.open(paths[i]).convert('RGB').resize((s, s))
                canvas.paste(t, ((pos[i][0] - min(xs)) * s, (pos[i][1] - min(ys)) * s))
            canvas.save(md / f'component_{k}_{len(mem)}tiles.jpg', quality=85)
        lines.append(f'Mosaics of the {len(big)} largest components (magenta = no tile): `{md}`')
    lines.append(f'\n({time.time() - t0:.0f} s)')
    write_out(args.md, args.json, lines, out)
    return 0


# =========================================================== synthetic gate
def cmd_selftest(args):
    rng = np.random.default_rng(0)

    def gaussian_filter(x, sigma):           # numpy-only (FFT), so the gate needs no scipy
        fy = np.fft.fftfreq(x.shape[0])[:, None]
        fx = np.fft.fftfreq(x.shape[1])[None, :]
        g = np.exp(-2 * (np.pi * sigma) ** 2 * (fy ** 2 + fx ** 2))
        return np.real(np.fft.ifft2(np.fft.fft2(x) * g))
    # a smooth "scene" with texture, cut into a 6x5 grid of 64px tiles, shuffled
    H, W, T = 5 * 64, 6 * 64, 64
    # generated on a larger torus and cropped, so the FFT blur's wrap-around leaves no true seam
    img = np.stack([gaussian_filter(rng.normal(size=(2 * H, 2 * W)), 4)[:H, :W] for _ in range(3)], -1)
    img = img / img.std() + 0.1 * rng.normal(size=img.shape)       # smooth scene, mild pixel noise
    img = np.clip(128 + 40 * img, 0, 255).astype(np.uint8)
    tiles = [(y, x) for y in range(H // T) for x in range(W // T)]
    perm = rng.permutation(len(tiles))
    order = [tiles[i] for i in perm]
    E = {k: np.stack([edges(img[y * T:(y + 1) * T, x * T:(x + 1) * T])[k] for (y, x) in order])
         for k in ('r1', 'r2', 'l1', 'l2', 'b1', 'b2', 't1', 't2')}
    where = {t: i for i, t in enumerate(order)}
    th = {i: where[(y, x + 1)] for i, (y, x) in enumerate(order) if (y, x + 1) in where}
    tv = {i: where[(y + 1, x)] for i, (y, x) in enumerate(order) if (y + 1, x) in where}
    tab = score_truth(pair_scores(E, 'r', 'l'), pair_scores(E, 'b', 't'), th, tv)
    for r in tab:
        print(f'  ratio {r["ratio"]}: accepted {r["accepted"]}, precision {r["precision"]:.3f}, recall {r["recall"]:.3f}')
    best = next(r for r in tab if r['ratio'] == 0.5)
    assert best['precision'] >= 0.99 and best['recall'] >= 0.8, best
    lh, lv = links_at(pair_scores(E, 'r', 'l'), 0.5), links_at(pair_scores(E, 'b', 't'), 0.5)
    comp, pos, coll, ok, bad = assemble(lh, lv, len(order))
    assert coll == 0 and bad == 0 and ok > 0, (coll, ok, bad)
    # random noise tiles must not link (no structure)
    Z = {k: rng.normal(size=v.shape).astype(np.float32) * 40 for k, v in E.items()}
    zr = score_truth(pair_scores(Z, 'r', 'l'), pair_scores(Z, 'b', 't'), {}, {})
    acc = next(r for r in zr if r['ratio'] == 0.5)['accepted']
    print(f'  pure noise: {acc} links accepted at ratio 0.5')
    assert acc <= 0.05 * len(order), acc
    # iSAID grid: reproduces the converter on a 1000 x 1500 image, and a small image gives one patch
    b, Hp, Wp = isaid_grid(1000, 1500)
    assert (Hp, Wp) == (1000, 1500) and (0, 896, 0, 896) in b and (104, 1000, 604, 1500) in b, b
    assert isaid_grid(500, 600)[0] == [(0, 896, 0, 896)]
    room, fits = context_room((0, 896, 0, 896), 500, 600, 1408)
    assert room == 0 and not fits
    room, fits = context_room((512, 1408, 512, 1408), 3000, 3000, 1408)
    assert fits and abs(room - (1408 ** 2 - 896 ** 2) / 1408 ** 2) < 1e-9
    # two unrelated scenes with black no-data edges must not link through them
    blk = {k: np.full((4, v.shape[1]), -128.0, np.float32) for k, v in E.items()}
    blk = {k: np.concatenate([blk[k][:, :], rng.normal(size=(4, v.shape[1])).astype(np.float32) * 40])
           for k, v in E.items()}
    Db = pair_scores(blk, 'r', 'l')
    assert np.isinf(Db[:4]).all() and np.isinf(Db[:, :4]).all(), 'black edges must be refused'
    print('  black no-data edges: refused')
    print('SELFTEST PASS')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('isaid')
    s.add_argument('--raw-masks', required=True, help='full-image iSAID masks (*_instance_color_RGB.png)')
    s.add_argument('--patch-dir', default='', help='mmseg-converted ann_dir/val, if present')
    s.add_argument('--img-dir', default='', help='mmseg-converted img_dir/val, if present')
    s.add_argument('--raw-images', default='', help='DOTA-v1.0 val images, if present')
    s.add_argument('--patch', type=int, default=896)
    s.add_argument('--overlap', type=int, default=384)
    s.add_argument('--windows', default='1408,1792', help='context window sides to test')
    s.add_argument('--min-room', type=float, default=0.25,
                   help='a patch "has context" if at least this share of its window is real image outside it')
    s.add_argument('--check-sources', type=int, default=20)
    s.add_argument('--md', default='')
    s.add_argument('--json', default='')
    j = sub.add_parser('jigsaw')
    j.add_argument('--target', required=True, help='the evaluated split, e.g. ~/data/loveda/img_dir/val')
    j.add_argument('--pool', default='', help='comma-separated extra dirs used only as context (train, test)')
    j.add_argument('--known-dir', default='', help='a dataset with boxes in its names (Potsdam img_dir/val)')
    j.add_argument('--known-limit', type=int, default=0)
    j.add_argument('--quadrants', type=int, default=400)
    j.add_argument('--seed', type=int, default=0)
    j.add_argument('--map-out', default='', help='write {tile: component, gx, gy}')
    j.add_argument('--mosaic-dir', default='')
    j.add_argument('--mosaics', type=int, default=4)
    j.add_argument('--mosaic-px', type=int, default=128)
    j.add_argument('--md', default='')
    j.add_argument('--json', default='')
    sub.add_parser('selftest')
    args = ap.parse_args()
    return {'isaid': cmd_isaid, 'jigsaw': cmd_jigsaw, 'selftest': cmd_selftest}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
