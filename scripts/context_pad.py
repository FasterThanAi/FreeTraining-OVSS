"""Context padding: give each tile its real neighbourhood, score only the tile. No labels used
to decide anything, no calibration.

Pre-registration: prereg/predict_context_padding.md

Potsdam and Vaihingen tiles are 512x512 crops of large orthophotos, and SAM 3 resizes every
input to 1008x1008, so today each tile is UPSAMPLED ~2x. Three arms, same tiles, same model,
same config; only the image handed to the model changes:

  a  the tile itself                                   (the published pipeline)
  b  the tile, mirror-padded to W x W                  (scale changes, no new content)
  c  the W x W window of the REAL orthophoto around it (scale changes AND real context)

The prediction is cropped back to the tile, so exactly the same pixels are scored in every
arm.  c - b is the value of context alone; b - a the value of scale alone.

Tile names from mmseg's ISPRS converters end in four integers, the tile's box in the source
image: Potsdam '2_13_5488_3072_6000_3584', Vaihingen 'area1_0_0_512_512'. Whatever precedes
them names the source image. The x/y order is not assumed: both are tried and the one under
which overlapping edge tiles agree pixel for pixel is used (the check is printed).

    # in ~/SegEarth-OV-3 (GPU). Windows are built in memory, written to a temp file for the
    # segmentor (which re-opens the image from disk), and deleted: nothing is stored.
    python ~/FreeTraining-OVSS/scripts/context_pad.py run --config configs/cfg_potsdam.py \\
        --arms a,b,c --out ~/outputs/ctx_potsdam
    # CPU, anywhere the outputs are:
    python ~/FreeTraining-OVSS/scripts/context_pad.py report --out ~/outputs/ctx_potsdam \\
        --md results/context/potsdam.md
    # optional end-to-end check with the unmodified eval.py (writes the windows, ~5 GB/arm):
    python ~/FreeTraining-OVSS/scripts/context_pad.py materialize --config configs/cfg_potsdam.py \\
        --arm c --data-out ~/data/potsdam_ctx_c --cfg-out configs/cfg_potsdam_ctx_c.py
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

EXTS = ('.png', '.tif', '.jpg')
BOX = re.compile(r'^(.*)_(\d+)_(\d+)_(\d+)_(\d+)$')
CATCH_ALL = ('clutter', 'background', 'clutter,background')


# ------------------------------------------------------------------ geometry (pure numpy)
def parse(stem):
    m = BOX.match(stem)
    if not m:
        raise SystemExit(f'⛔ tile name {stem!r} does not end in a 4-integer box')
    return m.group(1), tuple(int(v) for v in m.groups()[1:])


def boxes_for(stems, order):
    """order 'xy': name box is (x0, y0, x1, y1); 'yx': (y0, x0, y1, x1). Returns (x0,y0,x1,y1)."""
    out = {}
    for s in stems:
        area, (p, q, r, t) = parse(s)
        out[s] = (area, (p, q, r, t) if order == 'xy' else (q, p, t, r))
    return out


def paste(area_tiles, load):
    """area_tiles: [(stem, (x0,y0,x1,y1))]. load(stem) -> array (h, w[, c]).
    Returns (canvas, covered, n_overlap_px, n_disagree_px)."""
    W = max(b[2] for _, b in area_tiles)
    H = max(b[3] for _, b in area_tiles)
    first = load(area_tiles[0][0])
    canvas = np.zeros((H, W) + first.shape[2:], first.dtype)
    covered = np.zeros((H, W), bool)
    n_ov = n_dis = 0
    for s, (x0, y0, x1, y1) in area_tiles:
        a = first if s == area_tiles[0][0] else load(s)
        if a.shape[:2] != (y1 - y0, x1 - x0):
            return None
        cv, cov = canvas[y0:y1, x0:x1], covered[y0:y1, x0:x1]
        if cov.any():
            same = (cv == a) if a.ndim == 2 else (cv == a).all(-1)
            n_ov += int(cov.sum())
            n_dis += int((cov & ~same).sum())
        cv[...] = a
        cov[...] = True
    return canvas, covered, n_ov, n_dis


def window(box, area_hw, W):
    """The W x W window centred on the tile, shifted to stay inside the source image.
    Returns (wx0, wy0, ww, wh, ox, oy): window origin and size, tile offset inside it."""
    x0, y0, x1, y1 = box
    AH, AW = area_hw
    ww, wh = min(W, AW), min(W, AH)
    wx0 = int(np.clip((x0 + x1) // 2 - ww // 2, 0, AW - ww))
    wy0 = int(np.clip((y0 + y1) // 2 - wh // 2, 0, AH - wh))
    wx0 = min(wx0, x0)                       # the tile must lie inside the window
    wy0 = min(wy0, y0)
    wx0 = max(wx0, x1 - ww)
    wy0 = max(wy0, y1 - wh)
    return wx0, wy0, ww, wh, x0 - wx0, y0 - wy0


def arm_image(arm, tile, canvas, win, donor=None):
    """a tile | b mirror-padded | c real window | f flat-filled | e WRONG context.
    Every arm except a puts the tile at the same offset (ox, oy) inside a ww x wh frame."""
    wx0, wy0, ww, wh, ox, oy = win
    th, tw = tile.shape[:2]
    if arm == 'a':
        return tile
    if arm == 'c':
        return canvas[wy0:wy0 + wh, wx0:wx0 + ww]
    if arm == 'b':
        pad = ((oy, wh - th - oy), (ox, ww - tw - ox)) + ((0, 0),) * (tile.ndim - 2)
        return np.pad(tile, pad, mode='symmetric')
    if arm == 'f':                    # the source image's mean colour: scale, no structure
        mean = canvas.reshape(-1, *canvas.shape[2:]).mean(0)
        frame = np.empty((wh, ww) + tile.shape[2:], tile.dtype)
        frame[...] = np.round(mean).astype(tile.dtype)
    elif arm == 'e':                  # real imagery, but from a DIFFERENT source image
        DH, DW = donor.shape[:2]
        if DH < wh or DW < ww:
            raise SystemExit(f'⛔ donor image {donor.shape[:2]} smaller than the window')
        dx0, dy0 = min(wx0, DW - ww), min(wy0, DH - wh)
        frame = donor[dy0:dy0 + wh, dx0:dx0 + ww].copy()
    else:
        raise ValueError(arm)
    frame[oy:oy + th, ox:ox + tw] = tile
    return frame


def choose_order(stems, load_img, log):
    """Try both box orders; keep the one under which overlapping tiles agree and cover fully."""
    res = {}
    for order in ('xy', 'yx'):
        bx = boxes_for(stems, order)
        areas = {}
        for s, (a, b) in bx.items():
            areas.setdefault(a, []).append((s, b))
        ok, ov, dis = True, 0, 0
        for a, tl in sorted(areas.items())[:3]:           # three source images suffice
            r = paste(tl, load_img)
            if r is None:
                ok = False
                break
            _, cov, o, d = r
            ok &= bool(cov.all())
            ov, dis = ov + o, dis + d
        res[order] = (ok and dis == 0 and ov > 0, ov, dis)
        log(f'  box order {order}: shapes/coverage ok={ok}, overlapping px {ov}, disagreeing {dis}')
    good = [o for o, (g, _, _) in res.items() if g]
    if len(good) != 1:
        raise SystemExit(f'⛔ cannot decide the box order unambiguously: {res}')
    return good[0]


# ------------------------------------------------------------------ metrics (pure numpy)
def ious(conf):
    tp = np.diag(conf).astype(float)
    un = conf.sum(0) + conf.sum(1) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(un > 0, 100 * tp / un, np.nan)


def miou(conf, keep=None):
    v = ious(conf)
    if keep is not None:
        v = v[keep]
    return float(np.nanmean(v))


def confusion(gt, pred, nc):
    m = gt < nc
    return np.bincount(nc * gt[m].astype(np.int64) + pred[m], minlength=nc * nc).reshape(nc, nc)


def gt_from_raw(raw, rzl, nc):
    """mmseg's reduce_zero_label: raw 0 -> ignore, k -> k-1. Ignore is returned as nc."""
    g = raw.astype(np.int64)
    if rzl:
        g = np.where(g == 0, nc, g - 1)
    g[(g < 0) | (g >= nc)] = nc
    return g


# ------------------------------------------------------------------ the arm loop (injectable)
def process(stems, img_dir, ann_dir, ext, aext, arms, W, rzl, nc, infer, out, log, order=None):
    """infer(image_array) -> (H, W) int prediction. Writes out/<arm>/<area>.npz (confusion)."""
    from PIL import Image
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}'))
    order = order or choose_order(stems, load_img, log)
    bx = boxes_for(stems, order)
    areas = {}
    for s, (a, b) in bx.items():
        areas.setdefault(a, []).append((s, b))
    names = sorted(areas)
    dims = {a: (max(b[3] for _, b in t), max(b[2] for _, b in t)) for a, t in areas.items()}
    donor_of = {}                     # arm e: the next source image (cyclic) that fits the window
    for i, a in enumerate(names):
        need = (min(W, dims[a][0]), min(W, dims[a][1]))
        for k in range(1, len(names)):
            d = names[(i + k) % len(names)]
            if dims[d][0] >= need[0] and dims[d][1] >= need[1]:
                donor_of[a] = d
                break
    meta = dict(order=order, window=W, arms=arms, areas={a: len(t) for a, t in areas.items()},
                donor_of=donor_of)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    t0, done = time.time(), 0
    for area, tl in sorted(areas.items()):
        todo = [a for a in arms if not (out / a / f'{area}.npz').exists()]
        if not todo:
            done += len(tl)
            continue
        canvas, cov, _, dis = paste(tl, load_img)
        if not cov.all() or dis:
            raise SystemExit(f'⛔ {area}: tiles do not reassemble cleanly '
                             f'(covered {cov.mean():.4f}, disagreeing px {dis})')
        donor = None
        if 'e' in todo:
            if area not in donor_of:
                raise SystemExit(f'⛔ arm e: no other source image is large enough for {area}')
            donor, dcov, _, _ = paste(areas[donor_of[area]], load_img)
            if not dcov.all():
                raise SystemExit(f'⛔ donor {donor_of[area]} does not reassemble')
        conf = {a: np.zeros((nc, nc), np.int64) for a in todo}
        for s, b in tl:
            tile = load_img(s)
            gt = gt_from_raw(np.array(Image.open(ann_dir / f'{s}{aext}')), rzl, nc)
            win = window(b, canvas.shape[:2], W)
            _, _, _, _, ox, oy = win
            for a in todo:
                img = arm_image(a, tile, canvas, win, donor)
                p = np.asarray(infer(img))
                if a != 'a':
                    p = p[oy:oy + tile.shape[0], ox:ox + tile.shape[1]]
                if p.shape != gt.shape:
                    raise SystemExit(f'⛔ {s} arm {a}: prediction {p.shape} vs label {gt.shape}')
                conf[a] += confusion(gt, p.astype(np.int64), nc)
            done += 1
        for a in todo:
            (out / a).mkdir(exist_ok=True)
            np.savez(out / a / f'{area}.npz', conf=conf[a])
        el = time.time() - t0
        log(f'  {area}: {len(tl)} tiles  [{done}/{len(stems)}, {el / 60:.1f} min]')
    return order


# ------------------------------------------------------------------ subcommands
def dataset(config):
    from mmengine.config import Config
    ds = Config.fromfile(config).test_dataloader['dataset']
    root = Path(ds['data_root']).expanduser()
    img_dir, ann_dir = root / ds['data_prefix']['img_path'], root / ds['data_prefix']['seg_map_path']
    ext = next(e for e in EXTS if any(img_dir.glob(f'*{e}')))
    aext = next((e for e in EXTS if any(ann_dir.glob(f'*{e}'))), ext)
    stems = sorted(p.stem for p in img_dir.glob(f'*{ext}'))
    return stems, img_dir, ann_dir, ext, aext, ds.get('reduce_zero_label', True)


def class_names(config):
    """One class per LINE of the config's prompt file; commas separate synonyms of that class
    (`building,house` is one class). The first synonym names it. No fallback: refuse instead.
    SegEarth-OV3 configs call the file `classname_path`; SegEarth-OV (CLIP) configs `name_path`."""
    from mmengine.config import Config
    m = Config.fromfile(config).model
    keys = [k for k in ('classname_path', 'name_path') if m.get(k)]
    path = m.get(keys[0]) if keys else None
    if not path or not Path(path).is_file():
        raise SystemExit(f'⛔ cannot read the class list: {keys[0] if keys else "classname_path / name_path"}='
                         f'{path!r} from {config} (config paths are relative: run from the clone that owns '
                         f'the config, ~/SegEarth-OV-3 or ~/SegEarth-OV)')
    names = [l.split(',')[0].strip() for l in Path(path).read_text().splitlines() if l.strip()]
    if not names:
        raise SystemExit(f'⛔ {path} is empty')
    return names


def cmd_run(args):
    sys.path.insert(0, os.getcwd())
    import segearthov3_segmentor  # noqa: F401
    import custom_datasets        # noqa: F401
    import custom_transforms      # noqa: F401
    from PIL import Image
    from mmseg.apis import init_model, inference_model

    stems, img_dir, ann_dir, ext, aext, rzl = dataset(args.config)
    if args.areas:                                     # smoke test: whole source images only
        keep = sorted({parse(x)[0] for x in stems})[:args.areas]
        stems = [x for x in stems if parse(x)[0] in keep]
    classes = class_names(args.config)
    model = init_model(args.config, device='cuda')
    nc = len(classes)
    out = Path(args.out).expanduser()
    tmpd = Path(tempfile.mkdtemp(prefix='ctxpad_'))
    tmp = tmpd / f'window{ext if ext != ".jpg" else ".png"}'

    def infer(img):
        Image.fromarray(img).save(tmp)                 # lossless; the segmentor re-opens it
        r = inference_model(model, str(tmp))
        return r.pred_sem_seg.data[0].cpu().numpy()

    print(f'{len(stems)} tiles, {nc} classes {classes}, reduce_zero_label={rzl}, '
          f'window {args.window}, arms {args.arms}')
    process(stems, img_dir, ann_dir, ext, aext, args.arms.split(','), args.window, rzl, nc,
            infer, out, print)
    meta = json.loads((out / 'meta.json').read_text())
    meta.update(classes=classes, config=args.config, n_tiles=len(stems))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    tmp.unlink(missing_ok=True)
    tmpd.rmdir()
    print('done. Next: context_pad.py report --out', out)


def load_arm(out, arm):
    return {f.stem: np.load(f)['conf'] for f in sorted((out / arm).glob('*.npz'))}


def cmd_report(args):
    out = Path(args.out).expanduser()
    meta = json.loads((out / 'meta.json').read_text())
    classes = meta['classes']
    nc = len(classes)
    bg = [i for i, c in enumerate(classes) if c.lower() in CATCH_ALL]
    keep = [i for i in range(nc) if i not in bg]
    arms = [a for a in ('a', 'b', 'c', 'e', 'f') if (out / a).is_dir()]
    per = {a: load_arm(out, a) for a in arms}
    areas = sorted(set.intersection(*(set(v) for v in per.values())))
    if not areas:
        raise SystemExit('⛔ no area finished in every arm')
    tot = {a: sum(per[a][k] for k in areas) for a in arms}
    lines = []
    log = lambda s='': (print(s), lines.append(s))
    log(f"# Context padding: {out.name}\n")
    log(f"{len(areas)} source images, window {meta['window']}, box order {meta['order']}, "
        f"catch-all {[classes[i] for i in bg]}.\n")
    log('| arm | mIoU | catch-all-excluded |')
    log('|---|---|---|')
    name = dict(a='a  the tile (published)', b='b  tile, mirror-padded', c='c  real context',
                e='e  WRONG context (another image)', f='f  tile, flat mean-colour fill')
    res = {}
    for a in arms:
        res[a] = (miou(tot[a]), miou(tot[a], keep))
        log(f'| {name[a]} | {res[a][0]:.2f} | {res[a][1]:.2f} |')
    rng = np.random.default_rng(0)
    pairs = [(x, y) for x, y in (('c', 'a'), ('c', 'b'), ('b', 'a'), ('c', 'e'), ('e', 'f'),
                                 ('f', 'a'), ('c', 'f')) if x in arms and y in arms]
    log('\n| comparison | Δ mIoU | Δ excluded | 95% CI (bootstrap over source images) | '
        'images where it wins |')
    log('|---|---|---|---|---|')
    deltas = {}
    for x, y in pairs:
        d = res[x][0] - res[y][0]
        de = res[x][1] - res[y][1]
        bs = []
        for _ in range(2000):
            idx = rng.integers(0, len(areas), len(areas))
            cx = sum(per[x][areas[i]] for i in idx)
            cy = sum(per[y][areas[i]] for i in idx)
            bs.append(miou(cx) - miou(cy))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        wins = sum(miou(per[x][k]) > miou(per[y][k]) for k in areas)
        deltas[f'{x}-{y}'] = dict(full=d, excl=de, ci=[float(lo), float(hi)], wins=int(wins),
                                  n=len(areas))
        log(f'| {x} − {y} | **{d:+.2f}** | {de:+.2f} | [{lo:+.2f}, {hi:+.2f}] | '
            f'{wins}/{len(areas)} |')
    log('\n| class | ' + ' | '.join(arms) + ' | ' + ' | '.join(f'{x} − {y}' for x, y in pairs) + ' |')
    log('|---|' + '---|' * (len(arms) + len(pairs)))
    iou = {a: ious(tot[a]) for a in arms}
    for c in range(nc):
        log(f'| {classes[c]} | ' + ' | '.join(f'{iou[a][c]:.2f}' for a in arms) + ' | '
            + ' | '.join(f'{iou[x][c] - iou[y][c]:+.2f}' for x, y in pairs) + ' |')
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(lines) + '\n')
        Path(args.md).with_suffix('.json').write_text(json.dumps(dict(
            miou={a: res[a] for a in arms}, deltas=deltas, classes=classes,
            iou={a: iou[a].tolist() for a in arms}, areas=areas, meta=meta), indent=1))


def cmd_materialize(args):
    """Write one arm's windows + labels (ignore outside the tile) and a config for eval.py."""
    from PIL import Image
    stems, img_dir, ann_dir, ext, aext, rzl = dataset(args.config)
    if args.split != 'val':
        # another split of the same dataset (e.g. Vaihingen's 344 TRAIN tiles, where the
        # levers are fitted): same layout as the config's split, with 'val' replaced
        swap = lambda p: Path(str(p).replace('/val', f'/{args.split}'))
        img_dir, ann_dir = swap(img_dir), swap(ann_dir)
        if not img_dir.is_dir() or not ann_dir.is_dir():
            raise SystemExit(f'⛔ no {args.split} split at {img_dir} / {ann_dir}')
        stems = sorted(p.stem for p in img_dir.glob(f'*{ext}'))
    ignore = 0 if rzl else 255
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}'))
    order = choose_order(stems, load_img, print)
    bx = boxes_for(stems, order)
    areas = {}
    for s, (a, b) in bx.items():
        areas.setdefault(a, []).append((s, b))
    d = Path(args.data_out).expanduser()
    sp = args.split
    (d / 'img_dir' / sp).mkdir(parents=True, exist_ok=True)
    (d / 'ann_dir' / sp).mkdir(parents=True, exist_ok=True)
    for area, tl in sorted(areas.items()):
        canvas, cov, _, dis = paste(tl, load_img)
        if not cov.all() or dis:
            raise SystemExit(f'⛔ {area} does not reassemble')
        for s, b in tl:
            win = window(b, canvas.shape[:2], args.window)
            _, _, ww, wh, ox, oy = win
            tile = load_img(s)
            Image.fromarray(arm_image(args.arm, tile, canvas, win)).save(d / 'img_dir' / sp / f'{s}.png')
            lab = np.array(Image.open(ann_dir / f'{s}{aext}'))
            full = np.full((wh, ww), ignore, lab.dtype)
            full[oy:oy + lab.shape[0], ox:ox + lab.shape[1]] = lab
            Image.fromarray(full).save(d / 'ann_dir' / sp / f'{s}.png')
        print(f'  {area}: {len(tl)} windows')
    base = Path(args.config).name
    if not args.cfg_out:
        print(f'wrote {len(stems)} {sp} windows to {d} (no config requested)')
        return
    Path(args.cfg_out).write_text(
        f"# GENERATED by scripts/context_pad.py materialize (arm {args.arm}, window {args.window}).\n"
        f"# Labels are IGNORE outside the tile, so eval.py scores exactly the published tiles.\n"
        f"_base_ = './{base}'\n\n"
        f"# top-level too: measure_discard_rate.py checks it against --img-dir\n"
        f"data_root = '{d}'\n"
        f"test_dataloader = dict(dataset=dict(data_root='{d}', data_prefix=dict(\n"
        f"    img_path='img_dir/val', seg_map_path='ann_dir/val')))\n")
    print(f'wrote {len(stems)} windows to {d} and {args.cfg_out}.  Run: python eval.py {args.cfg_out}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--arms', default='a,b,c')
    r.add_argument('--window', type=int, default=1024)
    r.add_argument('--out', required=True)
    r.add_argument('--areas', type=int, default=0,
                   help='smoke test: only the first n source images (whole, so they reassemble)')
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    p.add_argument('--md', default=None)
    m = sub.add_parser('materialize')
    m.add_argument('--config', required=True)
    m.add_argument('--arm', choices=('b', 'c'), default='c')
    m.add_argument('--window', type=int, default=1024)
    m.add_argument('--data-out', required=True)
    m.add_argument('--cfg-out', default=None, help='write an eval.py config for these windows')
    m.add_argument('--split', default='val',
                   help="which split's tiles to window (the config's split is 'val')")
    args = ap.parse_args()
    dict(run=cmd_run, report=cmd_report, materialize=cmd_materialize)[args.cmd](args)


if __name__ == '__main__':
    main()
