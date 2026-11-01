"""Cut GID (Gaofen-2, 5 classes) into 1024 tiles exactly as SegEarth-OV3's converter does. prereg/predict_gid.md §1a.

SegEarth-OV-3/tools/dataset_converters/gid.py (read 1 Nov 2026) fixes the evaluation set: the 30 images in its
TEST_IMAGES, bands [1, 2, 3] of the 8-bit NirRGB GeoTIFF, the index mask unchanged, 1024 windows at stride 1024 with
the last row/column shifted back. This script reproduces it, and adds what the pre-registration needs and the
converter does not do:

  --split train   the calibration split: labelled images NOT in TEST_IMAGES, sorted, every --every-th (default 4)
  colour masks    the older GID layout ships RGB label tifs; they are mapped to indices through GID5Dataset's palette,
                  and any pixel outside the palette is fatal
  --upstream F    gate P0: import their converter and check that its test list, window coordinates, band extraction
                  and mask reading equal ours on the first image, pixel for pixel
  manifest.json   per image: size, window count, class histogram (gates P1-P3)

  python scripts/gid_prepare.py --gid-root ~/data/GID --split test --out ~/data/gid_prepared/test \
      --upstream ~/SegEarth-OV-3/tools/dataset_converters/gid.py
  python scripts/gid_prepare.py --gid-root ~/data/GID --split train --out ~/data/gid_prepared/train
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None          # GID images are 6800 x 7200; PIL's bomb check would refuse them

# verbatim from SegEarth-OV-3/tools/dataset_converters/gid.py
TEST_IMAGES = {
    "GF2_PMS1__L1A0001064454-MSS1.tif", "GF2_PMS1__L1A0001118839-MSS1.tif", "GF2_PMS1__L1A0001344822-MSS1.tif",
    "GF2_PMS1__L1A0001348919-MSS1.tif", "GF2_PMS1__L1A0001366278-MSS1.tif", "GF2_PMS1__L1A0001366284-MSS1.tif",
    "GF2_PMS1__L1A0001395956-MSS1.tif", "GF2_PMS1__L1A0001432972-MSS1.tif", "GF2_PMS1__L1A0001670888-MSS1.tif",
    "GF2_PMS1__L1A0001680857-MSS1.tif", "GF2_PMS1__L1A0001680858-MSS1.tif", "GF2_PMS1__L1A0001757429-MSS1.tif",
    "GF2_PMS1__L1A0001765574-MSS1.tif", "GF2_PMS2__L1A0000607677-MSS2.tif", "GF2_PMS2__L1A0000607681-MSS2.tif",
    "GF2_PMS2__L1A0000718813-MSS2.tif", "GF2_PMS2__L1A0001038935-MSS2.tif", "GF2_PMS2__L1A0001038936-MSS2.tif",
    "GF2_PMS2__L1A0001119060-MSS2.tif", "GF2_PMS2__L1A0001367840-MSS2.tif", "GF2_PMS2__L1A0001378491-MSS2.tif",
    "GF2_PMS2__L1A0001378501-MSS2.tif", "GF2_PMS2__L1A0001396036-MSS2.tif", "GF2_PMS2__L1A0001396037-MSS2.tif",
    "GF2_PMS2__L1A0001416129-MSS2.tif", "GF2_PMS2__L1A0001471436-MSS2.tif", "GF2_PMS2__L1A0001517494-MSS2.tif",
    "GF2_PMS2__L1A0001591676-MSS2.tif", "GF2_PMS2__L1A0001787564-MSS2.tif", "GF2_PMS2__L1A0001821754-MSS2.tif",
}
CLASSES = ('unlabeled', 'built-up', 'farmland', 'forest', 'meadow', 'water')
PALETTE = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 255, 255), (255, 255, 0), (0, 0, 255)]
IMG_DIRS = ('Image__8bit_NirRGB', 'image_NirRGB')
MASK_DIRS = ('Annotation__index', 'label_5classes', 'Annotation__color')


def read_rgb(p):
    """Their read_nirrgb_tif_extract_rgb: bands [1, 2, 3] of the 4-band tif."""
    arr = np.array(Image.open(str(p)))
    if arr.ndim != 3 or arr.shape[2] < 4:
        raise SystemExit(f'⛔ P1: {p.name} has shape {arr.shape}; the protocol needs the 4-band 8-bit NirRGB tif')
    if arr.dtype != np.uint8:
        raise SystemExit(f'⛔ P1: {p.name} is {arr.dtype}; the protocol uses the 8-bit release')
    return arr[:, :, [1, 2, 3]]


def read_mask(p):
    """Index masks unchanged (their read_index_mask); colour masks through the GID5 palette."""
    m = np.array(Image.open(str(p)))
    if m.ndim == 2 or (m.ndim == 3 and np.array_equal(m[..., 0], m[..., 1]) and np.array_equal(m[..., 0], m[..., 2])
                       and m[..., 0].max() <= 5):
        idx = (m if m.ndim == 2 else m[..., 0]).astype(np.uint8)
        bad = np.setdiff1d(np.unique(idx), np.arange(6))
        if bad.size:
            raise SystemExit(f'⛔ P1: {p.name} holds index values {bad.tolist()} outside 0..5')
        return idx, 'index'
    rgb = m[..., :3].astype(np.int32)
    code = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    idx = np.full(code.shape, 255, np.uint8)
    for k, (r, g, b) in enumerate(PALETTE):
        idx[code == ((r << 16) | (g << 8) | b)] = k
    if (idx == 255).any():
        u = np.unique(code[idx == 255])[:5]
        raise SystemExit(f'⛔ P1: {p.name} holds colours outside the GID5 palette, e.g. '
                         f'{[((c >> 16) & 255, (c >> 8) & 255, c & 255) for c in u]}')
    return idx, 'colour'


def windows(h, w, patch, stride):
    """Their sliding_window_coords."""
    ys = list(range(0, max(h - patch + 1, 1), stride)) or [0]
    xs = list(range(0, max(w - patch + 1, 1), stride)) or [0]
    if ys[-1] != h - patch and h >= patch:
        ys.append(h - patch)
    if xs[-1] != w - patch and w >= patch:
        xs.append(w - patch)
    if h < patch:
        ys = [0]
    if w < patch:
        xs = [0]
    return [(y, min(y + patch, h), x, min(x + patch, w)) for y in ys for x in xs]


def pad(a, patch, val):
    out = np.full((patch, patch) + a.shape[2:], val, a.dtype)
    out[:a.shape[0], :a.shape[1]] = a
    return out


def find(root, names):
    for n in names:
        for d in [root / n] + sorted(root.glob(f'*/{n}')):
            if d.is_dir():
                return d
    return None


MASK_SUFFIXES = ('_5label.png', '_label.tif', '_label.png', '_5label.tif')


def mask_stems(mdir):
    """{image stem: mask path}, from the MASK directory alone (the split must not depend on what was downloaded)."""
    out = {}
    for p in sorted(mdir.iterdir()):
        for suf in MASK_SUFFIXES:
            if p.name.endswith(suf):
                out[p.name[:-len(suf)]] = p
                break
    if not out:
        raise SystemExit(f'⛔ P1: no mask named *{MASK_SUFFIXES} in {mdir}')
    return out


def needed(masks, every):
    """The pre-registered splits (prereg §1a): the 30 TEST_IMAGES, and every `every`-th labelled non-test image."""
    stems = sorted(masks)
    test = [s for s in stems if s + '.tif' in TEST_IMAGES]
    missing = sorted(TEST_IMAGES - {s + '.tif' for s in test})
    if missing:
        raise SystemExit(f'⛔ P1: {len(missing)} of the 30 test images have no mask, e.g. {missing[:3]}')
    train = [s for s in stems if s + '.tif' not in TEST_IMAGES][::every]
    if not train:
        raise SystemExit('⛔ no labelled non-test image for the calibration split')
    return dict(test=test, train=train)


def select(idir, masks, split, every):
    stems = needed(masks, every)[split]
    absent = [s + '.tif' for s in stems if not (idir / f'{s}.tif').is_file()]
    if absent:
        raise SystemExit(f'⛔ P1: {len(absent)} of the {len(stems)} {split} images are not in {idir}, e.g. {absent[:3]}. '
                         f'Download them (gid_prepare.py --list-needed FILE lists every image the run needs).')
    return [idir / f'{s}.tif' for s in stems]


def upstream_gate(path, first_img, first_mask, patch, stride):
    if importlib.util.find_spec('tqdm') is None:       # their module imports it only for a progress bar
        import types
        sys.modules['tqdm'] = types.SimpleNamespace(tqdm=lambda x, **k: x)
    spec = importlib.util.spec_from_file_location('gid_upstream', path)
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)
    if set(up.TEST_IMAGES) != TEST_IMAGES:
        raise SystemExit('⛔ P0: the converter\'s TEST_IMAGES differ from ours')
    a = up.read_nirrgb_tif_extract_rgb(first_img)
    b = read_rgb(first_img)
    if not np.array_equal(a, b):
        raise SystemExit('⛔ P0: band extraction differs from the converter\'s')
    h, w = b.shape[:2]
    if list(up.sliding_window_coords(h, w, patch, stride)) != windows(h, w, patch, stride):
        raise SystemExit('⛔ P0: window coordinates differ from the converter\'s')
    mine, kind = read_mask(first_mask)
    if kind == 'index' and not np.array_equal(up.read_index_mask(first_mask), mine):
        raise SystemExit('⛔ P0: mask reading differs from the converter\'s')
    print(f'P0 | ours == SegEarth-OV3 converter on {first_img.name} (bands, {len(windows(h, w, patch, stride))} '
          f'windows, {"mask" if kind == "index" else "colour mask: converter not applicable, palette used"})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gid-root', required=True)
    ap.add_argument('--split', choices=['test', 'train'], default=None)
    ap.add_argument('--out', default=None, help='writes OUT/images, OUT/labels, OUT/manifest.json')
    ap.add_argument('--list-needed', default=None, metavar='FILE',
                    help='write the image file names both splits need (one per line) and exit; needs only the masks')
    ap.add_argument('--img-dir', default=None, help=f'default: the first of {IMG_DIRS} found under --gid-root')
    ap.add_argument('--mask-dir', default=None, help=f'default: the first of {MASK_DIRS} found under --gid-root')
    ap.add_argument('--every', type=int, default=4, help='train split: keep every N-th labelled non-test image')
    ap.add_argument('--patch', type=int, default=1024)
    ap.add_argument('--stride', type=int, default=1024)
    ap.add_argument('--upstream', default=None, help="SegEarth-OV-3's tools/dataset_converters/gid.py (gate P0)")
    a = ap.parse_args()
    root = Path(a.gid_root).expanduser()
    mdir = Path(a.mask_dir).expanduser() if a.mask_dir else find(root, MASK_DIRS)
    if not mdir:
        raise SystemExit(f'⛔ P1: under {root} expected a mask dir {MASK_DIRS}')
    masks = mask_stems(mdir)
    if a.list_needed:
        nd = needed(masks, a.every)
        names = [s + '.tif' for s in nd['test'] + nd['train']]
        Path(a.list_needed).expanduser().write_text('\n'.join(names) + '\n')
        print(f"NEEDED | {len(nd['test'])} test + {len(nd['train'])} calibration = {len(names)} images "
              f"(of {len(masks)} labelled) -> {a.list_needed}")
        return 0
    if not a.split or not a.out:
        raise SystemExit('--split and --out are required (unless --list-needed)')
    idir = Path(a.img_dir).expanduser() if a.img_dir else find(root, IMG_DIRS)
    if not idir:
        raise SystemExit(f'⛔ P1: under {root} expected an image dir {IMG_DIRS}')
    sel = select(idir, masks, a.split, a.every)
    print(f'{a.split}: {len(sel)} images from {idir}, masks from {mdir}')
    if a.upstream and Path(a.upstream).expanduser().is_file():
        upstream_gate(Path(a.upstream).expanduser(), sel[0], masks[sel[0].stem], a.patch, a.stride)
    elif a.upstream:
        print(f'P0 | {a.upstream} not found: gate skipped (our copy of the converter is used)')
    out = Path(a.out).expanduser()
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    man = dict(split=a.split, patch=a.patch, stride=a.stride, every=a.every if a.split == 'train' else None,
               img_dir=str(idir), mask_dir=str(mdir), classes=CLASSES, images=[])
    tot = np.zeros(256, np.int64)
    for p in sel:
        rgb = read_rgb(p)
        m, kind = read_mask(masks[p.stem])
        if m.shape != rgb.shape[:2]:
            raise SystemExit(f'⛔ P1: {p.name} image {rgb.shape[:2]} vs mask {m.shape}')
        h, w = m.shape
        wins = windows(h, w, a.patch, a.stride)
        for (y1, y2, x1, x2) in wins:
            ip, mp = rgb[y1:y2, x1:x2], m[y1:y2, x1:x2]
            if ip.shape[:2] != (a.patch, a.patch):
                ip, mp = pad(ip, a.patch, 0), pad(mp, a.patch, 255)
            n = f'{p.stem}_{x1}_{y1}_{a.patch}_{a.patch}.png'
            Image.fromarray(ip).save(out / 'images' / n)
            Image.fromarray(mp).save(out / 'labels' / n)
            tot += np.bincount(mp.ravel(), minlength=256)
        man['images'].append(dict(name=p.name, h=h, w=w, windows=len(wins), mask=kind,
                                  hist=np.bincount(m.ravel(), minlength=6)[:6].tolist()))
        print(f'  {p.name}: {h}x{w}, {len(wins)} windows, {kind} mask')
    n_img = len(list((out / 'images').glob('*.png')))
    n_lab = len(list((out / 'labels').glob('*.png')))
    exp = sum(i['windows'] for i in man['images'])
    if not (n_img == n_lab == exp):
        raise SystemExit(f'⛔ P2: {n_img} images / {n_lab} labels / {exp} windows expected '
                         f'(a stale directory? delete {out} and re-run)')
    share = tot[:6] / max(tot[:6].sum(), 1)
    man.update(tiles=exp, tile_px_hist=tot[:6].tolist(), ignore_px=int(tot[255]), share=share.tolist())
    (out / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(f'P2 | {exp} tiles (= the window arithmetic), images = labels')
    print('SHARE | ' + ' | '.join(f'{c} {100 * s:.2f}%' for c, s in zip(CLASSES, share)))
    low = [c for c, s in zip(CLASSES[1:], share[1:]) if s < 0.005]
    if a.split == 'test' and low:
        raise SystemExit(f'⛔ P3: real classes under 0.5% of the test pixels: {low}')
    print(f'GID-PREPARE {a.split} DONE')


if __name__ == '__main__':
    sys.exit(main())
