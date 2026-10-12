"""Shared pieces of the cross-dataset student (class_presence.py, crossdata_student.py).

The labels come from the SAM 3 caches each dataset already has: every cache .npz holds `gt` on
the cache grid (0 = no data, i+1 = classes[i]) and `classes`, the class names. So the source
labels are read exactly as every other measurement in this project read them, and no new label
decoder is written.

A SOURCE is one dataset, given as one or more caches (Vaihingen val + train, UAVid train + val):

    --source potsdam=~/outputs/potsdam_full/cache --source vaihingen=~/outputs/vaihingen_full/cache
    --source vaihingen=~/outputs/vaihingen_train_full/cache  --img vaihingen=DIR ...
"""
import json
import re
from pathlib import Path

import numpy as np

IGNORE = 255
EXTS = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')


def norm(name):
    """'building,house' -> 'building'; the cache stores the class name, sometimes with synonyms."""
    return str(name).split(',')[0].strip().lower()


def load_map(path):
    m = json.loads(Path(path).expanduser().read_text())
    tgt = [norm(c) for c in m['target_classes']]
    bad = {k: v for k, v in m['map'].items() if v not in tgt + ['ignore']}
    if bad:
        raise SystemExit(f'{path}: map targets not in target_classes or "ignore": {bad}; fatal')
    m['target_classes'] = tgt
    m['map'] = {norm(k): v for k, v in m['map'].items()}
    return m


def parse_kv(items, what):
    """['a=x', 'a=y', 'b=z'] -> {'a': ['x', 'y'], 'b': ['z']}"""
    out = {}
    for it in items or []:
        if '=' not in it:
            raise SystemExit(f'{what} {it!r}: expected NAME=VALUE; fatal')
        k, v = it.split('=', 1)
        out.setdefault(k.strip().lower(), []).append(v.strip())
    return out


class Source:
    """One dataset: its tiles (stem -> cache file), class names, and the LUT into the target classes."""

    def __init__(self, name, caches, cmap, exclude_re=None):
        self.name = name
        self.files = {}
        self.names = None
        for c in caches:
            d = Path(c).expanduser()
            fs = sorted(d.glob('*.npz'))
            if not fs:
                raise SystemExit(f'{name}: no .npz under {d}; fatal')
            z = np.load(fs[0], allow_pickle=True)
            if 'classes' not in z.files or 'gt' not in z.files:
                raise SystemExit(f'{name}: {fs[0]} has no `classes`/`gt`; fatal')
            names = [norm(x) for x in z['classes']]
            if self.names is not None and names != self.names:
                raise SystemExit(f'{name}: caches disagree on the class list {self.names} vs {names}; fatal')
            self.names = names
            for f in fs:
                if f.stem in self.files:
                    raise SystemExit(f'{name}: tile {f.stem} occurs in two caches; fatal')
                self.files[f.stem] = f
        rx = exclude_re or cmap.get('exclude_re', {}).get(name)
        self.excluded = 0
        if rx:
            r = re.compile(rx)
            keep = {k: v for k, v in self.files.items() if not r.search(k)}
            self.excluded = len(self.files) - len(keep)
            self.files = keep
        if not self.files:
            raise SystemExit(f'{name}: no tiles left; fatal')
        unknown = [n for n in self.names if n not in cmap['map']]
        if unknown:
            raise SystemExit(f'{name}: class names {unknown} are not in the map file; add each one '
                             f'(to a target class, "background" or "ignore") — fatal, so nothing is '
                             f'dropped silently')
        tgt = cmap['target_classes']
        self.lut = np.full(256, IGNORE, np.uint8)               # mask value -> target index
        self.dest = {}
        for i, n in enumerate(self.names):
            t = cmap['map'][n]
            self.dest[n] = t
            if t != 'ignore':
                self.lut[i + 1] = tgt.index(t)
        gsd = cmap.get('gsd_m', {}).get(name)
        self.gsd = float(gsd) if gsd is not None else None

    def gt(self, stem):
        """raw mask values on the cache grid (0 = no data)."""
        return np.load(self.files[stem])['gt']

    def mapped(self, stem):
        return self.lut[self.gt(stem).astype(np.int64)]


def find_images(stems, dirs):
    imgs = {}
    for d in dirs:
        p = Path(d).expanduser()
        if not p.is_dir():
            raise SystemExit(f'image folder {p} does not exist; fatal')
        for f in p.iterdir():
            if f.suffix.lower() in EXTS:
                imgs.setdefault(f.stem, f)
    miss = [s for s in stems if s not in imgs]
    if miss:
        raise SystemExit(f'{len(miss)} of {len(stems)} tiles have no image in {dirs} '
                         f'(e.g. {miss[:3]}); fatal')
    return {s: imgs[s] for s in stems}


def image_width(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size[0]


def grid_gsd(src, stem, img_path):
    """Ground size of one CACHE-GRID pixel: native GSD x (image width / label width)."""
    if src.gsd is None:
        return None
    w_lab = src.gt(stem).shape[1]
    return src.gsd * image_width(img_path) / w_lab
