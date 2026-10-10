"""Print the image folders that hold every tile of one or more caches (RGB files only, so label
folders with the same names are never picked). For datasets whose image path is not in a
config the runners can read (UAVid's train/val repack).

    python scripts/find_img_dirs.py --cache ~/outputs/uavid_val_full/cache --root ~/SegEarth-OV-3/data ~/data
"""
import argparse
import os
import re
import sys
from pathlib import Path

EXTS = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')

ap = argparse.ArgumentParser()
ap.add_argument('--cache', nargs='+', required=True)
ap.add_argument('--root', nargs='+', required=True)
ap.add_argument('--exclude-re', default=None)
a = ap.parse_args()
ex = re.compile(a.exclude_re) if a.exclude_re else None
need = {p.stem for c in a.cache for p in Path(c).expanduser().glob('*.npz') if not (ex and ex.search(p.stem))}
if not need:
    sys.exit('no tiles in the caches')
from PIL import Image
found = {}
for root in a.root:
    for d, _, fs in os.walk(os.path.expanduser(root), followlinks=True):
        hits = [f for f in fs if f.lower().endswith(EXTS) and os.path.splitext(f)[0] in need]
        if not hits:
            continue
        try:
            if Image.open(os.path.join(d, hits[0])).mode != 'RGB':
                continue                                   # a label folder
        except Exception:
            continue
        found[d] = {os.path.splitext(f)[0] for f in hits}
covered, out = set(), []
for d in sorted(found, key=lambda d: -len(found[d])):
    if found[d] - covered:
        out.append(d); covered |= found[d]
if need - covered:
    sys.exit(f'{len(need - covered)} of {len(need)} tiles have no RGB image under {a.root} '
             f'(e.g. {sorted(need - covered)[:3]})')
print(' '.join(out))
