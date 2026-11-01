"""Record a cache's --cache-stride in its _meta.json, inferred from the data, not typed.

measure_discard_rate.py wrote no `stride` into _meta.json before 15 Oct, so fair_eval.py read every
SAM 3 cache as stride 1. Harmless for full-resolution caches; wrong for the UAVid ones (stride 4),
which then landed on a 16x coarser grid than the CLIP caches. fair_compare.py's gt_digest refused it.

The stride is inferred by comparing each cached `gt` with its label file: the stored array must equal
label[::k, ::k] + 1 exactly (0 = ignore, as both cache writers store it). Checked on --check tiles.

    python scripts/set_cache_stride.py --cache ~/outputs/uavid_val_full/cache --ann ~/data/uavid/ann_dir/val
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--ann', required=True, help='label directory the cache was written from')
    ap.add_argument('--check', type=int, default=5, help='tiles to verify')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    cache, ann = Path(a.cache).expanduser(), Path(a.ann).expanduser()
    meta_f = cache / '_meta.json'
    files = sorted(cache.glob('*.npz'))
    ks, encs = set(), set()
    n = 0
    for f in files:
        labs = sorted(ann.glob(f.stem + '.*'))
        if not labs:
            continue                      # e.g. augmented copies absent from this label dir
        g = np.load(f)['gt']
        raw = np.array(Image.open(labs[0]))
        k = max(1, int(round(raw.shape[0] / g.shape[0])))
        sub = raw[::k, ::k].astype(np.int32)
        if sub.shape != g.shape:
            raise SystemExit(f'{f.stem}: label[::{k}, ::{k}] is {sub.shape}, cache gt {g.shape}; fatal')
        exp = np.where(sub == 255, 0, sub + 1)          # labels 0..N-1, 255 = ignore (UAVid, Potsdam)
        exp_rzl = np.where(sub == 255, 0, sub)          # reduce_zero_label datasets (LoveDA): raw 0 = ignore
        g32 = g.astype(np.int32)
        if np.array_equal(exp, g32):
            enc = 'label + 1'
        elif np.array_equal(exp_rzl, g32):
            enc = 'label (reduce_zero_label)'
        else:
            raise SystemExit(f'{f.stem}: cache gt is neither label[::{k}, ::{k}] + 1 nor label[::{k}, ::{k}] '
                             f'(reduce_zero_label); not this label dir or encoding; fatal')
        encs.add(enc)
        ks.add(k)
        n += 1
        if n >= a.check:
            break
    if n == 0:
        raise SystemExit(f'no cache tile has a label in {ann}; fatal')
    if len(ks) != 1 or len(encs) != 1:
        raise SystemExit(f'inconsistent strides {ks} or encodings {encs}; fatal')
    k = ks.pop()
    # a cache older than the sidecar gets a minimal one: only the stride, which was just verified.
    # bg_idx / prob_thd stay absent, so every reader keeps its existing fallback (catch-all by name).
    meta = json.loads(meta_f.read_text()) if meta_f.is_file() else {}
    print(f'  {n} tiles verified: gt == {encs.pop()} on [::{k}, ::{k}] exactly -> stride {k}'
          f' (recorded: {meta.get("stride", "none")})')
    if not a.dry_run:
        meta['stride'] = k
        meta_f.write_text(json.dumps(meta, indent=2))
        print(f'  wrote stride {k} to {meta_f}')


if __name__ == '__main__':
    main()
