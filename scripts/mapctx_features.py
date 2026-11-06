"""Map-context phase 1, GPU step: cache SAM 3's prompt-free image features for both views of every tile.
Pre-registration: prereg/predict_mapctx_phase1.md.

For each tile, two images go through SAM 3's image encoder exactly as the segmentor feeds them
(`processor.set_image`, bf16 autocast, the image as PIL RGB):
  view a: the 512 tile itself                        -> the whole `vision_features` map is stored
  view c: the W x W window of the real orthophoto    -> only the token rows/cols covering the tile
                                                        (+1 token margin) are stored
No text prompt, no head, no label is used. The window is built by context_pad.py's own functions,
and its geometry (wx0, wy0, ww, wh, ox, oy) is stored so that the CPU step can refuse a mismatch with
the context cache.

    # in ~/SegEarth-OV-3, segov3 env (GPU). --dry-run 3 prints MB/tile and the projected total first.
    python ~/FreeTraining-OVSS/scripts/mapctx_features.py --config configs/cfg_potsdam.py \\
        --out ~/outputs/mapctx_feat_potsdam --dry-run 3
    python ~/FreeTraining-OVSS/scripts/mapctx_features.py --config configs/cfg_potsdam.py \\
        --out ~/outputs/mapctx_feat_potsdam --check-windows ~/data/potsdam_ctx_c/img_dir/val
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import context_pad as cp  # noqa: E402


def token_span(o, L, n, W, margin=1):
    """Token indices [t0, t1) of an n-token axis spanning W pixels that cover pixels [o, o+L), +margin."""
    t0 = int(np.floor(o / W * n)) - margin
    t1 = int(np.ceil((o + L) / W * n)) + margin
    return max(t0, 0), min(t1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--dry-run', type=int, default=0, help='process N tiles, print MB/tile and the total, stop')
    ap.add_argument('--check-windows', default=None,
                    help='dir of the materialized arm-c windows the context cache was made from; the first '
                         '20 in-memory windows must equal them pixel for pixel')
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    try:
        import segearthov3_segmentor  # noqa: F401
        import custom_datasets        # noqa: F401
        import custom_transforms      # noqa: F401
    except ImportError as e:
        raise SystemExit(f'⛔ run from inside ~/SegEarth-OV-3 ({e})')
    import torch
    from PIL import Image
    from mmseg.apis import init_model

    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}').convert('RGB'))
    order = cp.choose_order(stems, load_img, print)
    if order != 'xy':
        raise SystemExit(f'⛔ box order {order}; the CPU loader (mapctx_arbiter.iter_aligned) assumes xy')
    bx = cp.boxes_for(stems, order)
    areas = {}
    for s, (ar, b) in bx.items():
        areas.setdefault(ar, []).append((s, b))
    out = Path(a.out).expanduser()
    (out / 'feat').mkdir(parents=True, exist_ok=True)
    model = init_model(a.config, device='cuda')

    def encode(img):
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            st = model.processor.set_image(Image.fromarray(img))
        return st['backbone_out']['vision_features'][0].float().cpu().numpy()   # (C, h, w)

    chk = Path(a.check_windows).expanduser() if a.check_windows else None
    n_chk = n_done = 0
    t0, shape = time.time(), None
    for area, tl in sorted(areas.items()):
        canvas, cov, _, dis = cp.paste(tl, load_img)
        if not cov.all() or dis:
            raise SystemExit(f'⛔ {area}: tiles do not reassemble cleanly')
        for s, b in tl:
            f = out / 'feat' / f'{s}.npz'
            if f.exists() and not a.dry_run:
                n_done += 1
                continue
            tile = load_img(s)
            win = cp.window(b, canvas.shape[:2], a.window)
            wx0, wy0, ww, wh, ox, oy = win
            wimg = cp.arm_image('c', tile, canvas, win)
            if chk is not None and n_chk < 20:
                ref = np.array(Image.open(chk / f'{s}.png').convert('RGB'))
                if ref.shape != wimg.shape or (ref != wimg).any():
                    raise SystemExit(f'⛔ {s}: in-memory window differs from {chk / (s + ".png")}')
                n_chk += 1
            Fa, Fc = encode(tile), encode(wimg)
            if not (np.isfinite(Fa).all() and np.isfinite(Fc).all()):
                raise SystemExit(f'⛔ {s}: non-finite features')
            if shape is None:
                shape = (Fa.shape, Fc.shape)
                print(f'vision_features: tile view {Fa.shape}, context view {Fc.shape}')
            elif (Fa.shape, Fc.shape) != shape:
                raise SystemExit(f'⛔ {s}: feature shape changed {(Fa.shape, Fc.shape)} vs {shape}')
            th, tw = tile.shape[:2]
            r0, r1 = token_span(oy, th, Fc.shape[1], wh)
            c0, c1 = token_span(ox, tw, Fc.shape[2], ww)
            np.savez_compressed(f, fa=Fa.astype(np.float16), fc=Fc[:, r0:r1, c0:c1].astype(np.float16),
                                crop=np.array([r0, r1, c0, c1, Fc.shape[1], Fc.shape[2]]),
                                win=np.array(win), tile_hw=np.array([th, tw]))
            n_done += 1
            if a.dry_run and n_done >= a.dry_run:
                mb = sum((out / 'feat' / f'{x}.npz').stat().st_size for x, _ in tl[:n_done]) / n_done / 2**20
                el = (time.time() - t0) / n_done
                print(f'DRY RUN: {mb:.2f} MB/tile, {el:.2f} s/tile -> {len(stems)} tiles ≈ '
                      f'{mb * len(stems) / 1024:.1f} GB, {el * len(stems) / 60:.0f} min. '
                      f'Free on {out}: {shutil.disk_usage(out).free / 2**30:.1f} GB')
                return
        print(f'  {area}: {len(tl)} tiles  [{n_done}/{len(stems)}, {(time.time() - t0) / 60:.1f} min]', flush=True)
    (out / 'meta.json').write_text(json.dumps(dict(
        config=a.config, window=a.window, order=order, n_tiles=len(stems), windows_checked=n_chk,
        shape_tile=list(shape[0]) if shape else None, shape_ctx=list(shape[1]) if shape else None,
        s_per_tile=(time.time() - t0) / max(n_done, 1), gpu=torch.cuda.get_device_name(0),
        peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20), indent=1))
    (out / '_done').write_text('ok\n')
    print(f'done: {n_done} tiles, windows checked against the materialized ones: {n_chk}')


if __name__ == '__main__':
    main()
