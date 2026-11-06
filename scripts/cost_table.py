"""Cost of the context window for SAM 3 (SegEarth-OV3): s/tile and peak GPU memory, tile alone
(arm a) against the tile's real 1024 window (arm c). GPU, run in ~/SegEarth-OV-3 (segov3).
Pre-registration: prereg/predict_audit_finish.md (part B). Review v6, point R6.

Both arms go through the unmodified segmentor exactly as context_pad.py runs them
(`inference_model` on a lossless file, prediction cropped back to the tile for arm c). Timing
covers inference only: the image file is written before the clock starts, and the clock stops
after torch.cuda.synchronize(). The two arms alternate tile by tile (a, c, a, c, ...) so drift
in clock speed or temperature (the card is power-capped) falls on both equally. The first
`--warmup` tiles are run and not timed.

Also recorded: SAM 3 image-encoder passes per tile (one per arm: the segmentor calls
set_image once per input), prompt passes per tile (one per query word), the GPU name, and the
power limit reported by nvidia-smi.

    cd ~/SegEarth-OV-3 && conda activate segov3
    python ~/FreeTraining-OVSS/scripts/cost_table.py --config configs/cfg_potsdam.py \
        --tiles 60 --json ~/FreeTraining-OVSS/results/cost/potsdam_sam3.json
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import context_pad as cp  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--tiles', type=int, default=60, help='timed tiles per arm (fixed seed draw)')
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', required=True)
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
    from mmseg.apis import init_model, inference_model

    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}'))
    order = cp.choose_order(stems, load_img, print)
    bx = cp.boxes_for(stems, order)
    areas = {}
    for s, (ar, b) in bx.items():
        areas.setdefault(ar, []).append((s, b))
    rs = np.random.default_rng(a.seed)
    pick = sorted(rs.choice(sorted(stems), min(a.tiles + a.warmup, len(stems)), replace=False).tolist())
    area_of = {s: ar for ar, tl in areas.items() for s, _ in tl}
    box_of = {s: b for tl in areas.values() for s, b in tl}
    canvases = {}

    model = init_model(a.config, device='cuda')
    nq = len(model.query_words) if hasattr(model, 'query_words') else None
    tmpd = Path(tempfile.mkdtemp(prefix='cost_'))
    tmp = tmpd / f'img{ext if ext != ".jpg" else ".png"}'
    rec = {'a': [], 'c': []}
    peak = {'a': 0.0, 'c': 0.0}
    for i, s in enumerate(pick):
        ar = area_of[s]
        if ar not in canvases:
            canvases.clear()                      # one source image in memory at a time
            canvas, cov, _, dis = cp.paste(areas[ar], load_img)
            if not cov.all() or dis:
                raise SystemExit(f'⛔ {ar}: tiles do not reassemble cleanly')
            canvases[ar] = canvas
        canvas = canvases[ar]
        tile = load_img(s)
        win = cp.window(box_of[s], canvas.shape[:2], a.window)
        for arm in ('a', 'c'):
            img = cp.arm_image(arm, tile, canvas, win)
            Image.fromarray(img).save(tmp)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            r = inference_model(model, str(tmp))
            _ = r.pred_sem_seg.data[0].cpu().numpy()
            torch.cuda.synchronize()
            el = time.perf_counter() - t0
            if i >= a.warmup:
                rec[arm].append(el)
                peak[arm] = max(peak[arm], torch.cuda.max_memory_allocated() / 2**20)
        if (i + 1) % 10 == 0:
            print(f'  {i + 1}/{len(pick)}  a {np.mean(rec["a"] or [0]):.3f} s  c {np.mean(rec["c"] or [0]):.3f} s',
                  flush=True)
    tmp.unlink(missing_ok=True)
    tmpd.rmdir()
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=name,power.limit', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        smi = ''
    ta, tc = np.array(rec['a']), np.array(rec['c'])
    res = dict(config=a.config, tiles_timed=len(ta), warmup=a.warmup, window=a.window, seed=a.seed,
               tile_hw=list(tile.shape[:2]), window_hw=[int(win[3]), int(win[2])],
               s_per_tile=dict(a=float(ta.mean()), c=float(tc.mean())),
               s_per_tile_median=dict(a=float(np.median(ta)), c=float(np.median(tc))),
               ratio_c_over_a=float(tc.mean() / ta.mean()),
               ratio_paired_median=float(np.median(tc / ta)),
               peak_mem_mb=peak, encoder_passes_per_tile=dict(a=1, c=1), prompt_passes_per_tile=nq,
               gpu=torch.cuda.get_device_name(0), nvidia_smi=smi)
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(res, indent=1))
    print(f'COST | {a.config} | a {ta.mean():.3f} s/tile, {peak["a"]:.0f} MB | c {tc.mean():.3f} s/tile, '
          f'{peak["c"]:.0f} MB | c/a {res["ratio_c_over_a"]:.2f} (paired median {res["ratio_paired_median"]:.2f}) '
          f'| {res["gpu"]} {smi}')


if __name__ == '__main__':
    main()
