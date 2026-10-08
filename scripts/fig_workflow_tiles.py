"""The whole decision pipeline on REAL tiles, one panel per stage, for the explainer animation.

For each tile it applies, to the cached SAM 3 scores and the deployed student checkpoints, exactly
the rules the patched segmentor applies (scripts/student_fuse.py):

    1 image          the RGB tile
    2 ground truth
    3 SAM 3 argmax   argmax_c s_c, no threshold
    4 A              published τ                                      (eval.py rung A)
    5 lever 2        argmax_c w_c s_c, no threshold
    6 C              + lever 1: keep if s_pred >= τ_pred              (eval.py rung C)
    7 student        argmax_c p_c, the cross-fitted SegFormer pair
    8 FS             argmax_c log s_c + log w_c + α log p_c, then τ   (eval.py rung FS)

The fitted vectors and checkpoints are read from the configs that run_student_e2e.sh deployed
(`e2e_pred_s0.json` -> cfg_*_e2e_{A,C,FS}.py), so nothing is refitted and nothing is typed.
Read-only on the cache and the checkpoints. GPU optional (~2 s/tile on CPU for SegFormer-B2).

Output, per tile: <out>/<stem>_<k>.png (k = 0..7, the animation frames), <out>/<stem>_sheet.png,
<out>/<stem>.gif; <out>/tiles.json with each stage's mIoU over the classes present in the tile;
and <out>/anim_<k>.png, a copy of the first tile's frames that explainer/student_teacher.tex
animates when the folder is explainer/real_frames.

    python scripts/fig_workflow_tiles.py --pred-json ~/outputs/student_segformer/potsdam_grp/e2e_pred_s0.json \
        --cache ~/outputs/potsdam_full/cache --tau 0.1 --auto 3 --scan 80 --out explainer/real_frames

The image folder is read from the deployed config (pass --img-dir only to override it).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import student_fuse as sf                                       # noqa: E402

EXTS = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')
# ISPRS colours for the six Potsdam/Vaihingen classes; other datasets get a generic palette
ISPRS = {'road': (255, 255, 255), 'impervious surface': (255, 255, 255), 'building': (0, 0, 255),
         'grass': (0, 255, 255), 'low vegetation': (0, 255, 255), 'tree': (0, 255, 0),
         'car': (255, 255, 0), 'clutter': (255, 0, 0)}
GENERIC = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178),
           (213, 94, 0), (204, 121, 167), (120, 120, 120), (150, 75, 0), (0, 0, 0)]
STAGES = ['image', 'ground truth', 'SAM 3 argmax\n(no threshold)', 'A: published τ',
          'lever 2: argmax w·s\n(no threshold)', 'C: + lever 1 (per-class τ)',
          'student alone\n(SegFormer-B2)', 'FS: fused, then τ']


def palette(names):
    if all(n in ISPRS for n in names):
        return np.array([ISPRS[n] for n in names], np.uint8)
    return np.array([GENERIC[i % len(GENERIC)] for i in range(len(names))], np.uint8)


def load_cfg(path):
    ns = {}
    exec(Path(path).read_text(), ns)
    return ns.get('model', {})


def img_dir_from_cfg(cfg_path):
    """The test image folder exactly as eval.py resolves it: data_root + data_prefix.img_path from
    the deployed config (mmengine follows its _base_), relative to the SegEarth-OV-3 checkout,
    i.e. the folder that holds configs/. Same rule as run_student_e2e.sh's imgdir()."""
    from mmengine.config import Config
    cfg_path = Path(cfg_path)
    d = Config.fromfile(str(cfg_path)).test_dataloader.dataset
    root = Path(d.data_root).expanduser()
    if not root.is_absolute():
        root = cfg_path.resolve().parent.parent / root
    return (root / d.data_prefix['img_path']).resolve()


def find_img(img_dirs, stem):
    for d in img_dirs:
        for e in EXTS:
            p = Path(d) / f'{stem}{e}'
            if p.exists():
                return p
    raise FileNotFoundError(f'no {stem}.<{"|".join(e[1:] for e in EXTS)}> in {[str(d) for d in img_dirs]}')


def tile_miou(pred, g, nc):
    """mIoU over the classes present in this tile's ground truth (a fixed denominator)."""
    m = g >= 0
    present = np.unique(g[m])
    v = []
    for c in present:
        tp = np.sum((pred == c) & (g == c) & m)
        den = np.sum(((pred == c) | (g == c)) & m)
        v.append(tp / den if den else np.nan)
    return 100 * float(np.nanmean(v)) if v else float('nan')


def stages(z, img, models, cfg, tau_a, bg, nc):
    seg = torch.from_numpy(z['logits'].astype(np.float32))
    s16 = seg.half().float()                                     # what the cache (and fit) saw
    wc = torch.tensor(cfg['C']['class_scale'], dtype=torch.float32)
    tc = torch.tensor(cfg['C']['prob_thd'], dtype=torch.float32)
    st = cfg['FS']['student']
    wf = torch.tensor(cfg['FS']['class_scale'], dtype=torch.float32)
    tf = torch.tensor(cfg['FS']['prob_thd'], dtype=torch.float32)

    def thr(pr, t):
        mv = s16.gather(0, pr[None])[0]
        pr = pr.clone()
        pr[mv < t[pr]] = bg
        return pr
    raw = torch.argmax(s16, 0)
    a = thr(raw, torch.full((nc,), float(tau_a)))
    l2 = torch.argmax(s16 * wc.view(-1, 1, 1), 0)
    c = thr(l2, tc)
    ls = sf.ensemble_logp(models, img).cpu()
    stu = torch.argmax(ls, 0)
    fs = thr(sf.fused_argmax(seg, ls, wf, st['alpha']).cpu(), tf)
    return [x.numpy() for x in (raw, a, l2, c, stu, fs)]


def colour(lbl, pal, ignore=None):
    out = pal[np.clip(lbl, 0, len(pal) - 1)]
    if ignore is not None:
        out[ignore] = (0, 0, 0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pred-json', required=True, help='e2e_pred_s0.json written by the deployment')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--img-dir', nargs='*', default=[],
                    help='optional; by default read from the deployed config, as eval.py does')
    ap.add_argument('--tau', type=float, required=True, help='the published τ (rung A)')
    ap.add_argument('--stems', nargs='*', default=[])
    ap.add_argument('--auto', type=int, default=0,
                    help='also pick this many tiles with the largest FS − A tile gain')
    ap.add_argument('--scan', type=int, default=60, help='held-out tiles scanned for --auto')
    ap.add_argument('--min-classes', type=int, default=3)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    pj = json.loads(Path(a.pred_json).expanduser().read_text())
    names, bg = pj['classes'], pj['bg']
    nc = len(names)
    cfg = {k: load_cfg(v) for k, v in pj['cfgs'].items()}
    st = cfg['FS']['student']
    models = sf.load_students(st['arch'], st['ckpts'], nc, a.device)
    held = Path(pj['split']).read_text().split()
    pal = palette(names)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache).expanduser()
    img_dirs = [Path(d).expanduser() for d in a.img_dir]
    if not img_dirs:
        img_dirs = [img_dir_from_cfg(pj['cfgs']['A'])]
        print(f'images: {img_dirs[0]}  (from {Path(pj["cfgs"]["A"]).name}, as eval.py resolves it)')
    missing = [d for d in img_dirs if not d.is_dir()]
    if missing:
        raise SystemExit(f'image folder(s) not found: {[str(d) for d in missing]}')
    find_img(img_dirs, held[0])            # fail now, not after loading the students

    def run(stem):
        z = np.load(cache / f'{stem}.npz')
        img = find_img(img_dirs, stem)
        preds = stages(z, img, models, cfg, a.tau, bg, nc)
        g = z['gt'].astype(np.int64) - 1                       # -1 = ignore
        return z, img, preds, g

    chosen = list(a.stems)
    for s in chosen:
        if s not in held:
            print(f'⚠ {s} is NOT a held-out tile of this deployment (it may be a calibration tile)')
    if a.auto:
        rng = np.random.default_rng(a.seed)
        scan = [held[i] for i in rng.permutation(len(held))[:a.scan]]
        gains = []
        for i, s in enumerate(scan):
            z, img, preds, g = run(s)
            if len(np.unique(g[g >= 0])) < a.min_classes:
                continue
            gains.append((tile_miou(preds[5], g, nc) - tile_miou(preds[1], g, nc), s))
            if (i + 1) % 20 == 0:
                print(f'  scanned {i + 1}/{len(scan)}')
        gains.sort(reverse=True)
        chosen += [s for _, s in gains[:a.auto] if s not in chosen]
        # and the median tile, so the figure is not only wins
        if gains:
            med = gains[len(gains) // 2][1]
            if med not in chosen:
                chosen.append(med)
    report = {}
    for stem in chosen:
        z, img, preds, g = run(stem)
        ign = g < 0
        rgb = np.asarray(Image.open(img).convert('RGB'))
        panels = [rgb, colour(np.where(ign, 0, g), pal, ign)] + [colour(p, pal, ign) for p in preds]
        scores = [None, None] + [tile_miou(p, g, nc) for p in preds]
        report[stem] = {STAGES[k].replace('\n', ' '): scores[k] for k in range(2, 8)}
        for k, (p, ttl) in enumerate(zip(panels, STAGES)):
            fig, ax = plt.subplots(figsize=(3.2, 3.5))
            ax.imshow(p); ax.axis('off')
            ax.set_title(ttl + (f'\ntile mIoU {scores[k]:.1f}' if scores[k] is not None else '\n'),
                         fontsize=9)
            fig.savefig(out / f'{stem}_{k}.png', dpi=110, bbox_inches='tight'); plt.close(fig)
        fig, axs = plt.subplots(2, 4, figsize=(12.8, 8.0), gridspec_kw=dict(hspace=0.32))
        for ax, p, ttl, sc in zip(axs.ravel(), panels, STAGES, scores):
            ax.imshow(p); ax.axis('off')
            ax.set_title(ttl.replace('\n', ' ') + (f'\ntile mIoU {sc:.1f}' if sc is not None else '\n'),
                         fontsize=9)
        handles = [plt.Rectangle((0, 0), 1, 1, fc=pal[c] / 255, ec='k', lw=0.4) for c in range(nc)]
        handles.append(plt.Rectangle((0, 0), 1, 1, fc='k'))
        fig.legend(handles, list(names) + ['not scored (eroded boundary)'], loc='lower center',
                   ncol=nc + 1, frameon=False, fontsize=9)
        fig.suptitle(f'{pj["tag"]} held-out tile {stem}: every stage of the deployed rule', fontsize=11)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.07)
        fig.savefig(out / f'{stem}_sheet.png', dpi=110); plt.close(fig)
        frames = [Image.open(out / f'{stem}_{k}.png').convert('RGB') for k in range(8)]
        size = frames[0].size
        frames = [f.resize(size) for f in frames]
        frames[0].save(out / f'{stem}.gif', save_all=True, append_images=frames[1:], duration=1400, loop=0)
        print(f'{stem}: ' + ' | '.join(f'{k} {v:.1f}' for k, v in report[stem].items()))
    if chosen:                       # the first tile doubles as the explainer's animation
        import shutil
        for k in range(8):
            shutil.copy(out / f'{chosen[0]}_{k}.png', out / f'anim_{k}.png')
    (out / 'tiles.json').write_text(json.dumps(dict(tag=pj['tag'], classes=names, tiles=report),
                                               indent=1))
    print(f'wrote {len(chosen)} tiles to {out}')


if __name__ == '__main__':
    main()
