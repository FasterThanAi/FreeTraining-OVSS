"""Do SAM 3's image features (or DINOv3's) separate grass from tree better than its text head?

Pre-registration: prereg/predict_feature_separability.md.

Three steps, in this order:

    # 1. SAM 3 (GPU, segov3 env, any directory; ~5-10 min for 500 tiles)
    python ~/FreeTraining-OVSS/scripts/feature_screen.py sam3 \
        --config configs/cfg_potsdam.py \
        --export ~/FreeTraining-OVSS/results/explainer/potsdam --out ~/outputs/feat_potsdam

    # 2. DINOv3 (GPU, the `coninfer` env -- it has the DINOv3 code; ~2 min)
    python ~/FreeTraining-OVSS/scripts/feature_screen.py dinov3 \
        --out ~/outputs/feat_potsdam --repo <dinov3 repo dir> \
        --weights ~/weights/dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

    # 3. analysis (CPU, any env with numpy)
    python ~/FreeTraining-OVSS/scripts/feature_screen.py analyse --out ~/outputs/feat_potsdam \
        --md results/feat/potsdam_screen.md --json results/feat/potsdam_screen.json

Step 1 draws the pixels (1500 labelled per tile, seed 0) and records them in
<out>/pixels/<stem>.npz; step 2 reads exactly those coordinates, so every
source is compared on the same pixels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_PX = 1500


def tile_lists(meta, img_dir, ext, n=300, seed=0):
    """The 200 calibration stems, and the SAME 300 held-out stems as the
    self-exemplar screen (identical draw)."""
    stems = sorted(p.stem for p in img_dir.glob(f'*{ext}'))
    cal = sorted(set(meta['cal_stems']))
    pool = [s for s in stems if s not in set(cal)]
    held = sorted(np.random.default_rng(seed).choice(pool, min(n, len(pool)), replace=False))
    return cal, [str(s) for s in held]


def stem_seed(stem):
    """A per-tile seed that is stable across runs and machines (Python's hash() is not)."""
    import hashlib
    return int(hashlib.md5(stem.encode()).hexdigest()[:8], 16)


def draw_pixels(gt, n, rng):
    ys, xs = np.nonzero(gt > 0)
    if len(ys) == 0:
        return np.zeros((0, 2), np.int32)
    sel = rng.choice(len(ys), min(n, len(ys)), replace=False)
    return np.stack([ys[sel], xs[sel]], 1).astype(np.int32)


def sample_map(F, yx, H, W, torch):
    """Bilinear-sample a (C, h, w) feature map at full-resolution pixel coords."""
    Ft = F if torch.is_tensor(F) else torch.as_tensor(F)
    Ft = Ft.float()
    gx = (yx[:, 1].astype(np.float32) + 0.5) / W * 2 - 1
    gy = (yx[:, 0].astype(np.float32) + 0.5) / H * 2 - 1
    grid = torch.as_tensor(np.stack([gx, gy], 1), device=Ft.device).view(1, 1, -1, 2)
    out = torch.nn.functional.grid_sample(Ft[None], grid, mode='bilinear', align_corners=False,
                                          padding_mode='border')
    return out[0, :, 0].T.cpu().numpy()                     # (n, C)


# --------------------------------------------------------------------------- #
def run_sam3(args):
    sys.path.insert(0, str(HERE))
    import self_exemplar_screen as sep
    sep.preflight(args)                                      # chdir + checkpoint/config checks
    import os
    sys.path.insert(0, os.getcwd())
    import segearthov3_segmentor  # noqa: F401
    import custom_datasets        # noqa: F401
    import custom_transforms      # noqa: F401
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from mmengine.config import Config
    from mmseg.apis import init_model

    ex = Path(args.export).expanduser()
    meta = json.loads(ex.with_suffix('.json').read_text())
    classes = meta['classes']
    nc = len(classes)
    cfg = Config.fromfile(args.config)
    ds = cfg.test_dataloader['dataset']
    root = Path(ds['data_root'])
    img_dir = root / ds['data_prefix']['img_path']
    ann_dir = root / ds['data_prefix']['seg_map_path']
    rzl = ds.get('reduce_zero_label', True)
    exts = ('.png', '.tif', '.jpg')
    ext = next(e for e in exts if any(img_dir.glob(f'*{e}')))
    aext = next((e for e in exts if any(ann_dir.glob(f'*{e}'))), ext)
    if args.cal_img_dir:
        # TRANSFER layout (Vaihingen): prototypes from a separate split (e.g. train),
        # scored tiles drawn from the config's split (val) exactly as tile_lists does.
        cal_img = Path(args.cal_img_dir).expanduser()
        cal_ann = Path(args.cal_ann_dir).expanduser()
        cal = sorted(p.stem for p in cal_img.glob(f'*{ext}'))
        vstems = sorted(p.stem for p in img_dir.glob(f'*{ext}'))
        if set(cal) & set(vstems):
            raise SystemExit('⛔ calibration and scored splits share tile names')
        held = [str(s) for s in sorted(np.random.default_rng(0).choice(
            vstems, min(args.n, len(vstems)), replace=False))]
    else:
        cal_img, cal_ann = img_dir, ann_dir
        cal, held = tile_lists(meta, img_dir, ext, n=args.n)
    if not cal:
        raise SystemExit('⛔ no calibration tiles found')
    dirs = {s: (cal_img, cal_ann) for s in cal}
    dirs.update({s: (img_dir, ann_dir) for s in held})
    print(f'{len(cal)} calibration tiles (prototypes), {len(held)} held-out tiles (scored)')

    model = init_model(args.config, device='cuda')
    qidx = model.query_idx.cpu().numpy()
    out = Path(args.out).expanduser()
    for d in ('pixels', 'sam3'):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / 'meta.json').write_text(json.dumps(dict(
        classes=classes, bg=int(meta['bg']), cal=cal, held=held,
        img_dir=str(Path.cwd() / img_dir), ann_dir=str(Path.cwd() / ann_dir),
        cal_img_dir=str(Path.cwd() / cal_img), aext=aext, rzl=bool(rzl),
        ext=ext, n_px=N_PX)))
    t0 = time.time()
    for i, stem in enumerate(cal + held, 1):
        if (out / 'sam3' / f'{stem}.npz').exists():
            continue
        idir, adir = dirs[stem]
        gt = np.array(Image.open(adir / f'{stem}{aext}')).astype(np.int32)
        if not rzl:
            gt = np.where(gt == 255, 0, gt + 1)
        rng = np.random.default_rng(stem_seed(stem))
        yx = draw_pixels(gt, N_PX, rng)
        image = Image.open(idir / f'{stem}{ext}').convert('RGB')
        W_, H_ = image.size
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = model.processor.set_image(image)
        bo = state['backbone_out']
        vis = sample_map(bo['vision_features'][0], yx, H_, W_, torch)
        fpn0 = sample_map(bo['backbone_fpn'][0][0], yx, H_, W_, torch)
        S = sep.collapse(sep.infer(model, state, H_, W_, {}, torch, F), qidx, nc)
        text = S[:, yx[:, 0], yx[:, 1]].T
        np.savez_compressed(out / 'pixels' / f'{stem}.npz', yx=yx, gt=gt[yx[:, 0], yx[:, 1]])
        np.savez_compressed(out / 'sam3' / f'{stem}.npz', text=text.astype(np.float32),
                            vis=vis.astype(np.float16), fpn0=fpn0.astype(np.float16),
                            shapes=np.array([bo['vision_features'].shape[-1],
                                             bo['backbone_fpn'][0].shape[-1]]))
        if i % 50 == 0 or i == len(cal) + len(held):
            print(f'  {i}/{len(cal) + len(held)}  {(time.time() - t0) / i:.2f} s/tile', flush=True)
    (out / 'sam3' / '_done').write_text('ok\n')
    print('SAM 3 features done: vision_features and backbone_fpn[0] sampled at the same pixels')


# --------------------------------------------------------------------------- #
SAT_MEAN, SAT_STD = (0.430, 0.411, 0.296), (0.213, 0.156, 0.143)


def dinov3_import_root(repo):
    """The directory to put on sys.path so that `import dinov3` works.

    hubconf.py does `from dinov3.hub.backbones import ...`. Two layouts exist:
      * <repo>/dinov3/...        (the GitHub clone)  -> put <repo> on the path
      * <repo> IS the package    (ConInfer's copy: <repo>/hub, <repo>/logging)
                                 -> put <repo>.parent on the path
    ⛔ Never put the package directory itself on the path: its `logging/`
    subpackage shadows the standard library and breaks `import torch`.
    """
    repo = Path(repo)
    if (repo / 'dinov3' / '__init__.py').is_file():
        return repo
    if repo.name == 'dinov3' and (repo / 'hub').is_dir():
        return repo.parent
    raise SystemExit(f'⛔ cannot find the dinov3 package under {repo} '
                     f'(expected {repo}/dinov3/, or {repo} itself to be the package)')


def run_dinov3(args):
    repo = Path(args.repo).expanduser().resolve()
    root = dinov3_import_root(repo)
    # drop the package dir if a PYTHONPATH put it there, BEFORE torch is imported
    sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != repo]
    sys.path.insert(0, str(root))
    import torch
    from PIL import Image
    out = Path(args.out).expanduser()
    if not (out / 'sam3' / '_done').is_file():
        raise SystemExit('⛔ run the `sam3` step first -- it draws the pixels this step reads')
    meta = json.loads((out / 'meta.json').read_text())
    wts = Path(args.weights).expanduser()
    for p in (repo / 'hubconf.py', wts):
        if not p.exists():
            raise SystemExit(f'⛔ not found: {p}')
    model = torch.hub.load(str(repo), 'dinov3_vitl16', source='local', weights=str(wts))
    model = model.cuda().eval()
    (out / 'dinov3').mkdir(exist_ok=True)
    mean = torch.tensor(SAT_MEAN).view(1, 3, 1, 1).cuda()
    std = torch.tensor(SAT_STD).view(1, 3, 1, 1).cuda()
    img_dir, ext = Path(meta['img_dir']), meta['ext']
    stems = meta['cal'] + meta['held']
    t0 = time.time()
    for i, stem in enumerate(stems, 1):
        px = np.load(out / 'pixels' / f'{stem}.npz')
        image = Image.open(img_dir / f'{stem}{ext}').convert('RGB')
        W_, H_ = image.size
        x = torch.as_tensor(np.asarray(image), dtype=torch.float32).permute(2, 0, 1)[None].cuda() / 255
        x = torch.nn.functional.interpolate(x, size=(args.size, args.size), mode='bilinear',
                                            align_corners=False)
        x = (x - mean) / std
        with torch.no_grad():
            f = model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0][0]  # (C,h,w)
        feats = sample_map(f, px['yx'], H_, W_, torch)
        np.savez_compressed(out / 'dinov3' / f'{stem}.npz', feat=feats.astype(np.float16),
                            shape=np.array(f.shape))
        if i % 100 == 0 or i == len(stems):
            print(f'  {i}/{len(stems)}  {(time.time() - t0) / i:.2f} s/tile', flush=True)
    (out / 'dinov3' / '_done').write_text('ok\n')
    print(f'DINOv3 done: feature grid {tuple(f.shape)} at input {args.size}')


# --------------------------------------------------------------------------- #
def auc(x, y):
    rk = np.argsort(np.argsort(x, kind='stable'), kind='stable') + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prototypes(Fc, gc, nc):
    Fn = Fc / np.maximum(np.linalg.norm(Fc, axis=1, keepdims=True), 1e-8)
    P = np.zeros((nc, Fc.shape[1]))
    for c in range(nc):
        m = gc == c + 1
        if m.any():
            v = Fn[m].mean(0)
            P[c] = v / max(np.linalg.norm(v), 1e-8)
    return P


def cosines(F_, P):
    Fn = F_ / np.maximum(np.linalg.norm(F_, axis=1, keepdims=True), 1e-8)
    return Fn @ P.T


def analyse(args):
    out = Path(args.out).expanduser()
    meta = json.loads((out / 'meta.json').read_text())
    classes, bg = meta['classes'], int(meta['bg'])
    nc = len(classes)
    a, b = (classes.index(s) for s in args.pair.split(','))
    real = [c for c in range(nc) if c != bg]
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    def load(stems, src, key):
        return np.concatenate([np.load(out / src / f'{s}.npz')[key].astype(np.float32)
                               for s in stems])

    gcal = np.concatenate([np.load(out / 'pixels' / f'{s}.npz')['gt'] for s in meta['cal']])
    ghel = np.concatenate([np.load(out / 'pixels' / f'{s}.npz')['gt'] for s in meta['held']])
    sources = {'sam3_vis': ('sam3', 'vis'), 'sam3_fpn0': ('sam3', 'fpn0')}
    if (out / 'dinov3' / '_done').is_file():
        sources['dinov3'] = ('dinov3', 'feat')
    else:
        log('⚠️ DINOv3 features absent -- that source is not scored')
    tcal, thel = load(meta['cal'], 'sam3', 'text'), load(meta['held'], 'sam3', 'text')

    pair_c = np.isin(gcal, [a + 1, b + 1])
    pair_h = np.isin(ghel, [a + 1, b + 1])
    yc, yh = gcal[pair_c] == a + 1, ghel[pair_h] == a + 1
    tdiff = lambda T: np.log(T[:, a] + 1e-4) - np.log(T[:, b] + 1e-4)
    t_c, t_h = tdiff(tcal[pair_c]), tdiff(thel[pair_h])
    auc_text = auc(t_h, yh)

    log(f'# Feature screen -- {out}\n')
    log(f'{len(meta["cal"])} calibration tiles build prototypes; {len(meta["held"])} held-out '
        f'tiles scored; pair `{classes[a]}` vs `{classes[b]}`\n')
    log('## Gates\n')
    log(f'- F0 text pair AUC here {auc_text:.3f} vs the self-exemplar screen\'s 0.874 '
        f'{"✅" if abs(auc_text - 0.874) <= 0.02 else "⛔"}')
    log(f'- F1 calibration pixels: {classes[a]} {int((gcal == a + 1).sum())}, '
        f'{classes[b]} {int((gcal == b + 1).sum())} '
        f'{"✅" if min((gcal == a + 1).sum(), (gcal == b + 1).sum()) >= 50 else "⛔"}\n')

    def acc_real(pred, g):
        m = np.isin(g, [c + 1 for c in real])
        return 100 * float((pred[m] == g[m] - 1).mean())

    log('## Pair separability, held-out pixels\n')
    log('| source | pair AUC | text + α·proto AUC | α (fitted on calibration) | Δ vs text |')
    log('|---|---|---|---|---|')
    log(f'| text (SAM 3 head) | **{auc_text:.3f}** | — | — | — |')
    res = {'text': dict(auc=auc_text)}
    alphas = np.concatenate([[0], np.logspace(-2, 2, 40)])
    for name, (src, key) in sources.items():
        Fc, Fh = load(meta['cal'], src, key), load(meta['held'], src, key)
        P = prototypes(Fc, gcal, nc)
        Cc, Ch = cosines(Fc, P), cosines(Fh, P)
        p_c = Cc[pair_c][:, a] - Cc[pair_c][:, b]
        p_h = Ch[pair_h][:, a] - Ch[pair_h][:, b]
        a_proto = auc(p_h, yh)
        # alpha chosen on CALIBRATION pixels only
        best = max(alphas, key=lambda al: auc(t_c + al * p_c, yc))
        a_comb = auc(t_h + best * p_h, yh)
        acc_p = acc_real(Ch.argmax(1), ghel)
        res[name] = dict(auc=a_proto, auc_comb=a_comb, alpha=float(best), acc_proto=acc_p)
        log(f'| proto({name}) | {a_proto:.3f} | **{a_comb:.3f}** | {best:.3g} | '
            f'{a_comb - auc_text:+.3f} |')
    acc_t = acc_real(thel.argmax(1), ghel)
    log(f'\nmulti-class accuracy on real-class pixels: text argmax {acc_t:.1f}%  ·  '
        + '  ·  '.join(f'proto({n}) {r["acc_proto"]:.1f}%' for n, r in res.items() if n != 'text'))

    log('\n## Predictions (prereg/predict_feature_separability.md)\n')
    feats = [n for n in res if n != 'text']
    best_n = max(feats, key=lambda n: res[n]['auc_comb'])
    p1 = res[best_n]['auc_comb'] - auc_text >= 0.05
    log(f'- **P1** some text + α·proto gains ≥ +0.05 AUC: **{"HOLDS" if p1 else "FAILS"}** '
        f'(best {best_n}: {res[best_n]["auc_comb"] - auc_text:+.3f})')
    log(f'- **P2** fpn0 ≥ vis: **{"HOLDS" if res["sam3_fpn0"]["auc"] >= res["sam3_vis"]["auc"] else "FAILS"}**'
        f' ({res["sam3_fpn0"]["auc"]:.3f} vs {res["sam3_vis"]["auc"]:.3f})')
    if 'dinov3' in res:
        log(f'- **P3** dinov3 > sam3_vis: **{"HOLDS" if res["dinov3"]["auc"] > res["sam3_vis"]["auc"] else "FAILS"}**'
            f' ({res["dinov3"]["auc"]:.3f} vs {res["sam3_vis"]["auc"]:.3f})')
    p4 = all(res[n]['acc_proto'] < acc_t for n in feats)
    log(f'- **P4** prototypes below text on multi-class accuracy: **{"HOLDS" if p4 else "FAILS"}**')
    if p1:
        where = 'SAM 3 features -> the loss is in TEXT GROUNDING' if best_n.startswith('sam3') \
            else 'only DINOv3 -> the information is outside SAM 3'
        log(f'\n**BRANCH: P1 holds via {best_n} ({where}).**')
    else:
        log('\n**CLOSURE: P1 fails for every source -- the grass/tree error is not recoverable '
            'from appearance features at this resolution.**')

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(lines) + '\n')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('sam3')
    s.add_argument('--segearth', default='~/SegEarth-OV-3')
    s.add_argument('--config', required=True)
    s.add_argument('--export', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--n', type=int, default=300, help='held-out tiles to score')
    s.add_argument('--cal-img-dir', default=None,
                   help='TRANSFER layout: the calibration split\'s images (relative to '
                        '--segearth), e.g. Vaihingen train. Omit for Potsdam\'s layout.')
    s.add_argument('--cal-ann-dir', default=None)
    d = sub.add_parser('dinov3')
    d.add_argument('--out', required=True)
    d.add_argument('--repo', required=True, help='the dinov3 code dir (has hubconf.py)')
    d.add_argument('--weights', required=True)
    d.add_argument('--size', type=int, default=1024, help='input side, a multiple of 16')
    a = sub.add_parser('analyse')
    a.add_argument('--out', required=True)
    a.add_argument('--pair', default='tree,grass')
    a.add_argument('--md', default=None)
    a.add_argument('--json', default=None)
    args = ap.parse_args()
    {'sam3': run_sam3, 'dinov3': run_dinov3, 'analyse': analyse}[args.mode](args)


if __name__ == '__main__':
    main()
