"""
Run ConInfer and cache (gt, pred, conf) in THIS project's .npz format.

WHY. §7.1a: ConInfer thresholds per-class scores with a single global `prob_thd`
(0.8 on LoveDA). That is exactly the design our per-class calibration replaces, and
our fit needs nothing but per-pixel `(gt, pred, conf)`. If it works on their CLIP
backbone as well as on SAM 3, the claim stops being "worth +1.18 on SAM 3" and
becomes "a property of any pipeline that thresholds per-class scores" -- which
answers "is this a SAM 3 quirk?", a question the paper currently cannot.

⭐ WHY THE REPRODUCTION GAP DOES NOT MATTER HERE. Our ConInfer run gives 36.99
against their published 39.33. This measures a DELTA on our own run, and a delta is
robust to a constant offset: if per-class τ adds +X to their scores as we measured
them, that is a valid statement about the method transferring to a different
backbone regardless of the absolute.

⭐ ZERO EDITS TO THEIR SOURCE. mmseg's `postprocess_result` leaves `seg_logits`,
`pred_sem_seg` and `gt_sem_seg` on each `SegDataSample` at ORIGINAL resolution, so
everything we need is available AFTER their `predict()` returns. We wrap it,
call it unmodified, and read the result. Their file is never touched, which means
the observation-only property is structural rather than something to verify by
diffing.

⚠️ VALIDATION GATE. This must print the SAME mIoU as the un-instrumented run
(LoveDA: 36.99). A wrapper that only reads cannot change it -- if the number moves,
something is wrong and the cache must not be used.

    cd ~/ConInfer && python ~/FreeTraining-OVSS/scripts/coninfer_cache.py \
        --config configs_ConInfer/cfg_loveda_1gpu.py \
        --out ~/outputs/coninfer_loveda/cache

⭐ `--cache-full` ALSO stores the per-class score stack, which argmax_reorder.py
needs. `pred` is an argmax, and an argmax stops being a sufficient statistic the
moment a per-class scale can reorder it -- so the whole (C, H, W) tensor is
required, at roughly 10x the cache size. It is the same tensor `predict()`
already returned, so this stays observation-only.

    cd ~/ConInfer && python ~/FreeTraining-OVSS/scripts/coninfer_cache.py \
        --config configs_ConInfer/cfg_loveda_1gpu.py --cache-full \
        --out ~/outputs/coninfer_loveda_full/cache
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import Runner

# Their modules. This script must be run with cwd=~/ConInfer, both because their
# configs use paths relative to it and because the repo VENDORS open_clip and
# dinov3 -- the local copies must win over anything pip installed.
sys.path.insert(0, str(Path.cwd()))
if (Path.cwd() / 'segearth_segmentor.py').is_file():
    import segearth_segmentor      # noqa: F401,E402  (registers SegEarthSegmentation)
elif (Path.cwd() / 'segmentor.py').is_file():
    import segmentor               # noqa: F401,E402  (RSCLIP's repo: registers RSCLIPSegmentation)
else:
    raise SystemExit('run from a SegEarth-OV, ConInfer or RSCLIP checkout (no segmentor module in cwd)')
import custom_datasets             # noqa: F401,E402
try:                               # absent in the upstream SegEarth-OV repo
    import ConInfer_segmentor      # noqa: F401,E402
except ImportError:
    ConInfer_segmentor = None

# ---- SimFeatUp's adaptive convolution ---------------------------------------
# Upstream SegEarth-OV (feature_up=True) calls FeatUp's COMPILED CUDA op
# `AdaptiveConv`; when it is absent `simfeatup_dev/upsamplers.py` sets it to None
# and crashes with "'NoneType' object has no attribute 'apply'". It cannot be built
# here (system nvcc 13.3 vs torch's cu121, WEEK1_RESULTS §2). The same file ships
# the reference math, `adaptive_conv_py_simple`, but it materialises a
# (C, k², H, W) unfold -- ~6 GB at the last 112->224 step. This computes the
# IDENTICAL sum, out[b,c,h,w] = Σ_ij x[b,c,h+i,w+j] · f[b,h,w,i,j], one kernel
# offset at a time, accumulating in float32. Tested equal to the reference in
# scripts/test_adaptive_conv.py. ⚠️ A deviation from their environment: report it,
# and rely on the reproduction gate (published mIoU) to catch any difference.
def adaptive_conv_offsets(x, filters):
    b, c, h1, w1 = x.shape
    b2, h2, w2, k, k2 = filters.shape
    assert b == b2 and k == k2 and h2 == h1 - k + 1 and w2 == w1 - k + 1
    out = torch.zeros((b, c, h2, w2), dtype=torch.float32, device=x.device)
    f = filters.float()
    for i in range(k):
        for j in range(k):
            out += x[:, :, i:i + h2, j:j + w2].float() * f[:, :, :, i, j].unsqueeze(1)
    return out.to(x.dtype)


class AdaptiveConvTorch:
    @staticmethod
    def apply(x, filters):
        return adaptive_conv_offsets(x, filters)


try:
    from simfeatup_dev import upsamplers as _UPS
except ImportError:                 # repo without SimFeatUp
    _UPS = None
ADAPTIVE_CONV = 'n/a'
if _UPS is not None:
    if getattr(_UPS, 'AdaptiveConv', None) is None:
        _UPS.AdaptiveConv = AdaptiveConvTorch
        ADAPTIVE_CONV = 'torch-fallback'
        print('  ⚠️ FeatUp CUDA AdaptiveConv not installed: using the pure-torch '
              'equivalent (scripts/test_adaptive_conv.py)')
    else:
        ADAPTIVE_CONV = 'cuda'

STATE = dict(out=None, classes=None, n=0, lo=float('inf'), hi=float('-inf'),
             ignore=0, seen=set(), full=False, thd=None, bg=None, mism=0, px=0, repeat=0)


def rule_pred(lg, thd, bg):
    """The decision our fitting scripts assume: argmax, winners below prob_thd -> bg_idx."""
    v, i = lg.max(0)
    return torch.where(v < thd, torch.full_like(i, bg), i)


def dump(ds):
    st = STATE
    lg = ds.seg_logits.data.float()                     # (C, H, W), original size
    if lg.ndim != 3:
        raise RuntimeError(f'expected (C,H,W) seg_logits, got {tuple(lg.shape)}')
    k = min(2, lg.shape[0])
    vals, idxs = torch.topk(lg, k=k, dim=0)

    gt = ds.gt_sem_seg.data
    gt = gt[0] if gt.ndim == 3 else gt

    # ---- RULE CHECK: the model's own prediction must equal the thresholded
    # argmax of the scores we cache, or nothing fitted on the cache describes it.
    if hasattr(ds, 'pred_sem_seg') and st['bg'] is not None:
        pm = ds.pred_sem_seg.data
        pm = pm[0] if pm.ndim == 3 else pm
        rp = rule_pred(lg, st['thd'], st['bg'])
        valid = gt != 255
        st['mism'] += int(((pm.to(rp.device) != rp) & valid.to(rp.device)).sum())
        st['px'] += int(valid.sum())

    # ---- convert to THIS project's convention -----------------------------
    # labels.py: mask value 0 = no-data/ignore, i+1 = classes[i].
    # mmseg with reduce_zero_label=True has already shifted (raw 0 -> 255 ignore,
    # raw c -> c-1); with reduce_zero_label=False the values are 0..C-1 directly.
    # Adding 1 and mapping 255 -> 0 lands both cases on our convention, which is
    # exactly what measure_discard_rate.py writes.
    ignore = int((gt == 255).sum())
    st['ignore'] += ignore
    gt_ours = torch.where(gt == 255, torch.zeros_like(gt), gt + 1)

    conf = vals[0]
    st['lo'] = min(st['lo'], float(conf.min()))
    st['hi'] = max(st['hi'], float(conf.max()))

    stem = Path(ds.metainfo.get('img_path', f'tile{st["n"]:05d}')).stem
    if stem in st['seen']:
        raise RuntimeError(f'duplicate tile stem {stem!r} -- would overwrite a cache entry')
    st['seen'].add(stem)

    k_ = st.get('stride', 1)
    if k_ > 1:                      # cache-only subsample; everything above stayed full-res
        conf, vals, idxs, gt_ours, lg = (conf[::k_, ::k_], vals[:, ::k_, ::k_], idxs[:, ::k_, ::k_],
                                         gt_ours[::k_, ::k_], lg[:, ::k_, ::k_])
    if st.get('hist_only'):
        # ⭐ HISTOGRAM-ONLY (prereg/predict_resolvability_phase2.md). Exactly what
        # resolve_test.py derives from a --cache-full cache: scores rounded to float16 (as
        # the full cache stores them), argmax, raw winner score binned into 200, on this
        # grid. ~40 KB per tile instead of a (C, H, W) stack. Observation-only as before.
        from resolve_test import tile_hist
        H, digest = tile_hist(lg.cpu().numpy(), gt_ours.cpu().numpy())
        np.savez_compressed(st['out'] / f'{stem}.npz', hist=H.astype(np.int32), gt_digest=digest,
                            classes=np.array(st['classes']))
        st['n'] += 1
        if st['n'] % 250 == 0:
            print(f'  cached {st["n"]}')
        return
    np.savez_compressed(
        st['out'] / f'{stem}.npz',
        conf=conf.cpu().numpy().astype(np.float16),
        pred=idxs[0].cpu().numpy().astype(np.uint8),
        conf2=(vals[1] if k > 1 else vals[0]).cpu().numpy().astype(np.float16),
        pred2=(idxs[1] if k > 1 else idxs[0]).cpu().numpy().astype(np.uint8),
        gt=gt_ours.cpu().numpy().astype(np.uint8),
        classes=np.array(st['classes']),
        # <<< ARGMAX SCALING. `pred` is an argmax and stops being a sufficient
        # statistic the moment a per-class scale can reorder it, so the whole
        # (C, H, W) stack is required. Still observation-only: this is the same
        # tensor `predict()` already returned, written out unchanged.
        **({'logits': lg.cpu().numpy().astype(np.float16)} if st['full'] else {}),
    )
    st['n'] += 1
    if st['n'] % 250 == 0:
        print(f'  cached {st["n"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--work-dir', default='./out_cache')
    ap.add_argument('--cache-full', action='store_true',
                    help='also store the per-class score stack, needed by '
                         'argmax_reorder.py. Roughly 10x the cache size.')
    ap.add_argument('--cfg-options', nargs='+', default=None, metavar='KEY=VALUE',
                    help='override config keys, e.g. model.model_type=SCLIP model.feature_up=False '
                         '(mmengine DictAction syntax). Recorded in _meta.json.')
    ap.add_argument('--extra-module', action='append', default=[],
                    help='a .py file to import before building the runner (registers a dataset '
                         'class the repo lacks, e.g. configs/segearth/dlrsd_dataset.py)')
    ap.add_argument('--cache-stride', type=int, default=1,
                    help='write every k-th pixel in each axis to the CACHE only (arr[..., ::k, ::k]). '
                         'The reported mIoU and the rule check stay at full resolution. A uniform '
                         'subsample of the (score, label) joint distribution: no interpolation. '
                         'Verified on UAVid at k=4: published-tau row 55.49 vs 55.48.')
    ap.add_argument('--hist-only', action='store_true',
                    help='write only each tile\'s (gt, pred, 200-bin conf) histogram on the --cache-stride '
                         'grid, from float16-rounded scores: what a published-setting (rung A) comparison '
                         'needs, ~40 KB/tile. Exclusive with --cache-full. Default behaviour unchanged.')
    args = ap.parse_args()
    if args.hist_only and args.cache_full:
        raise SystemExit('--hist-only and --cache-full are exclusive')
    STATE['hist_only'] = args.hist_only
    if args.cache_stride < 1:
        raise SystemExit('--cache-stride must be >= 1')
    STATE['full'] = args.cache_full
    STATE['stride'] = args.cache_stride

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    STATE['out'] = out

    import importlib.util
    for mp in args.extra_module:
        mp = Path(mp).expanduser().resolve()
        spec = importlib.util.spec_from_file_location(mp.stem, mp)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        print(f'  imported {mp}')
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        from mmengine.config import DictAction
        _p = argparse.ArgumentParser()
        _p.add_argument('--o', nargs='+', action=DictAction)
        opts = _p.parse_args(['--o', *args.cfg_options]).o
        cfg.merge_from_dict(opts)
        print(f'  config overrides: {opts}')
    cfg.work_dir = args.work_dir
    cfg.launcher = 'none'

    runner = Runner.from_cfg(cfg)

    ds = runner.test_dataloader.dataset
    classes = list(getattr(ds, 'METAINFO', {}).get('classes', []) or
                   ds.metainfo.get('classes', []))
    if not classes:
        raise SystemExit('could not read class names from the dataset metainfo')
    STATE['classes'] = classes
    print(f'  classes ({len(classes)}): {", ".join(classes)}')
    if args.cache_full:
        import shutil
        free = shutil.disk_usage(out).free / 1e9
        n_est = len(runner.test_dataloader.dataset)
        # Size from the FIRST tile's real shape (Potsdam is 512², LoveDA 1024²);
        # an assumed 1024² over-estimated Potsdam 4x and could refuse a run that fits.
        try:
            from PIL import Image
            w0, h0 = Image.open(runner.test_dataloader.dataset.get_data_info(0)['img_path']).size
        except Exception:                                       # noqa: BLE001
            w0 = h0 = 1024
        gb = w0 * h0 * 2 / 1e9 * len(classes) * n_est / args.cache_stride ** 2   # float16, uncompressed
        print(f'  --cache-full: storing the full ({len(classes)}, H, W) score '
              f'stack.\n    ~{gb:.1f} GB uncompressed for {n_est} tiles at {w0}x{h0}; '
              f'{free:.1f} GB free.')
        if gb > free * 0.9:
            raise SystemExit(
                f'\n⛔ Estimated {gb:.1f} GB against {free:.1f} GB free. Refusing '
                f'to start a multi-hour run that will fill the disk partway '
                f'through and leave a half-written cache -- which reads as valid.\n')

    # Wrap AFTER the runner is built, so construction is untouched. The class is
    # whatever the config built (ConInferSegmentation or SegEarthSegmentation).
    cls = type(runner.model)
    orig = cls.predict
    if getattr(orig, '_ovss_cache', False):
        raise SystemExit('predict() is already wrapped -- refusing to cache twice')

    def wrapped(self, inputs, data_samples):
        outs = orig(self, inputs, data_samples)      # their code, unmodified
        for d in outs:
            dump(d)
        return outs

    wrapped._ovss_cache = True
    cls.predict = wrapped
    m = runner.model
    STATE['thd'] = float(m.prob_thd)
    STATE['bg'] = int(m.bg_idx)
    print(f'  {cls.__name__}.predict wrapped (read-only); prob_thd {STATE["thd"]}, '
          f'bg_idx {STATE["bg"]}\n')

    runner.test()

    st = STATE
    print(f'\n  cached {st["n"]} tiles -> {out}')
    print(f'  conf range observed: [{st["lo"]:.4f}, {st["hi"]:.4f}]')
    if st['lo'] < -1e-6 or st['hi'] > 1.0 + 1e-6:
        print('  ⚠️  conf is OUTSIDE [0,1]. tau_oracle bins thresholds over [0,1],')
        print('      so a raw-logit score would be binned wrongly. Check whether')
        print('      their postprocess applies a sigmoid/softmax before prob_thd.')
    else:
        print('  ✅ conf lies in [0,1], matching the threshold grid our scripts use.')
    print(f'  ignored (255) pixels: {st["ignore"]:,}')
    if st['px']:
        r = st['mism'] / st['px']
        print(f'  RULE CHECK: model pred vs thresholded argmax of seg_logits differ on '
              f'{st["mism"]:,} of {st["px"]:,} valid px ({100 * r:.4f}%)'
              + ('  ✅' if r < 1e-4 else '  ⛔ the cache does NOT describe their decision'))
    import json
    (out / '_meta.json').write_text(json.dumps(dict(
        bg_idx=st['bg'], prob_thd=st['thd'], classes=st['classes'], stride=st.get('stride', 1),
        hist_only=bool(st.get('hist_only')),
        cfg_options=args.cfg_options,
        config=args.config, tiles=st['n'], source=cls.__name__,
        adaptive_conv=ADAPTIVE_CONV), indent=1))
    print('\n  ⚠️ GATE: the mIoU above must match the un-instrumented run exactly')
    print('     (ConInfer LoveDA: 36.99). A read-only wrapper cannot change it; if it')
    print('     moved, do not use this cache.')
    print('ALL_DONE')


if __name__ == '__main__':
    main()
