"""Run ProC-SAM3's own eval.py and cache its per-class score stack in THIS project's .npz format.

Same contract as coninfer_cache.py: OBSERVATION ONLY. Their main() runs unchanged; the
only substitutions are (1) the prompt-pool regeneration check, frozen to the shipped pool
(procsam3_run.py), and (2) the model's predict(), wrapped so that after it returns, the
SegDataSample's seg_logits / gt are written to disk. Nothing they compute is altered.

Stored per tile (same keys tau_cv.py / tau_oracle.py / argmax_reorder.py read):
  conf, pred (argmax, NOT thresholded), conf2, pred2, gt (0 = ignore, c+1 = class c),
  classes, and with --cache-full the (C, H, W) score stack `logits`.
Plus <out>/_meta.json: bg_idx, prob_thd, classes, stride, pool path + sha256.

GATES (printed at the end):
  * their mIoU (printed by mmengine) must equal the uninstrumented 46.06 on LoveDA;
  * RULE CHECK: the model's own pred_sem_seg must equal argmax(seg_logits) with
    winners below prob_thd sent to bg_idx -- the rule our fitting scripts assume.
    If it does not hold, ProC-SAM3's decision is not a thresholded argmax over the
    cached scores and NOTHING fitted on this cache describes their pipeline.

    conda activate procsam3 && cd ~/ProC-SAM3
    PYTHONPATH=$PWD:$PWD/configs python ~/FreeTraining-OVSS/scripts/procsam3_cache.py \\
        ./configs/cfg_loveda_local.py --out ~/outputs/procsam3_loveda/cache --cache-full
"""
import argparse
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import procsam3_run as PR                                       # noqa: E402

ST = dict(out=None, full=False, stride=1, n=0, lo=float('inf'), hi=float('-inf'),
          seen=set(), repeat=0, wraps=0, classes=None, thd=None, bg=None, mism=0, px=0, ignore=0)


def rule_pred(lg, thd, bg):
    import torch
    v, i = lg.max(0)
    if thd is None:
        return i
    t = torch.as_tensor(thd, dtype=lg.dtype, device=lg.device)
    t = t[i] if t.ndim == 1 else t
    return torch.where(v < t, torch.full_like(i, bg), i)


def dump(ds):
    import torch
    stem = Path(ds.metainfo.get('img_path', f'tile{ST["n"]:05d}')).stem
    if stem in ST['seen']:
        # eval.py may run the test loop more than once (e.g. a timing pass). The first
        # pass is cached; later passes are counted and NOT written, so a repeat can never
        # overwrite a tile or crash a two-hour run.
        ST['repeat'] += 1
        return
    ST['seen'].add(stem)
    lg = ds.seg_logits.data.float()
    if lg.ndim != 3:
        raise RuntimeError(f'expected (C,H,W) seg_logits, got {tuple(lg.shape)}')
    gt = ds.gt_sem_seg.data
    gt = gt[0] if gt.ndim == 3 else gt
    # ---- the rule check, at full resolution, on valid pixels ----------------
    if hasattr(ds, 'pred_sem_seg') and ST['bg'] is not None:
        pm = ds.pred_sem_seg.data
        pm = pm[0] if pm.ndim == 3 else pm
        rp = rule_pred(lg, ST['thd'], ST['bg'])
        v = gt != 255
        ST['mism'] += int(((pm != rp) & v).sum())
        ST['px'] += int(v.sum())
    s = ST['stride']
    lg, gt = lg[:, ::s, ::s], gt[::s, ::s]
    k = min(2, lg.shape[0])
    vals, idxs = torch.topk(lg, k=k, dim=0)
    ST['ignore'] += int((gt == 255).sum())
    gt_ours = torch.where(gt == 255, torch.zeros_like(gt), gt + 1)
    conf = vals[0]
    ST['lo'] = min(ST['lo'], float(conf.min()))
    ST['hi'] = max(ST['hi'], float(conf.max()))
    np.savez_compressed(
        ST['out'] / f'{stem}.npz',
        conf=conf.cpu().numpy().astype(np.float16),
        pred=idxs[0].cpu().numpy().astype(np.uint8),
        conf2=(vals[1] if k > 1 else vals[0]).cpu().numpy().astype(np.float16),
        pred2=(idxs[1] if k > 1 else idxs[0]).cpu().numpy().astype(np.uint8),
        gt=gt_ours.cpu().numpy().astype(np.uint8),
        classes=np.array(ST['classes']),
        **({'logits': lg.cpu().numpy().astype(np.float16)} if ST['full'] else {}))
    ST['n'] += 1
    if ST['n'] % 250 == 0:
        print(f'  cached {ST["n"]}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache-full', action='store_true')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--img-dir', default=None,
                    help='absolute tile dir to evaluate instead of the config\'s (with --ann-dir); '
                         'only the dataset paths change, never the model')
    ap.add_argument('--ann-dir', default=None)
    args, rest = ap.parse_known_args()
    if bool(args.img_dir) != bool(args.ann_dir):
        raise SystemExit('--img-dir and --ann-dir go together')
    ST['full'], ST['stride'] = args.cache_full, args.stride
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ST['out'] = out

    root = os.getcwd()
    for p in (os.path.join(root, 'configs'), root):
        if p not in sys.path:
            sys.path.insert(0, p)
    E = importlib.import_module('eval')
    pool = {}

    def frozen(cfg, a):
        if args.img_dir:                       # dataset paths only; the model dict is untouched
            ds = cfg.test_dataloader.dataset
            ds.data_root = '/'
            ds.data_prefix = dict(img_path=str(Path(args.img_dir).resolve()),
                                  seg_map_path=str(Path(args.ann_dir).resolve()))
            print(f'  dataset paths set to {ds.data_prefix}')
        m = cfg.get('model', {})
        if m.get('enable_expanded_prompt', False):
            if hasattr(E, 'normalize_optimize_method'):
                m['optimize_method'] = E.normalize_optimize_method(m.get('optimize_method', 'guided'))
            p = m.get('expanded_prompt_pool_path')
            if not p or not os.path.isfile(p):
                raise SystemExit(f'[frozen] prompt pool {p!r} not found -- refusing to regenerate')
            pool.update(path=p, sha256=PR.sha256(p))
            print(f'[frozen] using SHIPPED prompt pool {p}\n[frozen] sha256 {pool["sha256"]}')
        cfg.model = m
    E.check_and_generate_expanded_prompt_pool = frozen

    from mmengine.runner import Runner
    orig_test = Runner.test

    def test(self, *a, **k):
        model = self.model.module if hasattr(self.model, 'module') else self.model
        ds = self.test_dataloader.dataset
        ST['classes'] = list(ds.metainfo.get('classes', []))
        if not ST['classes']:
            raise SystemExit('could not read class names from the dataset metainfo')
        ST['thd'] = getattr(model, 'prob_thd', None)
        ST['bg'] = getattr(model, 'bg_idx', None)
        n = len(ds)
        free = shutil.disk_usage(out).free / 1e9
        if args.cache_full:
            gb = (1024 // args.stride) ** 2 * 2 * len(ST['classes']) * n / 1e9
            print(f'  --cache-full: ~{gb:.1f} GB uncompressed for {n} tiles at stride '
                  f'{args.stride} (1024² assumed); {free:.1f} GB free')
            if gb > free * 0.9:
                raise SystemExit(f'⛔ not enough disk ({gb:.1f} GB vs {free:.1f} free); '
                                 f'use --stride 2 or free space')
        cls = type(model)
        op = cls.predict
        if getattr(op, '_procsam3_cache', False):      # nested test(): already wrapped
            return orig_test(self, *a, **k)
        ST['wraps'] += 1

        def predict(slf, *pa, **pk):
            outs = op(slf, *pa, **pk)
            for d in outs:
                dump(d)
            return outs
        predict._procsam3_cache = True
        cls.predict = predict
        print(f'  {cls.__name__}.predict wrapped (read-only); prob_thd {ST["thd"]}, '
              f'bg_idx {ST["bg"]}; {len(ST["classes"])} classes')
        try:
            return orig_test(self, *a, **k)
        finally:
            cls.predict = op
    Runner.test = test

    sys.argv = ['eval.py', args.config] + rest
    E.main()

    thd = ST['thd'].tolist() if hasattr(ST['thd'], 'tolist') else ST['thd']
    (out / '_meta.json').write_text(json.dumps(dict(
        bg_idx=ST['bg'], prob_thd=thd, classes=ST['classes'], stride=args.stride,
        pool=pool, config=args.config, tiles=ST['n'], source='ProC-SAM3'), indent=1))
    print(f'\n  cached {ST["n"]} tiles -> {out}  (test passes wrapped: {ST["wraps"]}, '
          f'repeated tiles skipped: {ST["repeat"]})')
    print(f'  conf range [{ST["lo"]:.4f}, {ST["hi"]:.4f}]'
          + ('  ✅ inside [0,1]' if ST['lo'] >= -1e-6 and ST['hi'] <= 1 + 1e-6
             else '  ⛔ OUTSIDE [0,1]: the threshold grid does not apply'))
    if ST['px']:
        r = ST['mism'] / ST['px']
        print(f'  RULE CHECK: model pred vs thresholded argmax of seg_logits differ on '
              f'{ST["mism"]:,} of {ST["px"]:,} valid px ({100 * r:.4f}%)'
              + ('  ✅' if r < 1e-4 else '  ⛔ the cache does NOT describe their decision'))
    else:
        print('  ⛔ RULE CHECK not run (no pred_sem_seg or no bg_idx on the model)')
    print('  GATE: the mmengine mIoU above must equal the uninstrumented run (LoveDA 46.06).')
    print('ALL_DONE')


if __name__ == '__main__':
    main()
