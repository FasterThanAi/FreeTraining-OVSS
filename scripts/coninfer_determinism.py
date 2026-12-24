"""Why does ConInfer, run on one tile alone, disagree with the recorded ConInfer cache?

The family run's same-model check (prereg/predict_context_family.md) found 76% pixel agreement on
the first tile. Two explanations predict different things:

  RANDOM   ConInfer's GMM / k-means has a random initialisation:
           two unseeded runs of the same tile disagree; two seeded runs agree.
  BATCH    the GMM is fitted over the whole dataloader batch (the cache used batches of the
           config's batch_size): a tile run inside its ORIGINAL batch reproduces the cache, run
           alone it does not.

For each tile it prints: unseeded repeat, seeded repeat, alone vs cache, in-original-batch vs cache.
Observation only; nothing is written except stdout.

    conda activate coninfer && cd ~/ConInfer
    python ~/FreeTraining-OVSS/scripts/coninfer_determinism.py --config configs_ConInfer/cfg_potsdam_1gpu.py \
        --img-dir <tiles> --ref-cache ~/outputs/coninfer_potsdam_full/cache
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--ref-cache', required=True)
    ap.add_argument('--stems', default='2_13_1024_1536_1536_2048', help='comma list; the first failed the check')
    ap.add_argument('--extra', type=int, default=2, help='also test this many tiles spread through the split')
    ap.add_argument('--batch', type=int, default=0, help='batch size the cache was made with (default: config)')
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    import coninfer_cache  # noqa: F401  registers ConInfer's / SegEarth-OV's segmentors
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmseg.registry import MODELS
    from mmseg.apis import inference_model
    import context_spill as cs

    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get('default_scope', 'mmseg'))
    model = MODELS.build(cfg.model)
    model.cfg = cfg
    model.to('cuda').eval()
    if 'test_pipeline' not in model.cfg:
        model.cfg.test_pipeline = cfg.test_dataloader.dataset.pipeline
    bs = args.batch or int(cfg.test_dataloader.get('batch_size', 1))
    t = model.prob_thd
    tau = np.asarray(t.detach().cpu().numpy() if hasattr(t, 'detach') else t, np.float32)
    bg = int(model.bg_idx)
    print(f'{type(model).__name__}: prob_thd {tau}, bg_idx {bg}, batch size of the cache run assumed {bs}')

    img_dir, ref = Path(args.img_dir).expanduser(), Path(args.ref_cache).expanduser()
    ext = next(e for e in cs.cp.EXTS if any(img_dir.glob(f'*{e}')))
    allst = sorted(p.stem for p in img_dir.glob(f'*{ext}'))          # mmseg sorts by path too
    stems = [s for s in args.stems.split(',') if s]
    stems += [allst[(k + 1) * len(allst) // (args.extra + 1)] for k in range(args.extra)]
    path = lambda s: str(img_dir / f'{s}{ext}')  # noqa: E731
    pred = lambda r: r.pred_sem_seg.data[0].cpu().numpy()  # noqa: E731

    rows = []
    for s in stems:
        rp = cs.ref_pred(ref, s, tau, bg)
        if rp is None:
            print(f'  {s}: not in the reference cache, skipped')
            continue
        pr, st = rp
        valid = np.load(ref / f'{s}.npz')['gt'] > 0
        ag = lambda a, b: float((a[valid] == b[valid]).mean())  # noqa: E731
        sub = lambda p: p[::st, ::st]  # noqa: E731
        u1, u2 = sub(pred(inference_model(model, path(s)))), sub(pred(inference_model(model, path(s))))
        torch.manual_seed(0)
        s1 = sub(pred(inference_model(model, path(s))))
        torch.manual_seed(0)
        s2 = sub(pred(inference_model(model, path(s))))
        i = allst.index(s)
        batch = allst[i // bs * bs:i // bs * bs + bs]
        pb = sub(pred(inference_model(model, [path(x) for x in batch])[batch.index(s)]))
        row = dict(stem=s, rep=ag(u1, u2), seeded=ag(s1, s2), alone=ag(u1, pr), batch=ag(pb, pr),
                   batch_alone=ag(pb, u1))
        rows.append(row)
        print(f'  {s}: unseeded repeat {100 * row["rep"]:.2f}% · seeded repeat {100 * row["seeded"]:.2f}% · '
              f'alone vs cache {100 * row["alone"]:.2f}% · in its batch of {len(batch)} vs cache '
              f'{100 * row["batch"]:.2f}% · in-batch vs alone {100 * row["batch_alone"]:.2f}%', flush=True)
    if not rows:
        raise SystemExit('⛔ no tile could be checked')
    m = {k: float(np.mean([r[k] for r in rows])) for k in ('rep', 'seeded', 'alone', 'batch')}
    print(f'MEAN: repeat {100 * m["rep"]:.2f}% · seeded {100 * m["seeded"]:.2f}% · alone vs cache '
          f'{100 * m["alone"]:.2f}% · in-batch vs cache {100 * m["batch"]:.2f}%')
    if m['batch'] >= 0.99 and m['alone'] < 0.95:
        print('VERDICT: BATCH — predictions depend on which tiles share the batch; alone ≠ published run.')
    elif m['rep'] < 0.99 and m['seeded'] >= 0.999:
        print('VERDICT: RANDOM — unseeded runs differ, seeded runs agree.')
    elif m['rep'] < 0.99:
        print('VERDICT: RANDOM even when seeded (nondeterministic kernels or unseeded generators).')
    else:
        print('VERDICT: NEITHER — repeatable and batch does not restore the cache: config/model differs.')


if __name__ == '__main__':
    main()
