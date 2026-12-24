"""
Run CPR-SAM3 on our tiles and cache its label maps for the wave-2 audit (prereg/predict_audit_wave2.md).

CPR-SAM3 emits labels, not scores (its model.py deletes seg_logits), so the cache holds, per tile, on
the grid arr[::g, ::g]:
  maps  (F, h, w) uint8   F = 1 + 8: its `official` map (SegEarth-OV3 inside CPR) and the eight
                          `evidence_max_<route>` output families, one of which it publishes per dataset
  gt    (h, w)   uint8    this project's convention: 0 = ignore, class i -> i + 1
The model is CPR's own code, built by its own runtime from its pinned SegEarth-OV3 checkout; this
script only wraps predict() after the runner is built and reads what it returns (observation only).

Gate G1-C (printed): the model's final prediction equals the stored map of its published family on
every labelled pixel. The mIoU mmseg prints is CPR-pub on these tiles (gate G2-C).

    cd ~/CPR-SAM3 && conda activate cprsam3
    python ~/FreeTraining-OVSS/scripts/cpr_cache.py --dataset potsdam --paths paths.json \
        --img-dir IMG --ann-dir ANN --bank artifacts/potsdam_all.pt --out ~/outputs/cpr/potsdam_all
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / 'tools'))

STATE = dict(n=0, mism=0, px=0, seen=set(), t0=None)
# CPR's tools/eval.py sets cfg.randomness deterministic=True -> torch.use_deterministic_algorithms(True). The authors ran
# torch 2.10+cu128; our cprsam3 env has torch 2.4.1+cu121, where cuBLAS then refuses to run unless this workspace is
# fixed (20 Nov smoke stop on 4 of 4 datasets: RuntimeError in text_encoder_ve.py `pooled @ self.text_projection`).
# Set before torch initialises cuBLAS; it makes cuBLAS deterministic, which is what CPR's setting asks for.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def git_head(d):
    try:
        return subprocess.run(['git', '-C', str(d), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:                                       # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=('vaihingen', 'potsdam', 'loveda', 'openearthmap'))
    ap.add_argument('--paths', default='paths.json')
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--ann-dir', required=True)
    ap.add_argument('--bank', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--names-file', default=None, help='evaluate only these tile names (no suffix), one per line')
    ap.add_argument('--limit', type=int, default=0, help='first N tiles only (timing smoke test)')
    ap.add_argument('--work-dir', default=None)
    ap.add_argument('--allow-upstream-drift', action='store_true')
    ap.add_argument('--check-imports', action='store_true',
                    help='CPU check: run CPR setup, import its modules and build the config; no model, no GPU memory')
    a = ap.parse_args()

    import torch
    from _common import setup
    from cpr_sam3.runtime import model_config

    a.baseline = False
    # setup() -> cpr_sam3.runtime.initialize() puts the pinned SegEarth-OV3 checkout on sys.path. CPR's research
    # modules import `segearthov3_segmentor` at module level, so they can only be imported AFTER it (31 Oct stop:
    # ModuleNotFoundError, prereg/predict_audit_wave2.md amendment A1). CPR's own tools/eval.py has this order.
    paths, profile = setup(a)
    from cpr_sam3.research.cross_expert_trajectory_consensus.segmentor import OUTPUT_MODES, ROUTE_MODES
    from mmengine.runner import Runner
    bank = Path(a.bank).expanduser().resolve()
    if not bank.is_file():
        raise SystemExit(f'no prototype bank at {bank}')
    cfg, model = model_config(profile, paths, str(bank))
    if a.check_imports:
        fam = ['official'] + [f'evidence_max_{r}' for r in ROUTE_MODES]
        miss = [f for f in fam if f not in OUTPUT_MODES]
        if miss or f'evidence_max_{profile["output_family"]}' not in fam:
            raise SystemExit(f'output families not found in CPR: {miss}; published {profile["output_family"]}')
        print(f'CPR-IMPORTS OK | {a.dataset} | model {model["type"]} | published evidence_max_'
              f'{profile["output_family"]} | {len(fam)} families | torch {torch.__version__}')
        return
    cfg.model = model
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    d = cfg.test_dataloader.dataset
    d.data_root = ''
    d.data_prefix = dict(img_path=str(Path(a.img_dir).expanduser().resolve()),
                         seg_map_path=str(Path(a.ann_dir).expanduser().resolve()))
    names_file = a.names_file
    if a.limit:
        sfx = d.get('img_suffix', None)
        imgs = sorted(p.stem for p in Path(d.data_prefix['img_path']).iterdir() if p.is_file()
                      and (sfx is None or p.name.endswith(sfx)))
        if names_file:
            keep = set(Path(names_file).read_text().split())
            imgs = [s for s in imgs if s in keep]
        names_file = str(out / '_limit_names.txt')
        Path(names_file).write_text('\n'.join(imgs[:a.limit]) + '\n')
    if names_file:
        d.ann_file = str(Path(names_file).expanduser().resolve())
    cfg.test_dataloader.num_workers = 2
    cfg.test_dataloader.persistent_workers = False
    cfg.test_dataloader.batch_size = 1
    cfg.launcher = 'none'
    cfg.work_dir = str(Path(a.work_dir or out / '_work').resolve())
    cfg.randomness = dict(seed=0, deterministic=True)
    cfg.test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
    runner = Runner.from_cfg(cfg)
    # Same version gap (20 Nov): mmseg's IoUMetric calls torch.histc on CUDA, which torch 2.4.1 has no deterministic
    # kernel for. Determinism stays on; an op without a deterministic kernel warns instead of stopping. histc there
    # only counts integer pixels (exact in any order). Any model op that warns shows up in the log.
    torch.use_deterministic_algorithms(True, warn_only=True)

    m = runner.model
    fam_names = ['official'] + [f'evidence_max_{r}' for r in ROUTE_MODES]
    fam_idx = [OUTPUT_MODES.index(f) for f in fam_names]
    published = f'evidence_max_{profile["output_family"]}'
    pub_pos = fam_names.index(published)
    if fam_idx[pub_pos] != m._result_index:
        raise SystemExit('published family index does not match the model; fatal')
    classes = list(runner.test_dataloader.dataset.metainfo['classes'])
    g = a.grid
    print(f'  CPR-SAM3 on {a.dataset}: {len(runner.test_dataloader.dataset)} tiles, classes {classes}, '
          f'bg_idx {m.bg_idx}, published family {published}, grid {g}')

    cls = type(m)
    orig = cls.predict

    def dump(s):
        maps = s.cetc_candidate_preds.data.long()
        pred = s.pred_sem_seg.data[0].long()
        gt = s.gt_sem_seg.data[0].long().to(pred.device)
        valid = gt != 255
        STATE['mism'] += int(((pred != maps[m._result_index].to(pred.device)) & valid).sum())
        STATE['px'] += int(valid.sum())
        keep = maps[fam_idx][:, ::g, ::g]
        if int(keep.max()) > 255 or int(keep.min()) < 0:
            raise RuntimeError('label value outside uint8')
        gt_ours = torch.where(gt == 255, torch.zeros_like(gt), gt + 1)[::g, ::g]
        stem = Path(s.metainfo['img_path']).stem
        if stem in STATE['seen']:
            raise RuntimeError(f'duplicate tile {stem}')
        STATE['seen'].add(stem)
        np.savez_compressed(out / f'{stem}.npz', maps=keep.cpu().numpy().astype(np.uint8),
                            gt=gt_ours.cpu().numpy().astype(np.uint8))
        STATE['n'] += 1
        if STATE['n'] == 1:
            STATE['t0'] = time.time()
        if STATE['n'] % 100 == 0:
            el = time.time() - STATE['t0']
            print(f'  cached {STATE["n"]}  ({el / max(STATE["n"] - 1, 1):.2f} s/tile)', flush=True)

    def wrapped(self, inputs, data_samples):
        outs = orig(self, inputs, data_samples)          # CPR's code, unmodified
        for s in outs:
            dump(s)
        return outs

    cls.predict = wrapped
    t_start = time.time()
    metrics = runner.test()
    wall = time.time() - t_start
    r = STATE['mism'] / max(STATE['px'], 1)
    print(f'\n  cached {STATE["n"]} tiles -> {out}; {wall / max(STATE["n"], 1):.2f} s/tile overall')
    print(f'  G1-C: final prediction vs stored {published} map differ on {STATE["mism"]:,} of '
          f'{STATE["px"]:,} labelled px ({100 * r:.5f}%)' + ('  ok' if STATE['mism'] == 0 else '  FAIL'))
    sidecar = bank.with_suffix('.json')
    (out / '_meta.json').write_text(json.dumps(dict(
        method='CPR-SAM3', dataset=a.dataset, classes=classes, bg_idx=int(m.bg_idx),
        prob_thd=float(m.prob_thd) if not hasattr(m.prob_thd, '__len__') else list(m.prob_thd),
        families=fam_names, published=published, grid=g, tiles=STATE['n'],
        bank=str(bank), bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
        bank_references=json.loads(sidecar.read_text()).get('references') if sidecar.is_file() else None,
        cpr_commit=git_head(Path.cwd()), upstream_commit=git_head(paths.upstream),
        g1_mismatch_px=STATE['mism'], labelled_px=STATE['px'], metrics=metrics,
        sec_per_tile=wall / max(STATE['n'], 1), names_file=names_file,
        peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
        cache_bytes=sum(p.stat().st_size for p in out.glob('*.npz'))), indent=1, default=str))
    print('ALL_DONE' if STATE['mism'] == 0 else 'G1-C FAILED')


if __name__ == '__main__':
    main()
