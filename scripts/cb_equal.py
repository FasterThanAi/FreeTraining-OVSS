#!/usr/bin/env python
"""ConceptBank at equal labels (prereg/predict_conceptbank_equal.md, B1-B4).

The authors' code (~/ConceptBank, pinned 3c890c7) is used unchanged: their bank builder (sam3_concept_bank.py) and their
segmentor (sam3_ovss.SAM3_OVSS). This wrapper only (1) builds support folders holding exactly a budget's labelled
tiles, (2) runs their segmentor on our evaluation tiles and writes label maps, (3) scores with bench_score's rule, and
(4) the reproduction pilot's full-resolution metric (mmseg IoUMetric's rule: confusion over every labelled pixel).

    python scripts/cb_equal.py selftest
    python scripts/cb_equal.py prep    --dataset loveda --draw 0 --budget n25 --root ~/fable_outputs/cb_equal
    python scripts/cb_equal.py predict --dataset loveda --draw 0 --bank B.pt --out DIR [--tiles all] [--limit N]
    python scripts/cb_equal.py pilot   --pred DIR --dataset loveda          (full-resolution mIoU over all classes)
    python scripts/cb_equal.py card    --root ~/fable_outputs/cb_equal --md results/cb_equal/SCORECARD.md --json ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
CB = Path('~/ConceptBank').expanduser()
SEG3 = Path('~/SegEarth-OV-3').expanduser()
CKPT = SEG3 / 'weights' / 'sam3' / 'sam3.pt'
BPE = SEG3 / 'sam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'
DATASETS = ['loveda', 'potsdam', 'vaihingen']
BUDGETS = {'n5': 'n5', 'n25': 'n25', 'n200': 'cal200'}
ARM_BUDGET = {'n5': 'n5', 'n25': 'n25', 'n200': 'n200'}


def split(ds):
    return json.loads((REPO / 'benchmark' / 'splits' / ('%s.json' % ds)).read_text())


def dirs(ds):
    """(evaluation image dir, pool image dir, evaluation label dir, pool label dir, reduce_zero_label)."""
    import bench_score as bs
    from mmengine.config import Config
    evl, call, rzl = bs.label_dirs(ds)
    c = Config.fromfile(str(SEG3 / 'configs' / ('cfg_%s.py' % ds))).test_dataloader.dataset
    evi = Path(os.path.abspath(os.path.join(str(SEG3), c.get('data_root', '') or '', c.data_prefix['img_path'])))
    cali = Path(str(evi).replace('/val', '/train')) if ds == 'vaihingen' else evi
    return evi, cali, evl, call, rzl


def find(d, stem):
    for e in ('.png', '.tif', '.tiff', '.jpg', '.bmp'):
        f = Path(d) / (stem + e)
        if f.is_file():
            return f
    raise SystemExit('⛔ no file for %s under %s' % (stem, d))


def make_support(tiles, img_dir, lab_dir, dst):
    """Symlink exactly `tiles` (images and labels, same file names) into dst/img and dst/ann; G-budget."""
    dst = Path(dst)
    for sub in ('img', 'ann'):
        (dst / sub).mkdir(parents=True, exist_ok=True)
        for f in (dst / sub).iterdir():
            f.unlink()
    for t in tiles:
        fi, fl = find(img_dir, t), find(lab_dir, t)
        os.symlink(fi, dst / 'img' / fi.name)
        os.symlink(fl, dst / 'ann' / (Path(fi.name).stem + fl.suffix))
    got = sorted(Path(f).stem for f in os.listdir(dst / 'img'))
    gotl = sorted(Path(f).stem for f in os.listdir(dst / 'ann'))
    if got != sorted(tiles) or gotl != sorted(tiles):
        raise SystemExit('⛔ G-budget: support folder %s does not hold exactly the budget tiles' % dst)
    return len(got)


def cmd_prep(a):
    sp = split(a.dataset)
    tiles = sp['draws'][a.draw][BUDGETS[a.budget]]
    _, cali, _, call, _ = dirs(a.dataset)
    dst = Path(a.root).expanduser() / 'support' / ('%s_d%d_%s' % (a.dataset, a.draw, a.budget))
    n = make_support(tiles, cali, call, dst)
    print('PREP %s d%d %s: %d tiles in %s ✅ (G-budget)' % (a.dataset, a.draw, a.budget, n, dst))


def build_model(ds, bank):
    """Their segmentor from their config, with our checkpoint/tokenizer paths and the given bank; nothing else changed."""
    import torch
    sys.path.insert(0, str(CB))
    os.chdir(CB)
    from mmengine.config import Config
    from mmseg.registry import MODELS
    import sam3_ovss  # noqa: F401  (registers SAM3_OVSS)
    cfg = Config.fromfile(str(CB / 'configs' / ('cfg_%s.py' % ds)))
    m = dict(cfg.model)
    m.update(concept_path=str(bank), checkpoint_path=str(CKPT), bpe_path=str(BPE), compile=False, device='cuda')
    model = MODELS.build(m)
    # their eval.py (mmengine Runner) and app.py both move the built model to the device; registered buffers such as
    # bg_thr_per_class stay on the CPU otherwise (smoke stop 20 Dec, results/cb_equal/SMOKE_STOP_CAUSE.md)
    model.to(torch.device('cuda'))
    model.eval()
    return model, torch


def cmd_predict(a):
    from PIL import Image
    from mmseg.structures import SegDataSample
    sp = split(a.dataset)
    evi, _, evl, _, _ = dirs(a.dataset)
    if a.tiles == 'all':
        tiles = sorted(Path(f).stem for f in os.listdir(evl))
    else:
        tiles = sp['draws'][a.draw]['ev300']
    if a.limit:
        tiles = tiles[:a.limit]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    bank = Path(a.bank).expanduser().resolve()
    model, torch = build_model(a.dataset, bank)
    import time
    t0, n = time.time(), 0
    with torch.no_grad():
        for t in tiles:
            f = out / (t + '.png')
            if f.exists():
                continue
            img = Image.open(find(evi, t)).convert('RGB')
            dsm = model.predict([img], [SegDataSample()])[0]
            pred = dsm.pred_sem_seg.data[0].cpu().numpy().astype(np.uint8)
            if pred.shape != (img.size[1], img.size[0]):
                raise SystemExit('⛔ %s: prediction %s, image %s' % (t, pred.shape, img.size))
            Image.fromarray(pred).save(f)
            n += 1
    print('PREDICT %s d%d: %d tiles, %.2f s/tile, peak %.1f GB' % (a.dataset, a.draw, n, (time.time() - t0) / max(n, 1),
                                                                 torch.cuda.max_memory_allocated() / 2 ** 30))


def full_res_conf(pred, gt, nc):
    """mmseg IoUMetric's rule: gt 255 ignored; confusion over every remaining pixel."""
    m = gt != 255
    return np.bincount(gt[m].astype(np.int64) * nc + np.clip(pred[m].astype(np.int64), 0, nc - 1),
                       minlength=nc * nc).reshape(nc, nc)


def miou(C):
    tp = np.diag(C).astype(float)
    den = C.sum(0) + C.sum(1) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return float(np.nanmean(np.where(den > 0, tp / den, np.nan)) * 100)


def cmd_pilot(a):
    """Full-resolution mIoU over every class (their metric) of predictions on all evaluation tiles."""
    from PIL import Image
    sp = split(a.dataset)
    nc = len(sp['classes'])
    _, _, evl, _, rzl = dirs(a.dataset)
    C = np.zeros((nc, nc), np.int64)
    n = 0
    for f in sorted(Path(a.pred).expanduser().glob('*.png')):
        g = np.array(Image.open(find(evl, f.stem))).astype(np.int64)
        if rzl:                                   # reduce_zero_label: raw 0 = ignore, k -> k - 1
            g = np.where(g == 0, 255, g - 1)
        C += full_res_conf(np.array(Image.open(f)), g, nc)
        n += 1
    print('PILOT %s: %d tiles, full-resolution mIoU %.2f (all %d classes)' % (a.dataset, n, miou(C), nc))


def cmd_card(a):
    import bench_score as bs
    import prompt_stageb as sb
    from PIL import Image
    root = Path(a.root).expanduser()
    res, P_rows = {}, []
    for ds in DATASETS:
        sp = split(ds)
        nc, real, grid = len(sp['classes']), sp['land_cover'], sp['grid_stride']
        bg = sp['catch_all'] if sp['catch_all'] is not None else nc
        sink = sp['catch_all'] is None
        _, _, evl, _, rzl = dirs(ds)
        for b in BUDGETS:
            units = []
            for d in (0, 1, 2):
                pd = root / 'pred' / ('%s_d%d_%s' % (ds, d, b))
                ev = sp['draws'][d]['ev300']
                if not all((pd / (t + '.png')).exists() for t in ev):
                    units = None
                    break
                C = np.stack([bs.tile_conf(np.array(Image.open(pd / (t + '.png')))[::grid, ::grid],
                                           bs.load_label(find(evl, t), rzl)[::grid, ::grid], nc, bg, sink) for t in ev])
                arms = bs.load_arms(REPO / 'benchmark' / 'arms', ds, ARM_BUDGET[b])
                if arms[d]['pub']['ev'] != ev:
                    raise SystemExit('⛔ G-ev: %s %s draw %d' % (ds, b, d))
                u = dict(arms[d])
                u['CB'] = C
                units.append(u)
            if units is None:
                continue
            r = dict(land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in units]))
                           for k in units[0] if k != 'pub'})
            for arm in ('P_A', 'P_C', 'L_B', 'FS', 'FT', 'LR', 'FTS'):
                if arm in units[0]:
                    r['%s_CB' % arm] = list(sb.diff_ci(ds, units, lambda u, k=arm: u[k], lambda u: u['CB'], real))
            r['CB_full'] = float(np.mean([sb.land_of(u['CB'].sum(0), list(range(nc))) for u in units]))
            res.setdefault(ds, {})[b] = r
    def cnt(b, arm, sign=1):
        v = [res[ds][b].get('%s_CB' % arm) for ds in res if b in res[ds]]
        if len(v) < len(DATASETS) or any(x is None for x in v):
            return None
        return sum((x[1] > 0) if sign > 0 else (x[2] < 0) for x in v)
    c1, c2, c3, c4 = cnt('n25', 'FT'), cnt('n25', 'P_A', -1), cnt('n5', 'FT'), cnt('n200', 'FTS')
    P = [('B1', '⭐', '25 tiles: FT − CB > 0 with interval > 0 on ≥ 2 of 3', None if c1 is None else c1 >= 2),
         ('B2', '', '25 tiles: CB − P_A > 0 with interval > 0 on ≥ 2 of 3', None if c2 is None else c2 >= 2),
         ('B3', '', '5 tiles: FT − CB > 0 with interval > 0 on ≥ 2 of 3', None if c3 is None else c3 >= 2),
         ('B4', '', '200 tiles: FTS − CB > 0 with interval > 0 on ≥ 2 of 3', None if c4 is None else c4 >= 2)]
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    L = ['# ConceptBank at equal labels — scorecard', '', 'Generated by `scripts/cb_equal.py card` from '
         '`prereg/predict_conceptbank_equal.md`. Land-cover mIoU, mean of three draws, 95% scene intervals (draw-paired). '
         'Differences are arm − ConceptBank (CB).', '', '| | | prediction | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k, s_, p, mk(o)) for k, s_, p, o in P]
    L += ['', '| dataset | budget | CB | CB all-class | P_A − CB | P_C − CB | FS − CB | FT − CB | LR − CB | FTS − CB |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for ds, rb in res.items():
        for b, r in rb.items():
            L.append('| %s | %s | %.2f | %.2f | %s |' % (ds, b, r['land']['CB'], r['CB_full'], ' | '.join(
                f(r['%s_CB' % k]) if '%s_CB' % k in r else '—' for k in ('P_A', 'P_C', 'FS', 'FT', 'LR', 'FTS'))))
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text(txt)
    Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s_, prediction=p, ok=o)
                                                                  for k, s_, p, o in P]), indent=1))


def selftest(_a):
    import tempfile
    from PIL import Image
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / 'img').mkdir()
        (t / 'lab').mkdir()
        for i in range(6):
            Image.fromarray(np.full((4, 4), i, np.uint8)).save(t / 'img' / ('tile%d.png' % i))
            Image.fromarray(np.full((4, 4), i, np.uint8)).save(t / 'lab' / ('tile%d.png' % i))
        n = make_support(['tile1', 'tile3'], t / 'img', t / 'lab', t / 'sup')
        check(n == 2 and sorted(os.listdir(t / 'sup' / 'img')) == ['tile1.png', 'tile3.png'],
              'support folder holds exactly the budget tiles (%d)' % n)
        n2 = make_support(['tile0'], t / 'img', t / 'lab', t / 'sup')
        check(n2 == 1 and sorted(os.listdir(t / 'sup' / 'ann')) == ['tile0.png'], 'a rebuilt folder holds only the new list')
        try:
            make_support(['tile9'], t / 'img', t / 'lab', t / 'sup2')
            check(False, 'a missing tile stops the build')
        except SystemExit:
            check(True, 'a missing tile stops the build')
    g = np.array([[0, 1], [255, 2]])
    p = np.array([[0, 2], [1, 2]])
    C = full_res_conf(p, g, 3)
    check(C.sum() == 3 and C[0, 0] == 1 and C[1, 2] == 1 and C[2, 2] == 1, 'full-resolution confusion ignores 255')
    check(abs(miou(C) - 100 * (1 + 0 + 0.5) / 3) < 1e-9, 'mIoU over all classes (%.3f)' % miou(C))
    import inspect
    import torch
    src = inspect.getsource(build_model)
    check("model.to(torch.device('cuda'))" in src and src.index('model.to(') < src.index('model.eval()'),
          'build_model moves the model (and its buffers) to the GPU, as their Runner does')
    lin = torch.nn.Module()
    lin.register_buffer('bg', torch.zeros(3))
    lin.bg = torch.ones(3)            # their re-assignment branch keeps it a buffer, so .to() moves it
    check('bg' in dict(lin.named_buffers()), 'a re-assigned buffer stays a registered buffer')
    print('CB-EQUAL-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def cmd_confs(a):
    """Per-tile confusions of the CB arm, the card's scoring, for the benchmark package: CB_<ds>_d<k>_<b>.npz (ev, CB)."""
    import bench_score as bs
    from PIL import Image
    root = Path(a.root).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        sp = split(ds)
        nc, grid = len(sp['classes']), sp['grid_stride']
        bg = sp['catch_all'] if sp['catch_all'] is not None else nc
        sink = sp['catch_all'] is None
        _, _, evl, _, rzl = dirs(ds)
        for b in BUDGETS:
            for d in (0, 1, 2):
                pd = root / 'pred' / ('%s_d%d_%s' % (ds, d, b))
                ev = sp['draws'][d]['ev300']
                C = np.stack([bs.tile_conf(np.array(Image.open(pd / (t + '.png')))[::grid, ::grid],
                                           bs.load_label(find(evl, t), rzl)[::grid, ::grid], nc, bg, sink) for t in ev])
                np.savez_compressed(out / ('CB_%s_d%d_%s.npz' % (ds, d, b)), ev=np.array(ev), CB=C)
                print('  %s %s d%d: %d tiles' % (ds, b, d, len(ev)))


def cmd_released(a):
    """Descriptive (B2_FAIL_CAUSE.md): the released bank's pilot maps (whole LoveDA validation) scored on the records'
    evaluation tiles with the card's rule, against P_A, the budget banks and FT."""
    import bench_score as bs
    import prompt_stageb as sb
    from PIL import Image
    ds = 'loveda'
    sp = split(ds)
    nc, real, grid = len(sp['classes']), sp['land_cover'], sp['grid_stride']
    bg = sp['catch_all'] if sp['catch_all'] is not None else nc
    sink = sp['catch_all'] is None
    _, _, evl, _, rzl = dirs(ds)
    root = Path(a.root).expanduser()
    conf = lambda pd, ev: np.stack([bs.tile_conf(np.array(Image.open(pd / (t + '.png')))[::grid, ::grid],  # noqa: E731
                                                 bs.load_label(find(evl, t), rzl)[::grid, ::grid], nc, bg, sink) for t in ev])
    res = {}
    for b in ('n25', 'n200'):
        arms = bs.load_arms(REPO / 'benchmark' / 'arms', ds, ARM_BUDGET[b])
        units = []
        for d in (0, 1, 2):
            ev = sp['draws'][d]['ev300']
            if arms[d]['pub']['ev'] != ev:
                raise SystemExit('⛔ G-ev: %s %s draw %d' % (ds, b, d))
            u = dict(arms[d])
            u['CBrel'] = conf(root / 'pilot', ev)
            u['CB'] = conf(root / 'pred' / ('%s_d%d_%s' % (ds, d, b)), ev)
            units.append(u)
        land = {k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in units])) for k in ('P_A', 'CB', 'CBrel', 'FT')}
        res[b] = dict(land=land,
                      CBrel_PA=list(sb.diff_ci(ds, units, lambda u: u['CBrel'], lambda u: u['P_A'], real)),
                      FT_CBrel=list(sb.diff_ci(ds, units, lambda u: u['FT'], lambda u: u['CBrel'], real)))
        print(b, {k: round(v, 2) for k, v in land.items()}, 'CBrel-P_A %+.2f [%+.2f, %+.2f]' % tuple(res[b]['CBrel_PA'][:3]),
              'FT-CBrel %+.2f [%+.2f, %+.2f]' % tuple(res[b]['FT_CBrel'][:3]))
    Path(a.json).write_text(json.dumps(dict(descriptive=True, dataset=ds, per=res), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('prep')
    p.add_argument('--dataset', required=True)
    p.add_argument('--draw', type=int, required=True)
    p.add_argument('--budget', required=True, choices=list(BUDGETS))
    p.add_argument('--root', required=True)
    p = sp.add_parser('predict')
    p.add_argument('--dataset', required=True)
    p.add_argument('--draw', type=int, default=0)
    p.add_argument('--bank', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tiles', default='ev300', choices=['ev300', 'all'])
    p.add_argument('--limit', type=int, default=0)
    p = sp.add_parser('pilot')
    p.add_argument('--pred', required=True)
    p.add_argument('--dataset', required=True)
    p = sp.add_parser('card')
    p.add_argument('--root', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    p = sp.add_parser('confs')
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('released')
    p.add_argument('--root', required=True)
    p.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    dict(prep=cmd_prep, predict=cmd_predict, pilot=cmd_pilot, card=cmd_card, released=cmd_released, confs=cmd_confs)[a.cmd](a)


if __name__ == '__main__':
    main()
