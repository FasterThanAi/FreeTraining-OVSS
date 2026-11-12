"""RSKT-Seg (AAAI 2026, github.com/LiBingyu01/RSKT-Seg) on OUR evaluation tiles, written as a --cache-full cache
(prereg/predict_rskt_price.md). The model runs through RSKT-Seg's own code: its train_net.setup, Trainer.build_model,
Trainer.build_test_loader and detectron2's inference_on_dataset; we only add an evaluator that saves its per-class
sigmoid maps.

Each RSKT-Seg channel is mapped BY NAME onto the reference SAM 3 cache's class list (MAPS below, fixed in the
pre-registration). Synonym channels are merged by max: LoveDA's "no-data" into the catch-all, UAVid's moving and static
car into car. The ground truth is copied from the SAM 3 cache, so every method is scored on identical pixels.

    python scripts/rskt_cache.py selftest                       # CPU, no detectron2 needed (run it in segov3)
    # in the rsktseg env, from anywhere:
    python scripts/rskt_cache.py envcheck --rskt-root ~/RSKT-Seg --weights W.pth
    python scripts/rskt_cache.py run --rskt-root ~/RSKT-Seg --weights W.pth --dataset loveda \\
        --ref-cache ~/outputs/loveda_full_all/cache --img-dir IMG --out ~/outputs/rskt/loveda/cache

Python 3.8 syntax only (the rsktseg env); the self-test checks this.
"""
import argparse
import ast
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

# RSKT-Seg's own class files (repo datasets/<X>.json, read 7 Nov 2026), in order, and where each channel goes in our
# reference cache's class list. 'ours' is the SegEarth-OV3 record's class list (results/fair/<ds>_SegEarth-OV3.json).
MAPS = {
    'loveda': dict(json='datasets/LoveDA.json',
                   prompts=['no-data', 'Background', 'Building', 'Road', 'Water', 'Barren', 'Forest', 'Agriculture'],
                   to=[0, 0, 1, 2, 3, 4, 5, 6],
                   ours=['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural']),
    'potsdam': dict(json='datasets/Potsdam.json',
                    prompts=['Impervious surfaces', 'Building', 'Low vegetation', 'Tree', 'Car', 'Clutter/background'],
                    to=[0, 1, 2, 3, 4, 5],
                    ours=['road', 'building', 'grass', 'tree', 'car', 'clutter']),
    'vaihingen': dict(json='datasets/Vaihingen.json',
                      prompts=['Impervious surfaces', 'Building', 'Low vegetation', 'Tree', 'Car', 'Clutter/background'],
                      to=[0, 1, 2, 3, 4, 5],
                      ours=['road', 'building', 'grass', 'tree', 'car', 'clutter']),
    'uavid': dict(json='datasets/uavid.json',
                  prompts=['Background clutter', 'Building', 'Road', 'Tree', 'Low vegetation', 'Moving car',
                           'Static car', 'Human'],
                  to=[0, 1, 2, 4, 5, 3, 3, 6],
                  ours=['background', 'building', 'road', 'car', 'tree', 'vegetation', 'human']),
}
# RSKT-Seg's reproduction options for the DLRSD ViT-L model (KEY_reproduce.sh) and its evaluation options (eval.sh)
REPRO_OPTS = ['MODEL.SEM_SEG_HEAD.USE_ROTATE', 'True', 'MODEL.SEM_SEG_HEAD.USE_REMOTE_CLIP', 'True',
              'MODEL.SEM_SEG_HEAD.USE_REMOTE_DINO', 'True', 'MODEL.SEM_SEG_HEAD.NUM_LAYERS', '5']
EVAL_OPTS = ['TEST.SLIDING_WINDOW', 'False', 'MODEL.SEM_SEG_HEAD.POOLING_SIZES', '[1,1]']
CONFIG = 'configs/vitl_336_DLRSD.yaml'
README_LOVEDA = 31.43        # README table, RSKT ViT-L, LoveDA, first number (mIoU)
GENV_TOL = 3.0               # one-sided: the released DLRSD ViT-L weights were re-trained (README)
RANGE_TOL = 1e-6
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


# ============================================================================ pure numpy (tested on CPU)
def merge(S, to, nc):
    """S (K, H, W) RSKT-Seg channels -> (nc, H, W): channel k goes to class to[k]; several channels: max."""
    S = np.asarray(S, np.float32)
    if S.shape[0] != len(to):
        raise SystemExit('G-map: %d channels from the model, %d in the map' % (S.shape[0], len(to)))
    out = np.full((nc,) + S.shape[1:], -np.inf, np.float32)
    for k, i in enumerate(to):
        out[i] = np.maximum(out[i], S[k])
    if not np.all(np.isfinite(out)):
        raise SystemExit('G-map: a class received no channel')
    return out


def check_range(S, name):
    lo, hi = float(np.min(S)), float(np.max(S))
    if lo < -RANGE_TOL or hi > 1 + RANGE_TOL:
        raise SystemExit('G-range: %s: scores in [%.4f, %.4f], not sigmoid outputs in [0, 1]' % (name, lo, hi))


def tile_arrays(L, gt):
    """The --cache-full arrays for one tile: logits (nc, h, w) float16, top-2, gt (copied)."""
    L16 = np.asarray(L, np.float32).astype(np.float16)
    Lf = L16.astype(np.float32)
    order = np.argsort(-Lf, axis=0, kind='stable')
    p1, p2 = order[0], order[1] if Lf.shape[0] > 1 else order[0]
    c1 = np.take_along_axis(Lf, p1[None], 0)[0]
    c2 = np.take_along_axis(Lf, p2[None], 0)[0]
    return dict(logits=L16, conf=c1.astype(np.float16), pred=p1.astype(np.uint8), conf2=c2.astype(np.float16),
                pred2=p2.astype(np.uint8), gt=np.asarray(gt, np.uint8))


def write_tile(out_dir, stem, L, ref_npz, classes, stride):
    """L: merged scores on the cache grid. Ground truth and class names come from the SAM 3 reference tile."""
    with np.load(ref_npz) as z:
        gt = np.asarray(z['gt'])
    if gt.shape != tuple(L.shape[1:]):
        raise SystemExit('G-gt: %s: scores %s on the stride-%d grid, reference gt %s'
                         % (stem, tuple(L.shape[1:]), stride, gt.shape))
    arr = tile_arrays(L, gt)
    np.savez_compressed(Path(out_dir) / ('%s.npz' % stem), classes=np.array(classes), **arr)


def read_ref_meta(ref_cache):
    """The reference cache's _meta.json; the oldest caches (LoveDA, Potsdam) were written before that file existed.
    fair_eval.cache_stride treats a missing file as stride 1, and so do we."""
    m = Path(ref_cache) / '_meta.json'
    if m.is_file():
        return json.loads(m.read_text())
    print('  note: %s has no _meta.json (an old cache); stride 1 assumed, as fair_eval does' % ref_cache)
    return {}


def write_meta(out_dir, ref_cache, ds, extra):
    meta = read_ref_meta(ref_cache)
    meta.update(dict(prob_thd=0.0, tau=0.0, method='RSKT-Seg', ref_cache=str(ref_cache),
                     rskt_prompts=MAPS[ds]['prompts'], rskt_to=MAPS[ds]['to']))
    meta.update(extra)
    (Path(out_dir) / '_meta.json').write_text(json.dumps(meta, indent=1))


def stems_after(ref_cache, exclude_re):
    st = sorted(p.stem for p in Path(ref_cache).glob('*.npz'))
    if exclude_re:
        rx = re.compile(exclude_re)
        st = [s for s in st if not rx.search(s)]
    return st


def find_image(img_dir, stem):
    for e in IMG_EXTS:
        p = Path(img_dir) / (stem + e)
        if p.is_file():
            return p
    raise SystemExit('no image for tile %s under %s (%s)' % (stem, img_dir, ', '.join(IMG_EXTS)))


def check_maps(fair_dir):
    """The map's target list equals the SegEarth-OV3 record's classes, and every class gets a channel."""
    for ds, m in MAPS.items():
        rec = json.loads((Path(fair_dir) / ('%s_SegEarth-OV3.json' % ds)).read_text())
        if [str(c) for c in rec['classes']] != m['ours']:
            raise SystemExit('G-map: %s: record classes %s, map %s' % (ds, rec['classes'], m['ours']))
        if sorted(set(m['to'])) != list(range(len(m['ours']))) or len(m['to']) != len(m['prompts']):
            raise SystemExit('G-map: %s: the map does not cover every class exactly' % ds)


# ============================================================================ GPU path (rsktseg env)
def rskt_setup(rskt_root, weights, extra_opts, out_dir):
    os.chdir(rskt_root)                       # RSKT-Seg's dataset roots and class files are relative paths
    sys.path.insert(0, str(rskt_root))
    from detectron2.engine import default_argument_parser
    import train_net
    args = default_argument_parser().parse_args(
        ['--config-file', CONFIG, '--eval-only', '--num-gpus', '1',
         'OUTPUT_DIR', str(out_dir), 'MODEL.WEIGHTS', str(weights)] + REPRO_OPTS + EVAL_OPTS + extra_opts)
    return train_net, args


def build(train_net, args):
    from detectron2.checkpoint import DetectionCheckpointer
    cfg = train_net.setup(args)
    model = train_net.Trainer.build_model(cfg)
    DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
    model.eval()
    return cfg, model


def cmd_envcheck(a):
    """G-env: RSKT-Seg's own model, loader and SemSegEvaluator on its own OVRSISBench LoveDA test set."""
    import torch
    from detectron2.evaluation import SemSegEvaluator, inference_on_dataset
    work = Path(a.work).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    train_net, args = rskt_setup(Path(a.rskt_root).expanduser(), Path(a.weights).expanduser().resolve(),
                                 ['MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON', MAPS['loveda']['json'],
                                  'DATASETS.TEST', "('LoveDA_all_sem_seg',)"], work)
    if not Path('datasets/LoveDA/images_png').is_dir():
        raise SystemExit('G-env: RSKT-Seg/datasets/LoveDA/images_png missing: download OVRSISBench (README) first')
    cfg, model = build(train_net, args)
    ev = SemSegEvaluator('LoveDA_all_sem_seg', distributed=False, output_dir=str(work))
    loader = train_net.Trainer.build_test_loader(cfg, 'LoveDA_all_sem_seg')
    with torch.no_grad():
        res = inference_on_dataset(model, loader, ev)
    miou = float(res['sem_seg']['mIoU'])
    ok = miou >= README_LOVEDA - GENV_TOL
    out = dict(miou=miou, readme=README_LOVEDA, tol=GENV_TOL, ok=ok, weights=str(a.weights))
    (work / 'genv.json').write_text(json.dumps(out, indent=1))
    print('G-env: RSKT-Seg on its own LoveDA test set, mIoU %.2f (README %.2f, gate >= %.2f) %s'
          % (miou, README_LOVEDA, README_LOVEDA - GENV_TOL, 'PASS' if ok else 'FAIL'))
    if not ok:
        sys.exit(1)


def cmd_run(a):
    import torch
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.evaluation import DatasetEvaluator, inference_on_dataset
    from PIL import Image
    m = MAPS[a.dataset]
    ref = Path(a.ref_cache).expanduser().resolve()
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref_meta = read_ref_meta(ref)
    stride = int(ref_meta.get('stride', 1) or 1)
    with np.load(next(iter(sorted(ref.glob('*.npz'))))) as z:
        classes = [str(c) for c in z['classes']]
    if classes != m['ours']:
        raise SystemExit('G-map: reference cache classes %s, map %s' % (classes, m['ours']))
    stems = stems_after(ref, a.exclude_re)
    todo = [s for s in stems if not (out / ('%s.npz' % s)).is_file()]
    img_dir = Path(a.img_dir).expanduser().resolve()
    work = out.parent / (out.name + '_work')
    train_net, args = rskt_setup(Path(a.rskt_root).expanduser(), Path(a.weights).expanduser().resolve(),
                                 ['MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON', m['json'],
                                  'DATASETS.TEST', "('ours_%s',)" % a.dataset], work)
    got = json.loads(Path(m['json']).read_text())
    got = [g if isinstance(g, str) else g.get('name', g) for g in got] if isinstance(got, list) else got
    if got != m['prompts']:
        raise SystemExit('G-map: %s lists %s, the pre-registered map %s' % (m['json'], got, m['prompts']))
    print('%s: %d tiles, %d to do, stride %d, map %s'
          % (a.dataset, len(stems), len(todo), stride, list(zip(m['prompts'], [m['ours'][i] for i in m['to']]))),
          flush=True)
    dicts = []
    for s in todo:
        p = find_image(img_dir, s)
        with Image.open(p) as im:
            w, h = im.size
        dicts.append(dict(file_name=str(p), height=h, width=w, image_id=s))
    name = 'ours_%s' % a.dataset
    DatasetCatalog.register(name, lambda: dicts)
    MetadataCatalog.get(name).set(evaluator_type='sem_seg', ignore_label=255, stuff_classes=list(m['prompts']))
    timing = dict(n=0, s=0.0, px=0, px_ch0=0)        # px_ch0: labelled pixels whose raw argmax is channel 0

    class Dump(DatasetEvaluator):
        def reset(self):
            self.t = time.time()

        def process(self, inputs, outputs):
            for inp, o in zip(inputs, outputs):
                S = o['sem_seg'][:, ::stride, ::stride].float().cpu().numpy()
                stem = Path(inp['file_name']).stem
                check_range(S, stem)
                with np.load(ref / ('%s.npz' % stem)) as zr:
                    lab = np.asarray(zr['gt']) > 0
                if lab.shape == S.shape[1:]:
                    timing['px'] += int(lab.sum())
                    timing['px_ch0'] += int(((S.argmax(0) == 0) & lab).sum())
                write_tile(out, stem, merge(S, m['to'], len(m['ours'])), ref / ('%s.npz' % stem), classes, stride)
            now = time.time()
            timing['n'] += len(inputs)
            timing['s'] += now - self.t
            self.t = now

        def evaluate(self):
            return {}

    if todo:
        cfg, model = build(train_net, args)
        loader = train_net.Trainer.build_test_loader(cfg, name)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            inference_on_dataset(model, loader, Dump())
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        (out.parent / (out.name + '_timing.json')).write_text(json.dumps(
            dict(n=timing['n'], s_per_tile=timing['s'] / max(timing['n'], 1), peak_mb=peak,
                 gpu=torch.cuda.get_device_name(0), channel0=m['prompts'][0],
                 channel0_share=timing['px_ch0'] / max(timing['px'], 1)), indent=1))
    have = sorted(p.stem for p in out.glob('*.npz'))
    if have != stems:
        raise SystemExit('G-stems: %d tiles written, %d in the reference cache' % (len(have), len(stems)))
    write_meta(out, ref, a.dataset, dict(weights=str(a.weights), config=CONFIG, opts=REPRO_OPTS + EVAL_OPTS))
    print('RSKT-CACHE %s DONE: %d tiles' % (a.dataset, len(have)))


# ============================================================================ self-test (CPU)
def selftest(a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    src = Path(__file__).read_text()
    try:
        ast.parse(src, feature_version=(3, 8))
        p38 = True
    except SyntaxError as e:
        p38 = False
        print(e)
    check(p38, 'the script parses as Python 3.8 (the rsktseg env)')
    try:
        check_maps(REPO / 'results' / 'fair')
        mp = True
    except SystemExit as e:
        mp = False
        print(e)
    check(mp, 'every map targets the SegEarth-OV3 record\'s classes, in order, and covers each class once')
    rng = np.random.default_rng(0)
    S = rng.uniform(0, 1, (8, 5, 7)).astype(np.float32)
    M = merge(S, MAPS['uavid']['to'], 7)
    check(np.allclose(M[3], np.maximum(S[5], S[6])) and np.allclose(M[4], S[3]) and np.allclose(M[5], S[4])
          and np.allclose(M[0], S[0]), 'UAVid: car = max(moving, static), tree and low vegetation land on our order')
    M = merge(S, MAPS['loveda']['to'], 7)
    check(np.allclose(M[0], np.maximum(S[0], S[1])) and np.allclose(M[6], S[7]),
          'LoveDA: no-data merges into the catch-all; Agriculture lands on agricultural')
    am_rskt = np.array([MAPS['loveda']['to'][k] for k in S.argmax(0).ravel()]).reshape(S.shape[1:])
    check(np.array_equal(M.argmax(0), am_rskt), 'merging by max leaves RSKT-Seg\'s own argmax decision unchanged')
    try:
        check_range(np.array([1.2]), 't')
        rg = False
    except SystemExit:
        rg = True
    check(rg, 'G-range stops on scores outside [0, 1]')
    # the cache our pipeline reads: labels.from_cache, fair_eval.load_tile, the histogram path
    sys.path.insert(0, str(REPO / 'scripts'))
    import labels
    from fair_eval import load_tile
    from resolve_test import tile_hist
    tmp = Path(tempfile.mkdtemp(prefix='rskt_'))
    try:
        ref, out = tmp / 'ref', tmp / 'out'
        ref.mkdir()
        out.mkdir()
        cls = MAPS['potsdam']['ours']
        gt = rng.integers(0, 7, (16, 24)).astype(np.uint8)
        np.savez_compressed(ref / 't1.npz', gt=gt, classes=np.array(cls), logits=np.zeros((6, 16, 24), np.float16))
        (ref / '_meta.json').write_text(json.dumps(dict(bg_idx=5, stride=2, prob_thd=0.1, classes=cls)))
        full = rng.uniform(0, 1, (6, 32, 48)).astype(np.float32)        # model output at the original size
        L = merge(full[:, ::2, ::2], MAPS['potsdam']['to'], 6)
        write_tile(out, 't1', L, ref / 't1.npz', cls, 2)
        write_meta(out, ref, 'potsdam', dict(weights='w.pth'))
        LB = labels.from_cache(str(out))
        Lr, g = load_tile(out / 't1.npz', 1)
        meta = json.loads((out / '_meta.json').read_text())
        check(LB.n == 6 and LB.bg - 1 == 5 and np.array_equal(g, gt.astype(np.int32))
              and np.allclose(Lr, L.astype(np.float16).astype(np.float32)) and meta['prob_thd'] == 0.0
              and meta['stride'] == 2,
              'the written cache reads back through labels.from_cache and fair_eval.load_tile (catch-all 5, '
              'published tau 0, stride 2, gt copied)')
        H, _ = tile_hist(Lr, g)
        m = g > 0
        pr = Lr.argmax(0)[m]
        check(int(H.sum()) == int(m.sum()) and np.array_equal(H.sum(2), np.bincount((g[m] - 1) * 6 + pr,
                                                                                     minlength=36).reshape(6, 6)),
              'its histogram counts every labelled pixel at RSKT-Seg\'s argmax')
        try:
            write_tile(out, 't2', L[:, :8], ref / 't1.npz', cls, 2)
            gg = False
        except SystemExit:
            gg = True
        check(gg, 'G-gt stops when the score grid and the reference ground truth differ in shape')
        z = np.load(out / 't1.npz')
        top = np.sort(z['logits'].astype(np.float32), 0)
        check(np.allclose(z['conf'].astype(np.float32), top[-1]) and np.allclose(z['conf2'].astype(np.float32), top[-2]),
              'conf / conf2 are the top two scores')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('RSKT-CACHE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    sub.required = True
    sub.add_parser('selftest')
    p = sub.add_parser('envcheck')
    p.add_argument('--rskt-root', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--work', default='~/outputs/rskt/envcheck')
    p = sub.add_parser('run')
    p.add_argument('--rskt-root', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--dataset', required=True, choices=sorted(MAPS))
    p.add_argument('--ref-cache', required=True)
    p.add_argument('--img-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--exclude-re', default=None)
    a = ap.parse_args()
    {'selftest': selftest, 'envcheck': cmd_envcheck, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
