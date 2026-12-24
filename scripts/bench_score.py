#!/usr/bin/env python
"""The equal-label benchmark: export the splits, score a new method on them, and check that the release reproduces
the paper's records (docs/BENCHMARK.md).

    python scripts/bench_score.py selftest                      # CPU, synthetic
    python scripts/bench_score.py export   --out benchmark      # splits/<ds>.json (tile lists, scenes, protocol)
    python scripts/bench_score.py arms     --out ~/fable_outputs/benchmark_release   # per-tile confusions of the arms
    python scripts/bench_score.py baselines --arms ~/fable_outputs/benchmark_release --md benchmark/BASELINES.md
    python scripts/bench_score.py gtcheck                       # gate: official label files == the records' labels
    python scripts/bench_score.py repcheck                      # gate: scoring the cached published maps == P_A
    python scripts/bench_score.py score --dataset loveda --draw 0 --pred-dir PRED [--arms DIR]

Prediction format for `score`: one PNG per evaluation tile, named <tile>.png, at the official label's full
resolution, value = class index in the split file's `classes` order, 255 = no class (abstain). Abstained pixels go to
the catch-all class where the dataset has one, else to an unscored sink (DLRSD), as in the records.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd', 'openearthmap']
ABSTAIN = 255
FT_DIR = Path('~/fable_outputs/sam3ft').expanduser()
LORA_DIR = Path('~/fable_outputs/sam3ft_lora').expanduser()
CB_DIR = Path('~/fable_outputs/cb_equal/conf').expanduser()       # ConceptBank at equal labels (prereg/predict_conceptbank_equal.md)
LORAB_DIR = Path('~/fable_outputs/lora_budgets').expanduser()     # LoRA at 5 and 200 tiles (prereg/predict_lora_budgets.md)
FSS_DIR = Path('~/fable_outputs/fss_sam3').expanduser()
SEG3 = Path('~/SegEarth-OV-3').expanduser()
# arm -> (folder, file pattern, key); folders resolved at call time
ARMS = {'P_A': ('pcd', 'C_%s_d%d_n25.npz', 'P_A'), 'P_C': ('pcd', 'C_%s_d%d_n25.npz', 'P_C'),
        'SS': ('pcd', 'C_%s_d%d_n25.npz', 'SS'), 'FS': ('pcd', 'C_%s_d%d_n25.npz', 'FS'),
        'L_B': ('pbd', 'L_%s_d%d_n25.npz', 'L_B'), 'FT': ('ft', 'F_%s_d%d_n25.npz', 'FT_B'),
        'FTE': ('ft', 'F_%s_d%d_E25.npz', 'FT_B'), 'FTS': ('ft', 'FTS_%s_d%d_n25.npz', 'FTS'),
        'FTES': ('ft', 'FTES_%s_d%d_n25.npz', 'FTS'), 'LR': ('lora', 'F_%s_d%d_L25.npz', 'FT_B'),
        'FSA': ('fss', 'FSS_%s_d%d.npz', 'FSA'), 'LRS': ('lora', 'LRS_%s_d%d_n25.npz', 'FTS'),
        'CB': ('cb', 'CB_%s_d%d_n25.npz', 'CB')}
ARM_NOTE = {'P_A': 'published SegEarth-OV3, zero labels', 'P_C': 'per-class scale + thresholds fitted on the labelled tiles',
            'SS': 'SegFormer-B2 trained on the labelled tiles', 'FS': 'published scores fused with cross-fitted networks',
            'L_B': 'learned query words + thresholds', 'FT': 'SAM 3 fine-tuned after the encoders (40.5M parameters)',
            'FTE': 'FT plus the top 8 ViT blocks', 'FTS': 'fine-tuned halves fused with cross-fitted networks',
            'FTES': 'FTE halves fused with cross-fitted networks', 'LR': 'LoRA (r 16) on the trunk and the heads',
            'FSA': 'FSS-SAM3 example-image canvas, published threshold',
            'LRS': 'LoRA halves fused with cross-fitted networks',
            'CB': 'ConceptBank (released code), bank from the labelled tiles; LoveDA, Potsdam, Vaihingen'}


OEM = 'openearthmap'                 # sixth dataset, 25 tiles only (prereg/predict_oem_equal.md)
OEM_DIR = Path('~/fable_outputs/oem').expanduser()
OEMC_DIR = Path('~/fable_outputs/oem_confirm').expanduser()   # LoRA at 25, FT and LoRA at 5 (prereg/predict_oem_confirm.md)
BUDGETS = ('n25', 'n5', 'n200')       # arm files: arms_<ds>_d<k>.npz is n25 (as first released); others carry _n5/_n200
# arms recorded at 5 and 200 tiles (Stage B/C and the fine-tune label curve; FTS at 200 only)
ARMS_B = {'P_A': ('pcd', 'C_%s_d%d_{b}.npz', 'P_A'), 'P_C': ('pcd', 'C_%s_d%d_{b}.npz', 'P_C'),
          'SS': ('pcd', 'C_%s_d%d_{b}.npz', 'SS'), 'FS': ('pcd', 'C_%s_d%d_{b}.npz', 'FS'),
          'L_B': ('pbd', 'L_%s_d%d_{b}.npz', 'L_B'), 'FT': ('ft', 'F_%s_d%d_{b}.npz', 'FT_B'),
          'FTS': ('ft', 'FTS_%s_d%d_{b}.npz', 'FTS'), 'LR': ('lorab', 'F_%s_d%d_L{bn}.npz', 'FT_B'),
          'CB': ('cb', 'CB_%s_d%d_{b}.npz', 'CB')}


def setup(ds):
    """OpenEarthMap is registered through its wrapper (dataset list, scene rule, record folders)."""
    if ds == OEM:
        import oem_equal
        oem_equal.register()


def folders(ds=None, b='n25'):
    import sam3_finetune as ft
    if ds == OEM:
        return dict(pcd=OEM_DIR / 'promptc', pbd=OEM_DIR / 'promptb', ft=OEM_DIR / 'sam3ft' if b == 'n25' else OEMC_DIR / 'ft5',
                    lora=OEMC_DIR / 'lr25', fss=FSS_DIR, lorab=OEMC_DIR / 'lr5', cb=CB_DIR)
    return dict(pcd=ft.PCD, pbd=ft.PBD, ft=FT_DIR, lora=LORA_DIR, fss=FSS_DIR, lorab=LORAB_DIR, cb=CB_DIR)


def arm_file(out, ds, d, b):
    return Path(out) / (('arms_%s_d%d.npz' % (ds, d)) if b == 'n25' else ('arms_%s_d%d_%s.npz' % (ds, d, b)))


# ============================================================================ pure pieces
def tile_conf(pred, gt, nc, bg, sink):
    """pred: class index (0..nc-1) or ABSTAIN; gt: 0 = unlabelled, i+1 = class i. -> (nc, nc + sink) confusion.
    Abstain goes to the catch-all column bg (or the sink column nc when the dataset has no catch-all)."""
    p = np.asarray(pred).astype(np.int64)
    p = np.where(p == ABSTAIN, nc if sink else bg, p)
    if p.min() < 0 or p.max() > (nc if sink else nc - 1):
        raise SystemExit('⛔ prediction values outside 0..%d and %d' % (nc - 1, ABSTAIN))
    m = np.asarray(gt) > 0
    g = np.asarray(gt)[m].astype(np.int64) - 1
    ncp = nc + (1 if sink else 0)
    return np.bincount(g * ncp + p[m], minlength=nc * ncp).reshape(nc, ncp)


def find_file(d, stem):
    for e in ('.png', '.tif', '.tiff', '.jpg', '.bmp'):
        f = Path(d) / (stem + e)
        if f.is_file():
            return f
    raise SystemExit('⛔ no file for %s under %s' % (stem, d))


def load_label(f, rzl):
    """Raw label file -> 0 = unlabelled, i+1 = class i (as scripts/measure_discard_rate.py writes its caches)."""
    from PIL import Image
    g = np.array(Image.open(f))
    if rzl:
        return g
    g = g.astype(np.int32)
    return np.where(g == 255, 0, g + 1).astype(np.uint8)


def label_dirs(ds):
    """(evaluation label dir, calibration label dir, reduce_zero_label) of the records' caches."""
    import os
    from mmengine.config import Config
    if ds == 'uavid':
        # UAVid's raw masks are 0..6 with 0 a real class (`background`/clutter): shifted, as its caches were written
        return (Path('~/data/uavid/ann_dir/val').expanduser(), Path('~/data/uavid_train_real/ann').expanduser(), False)
    c = Config.fromfile(str(SEG3 / 'configs' / ('cfg_%s.py' % ds))).test_dataloader.dataset
    ev = Path(os.path.abspath(os.path.join(str(SEG3), c.get('data_root', '') or '', c.data_prefix['seg_map_path'])))
    if ds == OEM:     # its caches were written with --reduce-zero-label false; calibration tiles from train/labels
        return ev, Path(str(ev).replace('/val/', '/train/')), False
    cal = Path(str(ev).replace('/val', '/train')) if ds == 'vaihingen' else ev
    return ev, cal, bool(c.get('reduce_zero_label', True))


def split_of(ds, draw):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    setup(ds)
    S = pc.selection(ds, draw=draw)
    sc = dict(zip(S['ev300'], sb.scene_keys(ds, S['ev300'])))
    return S, dict(draw=draw, seed=S['s0']['seed'], cal200=sorted(S['cal']), n5=sb.cal_subset(S, 5),
                   n25=sb.cal_subset(S, 25), ev=sorted(S['ev']), ev300=list(S['ev300']), scene=sc,
                   cal_digest=S['s0']['cal_digest'], ev_digest=S['s0']['ev_digest'])


# ============================================================================ commands
def cmd_export(a):
    out = Path(a.out)
    (out / 'splits').mkdir(parents=True, exist_ok=True)
    for ds in a.datasets.split(','):
        draws = [split_of(ds, d) for d in (0, 1, 2)]
        S = draws[0][0]
        assert all(set(x['n5']) <= set(x['n25']) <= set(x['cal200']) for _, x in draws), 'budgets must be nested'
        info = dict(dataset=ds, classes=list(S['rec']['classes']), catch_all=(None if S['bg'] >= S['nc'] else int(S['bg'])),
                    land_cover=list(S['real']), published_tau=float(S['tau']), grid_stride=int(S['grid']),
                    separate_calibration_split=bool(S['sep']),
                    note=('Tiles are named as in the official release; scores are computed on every grid_stride-th '
                          'pixel in each axis of the official label. Land-cover mIoU = mean IoU over land_cover; full mIoU '
                          '= over all classes. Draws 0-2: cal200 is the labelled pool, n5 and n25 its nested subsets, '
                          'ev300 the evaluation tiles, scene the cluster used for intervals.'),
                    draws=[x for _, x in draws])
        (out / 'splits' / ('%s.json' % ds)).write_text(json.dumps(info, indent=1))
        print('  %s: %d calibration / %d evaluation tiles per draw, scenes %d' % (
            ds, len(draws[0][1]['cal200']), len(draws[0][1]['ev300']), len(set(draws[0][1]['scene'].values()))))
    print('EXPORT DONE')


def arm_table(ds, draw, fo=None, b='n25'):
    fo = fo or folders(ds, b)
    table = ARMS if b == 'n25' else {k: (fd, pat.format(b=b, bn=b[1:]), key) for k, (fd, pat, key) in ARMS_B.items()}
    out, ev = {}, None
    if ds == OEM and b == 'n5':        # no Stage C run at 5 tiles here: P_A and the tuned rule come from Stage B's published file
        table.update(P_A=('pbd', 'pub_%s_d%d.npz', 'P_A'), P_C=('pbd', 'pub_%s_d%d.npz', 'P_C_5'))
    for arm, (fd, pat, key) in table.items():
        f = Path(fo[fd]) / (pat % (ds, draw))
        if not f.is_file():
            continue
        z = np.load(f)
        if key not in z.files:
            continue
        e = [str(x) for x in z['ev']]
        if ev is None:
            ev = e
        elif e != ev:
            raise SystemExit('⛔ %s draw %d: %s has other evaluation tiles' % (ds, draw, arm))
        out[arm] = np.asarray(z[key])
    return ev, out


def cmd_arms(a):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets.split(','):
        setup(ds)
        for b in BUDGETS:
            for d in (0, 1, 2):
                ev, T = arm_table(ds, d, b=b)
                if ev is None:
                    print('  %s %s draw %d: no arm' % (ds, b, d))
                    continue
                np.savez_compressed(arm_file(out, ds, d, b), ev=np.array(ev), **T)
                print('  %s %s draw %d: %s' % (ds, b, d, ' '.join(sorted(T))))
    print('ARMS DONE')


def load_arms(d, ds, b='n25'):
    draws = []
    for k in (0, 1, 2):
        f = arm_file(Path(d).expanduser(), ds, k, b)
        if not f.is_file():
            return None
        z = np.load(f)
        draws.append(dict(pub=dict(ev=[str(x) for x in z['ev']]), **{n: z[n] for n in z.files if n != 'ev'}))
    return draws


def cmd_baselines(a):
    import prompt_stageb as sb
    L = ['# Equal-label benchmark: recorded arms', '',
         'Generated by `scripts/bench_score.py baselines` from the per-tile confusions of the records (no number typed). '
         'Land-cover mIoU, mean of three draws, on each draw\'s ev300 tiles (UAVid: 70 frames). Arms present in all three '
         'draws only. OpenEarthMap was run at 25 tiles and, for fewer arms, at 5, with the arms shown; the deeper, fused-variant and '
         'example-image arms at 25 tiles only; LoRA at 5, 25 and 200; the fused fine-tune at 25 and 200; ConceptBank at '
         '5, 25 and 200 on LoveDA, Potsdam and Vaihingen.', '']
    for b in BUDGETS:
        order = list(ARMS) if b == 'n25' else list(ARMS_B)
        rows = {}
        for ds in DATASETS:
            setup(ds)
            dr = load_arms(a.arms, ds, b)
            if dr is None:
                continue
            real = json.loads((REPO / 'benchmark' / 'splits' / ('%s.json' % ds)).read_text())['land_cover']
            rows[ds] = {n: float(np.mean([sb.land_of(u[n].sum(0), real) for u in dr])) for n in order
                        if all(n in u for u in dr)}
        if not rows:
            continue
        L += ['## %s labelled tiles' % b[1:], '', '| arm | what it is | ' + ' | '.join(rows) + ' |',
              '|---|---|' + '---|' * len(rows)]
        for n in order:
            if any(n in r for r in rows.values()):
                L.append('| %s | %s | %s |' % (n, ARM_NOTE[n], ' | '.join(('%.2f' % rows[d][n]) if n in rows[d] else '—'
                                                                            for d in rows)))
        L.append('')
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).write_text(txt)


def cmd_gtcheck(a):
    import prompt_ceiling as pc
    from fair_eval import cache_stride
    ok = True
    for ds in a.datasets.split(','):
        setup(ds)
        S = pc.selection(ds, draw=0)
        evd, cald, rzl = label_dirs(ds)
        for part, tiles, files, d, cache in (('ev', S['ev300'][:a.n], S['files_ev'], evd, S['ev_cache']),
                                             ('cal', sorted(S['cal'])[:a.n], S['files_cal'], cald, S['cal_cache'])):
            cs = cache_stride(cache)
            bad = 0
            for t in tiles:
                g_off = load_label(find_file(d, t), rzl)[::cs, ::cs]
                g_rec = np.load(files[t])['gt']
                bad += int(g_off.shape != g_rec.shape or not np.array_equal(g_off, g_rec))
            print('  %s %s: %d of %d tiles equal the record (official labels under %s, reduce_zero_label %s)'
                  % (ds, part, len(tiles) - bad, len(tiles), d, rzl))
            ok &= bad == 0
    print('GTCHECK', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def cmd_repcheck(a):
    """Score the caches' own published label maps with tile_conf and compare with the recorded P_A."""
    import prompt_ceiling as pc
    import prompt_stageb as sb
    ok = True
    for ds in a.datasets.split(','):
        setup(ds)
        S = pc.selection(ds, draw=0)
        nc, bg = S['nc'], S['bg']
        sink = bg >= nc
        C = []
        for t in S['ev300']:
            z = np.load(S['files_ev'][t])
            p = z['pred'].astype(np.int64)                            # caches store the plain argmax (class index)
            p = np.where((p >= nc) | (z['conf'].astype(np.float32) < S['tau']), ABSTAIN, p)   # the published rule
            k = S['k']
            C.append(tile_conf(p[::k, ::k], z['gt'][::k, ::k], nc, bg, sink))
        mine = sb.land_of(np.sum(C, 0), S['real'])
        ev, T = arm_table(ds, 0)
        if ev != list(S['ev300']):
            raise SystemExit('⛔ %s: record tiles differ from the selection' % ds)
        rec = sb.land_of(T['P_A'].sum(0), S['real'])
        good = abs(mine - rec) <= 0.05
        ok &= good
        print('  %s: published maps scored by bench_score %.2f, recorded P_A %.2f  %s' % (ds, mine, rec, '✅' if good else '⛔'))
    print('REPCHECK', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def cmd_score(a):
    import prompt_stageb as sb
    from PIL import Image
    sp = json.loads((REPO / 'benchmark' / 'splits' / ('%s.json' % a.dataset)).read_text())
    nc, real, grid = len(sp['classes']), sp['land_cover'], sp['grid_stride']
    bg = sp['catch_all'] if sp['catch_all'] is not None else nc
    sink = sp['catch_all'] is None
    evd, _, rzl = label_dirs(a.dataset) if a.label_dir is None else (Path(a.label_dir), None, a.rzl)
    draws = [a.draw] if a.draw is not None else [0, 1, 2]
    res = []
    for d in draws:
        dr = sp['draws'][d]
        C = []
        for t in dr['ev300']:
            pred = np.array(Image.open(find_file(a.pred_dir, t)))
            gt = load_label(find_file(evd, t), rzl)
            if pred.shape != gt.shape:
                raise SystemExit('⛔ %s: prediction %s, label %s' % (t, pred.shape, gt.shape))
            C.append(tile_conf(pred[::grid, ::grid], gt[::grid, ::grid], nc, bg, sink))
        C = np.stack(C)
        u = dict(pub=dict(ev=dr['ev300']), NEW=C)
        if a.arms:
            ar = load_arms(a.arms, a.dataset, a.budget)
            if ar is not None:
                if ar[d]['pub']['ev'] != dr['ev300']:
                    raise SystemExit('⛔ arm tiles differ from the split file')
                u.update({k: v for k, v in ar[d].items() if k != 'pub'})
        res.append(u)
    allc = list(range(nc))
    print('%s, draws %s: land-cover %.2f, full %.2f' % (
        a.dataset, draws, np.mean([sb.land_of(u['NEW'].sum(0), real) for u in res]),
        np.mean([sb.land_of(u['NEW'].sum(0), allc) for u in res])))
    if a.arms and all(len(u) > 2 for u in res):
        old = sb.DRAWS
        sb.DRAWS = draws
        try:
            for arm in ARMS:
                if all(arm in u for u in res):
                    m, lo, hi = sb.diff_ci(a.dataset, res, lambda u: u['NEW'], lambda u, k=arm: u[k], real)
                    print('  NEW − %-5s %+.2f [%+.2f, %+.2f]' % (arm, m, lo, hi))
        finally:
            sb.DRAWS = old


# ============================================================================ self-test
def selftest(_a):
    import tempfile
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    gt = np.array([[0, 1, 2], [3, 3, 1]])                    # 0 unlabelled
    pred = np.array([[1, 0, ABSTAIN], [2, 0, 0]])
    C = tile_conf(pred, gt, 3, 0, False)
    check(C.shape == (3, 3) and C[0, 0] == 2 and C[1, 0] == 1 and C[2, 2] == 1 and C[2, 0] == 1 and C.sum() == 5,
          'confusion: unlabelled ignored, abstain -> catch-all column')
    Cs = tile_conf(pred, gt, 3, 3, True)
    check(Cs.shape == (3, 4) and Cs[1, 3] == 1 and Cs[:, 3].sum() == 1, 'no catch-all: abstain -> unscored sink column')
    try:
        tile_conf(np.array([[7]]), np.array([[1]]), 3, 0, False)
        check(False, 'out-of-range prediction stops')
    except SystemExit:
        check(True, 'out-of-range prediction stops')
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        Image.fromarray(np.array([[0, 1], [2, 255]], np.uint8)).save(Path(td) / 'a.png')
        check((load_label(Path(td) / 'a.png', True) == [[0, 1], [2, 255]]).all()
              and (load_label(Path(td) / 'a.png', False) == [[1, 2], [3, 0]]).all(),
              'labels: reduce_zero_label keeps raw values; otherwise raw 0..N-1 -> 1..N and 255 -> 0 (the caches\' rule)')
        check(find_file(td, 'a').name == 'a.png', 'files found by tile name')
        # perfect prediction scores 100; arms through diff_ci
        import prompt_stageb as sb
        sb.SCENE['selftestbench'] = dict(scene_re=r'^(s\d)_')
        rng = np.random.default_rng(0)
        ev = ['s%d_%d' % (i % 3, i) for i in range(9)]
        gts = {t: rng.integers(1, 4, (8, 8)) for t in ev}
        Cp = np.stack([tile_conf(gts[t] - 1, gts[t], 3, 0, False) for t in ev])
        check(abs(sb.land_of(Cp.sum(0), [1, 2]) - 100) < 1e-9, 'a perfect prediction scores 100')
        Cr = np.stack([tile_conf(np.zeros((8, 8), int), gts[t], 3, 0, False) for t in ev])
        res = [dict(pub=dict(ev=ev), NEW=Cp, P_A=Cr) for _ in range(3)]
        m, lo, hi = sb.diff_ci('selftestbench', res, lambda u: u['NEW'], lambda u: u['P_A'], [1, 2])
        check(m > 90 and lo <= m <= hi, 'difference and scene interval vs a recorded arm (%+.1f [%+.1f, %+.1f])' % (m, lo, hi))
        np.savez(Path(td) / 'arms_selftestbench_d0.npz', ev=np.array(ev), P_A=Cr)
        check(load_arms(td, 'selftestbench') is None, 'arms: a missing draw gives no table')
        sb.SCENE.pop('selftestbench')
    print('BENCH-SCORE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    for c in ('export', 'arms'):
        p = sp.add_parser(c)
        p.add_argument('--out', required=True)
        p.add_argument('--datasets', default=','.join(DATASETS))
    p = sp.add_parser('baselines')
    p.add_argument('--arms', required=True)
    p.add_argument('--md', required=True)
    for c in ('gtcheck', 'repcheck'):
        p = sp.add_parser(c)
        p.add_argument('--datasets', default=','.join(DATASETS))
        p.add_argument('--n', type=int, default=10)
    p = sp.add_parser('score')
    p.add_argument('--dataset', required=True)
    p.add_argument('--draw', type=int, default=None)
    p.add_argument('--pred-dir', required=True)
    p.add_argument('--arms', default=None)
    p.add_argument('--budget', default='n25', choices=BUDGETS, help='which recorded arms to compare with')
    p.add_argument('--label-dir', default=None)
    p.add_argument('--rzl', type=lambda v: v.lower() == 'true', default=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    dict(export=cmd_export, arms=cmd_arms, baselines=cmd_baselines, gtcheck=cmd_gtcheck, repcheck=cmd_repcheck,
         score=cmd_score)[a.cmd](a)


if __name__ == '__main__':
    main()
