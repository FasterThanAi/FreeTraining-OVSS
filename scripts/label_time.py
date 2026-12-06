#!/usr/bin/env python
"""Timed labelling study (prereg/predict_label_time.md, T1-T3): prepare the tiles and sessions for the offline tool
`tools/label_timer/index.html`, and score the exported labels and times.

    python scripts/label_time.py selftest
    python scripts/label_time.py toolcheck                     # the HTML tool in headless Chrome (no files needed)
    python scripts/label_time.py prepare --study ~/label_study  # images as PNG, session_A.json, session_B.json
    python scripts/label_time.py score --study ~/label_study --md results/label_time/SUMMARY.md \\
        --json results/label_time/label_time.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

ORDER = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
N_DENSE = dict(loveda=2, potsdam=2, vaihingen=2, uavid=1, dlrsd=3)
N_POINTS = 50
SEED = 2026
FT_REC = Path('~/fable_outputs/sam3ft').expanduser()
BUDGETS, POINT_BUDGETS = [5, 25, 200], [1000, 3000, 10000]
T1_RATIO, T3_BAR = 5.0, 80.0
# benchmark names shown to annotators where the pipeline's query word differs (docs/CLASS_DEFINITIONS.md)
SHOW = dict(potsdam=dict(road='impervious surfaces', grass='low vegetation', clutter='clutter/background'),
            vaihingen=dict(road='impervious surfaces', grass='low vegetation', clutter='clutter/background'),
            uavid=dict(background='clutter', vegetation='low vegetation', car='car (static or moving)'))
ISPRS_CLUTTER = ('includes water bodies (present in two images with part of a river) and other objects that look very '
                 'different from everything else (e.g., containers, tennis courts, swimming pools) and that are '
                 'usually not of interest in semantic object classification in urban scenes')
DEFS = dict(
    uavid={'building': 'living houses, garages, skyscrapers, security booths, and buildings under construction. '
                       'Freestanding walls and fences are not included.',
           'road': 'road or bridge surface that cars can run on legally. Parking lots are not included.',
           'tree': 'tall trees that have canopies and main trunks.',
           'low vegetation': 'grass, bushes and shrubs.',
           'car (static or moving)': 'static or moving buses, trucks, automobiles, and tractors. Bicycles and '
                                     'motorcycles are not included.',
           'human': 'pedestrians, bikers, and all other humans occupied by different activities.',
           'clutter': 'all objects not belonging to any of the classes above.'},
    potsdam={'clutter/background': ISPRS_CLUTTER}, vaihingen={'clutter/background': ISPRS_CLUTTER})
PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c',
           '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3', '#808000', '#ffd8b1']
FILL_OK = None


# ============================================================================ pure pieces
def choose(cal25, n_dense, seed=SEED):
    """Draw 0's 25 labelled tiles -> (dense tiles, point tile), by a seeded permutation of the sorted list."""
    perm = [str(x) for x in np.random.default_rng(seed).permutation(sorted(cal25))]
    return perm[:n_dense], perm[n_dense]


def place_points(gt, k, n=N_POINTS, seed=SEED):
    """n points uniformly among labelled pixels of a cache-grid label; full-resolution (x, y) = grid index x k."""
    r, c = np.nonzero(gt > 0)
    idx = np.random.default_rng(seed).choice(len(r), size=min(n, len(r)), replace=False)
    return [[int(c[i]) * k, int(r[i]) * k] for i in sorted(idx)]


def rasterise(rec):
    """Full-resolution label map of a dense export: fill_rest everywhere, then polygons painted in drawing order."""
    from PIL import Image, ImageDraw
    im = Image.new('L', (int(rec['width']), int(rec['height'])), int(rec.get('fill_rest') or 0))
    d = ImageDraw.Draw(im)
    for p in rec['polygons']:
        pts = [(float(x), float(y)) for x, y in p['pts']]
        if len(pts) >= 3:
            d.polygon(pts, fill=int(p['cls']))
    return np.asarray(im)


def to_grid(lab, gt_shape, k):
    g = lab[::k, ::k]
    if g.shape != tuple(gt_shape):
        raise SystemExit('⛔ grid: annotation %s on stride %d gives %s, label is %s' % (lab.shape, k, g.shape, gt_shape))
    return g


def confusion(pred, gt, nc):
    """(nc+1, nc+1) over pixels the benchmark labels (gt > 0); values 0..nc, 0 = left unlabelled by the annotator."""
    m = gt > 0
    return np.bincount(gt[m].astype(np.int64) * (nc + 1) + pred[m].astype(np.int64), minlength=(nc + 1) ** 2).reshape(nc + 1, nc + 1)


def miou(C, classes):
    """mIoU over `classes` (label values 1..nc) with a non-empty union; nan if none."""
    v = []
    for c in classes:
        tp = C[c, c]
        un = C[c, :].sum() + C[:, c].sum() - tp
        if un > 0:
            v.append(tp / un)
    return float(100 * np.mean(v)) if v else float('nan')


def pair_confusion(a, b, nc):
    """Annotator vs annotator over pixels both labelled."""
    m = (a > 0) & (b > 0)
    return np.bincount(a[m].astype(np.int64) * (nc + 1) + b[m].astype(np.int64), minlength=(nc + 1) ** 2).reshape(nc + 1, nc + 1)


def load_exports(d):
    """Finished task records, one per (annotator, task): the latest `finished`."""
    out = {}
    for f in sorted(Path(d).expanduser().glob('*.json')):
        x = json.loads(f.read_text())
        for r in (x if isinstance(x, list) else [x]):
            if not r.get('done') or r.get('mode') == 'practice':
                continue
            key = (r['annotator'], r['task'])
            if key not in out or (r.get('finished') or '') > (out[key].get('finished') or ''):
                out[key] = r
    return out


def summarise(recs, sessions, gts):
    """recs: {(ann, task): record}; sessions: {ann: session}; gts: {task: (gt grid, k, nc, real values)}."""
    anns = sorted(sessions)
    tasks = {t['id']: t for s in sessions.values() for t in s['tasks'] if t['mode'] != 'practice'}
    per = {}
    for ds in ORDER:
        dense = [i for i, t in tasks.items() if t['dataset'] == ds and t['mode'] == 'dense']
        pts = [i for i, t in tasks.items() if t['dataset'] == ds and t['mode'] == 'points']
        if not dense:
            continue
        complete = all((a, i) in recs for a in anns for i in dense)
        complete_p = all((a, i) in recs for a in anns for i in pts)
        r = dict(complete=complete, complete_points=complete_p, tiles=len(dense))
        if complete:
            nc, real = gts[dense[0]][2], gts[dense[0]][3]
            mins = {a: [recs[(a, i)]['active_ms'] / 60000 for i in dense] for a in anns}
            wall = {a: [(recs[(a, i)]['active_ms'] + recs[(a, i)]['idle_ms']) / 60000 for i in dense] for a in anns}
            mpx = {a: [recs[(a, i)]['active_ms'] / 60000 / (tasks[i]['width'] * tasks[i]['height'] / 1e6) for i in dense]
                   for a in anns}
            agree, Cpair = {}, np.zeros((nc + 1, nc + 1), np.int64)
            for a in anns:
                C = np.zeros((nc + 1, nc + 1), np.int64)
                for i in dense:
                    gt, k = gts[i][0], gts[i][1]
                    C += confusion(to_grid(rasterise(recs[(a, i)]), gt.shape, k), gt, nc)
                agree[a] = miou(C, real)
            if len(anns) == 2:
                for i in dense:
                    gt, k = gts[i][0], gts[i][1]
                    la, lb = (to_grid(rasterise(recs[(a, i)]), gt.shape, k) for a in anns)
                    Cpair += pair_confusion(la, lb, nc)
            m = float(np.mean([x for a in anns for x in mins[a]]))
            r.update(min_per_tile=m, min_per_tile_by=dict((a, float(np.mean(mins[a]))) for a in anns),
                     min_wall_per_tile=float(np.mean([x for a in anns for x in wall[a]])),
                     min_per_mpx=float(np.mean([x for a in anns for x in mpx[a]])),
                     hours={str(n): n * m / 60 for n in BUDGETS},
                     hours_range={str(n): [n * min(np.mean(mins[a]) for a in anns) / 60,
                                           n * max(np.mean(mins[a]) for a in anns) / 60] for n in BUDGETS},
                     agree_benchmark=agree, agree_pair=miou(Cpair, real) if len(anns) == 2 else None)
        if complete_p and pts:
            sec, acc = [], []
            for a in anns:
                for i in pts:
                    x = recs[(a, i)]
                    sec.append(x['active_ms'] / 1000 / max(1, len(x['labels'])))
                    gt, k = gts[i][0], gts[i][1]
                    acc += [int(l_['cls']) == int(gt[int(l_['y']) // k, int(l_['x']) // k]) for l_ in x['labels']]
            r.update(sec_per_point=float(np.mean(sec)), point_acc=float(100 * np.mean(acc)) if acc else None)
        per[ds] = r
    dsd = [d for d in per if per[d]['complete']]
    dsp = [d for d in per if 'sec_per_point' in per[d]]
    pend = len(dsd) < len(ORDER)
    T = {}
    if dsd:
        mt = {d: per[d]['min_per_tile'] for d in dsd}
        ratio = max(mt.values()) / max(min(mt.values()), 1e-9)
        T['T1'] = dict(measured='slowest %s %.1f min, fastest %s %.1f min, ratio %.1f×' % (
            max(mt, key=mt.get), max(mt.values()), min(mt, key=mt.get), min(mt.values()), ratio),
            ok=None if pend else bool(ratio > T1_RATIO))
        n_low = sum(all(v < T3_BAR for v in per[d]['agree_benchmark'].values()) for d in dsd)
        T['T3'] = dict(measured='; '.join('%s %s' % (d, ' / '.join('%.1f' % v for v in per[d]['agree_benchmark'].values()))
                                          for d in dsd) + ' (%d of %d below %.0f for both)' % (n_low, len(dsd), T3_BAR),
                       ok=None if pend else bool(n_low >= 3))
    if dsp and 'loveda' in dsd:
        spp = float(np.mean([per[d]['sec_per_point'] for d in dsp]))
        five = 5 * per['loveda']['min_per_tile'] * 60
        T['T2'] = dict(measured='%.1f s per point × 1,000 = %.0f min; 5 LoveDA tiles %.0f min' % (spp, spp * 1000 / 60, five / 60),
                       ok=None if len(dsp) < len(ORDER) else bool(spp * 1000 < five))
        T['points_hours'] = {str(n): n * spp / 3600 for n in POINT_BUDGETS}
    return per, T


# ============================================================================ prepare
def img_dirs():
    """The calibration-image folders the recorded runs used (scripts/run_sam3_finetune.sh)."""
    import os
    from mmengine.config import Config
    seg3 = Path('~/SegEarth-OV-3').expanduser()
    cfg = dict(loveda='cfg_loveda.py', potsdam='cfg_potsdam.py', vaihingen='cfg_vaihingen.py', dlrsd='cfg_dlrsd.py')
    out = {}
    cwd = os.getcwd()
    os.chdir(seg3)
    try:
        for ds, c in cfg.items():
            d = Config.fromfile('configs/' + c).test_dataloader.dataset
            p = os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path']))
            out[ds] = p.replace('/val', '/train') if ds == 'vaihingen' else p
    finally:
        os.chdir(cwd)
    out['uavid'] = str(Path('~/data/uavid_train_real/img').expanduser())
    return out


def cmd_prepare(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import cache_stride
    from PIL import Image
    study = Path(a.study).expanduser()
    (study / 'images').mkdir(parents=True, exist_ok=True)
    (study / 'exports').mkdir(exist_ok=True)
    dirs = img_dirs()
    tasks, plan, practice = {}, {}, None
    for ds in ORDER:
        z = np.load(FT_REC / ('F_%s_d0_n25.npz' % ds))
        meta = json.loads(str(z['meta']))
        cal25 = list(meta['cal'])
        dense, ptile = choose(cal25, N_DENSE[ds])
        if not set(dense + [ptile]) <= set(cal25) or len(set(dense + [ptile])) != N_DENSE[ds] + 1:
            raise SystemExit('⛔ G-tiles: %s tiles not among draw 0\'s 25' % ds)
        S = pc.selection(ds, draw=0)
        k = cache_stride(S['cal_cache'])
        names = [SHOW.get(ds, {}).get(c, c) for c in meta['classes']]
        classes = [dict(id=i + 1, name=n, color=PALETTE[i % len(PALETTE)]) for i, n in enumerate(names)]
        plan[ds] = dict(dense=dense, points=ptile, stride=k, classes=names, real=[int(c) + 1 for c in meta['real']])
        tasks[ds] = []
        for tile, mode in [(t, 'dense') for t in dense] + [(ptile, 'points')]:
            src = sb.img_of(tile, dirs[ds])
            im = Image.open(src).convert('RGB')
            gt = np.load(S['files_cal'][tile])['gt']
            if gt.shape != tuple(-(-np.array(im.size[::-1]) // k)):
                raise SystemExit('⛔ G-tiles: %s %s image %s, label %s at stride %d' % (ds, tile, im.size, gt.shape, k))
            name = '%s_%s.png' % (ds, tile)
            if not (study / 'images' / name).exists():
                im.save(study / 'images' / name)
            t = dict(id='%s/%s/%s' % (ds, tile, mode), dataset=ds, tile=tile, mode=mode, image=name, width=im.size[0],
                     height=im.size[1], classes=classes)
            if ds in DEFS:
                t['definitions'] = DEFS[ds]
            if mode == 'points':
                t['points'] = place_points(gt, k)
            tasks[ds].append(t)
            print('  %s %-6s %s  %dx%d  stride %d' % (ds, mode, tile, im.size[0], im.size[1], k))
        if ds == 'loveda':
            rest = sorted(set(S['cal']) - set(cal25))
            pt = str(np.random.default_rng(SEED).permutation(rest)[0])
            im = Image.open(sb.img_of(pt, dirs[ds])).convert('RGB')
            im.save(study / 'images' / ('loveda_%s.png' % pt))
            practice = dict(id='loveda/%s/practice' % pt, dataset='loveda', tile=pt, mode='practice',
                            image='loveda_%s.png' % pt, width=im.size[0], height=im.size[1], classes=classes)
    for ann, order in (('A', ORDER), ('B', ORDER[::-1])):
        s = dict(study='label_time v1 (prereg/predict_label_time.md)', annotator=ann,
                 tasks=[practice] + [t for ds in order for t in tasks[ds]])
        (study / ('session_%s.json' % ann)).write_text(json.dumps(s, indent=1))
    (study / 'plan.json').write_text(json.dumps(plan, indent=1))
    (study / 'README.txt').write_text(README)
    print('PREPARED %s: %d tasks per annotator (1 practice, %d dense, %d point tiles)' % (
        study, 1 + sum(len(v) for v in tasks.values()), sum(N_DENSE.values()), len(ORDER)))


README = """Timed labelling study (prereg/predict_label_time.md). Two annotators, A and B.

1. Open tools/label_timer/index.html (from the repository) in Chrome or Firefox. It works offline; nothing is uploaded.
2. Choose your session file: session_A.json (annotator A) or session_B.json (annotator B).
3. Choose the folder `images` next to this file.
4. Do the tasks in the listed order. The first is a practice tile: it is not scored; use it to learn the tool
   (about 5 minutes).
5. Dense tiles: label every region with polygons in the class it belongs to, as you would for a training set. Use
   "Fill everything not covered" for the most common class instead of drawing it. Work at the zoom you need.
   Point tiles: give the class of each ringed pixel.
6. Press P (or the Pause button) for any break; the image is hidden and the clock stops. The clock also stops by
   itself after 2 minutes without input.
7. "Finish and export" downloads one JSON file per task. Put all downloaded files into the folder `exports`.
   The backup button downloads everything at once (also put it into `exports`).
Do not look at the benchmark's label images, and do not discuss tiles with the other annotator until both are done.

What you will do (each annotator, the same tiles; A and B go through the datasets in opposite orders):
  1 practice tile (LoveDA, not timed for the study), then 10 dense tiles: LoveDA 2 (1024 x 1024), Potsdam 2 and
  Vaihingen 2 (512 x 512), UAVid 1 (a 3840 x 2160 video frame), DLRSD 3 (256 x 256); and 5 point tiles of 50 points.
How long: nobody has timed it yet; that is what the study measures. A rough guess is 3-7 hours of work per person,
  most of it on the LoveDA and UAVid tiles. Split it over several sittings.
Sittings: progress is saved in the browser after every action, per annotator, so you can close the tab and continue
  later in the SAME browser on the SAME computer (do not clear browsing data, do not use a private window). At the end
  of each sitting press the backup button and put the file into `exports`; if anything is lost, it is in the backup.
  Two annotators can share one browser: each one's progress is stored under their own letter.
Label as you would for a training set: careful, but at your normal speed. Do not hurry, and do not go back to
  "improve" a finished tile. Breaks: press P. The tool's help line shows every key.
When both of you have finished: tell Claude (or run `python scripts/label_time.py score --study ~/label_study --md
  results/label_time/SUMMARY.md --json results/label_time/label_time.json`).
"""


# ============================================================================ score
def cmd_score(a):
    import prompt_ceiling as pc
    from fair_eval import cache_stride
    study = Path(a.study).expanduser()
    sessions = {s['annotator']: s for s in (json.loads((study / ('session_%s.json' % x)).read_text()) for x in 'AB')}
    plan = json.loads((study / 'plan.json').read_text())
    gts, sel = {}, {}
    for s in sessions.values():
        for t in s['tasks']:
            if t['mode'] == 'practice' or t['id'] in gts:
                continue
            ds = t['dataset']
            if ds not in sel:
                sel[ds] = pc.selection(ds, draw=0)
            S = sel[ds]
            k = cache_stride(S['cal_cache'])
            gts[t['id']] = (np.load(S['files_cal'][t['tile']])['gt'], k, len(plan[ds]['classes']), plan[ds]['real'])
    recs = load_exports(study / 'exports')
    per, T = summarise(recs, sessions, gts)
    write(per, T, a.md, a.json, len(recs))


def write(per, T, md, js, n_recs):
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    P = [('T1', 'tiles are not a unit of effort: mean active minutes per dense tile differ by > %.0f× across datasets' % T1_RATIO),
         ('T2', 'points are cheap: s per point × 1,000 < active time of 5 dense LoveDA tiles'),
         ('T3', 'a person does not reproduce the benchmark: agreement < %.0f mIoU on ≥ 3 of 5, both annotators' % T3_BAR)]
    L = ['# Timed labelling study: summary', '', 'Generated by `scripts/label_time.py score` from '
         '`prereg/predict_label_time.md`. %d finished task records. Active time = clock time minus pauses and idle '
         'periods (> 2 min without input). Agreement = land-cover mIoU against the benchmark label on the cache grid.'
         % n_recs, '', '| | prediction | measured | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k, p, T.get(k, {}).get('measured', 'missing'), mk(T.get(k, {}).get('ok'))) for k, p in P]
    L += ['', '| dataset | tiles | min/tile (A / B) | min/tile with idle | min/Mpx | h for 5 / 25 / 200 tiles | agreement '
          'with benchmark (A / B) | A vs B | s/point | point accuracy |', '|---' * 10 + '|']
    for ds, r in per.items():
        if not r['complete']:
            L.append('| %s | %d | missing (G-complete) | | | | | | | |' % (ds, r['tiles']))
            continue
        L.append('| %s | %d | %.1f (%s) | %.1f | %.1f | %s | %s | %s | %s | %s |' % (
            ds, r['tiles'], r['min_per_tile'], ' / '.join('%.1f' % v for v in r['min_per_tile_by'].values()),
            r['min_wall_per_tile'], r['min_per_mpx'], ' / '.join('%.1f' % r['hours'][str(n)] for n in BUDGETS),
            ' / '.join('%.1f' % v for v in r['agree_benchmark'].values()),
            '%.1f' % r['agree_pair'] if r['agree_pair'] is not None else '—',
            '%.1f' % r['sec_per_point'] if 'sec_per_point' in r else '—',
            '%.1f%%' % r['point_acc'] if r.get('point_acc') is not None else '—'))
    if 'points_hours' in T:
        L += ['', 'Hours for 1,000 / 3,000 / 10,000 points (mean s/point over datasets): ' +
              ' / '.join('%.1f' % T['points_hours'][str(n)] for n in POINT_BUDGETS) + '.']
    L += ['', 'Limits (fixed in advance): two annotators who are authors, one tool, 10 dense tiles each; an order of '
          'magnitude, not a market price.']
    txt = '\n'.join(L) + '\n'
    print(txt)
    if md:
        Path(md).parent.mkdir(parents=True, exist_ok=True)
        Path(md).write_text(txt)
    if js:
        Path(js).write_text(json.dumps(dict(per=per, predictions=T), indent=1, default=float))


# ============================================================================ self-tests
def selftest(_a):
    import tempfile
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    d, p = choose(['t%02d' % i for i in range(25)], 2)
    d2, p2 = choose(['t%02d' % i for i in range(25)][::-1], 2)
    check(d == d2 and p == p2 and len(set(d + [p])) == 3, 'tile choice depends on the set, not its order (%s, %s)' % (d, p))
    gt = np.zeros((20, 30), np.uint8)
    gt[:10, :] = 1
    gt[10:, :15] = 2
    gt[10:, 15:] = 3
    pts = place_points(np.where(np.arange(600).reshape(20, 30) % 7 == 0, gt, 0).astype(np.uint8), 2, n=10)
    check(len(pts) == 10 and all(((y // 2) * 30 + (x // 2)) % 7 == 0 for x, y in pts), 'points fall on labelled pixels; full-res = grid × k')
    # rasterise: fill, order; full-resolution 60x40 with stride 2 -> grid 30x20 equal to gt
    rec = dict(width=60, height=40, fill_rest=3, polygons=[dict(cls=2, pts=[[0, 20], [29, 20], [29, 39], [0, 39]]),
                                                         dict(cls=1, pts=[[0, 0], [59, 0], [59, 19], [0, 19]])])
    lab = rasterise(rec)
    g = to_grid(lab, gt.shape, 2)
    check(lab.shape == (40, 60) and (g == gt).all(), 'polygons trace the label exactly: grid agreement 100%')
    full = lambda c: dict(cls=c, pts=[[0, 0], [59, 0], [59, 39], [0, 39]])  # noqa: E731
    o12 = rasterise(dict(rec, polygons=[full(1), full(2)]))
    o21 = rasterise(dict(rec, polygons=[full(2), full(1)]))
    check((o12 == 2).all() and (o21 == 1).all(), 'later polygons cover earlier ones')
    C = confusion(g, gt, 3)
    check(abs(miou(C, [1, 2, 3]) - 100) < 1e-9 and abs(miou(C, [1, 2]) - 100) < 1e-9, 'perfect labels: mIoU 100')
    g3 = g.copy()
    g3[:, :] = 0
    check(miou(confusion(g3, gt, 3), [1, 2, 3]) == 0, 'unlabelled annotation pixels count as misses')
    # summarise on a synthetic study: two annotators, five datasets
    with tempfile.TemporaryDirectory() as td:
        ex = Path(td)
        sessions, gts, n = {}, {}, 0
        mins = dict(loveda=30, potsdam=10, vaihingen=10, uavid=60, dlrsd=3)
        for ann in 'AB':
            tasks = [dict(id='loveda/x/practice', dataset='loveda', tile='x', mode='practice')]
            for ds in ORDER:
                for j in range(N_DENSE[ds]):
                    tid = '%s/d%d/dense' % (ds, j)
                    tasks.append(dict(id=tid, dataset=ds, tile='d%d' % j, mode='dense', width=60, height=40))
                    gts[tid] = (gt, 2, 3, [1, 2])
                    r = dict(rec, annotator=ann, task=tid, mode='dense', done=True, finished='2026-12-05T10:00:%02d' % n,
                             active_ms=mins[ds] * 60000 * (1.2 if ann == 'B' else 0.8), idle_ms=60000, labels=[])
                    if ds == 'dlrsd' and ann == 'B':
                        r = dict(r, polygons=r['polygons'][:1], fill_rest=0)     # half missing
                    (ex / ('%s_%d.json' % (ann, n))).write_text(json.dumps(r))
                    n += 1
                tid = '%s/p/points' % ds
                tasks.append(dict(id=tid, dataset=ds, tile='p', mode='points', width=60, height=40))
                gts[tid] = (gt, 2, 3, [1, 2])
                labs = [dict(i=0, x=0, y=0, cls=1), dict(i=1, x=40, y=30, cls=3), dict(i=2, x=40, y=30, cls=1)]
                (ex / ('%s_%d.json' % (ann, n))).write_text(json.dumps(dict(annotator=ann, task=tid, mode='points',
                                                                             done=True, labels=labs, active_ms=9000, idle_ms=0)))
                n += 1
            sessions[ann] = dict(annotator=ann, tasks=tasks)
        # a stale duplicate (earlier finish) must be ignored
        (ex / 'old.json').write_text(json.dumps(dict(rec, annotator='A', task='loveda/d0/dense', mode='dense', done=True,
                                                     finished='2026-12-01T00:00:00', active_ms=1, idle_ms=0, labels=[])))
        recs = load_exports(ex)
        check(recs[('A', 'loveda/d0/dense')]['active_ms'] == 30 * 60000 * 0.8, 'the latest finished record is kept')
        per, T = summarise(recs, sessions, gts)
        check(abs(per['loveda']['min_per_tile'] - 30) < 1e-9 and abs(per['loveda']['hours']['25'] - 12.5) < 1e-9
              and abs(per['loveda']['hours_range']['25'][0] - 10) < 1e-9, 'minutes per tile, hours for 25 tiles and the range')
        check(abs(per['loveda']['min_wall_per_tile'] - 31) < 1e-9, 'wall time adds the idle minutes')
        check(abs(per['loveda']['min_per_mpx'] - 30 / 0.0024) < 1e-6, 'minutes per megapixel')
        check(per['loveda']['agree_benchmark'] == dict(A=100.0, B=100.0) and per['loveda']['agree_pair'] == 100.0,
              'agreement 100 when both trace the label')
        check(per['dlrsd']['agree_benchmark']['B'] < per['dlrsd']['agree_benchmark']['A'] == 100.0,
              'a partial annotation lowers its agreement (%.1f)' % per['dlrsd']['agree_benchmark']['B'])
        check(abs(per['loveda']['sec_per_point'] - 3.0) < 1e-9 and abs(per['loveda']['point_acc'] - 200 / 3) < 1e-9,
              'seconds per point and point accuracy against the label')
        check(T['T1']['ok'] is True and T['T2']['ok'] is True and T['T3']['ok'] is False,
              'predictions: T1 ✅ (60 vs 3 min), T2 ✅ (50 min vs 150 min), T3 ⛔ (agreement 100)')
        for f in ex.glob('B_*.json'):
            if json.loads(f.read_text())['task'].startswith('uavid/d0'):
                f.unlink()
        per2, T2 = summarise(load_exports(ex), sessions, gts)
        check(not per2['uavid']['complete'] and T2['T1']['ok'] is None, 'G-complete: a missing tile -> dataset missing, '
              'verdicts pending')
    print('LABEL-TIME-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


TOOL_TEST = r"""
<script>
'use strict';
(async () => {
  const out = [];
  const say = (ok, m) => out.push((ok ? 'OK ' : 'FAIL ') + m);
  try {
    const c = document.createElement('canvas'); c.width = 64; c.height = 48;
    const g = c.getContext('2d'); g.fillStyle = '#4a4'; g.fillRect(0, 0, 64, 48);
    const blob = await new Promise(r => c.toBlob(r, 'image/png'));
    images = { 't.png': new File([blob], 't.png', { type: 'image/png' }) };
    const cls = [{ id: 1, name: 'a', color: '#f00' }, { id: 2, name: 'b', color: '#00f' }];
    session = { study: 'test', annotator: 'Z', tasks: [
      { id: 'x/t/dense', dataset: 'x', tile: 't', mode: 'dense', image: 't.png', width: 64, height: 48, classes: cls },
      { id: 'x/t/points', dataset: 'x', tile: 't', mode: 'points', image: 't.png', width: 64, height: 48, classes: cls,
        points: [[3, 4], [10, 20]] } ] };
    localStorage.clear();
    openTask(session.tasks[0]);
    await new Promise(r => setTimeout(r, 300));
    say(img && img.naturalWidth === 64, 'image loaded from the chosen folder');
    view = { s: 1, ox: 0, oy: 0 };
    const md = (x, y, detail) => cv.dispatchEvent(new MouseEvent('mousedown', { clientX: x, clientY: y, button: 0, detail: detail || 1, bubbles: true }));
    const r0 = cv.getBoundingClientRect();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '2' }));
    say(st.cls === 2, 'key 2 selects the second class');
    [[2, 2], [30, 2], [30, 30]].forEach(p => md(r0.left + p[0] / devicePixelRatio, r0.top + p[1] / devicePixelRatio));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    say(st.polygons.length === 1 && st.polygons[0].cls === 2 && st.polygons[0].pts.length === 3, 'three clicks and Enter close a polygon');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true }));
    say(st.polygons.length === 0, 'Ctrl+Z undoes it');
    [[2, 2], [30, 2], [30, 30]].forEach(p => md(r0.left + p[0] / devicePixelRatio, r0.top + p[1] / devicePixelRatio));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    const f = document.getElementById('fillRest'); f.value = '1'; f.onchange({ target: f });
    st.lastInput = Date.now();
    await new Promise(r => setTimeout(r, 1200));
    const a1 = st.active_ms;
    say(a1 > 500, 'the clock runs while working (' + a1 + ' ms)');
    togglePause();
    await new Promise(r => setTimeout(r, 800));
    say(st.active_ms - a1 < 300 && st.paused_ms > 500, 'pause stops the clock');
    togglePause();
    st.lastInput = Date.now() - IDLE_MS - 10;
    const a2 = st.active_ms;
    await new Promise(r => setTimeout(r, 800));
    say(st.active_ms - a2 < 300 && st.idle_ms > 500 && st.idle, 'idle time is not active time');
    window.confirm = () => true; let dl = null; window.download = (n, o) => { dl = o; };
    document.getElementById('bFinish').onclick();
    say(st.done && st.fill_rest === 1 && st.polygons.length === 1, 'finish marks the task done');
    const rec = record(cur, st);
    say(rec.polygons.length === 1 && rec.fill_rest === 1 && rec.active_ms > 0 && rec.annotator === 'Z' && rec.mode === 'dense', 'export record fields');
    openTask(session.tasks[1]);
    await new Promise(r => setTimeout(r, 300));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '1' }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'b' }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '2' }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '1' }));
    const rp = record(cur, st);
    say(rp.labels.length === 2 && rp.labels[0].cls === 2 && rp.labels[1].cls === 1 && rp.labels[1].x === 10, 'points: label, back, relabel');
    const again = loadState(session.tasks[0]);
    say(again.done && again.polygons.length === 1, 'state survives in local storage');
  } catch (e) { out.push('FAIL exception ' + e); }
  document.title = 'TOOLTEST ' + out.join(' | ');
})();
</script>
"""


def toolcheck(_a):
    import os
    import re
    import shutil
    import subprocess
    import tempfile
    html = (REPO / 'tools' / 'label_timer' / 'index.html').read_text()
    html = html.replace('function download(', 'var download = function (').replace(
        "  a.download = name; document.body.appendChild(a); a.click(); a.remove();\n}",
        "  a.download = name; document.body.appendChild(a); a.click(); a.remove();\n};", 1)
    html = html.replace('</body>', TOOL_TEST + '</body>')
    chrome = shutil.which('google-chrome') or shutil.which('chromium')
    if not chrome:
        print('  (no Chrome on this machine: tool check skipped)')
        return True
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / 't.html'
        f.write_text(html)
        r = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-sandbox', '--user-data-dir=' + td + '/u',
                            '--window-size=800,600', '--virtual-time-budget=15000', '--dump-dom', 'file://' + str(f)],
                           capture_output=True, text=True, timeout=120, env=dict(os.environ))
    m = re.search(r'<title>(TOOLTEST[^<]*)</title>', r.stdout)
    if not m:
        print(r.stdout[-500:], r.stderr[-800:])
        print('LABEL-TIMER-TOOLCHECK FAIL (no result)')
        return False
    items = m.group(1)[len('TOOLTEST '):].split(' | ')
    for x in items:
        print(('  ✅ ' if x.startswith('OK') else '  ⛔ ') + x[3:].strip() if x.startswith('OK') else '  ⛔ ' + x)
    good = all(x.startswith('OK') for x in items) and len(items) == 11
    print('LABEL-TIMER-TOOLCHECK', 'PASS' if good else 'FAIL')
    return good


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    sp.add_parser('toolcheck')
    p = sp.add_parser('prepare')
    p.add_argument('--study', default='~/label_study')
    p = sp.add_parser('score')
    p.add_argument('--study', default='~/label_study')
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    if a.cmd == 'toolcheck':
        sys.exit(0 if toolcheck(a) else 1)
    {'prepare': cmd_prepare, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
