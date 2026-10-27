"""Ground sampling distance as a hidden choice (prereg/predict_gsd.md).

The same scenes are shown to each pipeline at a coarser GSD: every tile is reduced by a
factor k with area averaging and brought back to its own size with bilinear interpolation,
so the pixel grid, the file names and the ground truth are unchanged and only the
information content falls. Every pipeline is then run, cached and scored exactly as in the
realistic evaluation (fair_eval.py), and the gap between SAM 3 and the CLIP pipelines is
followed across k.

    make    write one degraded copy of a split (k = 1 links the original files)
    export  per-tile confusion at the published threshold, from a cache (optionally also from a
            recorded reference cache on the same tiles, for gate G0)
    score   gates, predictions G1-G4 and G1v, descriptive tables

    python scripts/gsd.py make --img-dir IMG --ann-dir ANN --factor 4 --thin 2 --out ~/outputs/gsd/loveda_x4/val
    python scripts/gsd.py export --cache D/cache --tau 0.5 --grid 2 --out results/gsd/tiles/loveda_x4_SegEarth-OV3.npz
    python scripts/gsd.py score --res results/gsd --md results/gsd/gsd.md --json results/gsd/gsd.json
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
NBINS = 200

# ---- fixed in prereg/predict_gsd.md ------------------------------------------------------------
LEVELS = {'loveda': [1, 2, 4, 8, 16], 'potsdam': [1, 2, 4, 8], 'vaihingen': [1, 2, 4]}
GSD_M = {'loveda': 0.30, 'potsdam': 0.05, 'vaihingen': 0.09}         # native ground sampling distance
SCENE = {'loveda': ('block', 100), 'potsdam': ('re', r'^(\d+_\d+)_'), 'vaihingen': ('re', r'^(area\d+)_')}
SAM, CLIP, CNF = 'SegEarth-OV3', 'SegEarth-OV', 'ConInfer'
G1_STEP_TOL = 0.5      # each coarsening step may raise the gap by at most this much
G1_DECLINE = 3.0       # gap(native) - gap(coarsest) must reach this
G3_DECLINE = 2.0       # the same at equal calibration (rung C, mean over draws)
G0_TOL = 0.10          # SAM 3 at k = 1 against its recorded cache, same tiles, full mIoU


# ----------------------------------------------------------------------------- make
def degrade(img, k):
    """Area-average down by k, bilinear back to the original size. uint8 in, uint8 out."""
    import cv2
    if k == 1:
        return img
    h, w = img.shape[:2]
    lo = cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    return cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR)


def pick_stems(img_dir, thin, exclude_re=None):
    fs = sorted(p for p in Path(img_dir).expanduser().iterdir()
                if p.suffix.lower() in ('.png', '.tif', '.tiff', '.jpg'))
    if exclude_re:
        rx = re.compile(exclude_re)
        fs = [p for p in fs if not rx.search(p.stem)]
    if not fs:
        raise SystemExit(f'no images under {img_dir}; fatal')
    return fs[::thin]


def find_label(ann_dir, stem):
    c = sorted(Path(ann_dir).expanduser().glob(stem + '.*'))
    if len(c) != 1:
        raise SystemExit(f'{len(c)} label files for {stem} under {ann_dir}; fatal')
    return c[0]


def cmd_make(a):
    import cv2
    out = Path(a.out).expanduser()
    imd, and_ = out / 'img', out / 'ann'
    imd.mkdir(parents=True, exist_ok=True)
    and_.mkdir(parents=True, exist_ok=True)
    fs = pick_stems(a.img_dir, a.thin, a.exclude_re)
    done = 0
    for p in fs:
        lab = find_label(a.ann_dir, p.stem)
        lt = and_ / lab.name
        if not lt.exists():
            lt.symlink_to(lab.resolve())
        t = imd / p.name
        if t.exists() or t.is_symlink():
            done += 1
            continue
        if a.factor == 1:
            t.symlink_to(p.resolve())          # identity: the original bytes, nothing re-encoded
        else:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None or img.dtype != np.uint8:
                raise SystemExit(f'{p}: unreadable or not uint8; fatal')
            d = degrade(img, a.factor)
            if not cv2.imwrite(str(t), d):
                raise SystemExit(f'could not write {t}; fatal')
        done += 1
    names = [p.stem for p in fs]
    man = dict(factor=a.factor, thin=a.thin, n=len(names), src_img=str(Path(a.img_dir).resolve()),
               src_ann=str(Path(a.ann_dir).resolve()), method='cv2 INTER_AREA down, INTER_LINEAR up',
               stems_sha=hashlib.sha1('\n'.join(names).encode()).hexdigest()[:16])
    (out / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(f'GSD make | factor {a.factor} | {done} tiles | {imd}')


# ----------------------------------------------------------------------------- export
def tile_conf(f, tau, bg, nc, k):
    """Confusion of one cached tile at one global threshold, on every k-th pixel.
    Rows: true class (0-indexed); columns: decided class, the catch-all/sink at bg."""
    from fair_eval import decide
    z = np.load(f)
    conf = z['conf'][::k, ::k].astype(np.float32)
    pred = z['pred'][::k, ::k].astype(np.int32)
    gt = z['gt'][::k, ::k].astype(np.int32)
    ncol = max(nc, bg + 1)
    C = np.zeros((nc, ncol), np.int64)
    m = gt > 0
    if m.any():
        edges = np.clip(np.rint(np.full(nc, tau) * NBINS).astype(int), 0, NBINS)
        d = decide(pred[m], conf[m], edges, bg, NBINS)
        np.add.at(C, (gt[m] - 1, d), 1)
    return C, hashlib.sha1(gt.tobytes()).hexdigest()[:12]


def export_dir(cache, tau, grid, stems=None):
    import labels
    from fair_eval import cache_stride
    cache = Path(cache).expanduser()
    LB = labels.from_cache(cache)
    nc, bg = LB.n, LB.bg - 1
    cs = cache_stride(cache)
    if grid % cs:
        raise SystemExit(f'grid {grid} is not a multiple of the stride {cs} of {cache}; fatal')
    k = grid // cs
    files = {p.stem: p for p in sorted(cache.glob('*.npz'))}
    if stems is None:
        stems = sorted(files)
    miss = [s for s in stems if s not in files]
    if miss:
        raise SystemExit(f'{len(miss)} tiles missing from {cache} (e.g. {miss[0]}); fatal')
    C = np.zeros((len(stems), nc, max(nc, bg + 1)), np.int64)
    gh = []
    for i, s in enumerate(stems):
        C[i], h = tile_conf(files[s], tau, bg, nc, k)
        gh.append(h)
    return stems, C, gh, LB.names, bg


def cache_tau(cache):
    m = Path(cache).expanduser() / '_meta.json'
    meta = json.loads(m.read_text()) if m.is_file() else {}
    t = meta.get('prob_thd', meta.get('tau'))
    if t is None:
        raise SystemExit(f'--tau auto: no prob_thd/tau in {m}; fatal')
    return float(t)


def cmd_export(a):
    a.tau = cache_tau(a.cache) if a.tau == 'auto' else float(a.tau)
    stems, C, gh, names, bg = export_dir(a.cache, a.tau, a.grid)
    out = dict(stems=np.array(stems), conf=C, gt_hash=np.array(gh), classes=np.array(names),
               bg=bg, tau=a.tau, grid=a.grid)
    if a.ref_cache:
        if not Path(a.ref_cache).expanduser().is_dir():
            print(f'  reference cache {a.ref_cache} not found; G0 will be reported as unavailable')
        else:
            _, Cr, ghr, nr, bgr = export_dir(a.ref_cache, a.tau, a.grid, stems)
            if list(nr) != list(names) or bgr != bg:
                raise SystemExit('reference cache has different classes; fatal')
            out.update(ref_conf=Cr, ref_gt_hash=np.array(ghr), ref_cache=str(a.ref_cache))
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out).expanduser(), **out)
    print(f'GSD export | {len(stems)} tiles | {a.out}')


# ----------------------------------------------------------------------------- score
def miou(C, real):
    from resolve_test import iou_batch
    land, full = iou_batch(C, real)
    return land, full


def groups_of(stems, ds):
    kind, v = SCENE[ds]
    if kind == 'block':
        keys = [str(int(re.sub(r'\D', '', s)) // v) for s in stems]
    else:
        rx = re.compile(v)
        keys = []
        for s in stems:
            m = rx.search(s)
            if not m:
                raise SystemExit(f'scene pattern {v!r} matches nothing in {s!r}; fatal')
            keys.append(m.group(1))
    u = sorted(set(keys))
    return np.array([u.index(x) for x in keys]), len(u)


def jk_diff(CA, CB, gid, G, real, fn):
    """Delete-one-scene jackknife of fn(A) - fn(B), fn on land-cover mIoU. Returns est, lo, hi."""
    from resolve_test import jk_se, t_ppf, group_sums
    SA = group_sums(CA[None], gid, G)[0]
    SB = group_sums(CB[None], gid, G)[0]
    tA, tB = SA.sum(0), SB.sum(0)
    est = fn(miou(tA, real)[0], miou(tB, real)[0])
    loo = np.array([fn(miou(tA - SA[g], real)[0], miou(tB - SB[g], real)[0]) for g in range(G)])
    se = float(jk_se(loo))
    t = t_ppf(0.975, G - 1)
    return float(est), float(est - t * se), float(est + t * se)


def load_level(res, ds, k, name):
    t = res / 'tiles' / f'{ds}_x{k}_{name}.npz'
    j = res / f'{ds}_x{k}_{name}.json'
    if not t.is_file():
        return None
    z = np.load(t, allow_pickle=True)
    out = dict(stems=[str(s) for s in z['stems']], conf=z['conf'], gt_hash=[str(h) for h in z['gt_hash']],
               classes=[str(c) for c in z['classes']], bg=int(z['bg']),
               ref=z['ref_conf'] if 'ref_conf' in z.files else None)
    if j.is_file():
        r = json.loads(j.read_text())
        out['seeds'] = r['seeds']
        out['gate_ok'] = r.get('gate_ok')
    return out


def mean_seed(r, key):
    if not r or 'seeds' not in r:
        return None
    return float(np.mean([s[key] for s in r['seeds']]))


def analyse(res, datasets):
    out, gates = {}, {}
    for ds in datasets:
        lv = {}
        for k in LEVELS[ds]:
            for nm in (SAM, CLIP, CNF):
                r = load_level(res, ds, k, nm)
                if r is not None:
                    lv[(k, nm)] = r
        if not lv:
            continue
        ref = next(iter(lv.values()))
        stems, gt0, cls, bg = ref['stems'], ref['gt_hash'], ref['classes'], ref['bg']
        real = [i for i in range(len(cls)) if i != bg]
        for key, r in lv.items():
            if r['stems'] != stems:
                gates[f'G-t {ds}'] = f'⛔ tile list differs at {key}'
            if r['gt_hash'] != gt0:
                gates[f'G-t {ds}'] = f'⛔ ground truth differs at {key}'
            # Class COUNT and catch-all index, not names: SAM 3's cache records its prompt words
            # (`road`, `grass`) and the CLIP caches the dataset's names (`impervious_surface`,
            # `low_vegetation`) for the same labels; the ground-truth hash above pins the labels.
            # Amendment A2 in prereg/predict_gsd.md.
            if len(r['classes']) != len(cls) or r['bg'] != bg:
                gates[f'G-t {ds}'] = f'⛔ classes differ at {key}'
        gates.setdefault(f'G-t {ds}', '✅ identical tiles, labels and classes at every level and pipeline')
        if gates[f'G-t {ds}'].startswith('⛔'):
            continue                       # nothing below is comparable across levels
        s1 = lv.get((1, SAM))
        if s1 is None or s1['ref'] is None:
            gates[f'G0 {ds}'] = '⛔ SAM 3 at k = 1 has no recorded reference on these tiles'
        else:
            fn_new = miou(s1['conf'].sum(0), real)[1]
            fn_ref = miou(s1['ref'].sum(0), real)[1]
            ok = abs(fn_new - fn_ref) <= G0_TOL
            gates[f'G0 {ds}'] = f'{"✅" if ok else "⛔"} SAM 3 k = 1 {fn_new:.2f} vs recorded {fn_ref:.2f}'
        for key, r in lv.items():
            if r.get('gate_ok') is False:
                gates[f'G-cache {ds} {key}'] = '⛔ fair_eval cache gate failed (cache mIoU vs eval mIoU)'
        gid, G = groups_of(stems, ds)
        rows = []
        for k in LEVELS[ds]:
            row = dict(k=k, gsd_m=round(GSD_M[ds] * k, 3))
            for nm in (SAM, CLIP, CNF):
                r = lv.get((k, nm))
                if r is None:
                    continue
                land, full = miou(r['conf'].sum(0), real)
                row[nm] = dict(A_land=float(land), A_full=float(full),
                               B_land=mean_seed(r, 'B_land'), C_land=mean_seed(r, 'C_land'))
            for nm in (CLIP, CNF):
                if (k, SAM) in lv and (k, nm) in lv:
                    e, lo, hi = jk_diff(lv[(k, SAM)]['conf'], lv[(k, nm)]['conf'], gid, G, real,
                                        lambda x, y: x - y)
                    row[f'gapA_{nm}'] = [e, lo, hi]
                    cs, cn = row[SAM]['C_land'], row[nm]['C_land']
                    row[f'gapC_{nm}'] = None if cs is None or cn is None else cs - cn
            rows.append(row)
        dec = None
        k0, kN = LEVELS[ds][0], LEVELS[ds][-1]
        if all((k, n) in lv for k in (k0, kN) for n in (SAM, CLIP)):
            # change of the gap from native to coarsest, scene jackknife on the double difference
            from resolve_test import jk_se, t_ppf, group_sums
            Cs = [group_sums(lv[(k, n)]['conf'][None], gid, G)[0] for k in (k0, kN) for n in (SAM, CLIP)]

            def dd(parts):
                v = [miou(p, real)[0] for p in parts]
                return (v[2] - v[3]) - (v[0] - v[1])     # gap(coarsest) - gap(native)
            tot = [c.sum(0) for c in Cs]
            est = dd(tot)
            loo = np.array([dd([t - c[g] for t, c in zip(tot, Cs)]) for g in range(G)])
            se = float(jk_se(loo))
            t = t_ppf(0.975, G - 1)
            dec = [float(est), float(est - t * se), float(est + t * se)]
        out[ds] = dict(rows=rows, n_tiles=len(stems), n_scenes=G, change=dec)
    return out, gates


def predictions(an):
    P = {}

    def gaps(ds, key):
        return [r.get(key) for r in an.get(ds, {}).get('rows', [])]
    for ds in ('loveda', 'potsdam'):
        g = [x[0] if x else None for x in gaps(ds, f'gapA_{CLIP}')]
        ch = an.get(ds, {}).get('change')
        if None in g or not g or ch is None:
            P[f'G1 {ds}'] = ('unscorable', 'a level or pipeline is missing')
            continue
        steps = all(g[i + 1] <= g[i] + G1_STEP_TOL for i in range(len(g) - 1))
        ok = steps and (g[0] - g[-1]) >= G1_DECLINE and ch[2] < 0
        P[f'G1 {ds}'] = ('✅' if ok else '⛔',
                         f'gap A {" → ".join(f"{x:+.2f}" for x in g)}; change {ch[0]:+.2f} '
                         f'[{ch[1]:+.2f}, {ch[2]:+.2f}]; steps within +{G1_STEP_TOL}: {"yes" if steps else "no"}')
    g = gaps('loveda', f'gapA_{CLIP}')
    if g and g[-1]:
        P['G2 loveda'] = ('✅' if g[-1][0] <= 0 else '⛔',
                          f'gap A at {GSD_M["loveda"] * LEVELS["loveda"][-1]:.1f} m: {g[-1][0]:+.2f} '
                          f'[{g[-1][1]:+.2f}, {g[-1][2]:+.2f}]')
    else:
        P['G2 loveda'] = ('unscorable', 'coarsest LoveDA level missing')
    for ds in ('loveda', 'potsdam'):
        g = gaps(ds, f'gapC_{CLIP}')
        if not g or None in g:
            P[f'G3 {ds}'] = ('unscorable', 'rung C missing at a level')
            continue
        P[f'G3 {ds}'] = ('✅' if g[0] - g[-1] >= G3_DECLINE else '⛔',
                         f'gap C {" → ".join(f"{x:+.2f}" for x in g)}')
    g = gaps('vaihingen', f'gapA_{CLIP}')
    if g and None not in g and len(g) == len(LEVELS['vaihingen']):
        ch = an['vaihingen']['change']
        P['G1v vaihingen'] = ('✅' if ch[2] < 0 else '⛔',
                              f'gap A {" → ".join(f"{x[0]:+.2f}" for x in g)}; change {ch[0]:+.2f} '
                              f'[{ch[1]:+.2f}, {ch[2]:+.2f}]')
    else:
        P['G1v vaihingen'] = ('unscorable', 'Vaihingen not run or incomplete')
    return P


def predictions_g4(res, P):
    # lever 1 on SAM 3: B − A on the draws' own evaluation tiles (both from fair_eval.py)
    for ds in ('loveda', 'potsdam'):
        gains = []
        for k in LEVELS[ds]:
            j = res / f'{ds}_x{k}_{SAM}.json'
            if not j.is_file():
                gains = None
                break
            s = json.loads(j.read_text())['seeds']
            gains.append(float(np.mean([x['B_land'] - x['A_land'] for x in s])))
        if gains is None:
            P[f'G4 {ds}'] = ('unscorable', 'a SAM 3 level is missing')
        else:
            P[f'G4 {ds}'] = ('✅' if all(x > 0 for x in gains) else '⛔',
                             'lever 1 (B − A, land cover, mean of draws) ' + ', '.join(f'{x:+.2f}' for x in gains))
    return P


def branch(P, gates):
    base = _branch(P, gates)
    g1 = [P.get('G1 loveda', ('',))[0], P.get('G1 potsdam', ('',))[0]]
    g3 = [P.get('G3 loveda', ('',))[0], P.get('G3 potsdam', ('',))[0]]
    if g1 == ['✅', '✅'] and '⛔' in g3 and not base.startswith('a gate'):
        base += ('; G3 ⛔: the shrinkage is partly a threshold effect at the published operating point, '
                 'absorbed by equal calibration')
    return base


def _branch(P, gates):
    if any(v.startswith('⛔') for v in gates.values()):
        return 'a gate failed: no prediction is read; fix and re-run with the bars unchanged'
    g1 = [P.get('G1 loveda', ('',))[0], P.get('G1 potsdam', ('',))[0]]
    g2 = P.get('G2 loveda', ('',))[0]
    if g1 == ['✅', '✅'] and g2 == '✅':
        return ('G1 ✅ G2 ✅ → which backbone family leads is set by GSD, and at satellite GSD the CLIP '
                'pipeline matches or passes SAM 3 on the same scenes (GID\'s reversal reproduced under control)')
    if g1 == ['✅', '✅']:
        return ('G1 ✅ G2 ⛔ → SAM 3\'s lead shrinks with GSD but survives at 4.8 m; GID\'s published reversal '
                'is not explained by resolution alone')
    if '⛔' in g1 and '✅' in g1:
        return 'G1 holds on one dataset only → report per dataset; no general GSD claim'
    if g1 == ['⛔', '⛔']:
        return ('G1 ⛔ on both → SAM 3\'s lead does not shrink with GSD; the crop result\'s scale reading is '
                'bounded, and GID\'s reversal is not resolution')
    return 'incomplete: some predictions unscorable'


def cmd_score(a):
    res = Path(a.res).expanduser()
    an, gates = analyse(res, a.datasets.split(','))
    P = predictions_g4(res, predictions(an))
    lines = ['# GSD as a hidden choice: scored (prereg/predict_gsd.md)', '',
             'Rung A: each pipeline at its published threshold, all subset tiles, scene-jackknife 95% '
             'intervals. Rung C: both levers on 200 calibration tiles, mean of 3 draws (fair_eval.py). '
             'Land cover = real-class mIoU.', '', '## Gates', '']
    lines += [f'- {k}: {v}' for k, v in gates.items()]
    lines += ['', '## Predictions', '', '| | measured | |', '|---|---|---|']
    for k, v in P.items():
        lines.append(f'| {k} | {v[1]} | {v[0]} |')
    lines += ['', f'**Branch:** {branch(P, gates)}', '']
    for ds, d in an.items():
        lines += [f'## {ds}: {d["n_tiles"]} tiles, {d["n_scenes"]} scenes', '',
                  '| k | GSD (m) | SAM 3 A | SegEarth-OV A | ConInfer A | gap A (SAM 3 − SegEarth-OV) '
                  '| gap C | SAM 3 C | SegEarth-OV C |', '|---|---|---|---|---|---|---|---|---|']
        for r in d['rows']:
            def f(nm, key):
                v = r.get(nm, {}).get(key)
                return '—' if v is None else f'{v:.2f}'
            gA = r.get(f'gapA_{CLIP}')
            gC = r.get(f'gapC_{CLIP}')
            lines.append(f'| {r["k"]} | {r["gsd_m"]} | {f(SAM, "A_land")} | {f(CLIP, "A_land")} | '
                         f'{f(CNF, "A_land")} | '
                         + ('—' if gA is None else f'{gA[0]:+.2f} [{gA[1]:+.2f}, {gA[2]:+.2f}]')
                         + f' | {"—" if gC is None else f"{gC:+.2f}"} | {f(SAM, "C_land")} | {f(CLIP, "C_land")} |')
        lines.append('')
    if a.md:
        Path(a.md).expanduser().write_text('\n'.join(lines) + '\n')
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(dict(gates=gates, predictions=P, analysis=an,
                                                             branch=branch(P, gates)), indent=1))
    print('\n'.join(lines))


def cmd_check_g0(a):
    """Exit 0 iff SAM 3 at k = 1 reproduces its recorded cache on the same tiles (full mIoU, ±G0_TOL)."""
    z = np.load(Path(a.tiles).expanduser(), allow_pickle=True)
    if 'ref_conf' not in z.files:
        raise SystemExit('G0: no reference confusion in ' + a.tiles)
    bg = int(z['bg'])
    real = [i for i in range(len(z['classes'])) if i != bg]
    new, ref = miou(z['conf'].sum(0), real)[1], miou(z['ref_conf'].sum(0), real)[1]
    ok = abs(new - ref) <= G0_TOL
    print(f'G0 | k = 1 {new:.2f} vs recorded {ref:.2f} | {"ok" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make')
    m.add_argument('--img-dir', required=True)
    m.add_argument('--ann-dir', required=True)
    m.add_argument('--factor', type=int, required=True)
    m.add_argument('--thin', type=int, default=1)
    m.add_argument('--exclude-re', default=None)
    m.add_argument('--out', required=True)
    e = sub.add_parser('export')
    e.add_argument('--cache', required=True)
    e.add_argument('--tau', required=True, help="the published threshold, or 'auto' to read it from _meta.json")
    e.add_argument('--grid', type=int, default=2)
    e.add_argument('--ref-cache', default=None)
    e.add_argument('--out', required=True)
    g = sub.add_parser('check-g0')
    g.add_argument('--tiles', required=True)
    s = sub.add_parser('score')
    s.add_argument('--res', default='results/gsd')
    s.add_argument('--datasets', default='loveda,potsdam,vaihingen')
    s.add_argument('--md', default=None)
    s.add_argument('--json', default=None)
    a = ap.parse_args()
    {'make': cmd_make, 'export': cmd_export, 'score': cmd_score, 'check-g0': cmd_check_g0}[a.cmd](a)


if __name__ == '__main__':
    main()
