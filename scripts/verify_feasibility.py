"""Feasibility of adapting SAM 3 from yes/no answers about its own masks (proposal, docs/NOVELTY_ROUND2.md).

Descriptive, CPU, recorded caches only. Nothing is trained and no prediction is tested: this measures what a
verification protocol would ask and what it would label on the 200 calibration tiles of each dataset (draw 0), the
tiles fine-tuning used at n = 200 (P3/P5 records).

Per tile, on the cache grid:
  DEC   regions = connected components (8-neighbour) of the published decision map (argmax, published tau), one
        class each. One question per region: "is this region <class>?". Oracle answer: yes if at least PUR of its
        labelled pixels carry that class in the ground truth. Regions of an unscored sink class (DLRSD) are not asked.
  ARG   the same on the argmax map without the threshold: every pixel is in some region, so gaps are asked too.
  ARG2  ARG, and every region answered "no" is asked once more with its second-best class (mean score over the
        region), as Benenson and Ferrari re-ask the next class (arXiv 2210.14142, sec. 5).
  POLY  connected components of each ground-truth class: one polygon each, the unit of dense annotation effort.
Regions and polygons smaller than MIN_FRAC of the tile are not counted (too small to show or draw); their pixels are
reported as "small".

Pixel shares are over labelled pixels (gt > 0): yes-region pixels give a positive for one class and a negative for
every other class; no-region pixels give a negative for the asked class only; noise = yes-region pixels whose ground
truth is another class.

  python scripts/verify_feasibility.py selftest
  python scripts/verify_feasibility.py run --out results/verify/feasibility.json      # segov3 env, ~minutes
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
MIN_FRAC = 0.001
PURS = (0.8, 0.9)
NB = 200
# effort constants (sources in docs/NOVELTY_ROUND2.md, read 25 Nov 2026): seconds per yes/no answer, robust mean,
# Benenson & Ferrari 2022 sec. 5 (PASCAL 0.8) and sec. 6.3 (Open Images 1.1); seconds per polygon, the COCO figure
# as quoted by Benenson & Ferrari sec. 5 (80 s).
T_ANSWER = (0.8, 1.1)
T_POLYGON = 80.0


# ============================================================================ pure pieces
def decide(L, tau, bg, nb=NB):
    """The segmentor's rule (float16 scores, binned confidence; sam3ft_scope.decide_rows), on a (nc, h, w) map."""
    nc, h, w = L.shape
    S = np.asarray(L).astype(np.float16).astype(np.float32).reshape(nc, -1).T
    pred = np.argmax(S, axis=1)
    conf = S[np.arange(len(pred)), pred]
    b = np.clip((conf * nb).astype(np.int32), 0, nb - 1)
    edges = np.clip(np.rint(np.full(nc, float(tau)) * nb).astype(int), 0, nb)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, nc - 1)])
    return np.where(keep, pred, bg).reshape(h, w).astype(np.int64)


def components(mask, min_px):
    """8-neighbour components of a boolean map: (list of flat index arrays >= min_px, pixels in smaller ones)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return [], 0
    flat = lab.ravel()
    order = np.argsort(flat, kind='stable')
    cuts = np.searchsorted(flat[order], np.arange(1, n + 2))
    big, small = [], 0
    for k in range(n):
        idx = order[cuts[k]:cuts[k + 1]]
        if len(idx) >= min_px:
            big.append(idx)
        else:
            small += len(idx)
    return big, small


def ask(regions, gt, pur):
    """regions: list of (class, flat idx). Returns per-region (labelled count, right count, yes) and pixel tallies."""
    g = gt.ravel()
    out = []
    for c, idx in regions:
        gl = g[idx]
        nl = int((gl > 0).sum())
        nr = int((gl == c + 1).sum())
        out.append((nl, nr, nl > 0 and nr >= pur * nl))
    return out


def tile_stats(L, gt, tau, bg, real, min_frac=MIN_FRAC, purs=PURS):
    nc = L.shape[0]
    h, w = gt.shape
    min_px = max(1, int(round(min_frac * h * w)))
    lab = int((gt > 0).sum())
    res = dict(labelled=lab)
    scored = list(range(nc))
    maps = dict(DEC=decide(L, tau, bg), ARG=decide(L, 0.0, bg))
    means = None
    for name, D in maps.items():
        regions = []
        for c in scored:
            comps, _ = components(D == c, min_px)
            regions += [(c, idx) for idx in comps]
        # pixels decided as an unscored sink (bg >= nc) are not asked; labelled pixels in no asked region and not in
        # the sink lie in regions below the size filter ("small")
        sink = int(((D >= nc) & (gt > 0)).sum())
        g = gt.ravel()
        for pur in purs:
            ans = ask(regions, gt, pur)
            yes_px = sum(nl for (nl, nr, y) in ans if y)
            yes_ok = sum(nr for (nl, nr, y) in ans if y)
            no_px = sum(nl for (nl, nr, y) in ans if not y)
            asked_px = yes_px + no_px
            r = dict(q=len(regions), yes=int(sum(1 for a in ans if a[2])), pos=yes_px, noise=yes_px - yes_ok,
                     neg=no_px, small=lab - asked_px - sink, sink=sink)
            if name == 'ARG':
                # ARG2: re-ask each "no" region with its second-best class by mean score over the region
                if means is None:
                    means = L.reshape(nc, -1)
                q2, pos2, ok2 = 0, 0, 0
                for (c, idx), (nl, nr, y) in zip(regions, ans):
                    if y or nl == 0:
                        continue
                    m = means[:, idx].mean(axis=1)
                    m[c] = -np.inf
                    c2 = int(np.argmax(m))
                    gl = g[idx]
                    n2 = int((gl == c2 + 1).sum())
                    q2 += 1
                    if n2 >= pur * nl:
                        pos2 += nl
                        ok2 += n2
                res['ARG2_%g' % pur] = dict(q=len(regions) + q2, pos=yes_px + pos2, noise=(yes_px - yes_ok) + (pos2 - ok2),
                                           neg=no_px - pos2, small=r['small'], sink=sink)
            res['%s_%g' % (name, pur)] = r
    polys = 0
    for c in np.unique(gt[gt > 0]):
        comps, _ = components(gt == c, min_px)
        polys += len(comps)
    res['poly'] = polys
    res['classes_present'] = int(len(np.unique(gt[gt > 0])))
    return res


def summarise(rows, purs=PURS):
    """Per-dataset summary from per-tile rows."""
    out = dict(tiles=len(rows))
    lab = sum(r['labelled'] for r in rows)
    out['poly_per_tile'] = dict(median=float(np.median([r['poly'] for r in rows])), mean=float(np.mean([r['poly'] for r in rows])))
    out['classes_per_tile'] = float(np.mean([r['classes_present'] for r in rows]))
    for key in ['DEC', 'ARG', 'ARG2']:
        for pur in purs:
            k = '%s_%g' % (key, pur)
            qs = [r[k]['q'] for r in rows]
            pos = sum(r[k]['pos'] for r in rows)
            out[k] = dict(q_median=float(np.median(qs)), q_mean=float(np.mean(qs)),
                          pos_share=pos / lab if lab else 0.0,
                          noise_in_pos=(sum(r[k]['noise'] for r in rows) / pos) if pos else 0.0,
                          neg_share=sum(r[k]['neg'] for r in rows) / lab if lab else 0.0,
                          small_share=sum(r[k]['small'] for r in rows) / lab if lab else 0.0,
                          sink_share=sum(r[k]['sink'] for r in rows) / lab if lab else 0.0)
            sec_v = [float(np.mean(qs)) * t for t in T_ANSWER]
            sec_d = out['poly_per_tile']['mean'] * T_POLYGON
            out[k]['seconds_per_tile_verify'] = sec_v
            out[k]['seconds_per_tile_dense'] = sec_d
            out[k]['dense_over_verify'] = [sec_d / s if s else None for s in sec_v]
    return out


# ============================================================================ run
def cmd_run(a):
    import prompt_ceiling as pc
    from fair_eval import load_tile, cache_stride
    res = dict(meta=dict(min_frac=MIN_FRAC, purities=list(PURS), t_answer=list(T_ANSWER), t_polygon=T_POLYGON,
                         draw=0, tiles='the 200 calibration tiles of draw 0 (fine-tuning n = 200)',
                         note='descriptive feasibility; oracle answers from the ground truth; nothing trained'))
    for ds in a.datasets.split(','):
        t0 = time.time()
        S = pc.selection(ds, draw=0)
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        tiles = sorted(S['cal'])[:a.limit] if a.limit else sorted(S['cal'])
        rows = []
        for s in tiles:
            L, gt = load_tile(S['files_cal'][s], kc)
            rows.append(tile_stats(L, gt, S['tau'], S['bg'], S['real']))
        sm = summarise(rows)
        sm.update(tau=S['tau'], bg=S['bg'], nc=S['nc'], grid=list(gt.shape), seconds=round(time.time() - t0, 1))
        res[ds] = sm
        k9 = sm['ARG2_0.9']
        print('%-10s %3d tiles  grid %s  polygons/tile %.1f  | DEC q %.1f pos %.3f  | ARG2(0.9) q %.1f pos %.3f '
              'noise %.3f neg %.3f small %.3f  | dense/verify %.1f-%.1f  (%.0f s)'
              % (ds, sm['tiles'], gt.shape, sm['poly_per_tile']['mean'], sm['DEC_0.9']['q_mean'], sm['DEC_0.9']['pos_share'],
                 k9['q_mean'], k9['pos_share'], k9['noise_in_pos'], k9['neg_share'], k9['small_share'],
                 min(k9['dense_over_verify']), max(k9['dense_over_verify']), sm['seconds']), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print('wrote', a.out)


# ============================================================================ self-test
def selftest(_a):
    ok = True

    def chk(name, cond):
        nonlocal ok
        print(('  ok   ' if cond else '  FAIL ') + name)
        ok = ok and bool(cond)
    # 1. decide: tau 0 keeps every non-bg argmax; tau 1 sends everything to bg
    rng = np.random.default_rng(0)
    L = rng.uniform(0.0, 0.9, size=(3, 8, 8)).astype(np.float32)
    chk('decide tau 0 = argmax', np.array_equal(decide(L, 0.0, 3), np.argmax(L.astype(np.float16).astype(np.float32), axis=0)))
    chk('decide tau 1 = all bg', np.all(decide(L, 1.0, 3) == 3))
    # 2. components and the size filter
    m = np.zeros((10, 10), bool)
    m[0:3, 0:3] = True          # 9 px
    m[7:9, 7:9] = True          # 4 px
    m[5, 0] = True              # 1 px
    big, small = components(m, 4)
    chk('components: two kept, one small', len(big) == 2 and small == 1)
    chk('components: 8-neighbour joins a diagonal', len(components(np.eye(4, dtype=bool), 1)[0]) == 1)
    # 3. a hand tile: class 0 left half, class 1 right half in the model; GT has a wrong strip
    L = np.zeros((2, 10, 10), np.float32)
    L[0, :, :5] = 0.9
    L[1, :, 5:] = 0.9
    gt = np.zeros((10, 10), np.int32)
    gt[:, :5] = 1
    gt[:, 5:] = 2
    gt[:, 5] = 1                # one column of class 0 inside the model's class-1 region (10 of 50 px)
    gt[0, 0] = 0                # one unlabelled pixel
    st = tile_stats(L, gt, 0.5, 2, [0, 1], min_frac=0.01, purs=(0.8, 0.9))
    d8, d9 = st['DEC_0.8'], st['DEC_0.9']
    chk('hand tile: two questions', d8['q'] == 2)
    chk('hand tile: purity 0.8 says yes to both', d8['yes'] == 2 and d8['pos'] == 99 and d8['noise'] == 10)
    chk('hand tile: purity 0.9 says no to the impure region', d9['yes'] == 1 and d9['pos'] == 49 and d9['neg'] == 50)
    chk('hand tile: shares add up', d9['pos'] + d9['neg'] + d9['small'] + d9['sink'] == st['labelled'] == 99)
    chk('hand tile: polygons = 2 (the strip joins class 0)', st['poly'] == 2)
    a2 = st['ARG2_0.9']
    chk('ARG2 re-asks the no region once (second class 0 is wrong on 40 of 50)', a2['q'] == 3 and a2['pos'] == 49)
    # 4. a sink class (bg >= nc) is not asked
    L = np.zeros((2, 6, 6), np.float32)
    L[0, :, :3] = 0.9
    L[1, :, 3:] = 0.1           # below tau 0.5 -> sink 2
    gt = np.ones((6, 6), np.int32)
    st = tile_stats(L, gt, 0.5, 2, [0, 1], min_frac=0.01)
    chk('sink pixels are counted as not asked', st['DEC_0.9']['sink'] == 18 and st['DEC_0.9']['q'] == 1)
    chk('ARG asks the sink area too', st['ARG_0.9']['sink'] == 0 and st['ARG_0.9']['q'] == 2)
    # 5. summary arithmetic
    sm = summarise([st, st])
    chk('summary: per-tile mean questions', sm['DEC_0.9']['q_mean'] == 1.0 and sm['tiles'] == 2)
    chk('summary: dense/verify ratio from the constants',
        abs(sm['DEC_0.9']['dense_over_verify'][0] - sm['poly_per_tile']['mean'] * T_POLYGON / (1.0 * T_ANSWER[0])) < 1e-9)
    print('VERIFY-FEASIBILITY-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('selftest')
    s.set_defaults(f=selftest)
    r = sp.add_parser('run')
    r.add_argument('--datasets', default=','.join(DATASETS))
    r.add_argument('--limit', type=int, default=0, help='first N calibration tiles only (smoke)')
    r.add_argument('--out', default='')
    r.set_defaults(f=cmd_run)
    a = ap.parse_args()
    res = a.f(a)
    if a.cmd == 'selftest' and not res:
        sys.exit(1)


if __name__ == '__main__':
    main()
