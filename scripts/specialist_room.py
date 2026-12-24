#!/usr/bin/env python3
"""Room for a per-class specialist (prereg/predict_specialist_room.md; direction A, step A0). CPU only.

Question: if a specialist model decided ONE class and SAM 3 kept the rest, how much land-cover mIoU could that add,
and how good must the specialist be? No specialist is run here. The specialist is simulated from the ground truth:
  quality q (its IoU for the class on our tiles): it misses a fraction a = (1 - q) / (1 + q) of the class's pixels and
  marks the same number of other pixels (uniformly at random among labelled pixels of other classes) as the class.
Composition rule (nothing fitted): where the specialist says "c" the pixel is c; elsewhere class c is removed from
SAM 3's argmax and the segmentor's rule decides among the other classes. Expected confusions are exact (no sampling).

Bases: A (published threshold) and C (the record's scale + per-class thresholds of each fair-eval draw).

  python scripts/specialist_room.py selftest
  python scripts/specialist_room.py run --dataset loveda --out ~/fable_outputs/specialist
  python scripts/specialist_room.py score --dir ~/fable_outputs/specialist --md results/specialist/SCORECARD.md \
        --json results/specialist/specialist.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from point_budget import (NB, DRAWS, DATASETS, TOL_LAND, edges_of, iou_batch, land_full,  # noqa: E402
                          scene_keys_of, boot_weights)

QGRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)     # specialist quality (IoU on our tiles)
QTAB = [0.60, 0.70, 0.80, 0.90, 1.00]
Q_PRIMARY = 0.80
GAIN_BAR = 2.0                                          # the stop bar of step A1 (docs/RESEARCH_ASSESSMENT.md)
CONCEPTS = {'building': ['building', 'buildings'], 'road': ['road'], 'water': ['water'],
            'field': ['agricultural', 'field'], 'tree': ['forest', 'tree', 'trees']}
# bars (prereg section 5)
O1_NEED = 2
O3_BAR, O3_NEED = 1.0, 4
O4_SHARE = 0.80
_G = {}


def concept_of(name):
    for k, v in CONCEPTS.items():
        if name in v:
            return k
    return None


# ============================================================================ per-tile counts
def tile_counts(flat, g0, nc, bg, w, edges):
    """flat (P, nc) scores, g0 (P,) 0-indexed labels. Returns N1, N2 (nc, nc, ncp):
    N1[g, p, d]: pixels with label g whose winning class is p and whose decision (segmentor's rule) is d;
    N2[g, p, d]: the same pixels, decision when the winner p is removed from the argmax."""
    ncp = max(nc, bg + 1)
    P = len(g0)
    ar = np.arange(P)
    sc = flat * w
    p1 = sc.argmax(1)
    sc[ar, p1] = -np.inf
    p2 = sc.argmax(1)

    def dec(pred):
        b = np.clip((flat[ar, pred] * NB).astype(np.int32), 0, NB - 1)
        return np.where((pred != bg) & (b >= edges[pred]), pred, bg)

    key = (g0.astype(np.int64) * nc + p1) * ncp
    N1 = np.bincount(key + dec(p1), minlength=nc * nc * ncp).reshape(nc, nc, ncp)
    N2 = np.bincount(key + dec(p2), minlength=nc * nc * ncp).reshape(nc, nc, ncp)
    return N1, N2


def base_and_excl(N1, N2, c):
    """(..., nc, nc, ncp) counts -> base confusion and the confusion with class c removed from the argmax."""
    Cb = N1.sum(-2)
    return Cb, Cb - N1[..., :, c, :] + N2[..., :, c, :]


def compose(Cb, Cx, c, a, p):
    """Expected confusion when a specialist of miss rate a and false-positive rate p (per other-class pixel) decides
    class c. Cb is only used for the row totals."""
    n = Cb.sum(-1)
    G = Cx * (1.0 - p)
    G[..., c, :] = Cx[..., c, :] * a
    G[..., :, c] += n * p
    G[..., c, c] = n[..., c] * (1.0 - a)
    return G


def rates(q, n, c):
    """a and p of a specialist of IoU q for class c, given the labelled pixel counts n (nc,) of the whole set."""
    a = (1.0 - q) / (1.0 + q)
    other = float(n.sum() - n[c])
    return a, (a * float(n[c]) / other if other > 0 else 0.0)


def recall_only(Cb, c):
    G = Cb.astype(np.float64).copy()
    n = G[..., c, :].sum(-1)
    G[..., c, :] = 0
    G[..., c, c] = n
    return G


def precision_only(Cb, Cx, c):
    G = Cx.astype(np.float64).copy()
    G[..., c, :] = Cb[..., c, :]
    return G


# ============================================================================ run
def _eval_tile(job):
    from fair_eval import load_tile
    s, path, k = job
    nc, bg = _G['nc'], _G['bg']
    ncp = max(nc, bg + 1)
    L, gt = load_tile(path, k)
    m = gt > 0
    out = np.zeros((2, 2, nc, nc, ncp), np.int32)
    if m.any():
        flat, g0 = L[:, m].T, gt[m].astype(np.int64) - 1
        for i, (w, e) in enumerate(_G['bases']):
            out[i, 0], out[i, 1] = tile_counts(flat, g0, nc, bg, w, e)
        n = int(m.sum())
        if not np.all(out.sum((2, 3, 4)) == n):
            raise SystemExit('⛔ G-ev: %s: a base does not count every labelled pixel' % s)
    return s, out


def run_dataset(ds, fair_dir, alt_root, out, workers, log=print):
    import multiprocessing as mp
    import prompt_ceiling as pc
    t0 = time.time()
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    meta = None
    for d in DRAWS:
        S = pc.selection(ds, fair_dir, alt_root, draw=d)                     # V0: recorded digests
        rec, nc, bg, real, s0 = S['rec'], S['nc'], S['bg'], S['real'], S['s0']
        ncp = max(nc, bg + 1)
        if meta is None:
            meta = dict(dataset=ds, nc=nc, bg=bg, real=real, classes=rec['classes'], tau=S['tau'], draws=[])
        _G.update(nc=nc, bg=bg, bases=[(np.ones(nc, np.float32), edges_of(np.full(nc, S['tau']))),
                                       (np.asarray(s0['w'], np.float32), edges_of(s0['tau_c']))])
        ev = sorted(S['ev'])
        jobs = [(s, S['files_ev'][s], S['k']) for s in ev]
        X = np.zeros((len(ev), 2, 2, nc, nc, ncp), np.int32)
        pos = {s: i for i, s in enumerate(ev)}
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                for s, x in pool.imap_unordered(_eval_tile, jobs, chunksize=4):
                    X[pos[s]] = x
        else:
            for j in jobs:
                s, x = _eval_tile(j)
                X[pos[s]] = x
        tot = X.sum(0)
        lA = float(land_full(tot[0, 0].sum(-2), real)[0])
        lC = float(land_full(tot[1, 0].sum(-2), real)[0])
        log('  draw %d gates: A %.3f vs %.3f | C %.3f vs %.3f  (%d tiles, %.0f s)'
            % (d, lA, s0['A_land'], lC, s0['C_land'], len(ev), time.time() - t0))
        if abs(lA - s0['A_land']) > TOL_LAND or abs(lC - s0['C_land']) > TOL_LAND:
            raise SystemExit('⛔ G-A/C: %s draw %d does not reproduce the recorded land-cover mIoU' % (ds, d))
        for i in range(2):
            for c in real:
                Cb, Cx = base_and_excl(tot[i, 0], tot[i, 1], c)
                if Cx[:, c].sum() != 0 or not np.array_equal(Cx.sum(-1), Cb.sum(-1)):
                    raise SystemExit('⛔ G-ex: %s draw %d class %d: the exclusion counts are inconsistent' % (ds, d, c))
        np.savez_compressed(out / ('sp_%s_d%d.npz' % (ds, d)), ev=np.array(ev), X=X)
        meta['draws'].append(dict(draw=d, n_ev=len(ev), gates=dict(A=[lA, s0['A_land']], C=[lC, s0['C_land']])))
    meta['seconds'] = time.time() - t0
    (out / ('sp_%s.json' % ds)).write_text(json.dumps(meta))
    log('RUN %s DONE (%.0f s)' % (ds, time.time() - t0))


# ============================================================================ score
def analyse(meta, draws):
    """draws: list of (draw index, tiles, X). Returns per-base, per-class results (means over draws, 95% scene
    bootstrap paired within a draw and averaged across draws)."""
    ds, nc, real = meta['dataset'], meta['nc'], meta['real']
    res = {b: {} for b in 'AC'}
    for bi, b in enumerate('AC'):
        acc = {}
        for d, ev, X in draws:
            T = X.shape[0]
            W = boot_weights(scene_keys_of(ds, list(ev)), d)
            Nb = (W @ X[:, bi].reshape(T, -1).astype(np.float64)).reshape((len(W),) + X.shape[2:])
            N1, N2 = Nb[:, 0], Nb[:, 1]
            ntot = N1[0].sum((1, 2))
            for c in real:
                Cb, Cx = base_and_excl(N1, N2, c)
                iou_b = iou_batch(Cb)
                lb = np.nanmean(iou_b[:, real], -1)
                others = [r for r in real if r != c]
                r_ = acc.setdefault(c, dict(gain=[], own=[], oth=[], rec=[], pre=[], iou=[]))
                gq, own, oth = [], [], []
                for q in QGRID:
                    a, p = rates(float(q), ntot, c)
                    v = iou_batch(compose(Cb, Cx, c, a, p))
                    gq.append(np.nanmean(v[:, real], -1) - lb)
                    own.append(v[0, c] - iou_b[0, c])
                    oth.append(float(np.nanmean(v[0, others]) - np.nanmean(iou_b[0, others])) if others else 0.0)
                r_['gain'].append(np.stack(gq))                      # (Q, B)
                r_['own'].append(own)
                r_['oth'].append(oth)
                r_['rec'].append(np.nanmean(iou_batch(recall_only(Cb, c))[:, real], -1) - lb)
                r_['pre'].append(np.nanmean(iou_batch(precision_only(Cb, Cx, c))[:, real], -1) - lb)
                r_['iou'].append(float(iou_b[0, c]))
        for c, r_ in acc.items():
            g = np.mean(r_['gain'], 0)                               # (Q, B)

            def ci(v):
                return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]
            pt = g[:, 0]
            ok2, ok0 = np.flatnonzero(pt >= GAIN_BAR), np.flatnonzero(pt >= 0)
            res[b][c] = dict(
                name=meta['classes'][c], concept=concept_of(meta['classes'][c]), iou=float(np.mean(r_['iou'])),
                gain={'%.2f' % q: ci(g[i]) for i, q in enumerate(QGRID) if float(q) in QTAB},
                own={'%.2f' % q: float(np.mean(r_['own'], 0)[i]) for i, q in enumerate(QGRID) if float(q) in QTAB},
                others={'%.2f' % q: float(np.mean(r_['oth'], 0)[i]) for i, q in enumerate(QGRID) if float(q) in QTAB},
                recall_only=ci(np.mean(r_['rec'], 0)), precision_only=ci(np.mean(r_['pre'], 0)),
                q_need=float(QGRID[ok2[0]]) if len(ok2) else None,
                q_even=float(QGRID[ok0[0]]) if len(ok0) else None)
    return res


def predictions(res):
    """res: {dataset: {'A': {c: cell}, 'C': {c: cell}}}. Returns rows (key, star, text, measured, ok)."""
    k8 = '%.2f' % Q_PRIMARY
    dss = [d for d in DATASETS if d in res]
    rows = []
    spec = {d: {c: v for c, v in res[d]['C'].items() if v['concept']} for d in dss}
    # O1
    hit, txt = 0, []
    for d in dss:
        best = max(spec[d].values(), key=lambda v: v['gain'][k8][0], default=None)
        if best is None:
            txt.append('%s: no specialist class' % d)
            continue
        g = best['gain'][k8]
        ok = g[0] >= GAIN_BAR and g[1] > 0
        hit += ok
        txt.append('%s %s %+.2f [%+.2f, %+.2f]' % (d, best['name'], *g))
    rows.append(('O1', '⭐', 'kill line: a specialist of IoU %.2f for one class adds ≥ +%.1f land-cover over the '
                 'calibrated base C, scene interval above 0, on ≥ %d of %d datasets' % (Q_PRIMARY, GAIN_BAR, O1_NEED,
                                                                                    len(dss)),
                 ', '.join(txt), hit >= O1_NEED))
    # O2
    if 'loveda' in res:
        cells = sorted(spec['loveda'].values(), key=lambda v: -v['gain'][k8][0])
        rows.append(('O2', '', 'on LoveDA the field class (`agricultural`) has the largest gain at IoU %.2f among '
                     'the specialist classes' % Q_PRIMARY,
                     ', '.join('%s %+.2f' % (v['name'], v['gain'][k8][0]) for v in cells),
                     bool(cells) and cells[0]['concept'] == 'field'))
    # O3
    oks, txt = [], []
    for con in ('building', 'road'):
        low, n = 0, 0
        for d in dss:
            for v in spec[d].values():
                if v['concept'] == con:
                    n += 1
                    low += v['gain'][k8][0] < O3_BAR
                    txt.append('%s %s %+.2f' % (d, v['name'], v['gain'][k8][0]))
        oks.append(n > 0 and low >= min(O3_NEED, n))
    rows.append(('O3', '', 'little room for building and road specialists: gain at IoU %.2f below +%.1f on ≥ %d '
                 'datasets, for each of the two' % (Q_PRIMARY, O3_BAR, O3_NEED), ', '.join(txt), all(oks)))
    # O4
    cells = [v for d in dss for v in spec[d].values()]
    pos = sum(v['others']['1.00'] >= 0 for v in cells)
    rows.append(('O4', '', 'a perfect specialist does not harm the other land-cover classes (their mean IoU change '
                 '≥ 0) in ≥ %d%% of specialist cells' % round(100 * O4_SHARE),
                 '%d of %d cells; worst %+.2f' % (pos, len(cells), min([v['others']['1.00'] for v in cells] or [0])),
                 bool(cells) and pos >= O4_SHARE * len(cells)))
    return rows


def branch(rows):
    ok = {r[0]: r[4] for r in rows}
    if ok.get('O1'):
        return ('O1 ✅: the room exists on paper. Step A1 may be pre-registered (public specialists as released, on '
                'our evaluation tiles); a specialist only matters where its measured IoU on our tiles can exceed the '
                '"IoU needed" column. This is a ceiling, not a result.')
    return 'O1 ⛔: direction A is CLOSED before any specialist is run (no A1).'


def cmd_score(a):
    d_ = Path(a.dir).expanduser()
    res, metas = {}, {}
    for ds in DATASETS:
        f = d_ / ('sp_%s.json' % ds)
        if not f.exists():
            continue
        meta = json.loads(f.read_text())
        draws = []
        for dr in meta['draws']:
            z = np.load(d_ / ('sp_%s_d%d.npz' % (ds, dr['draw'])), allow_pickle=False)
            draws.append((dr['draw'], [str(s) for s in z['ev']], z['X']))
        res[ds], metas[ds] = analyse(meta, draws), meta
    if not res:
        raise SystemExit('no results in %s' % d_)
    rows, L = render(res, metas)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(
        predictions=[dict(key=k, text=t, measured=m, ok=bool(o)) for k, _, t, m, o in rows], branch=branch(rows),
        results={ds: {b: {str(c): v for c, v in res[ds][b].items()} for b in 'AC'} for ds in res}), indent=1))
    for r in rows:
        print('| %s | %s | %s | %s |' % (r[0], r[2][:70], r[3][:160], '✅' if r[4] else '⛔'))
    print('- ' + branch(rows))


def render(res, metas):
    rows = predictions(res)
    k8 = '%.2f' % Q_PRIMARY
    L = ['# Room for a per-class specialist: scorecard (prereg/predict_specialist_room.md)', '',
         'Generated by `scripts/specialist_room.py score` from the prediction list. SegEarth-OV3, the three recorded '
         'fair-eval draws, recorded evaluation tiles. **No specialist model is run: the specialist is simulated from '
         'the ground truth** (IoU q on our tiles; missed pixels and an equal number of uniformly placed false '
         'positives). Gains are land-cover (real-class) mIoU over the named base, mean of draws, 95%% scene '
         'bootstrap. Base A: published threshold. Base C: the record\'s scale + thresholds (200 calibration tiles). '
         'Datasets present: %s.' % ', '.join(res), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    for k, star, text, meas, ok in rows:
        L.append('| %s | %s | %s | %s | %s |' % (k, star, text, meas, '✅' if ok else '⛔'))
    L += ['', '**Branch:** ' + branch(rows), '', '## Gates', '', '| dataset | draw | A ours / record | C ours / record |',
          '|---|---|---|---|']
    for ds, meta in metas.items():
        for dr in meta['draws']:
            L.append('| %s | %d | %.2f / %.2f | %.2f / %.2f |' % (ds, dr['draw'], *dr['gates']['A'], *dr['gates']['C']))
    for ds in res:
        L += ['', '## %s' % ds, '',
              'Specialist classes are marked with their concept. "IoU needed": the lowest simulated specialist IoU '
              'that adds ≥ +%.1f land-cover; "break-even": the lowest that does not lose.' % GAIN_BAR, '']
        for b in 'CA':
            L += ['Base %s:' % b, '',
                  '| class | concept | SAM 3 IoU | ' + ' | '.join('gain at %s' % ('%.2f' % q) for q in QTAB)
                  + ' | interval at %s | other classes at %s / 1.00 | recall only | precision only | IoU needed | '
                    'break-even |' % (k8, k8), '|' + '---|' * (len(QTAB) + 9)]
            for c, v in res[ds][b].items():
                L.append('| %s | %s | %.2f | %s | [%+.2f, %+.2f] | %+.2f / %+.2f | %+.2f | %+.2f | %s | %s |' % (
                    v['name'], v['concept'] or '—', v['iou'],
                    ' | '.join('%+.2f' % v['gain']['%.2f' % q][0] for q in QTAB), v['gain'][k8][1], v['gain'][k8][2],
                    v['others'][k8], v['others']['1.00'], v['recall_only'][0], v['precision_only'][0],
                    '%.2f' % v['q_need'] if v['q_need'] is not None else '> 1',
                    '%.2f' % v['q_even'] if v['q_even'] is not None else '> 1'))
            L.append('')
    return rows, L


# ============================================================================ self-test (synthetic only)
def selftest(a):
    rng = np.random.default_rng(7)
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print('  %s %s' % ('✅' if cond else '⛔', name))

    for nc, bg in ((5, 0), (4, 4)):
        ncp = max(nc, bg + 1)
        P = 20000
        g0 = rng.integers(0, nc, P)
        flat = rng.random((P, nc)).astype(np.float32) * 0.6
        flat[np.arange(P), g0] += rng.random(P).astype(np.float32) * 0.5      # the true class tends to win
        flat = np.clip(flat, 0, 0.999)
        w = np.exp(rng.normal(0, 0.3, nc)).astype(np.float32)
        e = edges_of(rng.uniform(0.2, 0.6, nc))
        N1, N2 = tile_counts(flat, g0, nc, bg, w, e)

        def brute(excl=None):                                                # an independent path
            sc = flat * w
            if excl is not None:
                sc[:, excl] = -np.inf
            pr = sc.argmax(1)
            b = np.clip((flat[np.arange(P), pr] * NB).astype(np.int32), 0, NB - 1)
            return np.where((pr != bg) & (b >= e[pr]), pr, bg)

        def conf(dec):
            return np.bincount(g0 * ncp + dec, minlength=nc * ncp).reshape(nc, ncp)

        real = [c for c in range(nc) if c != bg]
        c = real[1]
        Cb, Cx = base_and_excl(N1, N2, c)
        chk('nc %d bg %d: base confusion equals the direct rule' % (nc, bg), np.array_equal(Cb, conf(brute())))
        chk('nc %d bg %d: exclusion confusion equals the direct rule without class c' % (nc, bg),
            np.array_equal(Cx, conf(brute(c))))
        n = Cb.sum(-1)
        dx = brute(c)
        Gp = compose(Cb.astype(np.float64), Cx.astype(np.float64), c, 0.0, 0.0)
        chk('perfect specialist equals the explicit composition', np.allclose(Gp, conf(np.where(g0 == c, c, dx))))
        chk('perfect specialist has IoU 100 for its class', abs(iou_batch(Gp)[c] - 100) < 1e-9)
        q = 0.7
        a_, p_ = rates(q, n, c)
        G = compose(Cb.astype(np.float64), Cx.astype(np.float64), c, a_, p_)
        chk('simulated specialist has IoU q for its class (%.4f)' % (iou_batch(G)[c] / 100),
            abs(iou_batch(G)[c] / 100 - q) < 1e-9)
        chk('every labelled pixel is counted', np.allclose(G.sum(), P) and np.allclose(G.sum(-1), n))
        mc = np.zeros((nc, ncp))
        R = 300
        for _ in range(R):
            says = np.where(g0 == c, rng.random(P) >= a_, rng.random(P) < p_)
            mc += conf(np.where(says, c, dx))
        mc /= R
        chk('expected confusion matches %d sampled specialists (max dev %.2f px)' % (R, np.abs(mc - G).max()),
            np.abs(mc - G).max() < 6 * np.sqrt(P * 0.25 / R) / 10 + 3)
        chk('recall-only fixes only the row of c',
            np.array_equal(recall_only(Cb, c), conf(np.where(g0 == c, c, brute()))))
        chk('precision-only removes c from other rows only',
            np.array_equal(precision_only(Cb, Cx, c), conf(np.where(g0 == c, brute(), dx))))
    # the prediction evaluator on fabricated cells
    def cell(name, g8, oth=0.1):
        return dict(name=name, concept=concept_of(name), iou=50.0, gain={'%.2f' % q: [g8, g8 - 0.5, g8 + 0.5]
                    for q in QTAB}, own={}, others={'%.2f' % q: oth for q in QTAB}, recall_only=[0, 0, 0],
                    precision_only=[0, 0, 0], q_need=0.8, q_even=0.5)
    fab = {d: {'A': {}, 'C': {1: cell('building', 0.2), 2: cell('road', 0.3), 3: cell('agricultural', 3.0)}}
           for d in DATASETS}
    r = {x[0]: x[4] for x in predictions(fab)}
    chk('evaluator: planted pass (O1, O2, O3, O4)', r == dict(O1=True, O2=True, O3=True, O4=True))
    fab2 = {d: {'A': {}, 'C': {1: cell('building', 1.5, -0.2), 2: cell('road', 0.3, -0.2),
                               3: cell('agricultural', 0.4 if d != 'loveda' else 1.0, -0.2)}} for d in DATASETS}
    r = {x[0]: x[4] for x in predictions(fab2)}
    chk('evaluator: planted fail (O1, O2, O3, O4)', r == dict(O1=False, O2=False, O3=False, O4=False))
    # the scoring path end to end on synthetic tiles
    nc, bg, T = 5, 0, 12
    X = np.zeros((T, 2, 2, nc, nc, max(nc, bg + 1)), np.int32)
    for t in range(T):
        g0 = rng.integers(0, nc, 3000)
        fl = rng.random((3000, nc)).astype(np.float32) * 0.6
        fl[np.arange(3000), g0] += rng.random(3000).astype(np.float32) * 0.4
        fl = np.clip(fl, 0, 0.999)
        for i in range(2):
            X[t, i, 0], X[t, i, 1] = tile_counts(fl, g0, nc, bg, np.ones(nc, np.float32), edges_of(np.full(nc, 0.3 + 0.1 * i)))
    meta = dict(dataset='synthetic', nc=nc, bg=bg, real=[1, 2, 3, 4], classes=['background', 'building', 'road', 'water', 'forest'],
                draws=[dict(draw=0, gates=dict(A=[1.0, 1.0], C=[1.0, 1.0]))])
    an = analyse(meta, [(0, ['t%d' % t for t in range(T)], X)])
    tot = X.sum(0)
    Cb, Cx = base_and_excl(tot[1, 0], tot[1, 1], 3)
    direct = (np.nanmean(iou_batch(compose(Cb.astype(float), Cx.astype(float), 3, 0, 0))[[1, 2, 3, 4]])
              - np.nanmean(iou_batch(Cb)[[1, 2, 3, 4]]))
    chk('analyse: perfect-specialist gain equals the direct computation', abs(an['C'][3]['gain']['1.00'][0] - direct) < 1e-9)
    g = [an['C'][3]['gain']['%.2f' % q][0] for q in QTAB]
    chk('analyse: gain rises with specialist quality', all(x < y for x, y in zip(g, g[1:])))
    chk('analyse: interval contains the point', an['C'][3]['gain']['0.80'][1] <= g[2] <= an['C'][3]['gain']['0.80'][2])
    _, lines = render({'loveda': an}, {'loveda': meta})
    chk('render: one row per real class and base, no missing fields',
        sum(l.startswith('| water |') for l in lines) == 2 and not any('%' in l and 'd%%' in l for l in lines))
    chk('branch sentences differ', branch(predictions(fab)) != branch(predictions(fab2)))
    print('SPECIALIST-ROOM-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    r = sub.add_parser('run')
    r.add_argument('--dataset', required=True, choices=DATASETS)
    r.add_argument('--out', required=True)
    r.add_argument('--fair-dir', default=str(Path(__file__).resolve().parent.parent / 'results' / 'fair'))
    r.add_argument('--alt-root', default='~/outputs/resolve_hist')
    r.add_argument('--workers', type=int, default=8)
    s = sub.add_parser('score')
    s.add_argument('--dir', required=True)
    s.add_argument('--md', required=True)
    s.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        selftest(a)
    elif a.cmd == 'run':
        run_dataset(a.dataset, a.fair_dir, a.alt_root, a.out, a.workers)
    else:
        cmd_score(a)


if __name__ == '__main__':
    main()
