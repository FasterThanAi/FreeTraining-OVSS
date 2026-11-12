#!/usr/bin/env python3
"""Which tiles to label: the ceiling for choosing 25 calibration tiles, and three label-free selectors.

Pre-registration: prereg/predict_tile_select.md. CPU only, on the recorded SegEarth-OV3 caches, three fair-eval draws.
From each draw's calibration tiles we take 25-tile subsets, fit the per-class scale and thresholds on each (the dense
rule of fair_eval.py, through point_budget.py's functions) and score every fit exactly on the recorded evaluation
tiles.

  arms   D<all>  the record's calibration set (gate)        D25  Stage B's nested 25 tiles (gate vs point budget)
         R000..  random 25-tile subsets                      SC_r*  scene spread (round robin over scenes)
         PB      predicted-class balance (greedy)            PR     representative of the pool (greedy)

  python scripts/tile_select.py selftest
  python scripts/tile_select.py run --dataset potsdam --out ~/fable_outputs/tile_select --workers 16
  python scripts/tile_select.py score --dir ~/fable_outputs/tile_select --md results/tile_select/SCORECARD.md \
      --json results/tile_select/tile_select.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
import point_budget as pb                                              # noqa: E402

SEED = 2026
DRAWS = [0, 1, 2]
DATASETS = pb.DATASETS
N_SEL = 25
N_RANDOM = 200
SC_REPS = 10
N_SPLITS = 20
B_BOOT = 1000
TOL_LAND = 0.005
# bars (prereg section 5)
S1_GAIN, S2_SD, S3_RHO, S5_SHARE, S6_RHO = 1.0, 1.0, 0.5, 0.5, -0.3
NEED = 3
_F = {}


# ============================================================================ label-free selectors
def pred_hist(L, tau, bg, ncp):
    """Predicted-class pixel counts of one tile under the published rule. Uses no label."""
    p = L.argmax(0)
    c = L.max(0)
    dec = np.where((p != bg) & (c >= tau), p, bg)
    return np.bincount(dec.ravel(), minlength=ncp).astype(np.float64)


def sel_random(tiles, n, rng):
    return sorted(str(x) for x in rng.permutation(sorted(tiles))[:n])


def sel_scene(tiles, scenes, n, rng):
    """Round robin over scenes in a random order, a random unused tile from each."""
    by = {}
    for t, s in zip(tiles, scenes):
        by.setdefault(s, []).append(t)
    order = [str(x) for x in rng.permutation(sorted(by))]
    pools = {s: [str(x) for x in rng.permutation(sorted(by[s]))] for s in order}
    out = []
    while len(out) < n:
        took = False
        for s in order:
            if pools[s] and len(out) < n:
                out.append(pools[s].pop())
                took = True
        if not took:
            break
    return sorted(out)


def entropy(p):
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def sel_balance(tiles, PH, real, n):
    """Greedy: add the tile that makes the pooled predicted distribution over the real classes most even."""
    tiles = sorted(tiles)
    acc, out, left = np.zeros(len(real)), [], list(tiles)
    for _ in range(n):
        best = max(left, key=lambda t: (entropy(acc + PH[t][real]) if (acc + PH[t][real]).sum() > 0 else -1.0))
        out.append(best)
        acc = acc + PH[best][real]
        left.remove(best)
    return sorted(out)


def l1_to_pool(sel, PH, pool):
    q = sum(PH[t] for t in sel)
    return float(np.abs(q / max(q.sum(), 1.0) - pool).sum())


def sel_repr(tiles, PH, n):
    """Greedy: add the tile that brings the pooled predicted distribution closest (L1) to that of all tiles."""
    tiles = sorted(tiles)
    pool = sum(PH[t] for t in tiles)
    pool = pool / pool.sum()
    acc, out, left = np.zeros_like(pool), [], list(tiles)
    for _ in range(n):
        def dist(t):
            q = acc + PH[t]
            return float(np.abs(q / max(q.sum(), 1.0) - pool).sum())
        best = min(left, key=dist)
        out.append(best)
        acc = acc + PH[best]
        left.remove(best)
    return sorted(out)


def cal_scene_keys(ds, tiles):
    """Scene of each calibration tile. UAVid's calibration tiles come from the train cache, whose names
    (seq1_file12-7, seq1_000300) do not carry the evaluation naming; there the scene is the name without its
    trailing frame index (prereg amendment A1)."""
    import re
    if ds == 'uavid':
        return [re.sub(r'[-_]?[0-9]+$', '', t) for t in tiles]
    return pb.scene_keys_of(ds, tiles)


# ============================================================================ the dense fit on a subset
def _fit(job):
    name, tiles = job
    hist, sub, bg, nc = _F['hist'], _F['sub'], _F['bg'], _F['nc']
    tb, _ = pb.fit_tau_fast(sum(hist[s] for s in tiles), bg)
    Sx = np.concatenate([sub[s][0] for s in tiles if s in sub])
    Gx = np.concatenate([sub[s][1] for s in tiles if s in sub]).astype(np.int64) - 1
    w, _ = pb.fit_scale_w(Sx, Gx, bg, nc)
    tc, _ = pb.fit_tau_fast(pb.whist(Sx, Gx, w, nc), bg)
    return name, tb, w, tc


def run_dataset(ds, fair_dir, alt_root, pb_dir, out, workers, log=print):
    import multiprocessing as mp
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile, cache_stride
    t0 = time.time()
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    Ss = [pc.selection(ds, fair_dir, alt_root, draw=d) for d in DRAWS]
    S0 = Ss[0]
    rec, nc, bg, real = S0['rec'], S0['nc'], S0['bg'], S0['real']
    ncp = max(nc, bg + 1)
    kc = S0['k'] if not S0['sep'] else int(rec['grid_stride']) // cache_stride(S0['cal_cache'])
    sub = sb.subsamples(S0, rec)
    need = sorted(set().union(*[set(S['cal']) for S in Ss]))
    hist, PH = {}, {}
    for s in need:
        L, gt = load_tile(S0['files_cal'][s], kc)
        hist[s] = pc.hist_of(L, gt).astype(np.int64)
        PH[s] = pred_hist(L, S0['tau'], bg, ncp)
    log('%s: %d calibration tiles loaded (%.0f s)' % (ds, len(need), time.time() - t0))
    pbm = json.loads((Path(pb_dir) / ('pb_%s.json' % ds)).read_text())
    _F.update(hist=hist, sub=sub, bg=bg, nc=nc)
    meta = dict(dataset=ds, nc=nc, bg=bg, real=real, classes=rec['classes'], tau=S0['tau'], n_sel=N_SEL, draws=[])
    for S in Ss:
        d, s0 = S['draw'], S['s0']
        td = time.time()
        cals = sorted(S['cal'])
        ncal = len(cals)
        scenes = cal_scene_keys(ds, cals)
        has_scenes = len(set(scenes)) < len(cals)
        full = 'D%d' % ncal
        sets = {full: cals, 'D%d' % N_SEL: sb.cal_subset(S, N_SEL)}
        for r in range(N_RANDOM):
            sets['R%03d' % r] = sel_random(cals, N_SEL, np.random.default_rng([SEED, d, 11, r]))
        if has_scenes:
            for r in range(SC_REPS):
                sets['SC_r%d' % r] = sel_scene(cals, scenes, N_SEL, np.random.default_rng([SEED, d, 12, r]))
        sets['PB'] = sel_balance(cals, PH, real, N_SEL)
        sets['PR'] = sel_repr(cals, PH, N_SEL)
        for a, t in sets.items():
            if a != full and (len(t) != N_SEL or len(set(t)) != N_SEL or not set(t) <= set(cals)):
                raise SystemExit('⛔ G-sel: %s draw %d arm %s is not %d distinct calibration tiles' % (ds, d, a, N_SEL))
        P = {}
        jobs = list(sets.items())
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                for name, tb, w, tc in pool.imap_unordered(_fit, jobs, chunksize=2):
                    P[name] = (tb, w, tc)
        else:
            for j in jobs:
                name, tb, w, tc = _fit(j)
                P[name] = (tb, w, tc)
        log('  draw %d: %d fits (%.0f s)' % (d, len(P), time.time() - td))
        gD = bool(np.allclose(P[full][0], s0['tau_b']) and np.allclose(P[full][1], s0['w'])
                  and np.allclose(P[full][2], s0['tau_c']))
        ref = [x for x in pbm['draws'] if x['draw'] == d][0]['params']['D%d' % N_SEL]
        g25 = bool(np.allclose(P['D%d' % N_SEL][1], ref['w']) and np.allclose(P['D%d' % N_SEL][2], ref['tau_c']))
        if not (gD and g25):
            raise SystemExit('⛔ G-fit: %s draw %d: full set reproduces the record %s; nested 25 tiles reproduce the '
                             'point-budget fit %s' % (ds, d, gD, g25))
        arms = sorted(P)
        EB = np.stack([pb.edges_of(np.full(nc, S['tau'])), pb.edges_of(P[full][0])])
        W = np.stack([P[a][1] for a in arms])
        EC = np.stack([pb.edges_of(P[a][2]) for a in arms])
        pb._G.update(nc=nc, bg=bg, EB=EB, W=W, EC=EC)
        ev = sorted(S['ev'])
        jobs = [(s, S['files_ev'][s], S['k']) for s in ev]
        CB = np.zeros((len(ev), 2, nc, ncp), np.int32)
        CC = np.zeros((len(ev), len(arms), nc, ncp), np.int32)
        pos = {s: i for i, s in enumerate(ev)}
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                for s, cb, cc in pool.imap_unordered(pb._eval_tile, jobs, chunksize=4):
                    CB[pos[s]], CC[pos[s]] = cb, cc
        else:
            for j in jobs:
                s, cb, cc = pb._eval_tile(j)
                CB[pos[s]], CC[pos[s]] = cb, cc
        lA = float(pb.land_full(CB[:, 0].sum(0), real)[0])
        lB = float(pb.land_full(CB[:, 1].sum(0), real)[0])
        lC = float(pb.land_full(CC[:, arms.index(full)].sum(0), real)[0])
        gates = dict(A=[lA, s0['A_land']], B=[lB, s0['B_land']], C=[lC, s0['C_land']])
        log('  draw %d gates: A %.3f vs %.3f | B %.3f vs %.3f | C %.3f vs %.3f' % (d, lA, s0['A_land'], lB, s0['B_land'],
                                                                                  lC, s0['C_land']))
        for k_ in 'ABC':
            if abs(gates[k_][0] - gates[k_][1]) > TOL_LAND:
                raise SystemExit('⛔ G-%s: %s draw %d: %.3f, the record says %.3f' % (k_, ds, d, *gates[k_]))
        pool_d = sum(PH[t] for t in cals)
        pool_d = pool_d / pool_d.sum()
        stats = {a: dict(n_scenes=len({scenes[cals.index(t)] for t in sets[a]}),
                         entropy=entropy(sum(PH[t] for t in sets[a])[real]),
                         l1=l1_to_pool(sets[a], PH, pool_d)) for a in arms}
        np.savez_compressed(out / ('ts_%s_d%d.npz' % (ds, d)), ev=np.array(ev), arms=np.array(arms), CC=CC,
                            CA=CB[:, 0])
        meta['draws'].append(dict(draw=d, n_cal=ncal, n_ev=len(ev), full=full, has_scenes=has_scenes,
                                  n_cal_scenes=len(set(scenes)), gates=gates, stats=stats,
                                  sets={a: sets[a] for a in arms if a != full}, seconds=time.time() - td))
        log('  draw %d done (%.0f s)' % (d, time.time() - td))
    meta['seconds'] = time.time() - t0
    (out / ('ts_%s.json' % ds)).write_text(json.dumps(meta))
    log('RUN %s DONE (%.0f s)' % (ds, time.time() - t0))


# ============================================================================ scoring
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float('nan')
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    if ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def by_scene(C, keys):
    uniq = sorted(set(keys))
    g = np.array([uniq.index(k) for k in keys])
    out = np.zeros((len(uniq),) + C.shape[1:], np.float64)
    np.add.at(out, g, C)
    return out


def cv_oracle(Cs, real, rng, splits=N_SPLITS):
    """Cs (scenes, arms, nc, ncp). Choose the best arm on one half of the scenes, score it on the other half, minus
    the mean arm there. Returns (gain, split-half Spearman), means over splits and both directions."""
    n = Cs.shape[0]
    gains, rhos = [], []
    for _ in range(splits):
        perm = rng.permutation(n)
        h = [perm[:n // 2], perm[n // 2:]]
        L = [pb.land_full(Cs[i].sum(0), real)[0] for i in h]
        rhos.append(spearman(L[0], L[1]))
        for a, b in ((0, 1), (1, 0)):
            if np.all(np.isnan(L[a])):
                continue
            gains.append(L[b][int(np.nanargmax(L[a]))] - np.nanmean(L[b]))
    return float(np.nanmean(gains)), float(np.nanmean(rhos))


def boot_land(Cs, real, Wb):
    """Cs (scenes, nc, ncp) -> land-cover mIoU under every bootstrap row of Wb (B, scenes)."""
    S = Cs.shape[0]
    return pb.land_full((Wb @ Cs.reshape(S, -1)).reshape((len(Wb),) + Cs.shape[1:]), real)[0]


def group_of(arm):
    return 'R' if arm.startswith('R') else 'SC' if arm.startswith('SC') else arm


def score_dataset(d, ds):
    meta = json.loads((d / ('ts_%s.json' % ds)).read_text())
    real = meta['real']
    per = []
    for dr in meta['draws']:
        z = np.load(d / ('ts_%s_d%d.npz' % (ds, dr['draw'])))
        arms, ev = [str(a) for a in z['arms']], [str(s) for s in z['ev']]
        keys = pb.scene_keys_of(ds, ev)
        Cs = by_scene(z['CC'], keys)                                    # (scenes, arms, nc, ncp)
        CAs = by_scene(z['CA'], keys)
        land, fullm = pb.land_full(Cs.sum(0), real)
        A = float(pb.land_full(CAs.sum(0), real)[0])
        ix = {g: [i for i, a in enumerate(arms) if group_of(a) == g] for g in ('R', 'SC', 'PB', 'PR')}
        iD, i25 = arms.index(dr['full']), arms.index('D%d' % N_SEL)
        R = land[ix['R']]
        rs = np.random.default_rng([SEED, dr['draw'], 31])
        gain, rho = cv_oracle(Cs[:, ix['R']], real, rs)
        n = Cs.shape[0]
        rb = np.random.default_rng([SEED, dr['draw'], 32])
        Wb = np.ones((B_BOOT, n))
        for b in range(1, B_BOOT):
            Wb[b] = np.bincount(rb.integers(0, n, n), minlength=n)
        bR = np.mean([boot_land(Cs[:, i], real, Wb) for i in ix['R']], 0)
        bD = boot_land(Cs[:, iD], real, Wb)
        sel = {}
        for g in ('SC', 'PB', 'PR'):
            if ix[g]:
                sel[g] = np.mean([boot_land(Cs[:, i], real, Wb) for i in ix[g]], 0) - bR
        st = dr['stats']
        rho_stat = {k: spearman([st[arms[i]][k] for i in ix['R']], R) for k in ('n_scenes', 'entropy', 'l1')}
        per.append(dict(draw=dr['draw'], A=A, D=float(land[iD]), D25=float(land[i25]), R_mean=float(R.mean()),
                        R_sd=float(R.std(ddof=1)), R_min=float(R.min()), R_p10=float(np.percentile(R, 10)),
                        R_p50=float(np.percentile(R, 50)), R_p90=float(np.percentile(R, 90)), R_max=float(R.max()),
                        R_full_mean=float(fullm[ix['R']].mean()), D_full=float(fullm[iD]),
                        R_below_A=float((R < A).mean()), cv_gain=gain, cv_rho=rho, n_scenes=n,
                        has_scenes=dr['has_scenes'], n_cal_scenes=dr['n_cal_scenes'], rho_stat=rho_stat,
                        sel=sel, gap=bD - bR,
                        sel_full={g: float(fullm[ix[g]].mean() - fullm[ix['R']].mean()) for g in sel},
                        gates=dr['gates']))
    out = dict(dataset=ds, per=per)
    for k in ('A', 'D', 'D25', 'R_mean', 'R_sd', 'R_min', 'R_p10', 'R_p50', 'R_p90', 'R_max', 'R_full_mean', 'D_full',
              'R_below_A', 'cv_gain', 'cv_rho'):
        out[k] = float(np.nanmean([p[k] for p in per]))
    out['rho_stat'] = {k: float(np.nanmean([p['rho_stat'][k] for p in per])) for k in ('n_scenes', 'entropy', 'l1')}
    out['has_scenes'] = all(p['has_scenes'] for p in per)
    out['n_ev_scenes'] = per[0]['n_scenes']
    out['n_cal_scenes'] = per[0]['n_cal_scenes']

    def ci(vs):
        v = np.mean(vs, 0)
        return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]

    out['gap'] = ci([p['gap'] for p in per])
    out['sel'] = {g: ci([p['sel'][g] for p in per]) for g in ('SC', 'PB', 'PR') if all(g in p['sel'] for p in per)}
    out['sel_full'] = {g: float(np.mean([p['sel_full'][g] for p in per])) for g in out['sel']}
    out['share'] = {g: (out['sel'][g][0] / out['gap'][0] if out['gap'][0] > 0.25 else float('nan')) for g in out['sel']}
    return out


def need_of(n):
    return NEED if n >= 5 else max(1, math.ceil(NEED * n / 5))


def predictions(res):
    """res: dataset -> score_dataset output. Returns the prediction list with verdicts."""
    dss = list(res)
    n = len(dss)
    P = []

    def add(pid, text, cells, k, need, star=False, predicted=True):
        P.append(dict(id=pid, text=text, cells=cells, passed=int(k), need=int(need), ok=bool(k >= need), star=star,
                      predicted=predicted))

    c = {ds: res[ds]['cv_gain'] for ds in dss}
    add('S1', 'ceiling: the best 25-tile subset chosen on half of the evaluation scenes beats the average random '
        'subset on the other half by >= %+.1f land-cover, on >= 3 of 5' % S1_GAIN,
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(v >= S1_GAIN for v in c.values()), need_of(n), star=True)
    c = {ds: res[ds]['R_sd'] for ds in dss}
    add('S2', 'random 25-tile subsets differ: standard deviation of land-cover mIoU >= %.1f, on >= 3 of 5' % S2_SD,
        {ds: '%.2f' % c[ds] for ds in dss}, sum(v >= S2_SD for v in c.values()), need_of(n))
    c = {ds: res[ds]['cv_rho'] for ds in dss}
    add('S3', 'a good subset is good on other scenes too: split-half rank correlation >= %.1f, on >= 3 of 5' % S3_RHO,
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(v >= S3_RHO for v in c.values()), need_of(n))
    sc = [ds for ds in dss if 'SC' in res[ds]['sel']]
    add('S4', 'scene spread beats random (interval above 0), on >= 3 of the datasets that have scenes',
        {ds: '%+.2f [%+.2f, %+.2f]' % tuple(res[ds]['sel']['SC']) for ds in sc},
        sum(res[ds]['sel']['SC'][1] > 0 for ds in sc), need_of(len(sc)))
    best = None
    for g in ('SC', 'PB', 'PR'):
        k = sum((res[ds]['share'].get(g, float('nan')) >= S5_SHARE) for ds in dss)
        if best is None or k > best[1]:
            best = (g, k)
    g = best[0]
    add('S5', 'one label-free selector closes >= %d%% of the gap between random 25 tiles and the full calibration '
        'set, on >= 3 of 5 (best selector shown: %s)' % (round(100 * S5_SHARE), g),
        {ds: ('%.0f%%' % (100 * res[ds]['share'][g]) if g in res[ds]['share'] and np.isfinite(res[ds]['share'][g])
              else 'n/a') for ds in dss}, best[1], need_of(n))
    c = {ds: res[ds]['rho_stat']['l1'] for ds in dss}
    add('S6', 'subsets whose predicted-class mix is closer to the pool score higher: rank correlation <= %.1f, '
        'on >= 3 of 5' % S6_RHO, {ds: '%+.2f' % c[ds] for ds in dss},
        sum(v <= S6_RHO for v in c.values()), need_of(n))
    add('S7', 'predicted-class balance beats random (interval above 0), on >= 3 of 5',
        {ds: '%+.2f [%+.2f, %+.2f]' % tuple(res[ds]['sel']['PB']) for ds in dss},
        sum(res[ds]['sel']['PB'][1] > 0 for ds in dss), need_of(n))
    return P


def branch(P):
    ok = {p['id']: p['ok'] for p in P}
    if not ok['S1']:
        return ('S1 fails: knowing the best 25 tiles in advance buys too little. Tile selection is closed as a method; '
                'the paper recommends random tiles spread over scenes and reports the spread as a risk.')
    if ok['S5']:
        return ('S1 and S5 hold: there is room and a label-free rule finds part of it. Next, under its own '
                'pre-registration: the same rule for the 25 tiles a student is trained on (GPU).')
    return ('S1 holds, S5 fails: the room exists but the three simple label-free rules do not find it. No further '
            'selector is tried on these tiles without a new pre-registration that names what is different.')


def cmd_score(a):
    d = Path(a.dir).expanduser()
    res = {ds: score_dataset(d, ds) for ds in DATASETS if (d / ('ts_%s.json' % ds)).is_file()}
    P = predictions(res)
    L = ['# Which tiles to label: scorecard', '',
         'Generated by `scripts/tile_select.py score`. Pre-registration: `prereg/predict_tile_select.md`.',
         'All numbers are land-cover mIoU (catch-all excluded) of scale + thresholds (rung C) on the recorded '
         'evaluation tiles, mean of %d draws, unless a column says full.' % len(DRAWS), '',
         '## Predictions', '', '| | prediction | ' + ' | '.join(res) + ' | passed | verdict |',
         '|---|---|' + '---|' * (len(res) + 2)]
    for p in P:
        L.append('| %s%s | %s | %s | %d (need %d) | %s |' % (
            p['id'], ' ⭐' if p['star'] else '', p['text'], ' | '.join(p['cells'].get(ds, 'n/a') for ds in res),
            p['passed'], p['need'], '✅' if p['ok'] else '⛔'))
    L += ['', '**Branch:** ' + branch(P), '', '## Random 25-tile subsets (%d per draw)' % N_RANDOM, '',
          '| dataset | published (A) | all tiles | random mean | sd | min | 10% | median | 90% | max | below A | '
          'Stage B nested 25 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.0f%% | %.2f |' % (
            ds, r['A'], r['D'], r['R_mean'], r['R_sd'], r['R_min'], r['R_p10'], r['R_p50'], r['R_p90'], r['R_max'],
            100 * r['R_below_A'], r['D25']))
    L += ['', 'Full mIoU: ' + '; '.join('%s random mean %.2f, all tiles %.2f' % (ds, r['R_full_mean'], r['D_full'])
                                         for ds, r in res.items()), '',
          '## Ceiling (cross-validated over evaluation scenes, %d splits per draw)' % N_SPLITS, '',
          '| dataset | evaluation scenes | best subset on the other half − random mean | split-half rank correlation | '
          'all tiles − random mean [95%] |', '|---|---|---|---|---|']
    for ds, r in res.items():
        L.append('| %s | %d | %+.2f | %+.2f | %+.2f [%+.2f, %+.2f] |' % (ds, r['n_ev_scenes'], r['cv_gain'],
                                                                        r['cv_rho'], *r['gap']))
    L += ['', '## Label-free selectors, minus the random mean [95% scene bootstrap]', '',
          '| dataset | calibration scenes | scene spread | class balance | representative | share of the gap '
          '(SC / PB / PR) |', '|---|---|---|---|---|---|']
    for ds, r in res.items():
        cell = lambda g: ('%+.2f [%+.2f, %+.2f] (full %+.2f)' % (*r['sel'][g], r['sel_full'][g])) if g in r['sel'] else 'n/a'
        sh = ' / '.join(('%.0f%%' % (100 * r['share'][g])) if g in r['share'] and np.isfinite(r['share'][g]) else 'n/a'
                        for g in ('SC', 'PB', 'PR'))
        L.append('| %s | %d | %s | %s | %s | %s |' % (ds, r['n_cal_scenes'], cell('SC'), cell('PB'), cell('PR'), sh))
    L += ['', '## What predicts a good random subset (rank correlation with its score; descriptive except S6)', '',
          '| dataset | number of scenes | predicted-class evenness | distance of the predicted mix from the pool |',
          '|---|---|---|---|']
    for ds, r in res.items():
        L.append('| %s | %+.2f | %+.2f | %+.2f |' % (ds, r['rho_stat']['n_scenes'], r['rho_stat']['entropy'],
                                                      r['rho_stat']['l1']))
    L += ['', '## Gates', '']
    for ds, r in res.items():
        L.append('- %s: ' % ds + '; '.join('draw %d A %.3f/%.3f C %.3f/%.3f' % (p['draw'], *p['gates']['A'],
                                                                                 *p['gates']['C']) for p in r['per']))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        def clean(o):
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items() if k not in ('sel', 'gap') or not isinstance(v, np.ndarray)}
            if isinstance(o, (list, tuple)):
                return [clean(v) for v in o]
            if isinstance(o, np.ndarray):
                return None
            return o
        for r in res.values():
            for p in r['per']:
                p.pop('sel', None)
                p.pop('gap', None)
        Path(a.json).write_text(json.dumps(dict(results=clean(res), predictions=P, branch=branch(P)), indent=1))


# ============================================================================ self-test
def selftest(a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print('  %s %s' % ('✅' if c else '⛔', msg))
        ok = ok and bool(c)

    rng = np.random.default_rng(0)
    tiles = ['s%d_t%02d' % (i // 10, i) for i in range(60)]
    scenes = [t.split('_')[0] for t in tiles]
    s = sel_scene(tiles, scenes, 25, np.random.default_rng(1))
    cnt = np.bincount([int(t[1]) for t in s], minlength=6)
    check(len(set(s)) == 25 and cnt.min() >= 4 and cnt.max() <= 5, 'scene spread takes 4 or 5 tiles from each of 6 scenes')
    check(sel_random(tiles, 25, np.random.default_rng(3)) == sel_random(tiles, 25, np.random.default_rng(3))
          and len(set(sel_random(tiles, 25, np.random.default_rng(3)))) == 25, 'random subsets are seeded and distinct')
    PH = {t: np.zeros(4) for t in tiles}
    for i, t in enumerate(tiles):
        PH[t][0 if i < 54 else 1 + i % 3] = 100.0                      # 54 tiles of class 0, 6 of the rare classes
    real = [0, 1, 2]
    b = sel_balance(tiles, PH, real, 25)
    r = sel_random(tiles, 25, np.random.default_rng(5))
    check(entropy(sum(PH[t] for t in b)[real]) > entropy(sum(PH[t] for t in r)[real]),
          'class balance gives a more even predicted mix than a random subset')
    pool = sum(PH.values()) / sum(PH.values()).sum()
    p = sel_repr(tiles, PH, 25)
    check(l1_to_pool(p, PH, pool) <= l1_to_pool(r, PH, pool) and l1_to_pool(p, PH, pool) < 0.1,
          'the representative subset is closer to the pool mix than a random subset')
    check(len(set(b)) == 25 and len(set(p)) == 25, 'greedy selectors return 25 distinct tiles')
    k = cal_scene_keys('uavid', ['seq1_file12-7', 'seq1_file12-10', 'seq1_file-1', 'seq1_000300', 'seq1_file1-2'])
    check(k == ['seq1_file12', 'seq1_file12', 'seq1_file', 'seq1', 'seq1_file1'], 'UAVid calibration scenes are read from the train-cache names')
    L = rng.random((3, 8, 8)).astype(np.float32)
    h = pred_hist(L, 0.5, 2, 3)
    check(h.sum() == 64 and h[2] >= ((L.argmax(0) == 2).sum()), 'predicted-class counts cover every pixel, below-threshold to catch-all')
    # cross-validated oracle: arm 0 truly better -> positive; pure noise -> about zero
    nS, nA, nc = 40, 30, 3

    def fake(acc):
        C = np.zeros((nS, nA, nc, nc))
        for s_ in range(nS):
            for a_ in range(nA):
                n = 300
                good = rng.binomial(n, acc[a_], size=nc)
                for c_ in range(nc):
                    C[s_, a_, c_, c_] = good[c_]
                    C[s_, a_, c_, (c_ + 1) % nc] = n - good[c_]
        return C
    acc = np.full(nA, 0.6)
    acc[0] = 0.8
    g1, r1 = cv_oracle(fake(acc), [0, 1, 2], np.random.default_rng(7))
    g0, r0 = cv_oracle(fake(np.full(nA, 0.6)), [0, 1, 2], np.random.default_rng(7))
    check(g1 > 10 and abs(g0) < 1.0, 'the cross-validated ceiling finds a truly better subset (%+.1f) and gives about '
          'zero on noise (%+.2f)' % (g1, g0))
    check(abs(r0) < 0.3, 'split-half rank correlation is near zero on noise (%+.2f)' % r0)
    C = fake(acc)
    Wb = np.ones((5, nS))
    check(np.allclose(boot_land(C[:, 0], [0, 1, 2], Wb)[0], pb.land_full(C[:, 0].sum(0), [0, 1, 2])[0]),
          'the bootstrap with unit weights equals the plain score')
    check(abs(spearman([1, 2, 3, 4], [2, 4, 6, 9]) - 1) < 1e-9 and abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-9,
          'rank correlation is +1 / -1 on monotone data')
    res = {ds: dict(cv_gain=1.5, R_sd=1.2, cv_rho=0.6, sel=dict(SC=[0.5, 0.1, 0.9], PB=[0.1, -0.2, 0.4], PR=[0.6, 0.2, 1.0]),
                    share=dict(SC=0.3, PB=0.1, PR=0.6), rho_stat=dict(l1=-0.4)) for ds in DATASETS}
    P = predictions(res)
    v = {p['id']: p['ok'] for p in P}
    check(v == dict(S1=True, S2=True, S3=True, S4=True, S5=True, S6=True, S7=False), 'verdicts follow the bars')
    res['loveda']['cv_gain'] = res['potsdam']['cv_gain'] = res['uavid']['cv_gain'] = 0.4
    check(not predictions(res)[0]['ok'] and 'closed' in branch(predictions(res)), 'S1 failing closes the direction')
    print('TILE-SELECT-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    r = sp.add_parser('run')
    r.add_argument('--dataset', required=True, choices=DATASETS)
    r.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
    r.add_argument('--alt-root', default='~/outputs/resolve_hist')
    r.add_argument('--pb-dir', default=str(REPO / 'results' / 'pointbudget'))
    r.add_argument('--out', required=True)
    r.add_argument('--workers', type=int, default=8)
    s = sp.add_parser('score')
    s.add_argument('--dir', required=True)
    s.add_argument('--md', default=None)
    s.add_argument('--json', default=None)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        selftest(a)
    elif a.cmd == 'run':
        run_dataset(a.dataset, a.fair_dir, a.alt_root, a.pb_dir, a.out, a.workers)
    else:
        cmd_score(a)


if __name__ == '__main__':
    main()
