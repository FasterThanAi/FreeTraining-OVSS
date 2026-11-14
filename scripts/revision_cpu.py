#!/usr/bin/env python
"""Revision analyses on stored results (prereg/predict_revision_cpu.md). CPU only; no model runs, nothing trains.

  R1 LoveDA leakage: every LoveDA arm difference on evaluation tiles that touch no labelled tile
  R2 abstention: coverage of every arm; risk-coverage curves; fused vs tuned at matched coverage
  R3 intervals: every Table II cell (both metrics), two-level bootstrap, sign count, paired textual-inversion test
  R4 label effort: labelled pixels, scenes and classes per budget

  python scripts/revision_cpu.py selftest
  python scripts/revision_cpu.py run --out ~/fable_outputs/revision_cpu [--only loveda ...] [--workers 6]
  python scripts/revision_cpu.py card --dir ~/fable_outputs/revision_cpu --md results/revision_cpu/SCORECARD.md \
      --json results/revision_cpu/revision_cpu.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent
PB = Path('~/outputs/promptb').expanduser()
PCD = Path('~/outputs/promptc').expanduser()
HEO = Path('~/fable_outputs/heo').expanduser()
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
DRAWS = [0, 1, 2]
NB_ALL = [5, 25, 50, 100, 200]      # Stage B budgets (tuned, learned words)
NC_BUD = [5, 25, 200]               # Stage C budgets (network alone, fused)
TI_BUD = [5, 25]
TI_DS = ['loveda', 'potsdam', 'vaihingen']
NBINS = 200
B_HIER = 2000
TAU_GRID = np.round(np.arange(0, 100) / 100.0, 2)            # 0.00 .. 0.99
DELTA_GRID = np.round(np.arange(-50, 51) / 100.0, 2)         # -0.50 .. +0.50
TOL = 1e-6
LAYOUT = REPO / 'results' / 'context_check' / 'loveda_map.json'
BLOCKS = REPO / 'results' / 'loveda_blocks' / 'scene_map_block4.json'


# ============================================================================ metrics (pure numpy)
def iou(C):
    C = np.asarray(C, float)
    nc = C.shape[-2]
    idx = np.arange(nc)
    tp = C[..., idx, idx]
    den = C.sum(-1) + C.sum(-2)[..., :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def land(C, real):
    return np.nanmean(iou(C)[..., real], -1)


def full(C):
    return np.nanmean(iou(C), -1)


def coverage(C, real, bg):
    """Share (%) of labelled real-class pixels given a real class (not the catch-all column)."""
    C = np.asarray(C, float)
    R = C[..., real, :]
    tot = R.sum((-1, -2))
    with np.errstate(invalid='ignore', divide='ignore'):
        return 100.0 * (1.0 - R[..., bg].sum(-1) / tot)


def conf_grid(H, edges, bg):
    """Per-tile confusions for many threshold vectors at once, exactly tau_oracle.confusion_at's rule.
    H (T, nc, nc, NB) = (tile, gt, pred, bin); edges (G, nc) int bins. Returns (G, T, nc, ncp) int64."""
    H = np.asarray(H, np.int64)
    T, nc, _, nb = H.shape
    ncp = max(nc, bg + 1)
    tail = np.concatenate([np.cumsum(H[..., ::-1], -1)[..., ::-1], np.zeros(H.shape[:-1] + (1,), np.int64)], -1)
    allp = tail[..., 0]                                        # (T, gt, pred): every bin
    G = edges.shape[0]
    out = np.zeros((G, T, nc, ncp), np.int64)
    for p in range(nc):
        if p == bg:
            out[:, :, :, bg] += allp[None, :, :, p]
            continue
        keep = tail[:, :, p, :][:, :, edges[:, p]]             # (T, gt, G)
        keep = np.moveaxis(keep, -1, 0)                        # (G, T, gt)
        out[:, :, :, p] += keep
        out[:, :, :, bg] += allp[None, :, :, p] - keep
    return out


def edges_of(taus):
    return np.clip(np.rint(np.asarray(taus, float) * NBINS).astype(int), 0, NBINS)


# ============================================================================ bootstrap
def boot_rows(keys, draw):
    import prompt_stageb as sb
    return sb.boot_weights(keys, draw)


def scene_keys(ds, tiles):
    import prompt_stageb as sb
    return sb.scene_keys(ds, list(tiles))


def boot_terms(ds, units, terms, metric, masks=None):
    """terms: [(sign, arm_key)], arms are per-tile confusions in u['A']. Draw-paired scene bootstrap, draws
    averaged (Stage B's diff_ci when terms = [(+1, a), (-1, b)] and no mask). Returns dict(est, lo, hi, per_draw,
    boots)."""
    est, boots = [], []
    for k, u in enumerate(units):
        if any(t[1] not in u['A'] for t in terms):
            return None
        m = np.ones(len(u['ev']), bool) if masks is None else masks[k]
        W = boot_rows(scene_keys(ds, [e for e, mm in zip(u['ev'], m) if mm]), DRAWS[k])
        v = 0.0
        for sgn, key in terms:
            c = np.einsum('bt,tij->bij', W, np.asarray(u['A'][key], float)[m])
            v = v + sgn * metric(c, u)
        est.append(float(v[0]))
        boots.append(v)
    bt = np.mean(boots, 0)
    return dict(est=float(np.mean(est)), lo=float(np.percentile(bt[1:], 2.5)), hi=float(np.percentile(bt[1:], 97.5)),
                per_draw=est, sd=float(np.std(est, ddof=1)) if len(est) > 1 else 0.0, boots=boots)


def hier(boots, seed=777, B=B_HIER):
    """Two-level bootstrap: draws with replacement, then one scene resample within each drawn draw."""
    rs = np.random.default_rng([0, seed])
    nd = len(boots)
    nb = len(boots[0])
    vals = np.empty(B)
    for b in range(B):
        ks = rs.integers(0, nd, nd)
        rows = rs.integers(1, nb, nd)
        vals[b] = np.mean([boots[k][r] for k, r in zip(ks, rows)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


M_LAND = lambda c, u: land(c, u['real'])      # noqa: E731
M_FULL = lambda c, u: full(c)                 # noqa: E731


# ============================================================================ loading recorded arms
def conf_tiles(H, taus, bg):
    return conf_grid(H, edges_of(taus)[None], bg)[0]


def units_of(ds):
    out = []
    plan = json.loads((HEO / 'plan.json').read_text()) if ds in TI_DS else None
    zs = np.load(HEO / ds / 'zs_ev.npz') if ds in TI_DS else None
    for d in DRAWS:
        z = np.load(PB / ('pub_%s_d%d.npz' % (ds, d)))
        meta = json.loads(str(z['meta']))
        ev = [str(e) for e in z['ev']]
        u = dict(ds=ds, draw=d, ev=ev, meta=meta, real=list(meta['real']), bg=int(meta['bg']), nc=int(meta['nc']),
                 tau=float(meta['tau']), A={'P_A': z['P_A']})
        for n in NB_ALL:
            u['A']['P_C_%d' % n] = z['P_C_%d' % n]
            ll = np.load(PB / ('L_%s_d%d_n%d.npz' % (ds, d, n)))
            if [str(e) for e in ll['ev']] != ev:
                raise SystemExit('⛔ G-arm: %s d%d L_B n%d on other tiles' % (ds, d, n))
            u['A']['L_B_%d' % n] = ll['L_B']
        for n in NC_BUD:
            c = np.load(PCD / ('C_%s_d%d_n%d.npz' % (ds, d, n)))
            if [str(e) for e in c['ev']] != ev or not np.array_equal(c['P_A'], z['P_A']) \
                    or not np.array_equal(c['P_C'], z['P_C_%d' % n]):
                raise SystemExit('⛔ G-arm: %s d%d n%d: Stage C tiles or arms differ from Stage B' % (ds, d, n))
            u['A']['SS_%d' % n] = c['SS']
            u['A']['FS_%d' % n] = c['FS']
        if ds in TI_DS:
            P = plan[ds]
            if P['bg'] != u['bg'] or list(P['real']) != u['real']:
                raise SystemExit('⛔ G-arm: %s textual-inversion plan has another class layout' % ds)
            zpos = {str(k): i for i, k in enumerate(zs['keys'])}
            pub = np.full(u['nc'], float(P['tau']))
            u['A']['Z_A'] = conf_tiles(zs['H'][[zpos[s] for s in ev]], pub, u['bg'])
            for n in TI_BUD:
                t = np.load(HEO / ds / ('ti_d%d_n%d_ev.npz' % (d, n)))
                tpos = {str(k): i for i, k in enumerate(t['keys'])}
                u['A']['H_A_%d' % n] = conf_tiles(t['H'][[tpos[s] for s in ev]], pub, u['bg'])
        out.append(u)
    return out


def gate_arms(ds, units):
    sc = json.loads((REPO / 'results' / 'promptc' / 'stagec.json').read_text())['per'][ds]
    bad = []
    for n in NC_BUD:
        rec = sc[str(n)]['land']
        for arm, key in (('P_A', 'P_A'), ('P_C_%d' % n, 'P_C'), ('SS_%d' % n, 'SS'), ('FS_%d' % n, 'FS'),
                         ('L_B_%d' % n, 'L_B')):
            mine = float(np.mean([land(u['A'][arm].sum(0), u['real']) for u in units]))
            if abs(mine - rec[key]) > TOL:
                bad.append('%s n%d %s %.6f vs %.6f' % (ds, n, arm, mine, rec[key]))
    ci = boot_terms(ds, units, [(1, 'FS_25'), (-1, 'P_C_25')], M_LAND)
    rec = sc['25']['FS_PC']
    if max(abs(ci['est'] - rec[0]), abs(ci['lo'] - rec[1]), abs(ci['hi'] - rec[2])) > TOL:
        bad.append('%s G-ci FS-P_C %s vs %s' % (ds, [ci['est'], ci['lo'], ci['hi']], rec))
    if ds in TI_DS:
        h = json.loads((REPO / 'results' / 'heo' / 'heo.json').read_text())['results'][ds]['cells']
        for key, rk in [('Z_A', 'Z_A')] + [('H_A_%d' % n, 'H_A%d' % n) for n in TI_BUD]:
            for u in units:
                mine = float(land(u['A'][key].sum(0), u['real']))
                if abs(mine - h[str(u['draw'])][rk]['land']) > TOL:
                    bad.append('%s d%d %s %.6f vs %.6f' % (ds, u['draw'], key, mine, h[str(u['draw'])][rk]['land']))
    if bad:
        raise SystemExit('⛔ G-arm / G-ci:\n  ' + '\n  '.join(bad))
    return dict(arms=True, ci=True)


# ============================================================================ R2: histograms from the caches
_G = {}


def _hist_job(job):
    import prompt_ceiling as pc
    from fair_eval import load_tile
    s, f, k = job
    L, gt = load_tile(f, k)
    hs = [pc.hist_of(L, gt)] + [pc.hist_of(L, gt, np.asarray(w, float)) for w in _G['ws']]
    return s, np.stack(hs)


def hists(ds, u, workers):
    """(1 + len(NC_BUD), T, nc, nc, NB): zero-label histograms, then with the tuned scale of each budget."""
    import multiprocessing as mp
    import prompt_ceiling as pc
    S = pc.selection(ds, draw=u['draw'])
    if list(S['ev300']) != u['ev']:
        raise SystemExit('⛔ G-hist: %s d%d: the cache selection gives other evaluation tiles' % (ds, u['draw']))
    _G['ws'] = [u['meta']['params'][str(n)]['w'] for n in NC_BUD]
    jobs = [(s, S['files_ev'][s], S['k']) for s in u['ev']]
    pos = {s: i for i, s in enumerate(u['ev'])}
    out = None
    with mp.get_context('fork').Pool(workers) as pool:
        for s, h in pool.imap_unordered(_hist_job, jobs, chunksize=4):
            if out is None:
                out = np.zeros((h.shape[0], len(jobs)) + h.shape[1:], np.int64)
            out[:, pos[s]] = h
    return out


# ============================================================================ R1: clean tiles on LoveDA
def layout():
    m = json.loads(LAYOUT.read_text())
    return {k[:-4] if k.endswith('.png') else k: (v['component'], v['gx'], v['gy']) for k, v in m.items()}


def clean_masks(ev, labelled, lay, blocks):
    """(clean 8-neighbourhood, block-clean) boolean masks over ev; unplaced evaluation tiles are not clean.
    Amendment A1: an unplaced labelled tile has no known neighbours and is left out of the 8-neighbourhood rule
    (the caller gates and reports how many there are)."""
    near = set()
    for s in labelled:
        if s not in lay:
            continue
        c, x, y = lay[s]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near.add((c, x + dx, y + dy))
    lb = {blocks[s] for s in labelled}
    m1 = np.array([(s in lay) and (lay[s] not in near) for s in ev])
    m2 = np.array([(s in blocks) and (blocks[s] not in lb) for s in ev])
    return m1, m2


def table_terms(ds, n):
    """Table II cells as (name, terms): gain over the zero-label model, plus the two headline differences."""
    T = [('tuned', [(1, 'P_C_%d' % n), (-1, 'P_A')]), ('learned words', [(1, 'L_B_%d' % n), (-1, 'P_A')])]
    if n in NC_BUD:
        T += [('network alone', [(1, 'SS_%d' % n), (-1, 'P_A')]), ('fused', [(1, 'FS_%d' % n), (-1, 'P_A')]),
              ('fused - tuned', [(1, 'FS_%d' % n), (-1, 'P_C_%d' % n)]),
              ('fused - network', [(1, 'FS_%d' % n), (-1, 'SS_%d' % n)]),
              ('fused - learned words', [(1, 'FS_%d' % n), (-1, 'L_B_%d' % n)])]
    if ds in TI_DS and n in TI_BUD:
        T += [('textual inversion', [(1, 'H_A_%d' % n), (-1, 'Z_A')])]
        if n in NC_BUD:
            T += [('fused gain - TI gain', [(1, 'FS_%d' % n), (-1, 'P_A'), (-1, 'H_A_%d' % n), (1, 'Z_A')])]
    return T


def strip(r):
    return None if r is None else {k: v for k, v in r.items() if k != 'boots'}


# ============================================================================ run
def cmd_run(a):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    R = {}
    for ds in a.only:
        t0 = time.time()
        units = units_of(ds)
        gates = gate_arms(ds, units)
        print('%s: G-arm ✅ G-ci ✅ (%d draws)' % (ds, len(units)), flush=True)
        res = dict(gates=gates, table={}, hier={}, signs={}, coverage={}, curves={}, matched={}, effort={})
        # ---- R3 table cells, both metrics
        for n in NB_ALL:
            for name, terms in table_terms(ds, n):
                res['table']['%s|%d' % (name, n)] = dict(land=strip(boot_terms(ds, units, terms, M_LAND)),
                                                          full=strip(boot_terms(ds, units, terms, M_FULL)))
        for n in NC_BUD:
            for name, b in (('fused - tuned', 'P_C_%d' % n), ('fused - network', 'SS_%d' % n),
                            ('fused - learned words', 'L_B_%d' % n)):
                r = boot_terms(ds, units, [(1, 'FS_%d' % n), (-1, b)], M_LAND)
                lo, hi = hier(r['boots'])
                res['hier']['%s|%d' % (name, n)] = dict(est=r['est'], lo=lo, hi=hi)
            r = boot_terms(ds, units, [(1, 'FS_%d' % n), (-1, 'P_C_%d' % n)], M_LAND)
            res['signs'][str(n)] = [float(x) for x in r['per_draw']]
        # ---- R2 coverage of every arm
        for key in units[0]['A']:
            res['coverage'][key] = [float(coverage(u['A'][key].sum(0), u['real'], u['bg'])) for u in units]
        # ---- R2 curves and matched coverage
        for k, u in enumerate(units):
            H = hists(ds, u, a.workers)
            Z = conf_grid(H[0], np.repeat(edges_of(TAU_GRID)[:, None], u['nc'], 1), u['bg'])
            j_pub = int(np.argmin(np.abs(TAU_GRID - u['tau'])))
            if abs(TAU_GRID[j_pub] - u['tau']) > 1e-9 or not np.array_equal(Z[j_pub], u['A']['P_A']):
                raise SystemExit('⛔ G-hist: %s d%d: zero-label curve at the published tau != P_A' % (ds, u['draw']))
            zs = Z.sum(1)
            res['curves'].setdefault('zero', []).append(dict(
                tau=TAU_GRID.tolist(), land=land(zs, u['real']).tolist(), full=full(zs).tolist(),
                cov=coverage(zs, u['real'], u['bg']).tolist()))
            for j, n in enumerate(NC_BUD):
                tc = np.asarray(u['meta']['params'][str(n)]['tau_c'], float)
                E = edges_of(np.clip(tc[None, :] + DELTA_GRID[:, None], 0, 1))
                Cg = conf_grid(H[1 + j], E, u['bg'])
                j0 = int(np.where(DELTA_GRID == 0)[0][0])
                if not np.array_equal(Cg[j0], u['A']['P_C_%d' % n]):
                    raise SystemExit('⛔ G-hist: %s d%d n%d: tuned curve at delta 0 != P_C' % (ds, u['draw'], n))
                cs = Cg.sum(1)
                lc, fc, cc = land(cs, u['real']), full(cs), coverage(cs, u['real'], u['bg'])
                res['curves'].setdefault('tuned_%d' % n, []).append(dict(
                    delta=DELTA_GRID.tolist(), land=lc.tolist(), full=fc.tolist(), cov=cc.tolist()))
                cf = float(coverage(u['A']['FS_%d' % n].sum(0), u['real'], u['bg']))
                js = int(np.argmin(np.abs(cc - cf)))
                u['A']['P_Cm_%d' % n] = Cg[js]
                res['matched'].setdefault(str(n), []).append(dict(
                    delta=float(DELTA_GRID[js]), cov_fused=cf, cov_tuned=float(cc[js]),
                    fused=float(land(u['A']['FS_%d' % n].sum(0), u['real'])), tuned_matched=float(lc[js]),
                    tuned_best=float(np.nanmax(lc)), delta_best=float(DELTA_GRID[int(np.nanargmax(lc))])))
            print('  %s d%d: histograms, curves ✅ G-hist (%.0f s)' % (ds, u['draw'], time.time() - t0), flush=True)
        for n in NC_BUD:
            r1 = boot_terms(ds, units, [(1, 'FS_%d' % n), (-1, 'P_Cm_%d' % n)], M_LAND)
            r2 = boot_terms(ds, units, [(1, 'FS_%d' % n), (-1, 'P_Cm_%d' % n)], M_FULL)
            res['matched_ci'] = res.get('matched_ci', {})
            res['matched_ci'][str(n)] = dict(land=strip(r1), full=strip(r2))
        # ---- R1 LoveDA clean tiles
        if ds == 'loveda':
            lay = layout()
            blocks = json.loads(BLOCKS.read_text())['map']
            placed = np.mean([np.mean([s in lay for s in u['ev']]) for u in units])
            if placed < 0.99:
                raise SystemExit('⛔ G-map: only %.3f of evaluation tiles are placed' % placed)
            res['leak'] = dict(placed=float(placed), cells={}, n_clean={})
            for n in NB_ALL:
                m1, m2, unp = [], [], []
                for u in units:
                    cal = u['meta']['params'][str(n)]['cal']
                    miss = [s for s in cal if s not in lay]
                    if (n in (5, 25) and miss) or len(miss) > 0.02 * len(cal):
                        raise SystemExit('⛔ G-map (A1): %s draw %d n%d: unplaced labelled tiles %s'
                                         % (ds, u['draw'], n, miss))
                    unp.append(miss)
                    a1, a2 = clean_masks(u['ev'], cal, lay, blocks)
                    m1.append(a1)
                    m2.append(a2)
                res['leak']['n_clean'][str(n)] = dict(clean=[int(x.sum()) for x in m1],
                                                      block=[int(x.sum()) for x in m2], total=[len(u['ev']) for u in units],
                                                      unplaced_labelled=unp)
                for name, terms in table_terms(ds, n):
                    res['leak']['cells']['%s|%d' % (name, n)] = dict(
                        all=strip(boot_terms(ds, units, terms, M_LAND)),
                        clean=strip(boot_terms(ds, units, terms, M_LAND, m1)),
                        block=strip(boot_terms(ds, units, terms, M_LAND, m2)),
                        clean_full=strip(boot_terms(ds, units, terms, M_FULL, m1)))
            print('  %s: R1 clean tiles ✅ G-map (placed %.3f)' % (ds, placed), flush=True)
        # ---- R4 effort
        res['effort'] = effort(ds, units)
        R[ds] = res
        (out / ('rev_%s.json' % ds)).write_text(json.dumps(res))
        print('%s done (%.0f s)' % (ds, time.time() - t0), flush=True)
    print('REVISION-CPU RUN DONE')


def effort(ds, units):
    import prompt_ceiling as pc
    import tile_select as ts
    E = {}
    for n in NB_ALL:
        rows = []
        for u in units:
            S = pc.selection(ds, draw=u['draw'])
            cal = u['meta']['params'][str(n)]['cal']
            px, share, cls, per = 0, [], set(), []
            for s in cal:
                g = np.load(S['files_cal'][s])['gt']
                lab = g > 0
                px += int(lab.sum())
                share.append(float(lab.mean()))
                cs = set((np.unique(g[lab]) - 1).tolist()) & set(u['real'])
                cls |= cs
                per.append(len(cs))
            sk = ts.cal_scene_keys(ds, cal)
            rows.append(dict(pixels=px, share=float(np.mean(share)), scenes=len(set(sk)), classes=len(cls),
                             per_tile=float(np.mean(per)), grid=list(np.load(S['files_cal'][cal[0]])['gt'].shape)))
        E[str(n)] = dict(pixels=float(np.mean([r['pixels'] for r in rows])),
                         share=float(np.mean([r['share'] for r in rows])),
                         scenes=float(np.mean([r['scenes'] for r in rows])),
                         classes=float(np.mean([r['classes'] for r in rows])),
                         per_tile=float(np.mean([r['per_tile'] for r in rows])), grid=rows[0]['grid'],
                         n_real=len(units[0]['real']), draws=rows)
    return E


# ============================================================================ predictions and card
def mean(x):
    return float(np.mean(x))


def predictions(R):
    P = []
    L = R.get('loveda', {}).get('leak')
    if L:
        c25 = L['cells']['fused - tuned|25']
        P.append(('R1a ⭐', 'LoveDA 25, clean tiles: FS − P_C ≥ +1.0, interval > 0',
                  '%+.2f [%+.2f, %+.2f] (all tiles %+.2f)' % (c25['clean']['est'], c25['clean']['lo'],
                                                              c25['clean']['hi'], c25['all']['est']),
                  c25['clean']['est'] >= 1.0 and c25['clean']['lo'] > 0))
        ds_ = [abs(L['cells']['fused - tuned|%d' % n]['clean']['est'] - L['cells']['fused - tuned|%d' % n]['all']['est'])
               for n in (25, 200)]
        P.append(('R1b', '|clean − all| of FS − P_C ≤ 1.0 at 25 and 200', '%.2f, %.2f' % tuple(ds_),
                  all(x <= 1.0 for x in ds_)))
        ok, txt = True, []
        for n in (25, 200):
            ss = L['cells']['network alone|%d' % n]
            pcc = L['cells']['tuned|%d' % n]
            a_, b_ = ss['all']['est'] - ss['clean']['est'], pcc['all']['est'] - pcc['clean']['est']
            txt.append('n%d: %+.2f vs %+.2f' % (n, a_, b_))
            ok &= a_ > b_
        P.append(('R1c', 'network loses more than tuned on clean tiles (25, 200)', '; '.join(txt), ok))
        flips = []
        for key, c in L['cells'].items():
            n = int(key.split('|')[1])
            if n in (25, 200) and abs(c['all']['est']) >= 1.0 and np.sign(c['all']['est']) != np.sign(c['clean']['est']):
                flips.append(key)
        P.append(('R1d', 'no LoveDA gain ≥ 1.0 changes sign on clean tiles', 'flips: %s' % (', '.join(flips) or 'none'),
                  not flips))
    cov_ok, cov_txt, mb_ok, mb_txt, hb_ok, hb_txt, zd_ok, zd_txt = 0, [], 0, [], 0, [], 0, []
    for ds in DATASETS:
        if ds not in R:
            continue
        r = R[ds]
        cf, cp = mean(r['coverage']['FS_25']), mean(r['coverage']['P_C_25'])
        cov_ok += cf >= cp - 1.0
        cov_txt.append('%s %.1f vs %.1f' % (ds[:4], cf, cp))
        m = r['matched_ci']['25']['land']
        mb_ok += m['est'] >= 1.0 and m['lo'] > 0
        mb_txt.append('%s %+.2f [%+.2f, %+.2f]' % (ds[:4], m['est'], m['lo'], m['hi']))
        hb = mean([x['fused'] - x['tuned_best'] for x in r['matched']['25']])
        hb_ok += hb > 0
        hb_txt.append('%s %+.2f' % (ds[:4], hb))
        z = r['curves']['zero']
        lz = np.mean([c['land'] for c in z], 0)
        zd = float(np.nanmax(lz) - lz[0])
        zd_ok += zd > 0
        zd_txt.append('%s %+.2f' % (ds[:4], zd))
    P.append(('R2a ⭐', 'coverage(FS) ≥ coverage(P_C) − 1 at 25, ≥ 4 of 5', '; '.join(cov_txt), cov_ok >= 4))
    P.append(('R2b ⭐', 'FS − P_C(matched coverage) ≥ +1.0, interval > 0, at 25, ≥ 4 of 5', '; '.join(mb_txt), mb_ok >= 4))
    P.append(('R2c', 'FS − max_δ P_C(δ) > 0 at 25, ≥ 4 of 5', '; '.join(hb_txt), hb_ok >= 4))
    P.append(('R2d', 'zero-label: max over τ − value at τ = 0 > 0, ≥ 4 of 5', '; '.join(zd_txt), zd_ok >= 4))
    a_ok, a_txt, b_ok, b_txt, signs, d_ok, d_txt = 0, [], 0, [], [], 0, []
    for ds in DATASETS:
        if ds not in R:
            continue
        r = R[ds]
        f = r['table']['fused - tuned|25']['full']
        a_ok += f['lo'] > 0
        a_txt.append('%s %+.2f [%+.2f, %+.2f]' % (ds[:4], f['est'], f['lo'], f['hi']))
        h = r['hier']['fused - tuned|25']
        b_ok += h['lo'] > 0
        b_txt.append('%s %+.2f [%+.2f, %+.2f]' % (ds[:4], h['est'], h['lo'], h['hi']))
        signs += r['signs']['25']
        if ds in TI_DS:
            t = r['table']['fused gain - TI gain|25']['land']
            d_ok += t['lo'] > 0
            d_txt.append('%s %+.2f [%+.2f, %+.2f]' % (ds[:4], t['est'], t['lo'], t['hi']))
    P.append(('R3a', 'all-class FS − P_C at 25, interval > 0, ≥ 4 of 5', '; '.join(a_txt), a_ok >= 4))
    P.append(('R3b ⭐', 'two-level interval of FS − P_C at 25 > 0, ≥ 4 of 5', '; '.join(b_txt), b_ok >= 4))
    npos = int(sum(x > 0 for x in signs))
    P.append(('R3c', 'FS > P_C at 25 on ≥ 13 of 15 dataset-draws', '%d of %d' % (npos, len(signs)), npos >= 13))
    P.append(('R3d', '(FS − P_A) − (H_A − Z_A) at 25, interval > 0, ≥ 2 of 3', '; '.join(d_txt), d_ok >= 2))
    return P


def cmd_card(a):
    d = Path(a.dir).expanduser()
    R = {ds: json.loads((d / ('rev_%s.json' % ds)).read_text()) for ds in DATASETS if (d / ('rev_%s.json' % ds)).is_file()}
    P = predictions(R)
    L = ['# Revision analyses on stored results — scorecard (generated)', '',
         'Pre-registration: `prereg/predict_revision_cpu.md`. Land-cover mIoU unless marked. Gates: G-arm, G-ci, G-hist'
         ' and G-map passed for every dataset listed (the run stops otherwise).', '',
         '| | prediction | measured | |', '|---|---|---|---|']
    for k, txt, m, ok in P:
        L.append('| %s | %s | %s | %s |' % (k, txt, m, '✅' if ok else '⛔'))
    L += ['', '## Table II with intervals (mean of three draws; scene interval; sd over draws; all-class in brackets)', '',
          '| dataset | n | cell | land-cover | sd | all-class |', '|---|---|---|---|---|---|']
    for ds, r in R.items():
        for key, v in r['table'].items():
            name, n = key.split('|')
            l_, f_ = v['land'], v['full']
            if l_ is None:
                continue
            L.append('| %s | %s | %s | %+.2f [%+.2f, %+.2f] | %.2f | %+.2f [%+.2f, %+.2f] |' % (
                ds, n, name, l_['est'], l_['lo'], l_['hi'], l_['sd'], f_['est'], f_['lo'], f_['hi']))
    L += ['', '## Two-level bootstrap (draws, then scenes)', '', '| dataset | cell | estimate | interval |', '|---|---|---|---|']
    for ds, r in R.items():
        for key, v in r['hier'].items():
            L.append('| %s | %s | %+.2f | [%+.2f, %+.2f] |' % (ds, key.replace('|', ' at '), v['est'], v['lo'], v['hi']))
    L += ['', '## Coverage (% of real-class pixels given a real class; mean of draws)', '',
          '| dataset | ' + ' | '.join(['zero-label'] + ['tuned %d' % n for n in NB_ALL] + ['network %d' % n for n in NC_BUD]
                                       + ['fused %d' % n for n in NC_BUD]) + ' |', '|---' * (1 + 1 + 5 + 3 + 3) + '|']
    for ds, r in R.items():
        c = r['coverage']
        L.append('| %s | ' % ds + ' | '.join('%.1f' % mean(c[k]) for k in ['P_A'] + ['P_C_%d' % n for n in NB_ALL]
                                             + ['SS_%d' % n for n in NC_BUD] + ['FS_%d' % n for n in NC_BUD]) + ' |')
    L += ['', '## Fused against tuned at matched coverage', '',
          '| dataset | n | δ* (per draw) | coverage fused / tuned(δ*) | FS − P_C | FS − P_C(δ*) | FS − max_δ P_C(δ) (hindsight) | all-class FS − P_C(δ*) |',
          '|---|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        for n in NC_BUD:
            m = r['matched'][str(n)]
            ci = r['matched_ci'][str(n)]
            base = r['table']['fused - tuned|%d' % n]['land']
            L.append('| %s | %d | %s | %.1f / %.1f | %+.2f | %+.2f [%+.2f, %+.2f] | %+.2f | %+.2f [%+.2f, %+.2f] |' % (
                ds, n, ', '.join('%+.2f' % x['delta'] for x in m), mean([x['cov_fused'] for x in m]),
                mean([x['cov_tuned'] for x in m]), base['est'], ci['land']['est'], ci['land']['lo'], ci['land']['hi'],
                mean([x['fused'] - x['tuned_best'] for x in m]), ci['full']['est'], ci['full']['lo'], ci['full']['hi']))
    if 'loveda' in R and 'leak' in R['loveda']:
        Lk = R['loveda']['leak']
        L += ['', '## LoveDA: evaluation tiles that touch no labelled tile (R1)', '',
              'Placed share of evaluation tiles: %.3f. Clean tiles per draw (8-neighbourhood / spatial block / all): %s.'
              % (Lk['placed'], '; '.join('n%s %s / %s / %s' % (n, v['clean'], v['block'], v['total'])
                                         for n, v in Lk['n_clean'].items())), '',
              'Unplaced labelled tiles (amendment A1; each can leave at most 8 evaluation tiles wrongly clean): %s.'
              % ('; '.join('n%s %s' % (n, [len(x) for x in v['unplaced_labelled']]) for n, v in Lk['n_clean'].items())),
              '',
              '| cell | all tiles | clean | block-clean | clean, all-class |', '|---|---|---|---|---|']
        for key, c in Lk['cells'].items():
            f = lambda x: '%+.2f [%+.2f, %+.2f]' % (x['est'], x['lo'], x['hi'])   # noqa: E731
            L.append('| %s | %s | %s | %s | %s |' % (key.replace('|', ' at '), f(c['all']), f(c['clean']), f(c['block']),
                                                     f(c['clean_full'])))
    L += ['', '## Label effort per budget (mean of three draws)', '',
          '| dataset | n | label grid | labelled pixels | labelled share | scenes | classes present (of real) | classes per tile |',
          '|---|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        for n, e in r['effort'].items():
            L.append('| %s | %s | %s | %.0f | %.1f%% | %.1f | %.1f of %d | %.2f |' % (
                ds, n, '×'.join(map(str, e['grid'])), e['pixels'], 100 * e['share'], e['scenes'], e['classes'],
                e['n_real'], e['per_tile']))
    L += ['', '## Branch', '']
    ok = {k.split()[0]: v for k, _, _, v in P}
    L.append('- R1a %s: %s' % ('✅' if ok.get('R1a') else '⛔', 'report both; the region-disjoint run decides the stronger claim'
                                if ok.get('R1a') else 'the LoveDA 25-tile headline does not survive a leakage-free evaluation'))
    L.append('- R2a/R2b %s' % ('✅: the fused lead is not abstention' if ok.get('R2a') and ok.get('R2b')
                               else '⛔: the fused lead is partly abstention; matched-coverage numbers beside every 25-tile claim'))
    L.append('- R3b %s' % ('✅' if ok.get('R3b') else '⛔: the 25-tile claim is weakened to the draws we ran'))
    L.append('- R3d %s' % ('✅' if ok.get('R3d') else '⛔: the textual-inversion sentence names the datasets that are not distinguishable'))
    md = Path(a.md)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(predictions=[dict(id=k, text=t, measured=m, ok=bool(v)) for k, t, m, v in P],
                                            results=R), indent=1))
    for k, t, m, v in P:
        print('| %s | %s | %s |' % (k, m, '✅' if v else '⛔'))


# ============================================================================ self-test
def selftest(_a):
    rs = np.random.default_rng(0)

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg)
        if not c:
            raise SystemExit('REVISION-CPU-SELFTEST FAIL')
    # metrics against prompt_stageb
    import prompt_stageb as sb
    C = rs.integers(0, 50, (4, 5, 6))
    check(np.allclose(iou(C), sb.iou_batch(C), equal_nan=True), 'iou equals Stage B iou_batch')
    # the reviewer's example: a wrong pixel moved to the catch-all raises land-cover mIoU
    C1 = np.array([[10, 0, 0], [0, 8, 2], [0, 2, 8]], float)          # bg 0; pixel of class 1 predicted 2
    C2 = C1.copy()
    C2[1, 2] -= 2
    C2[1, 0] += 2                                                      # class-1 pixels predicted 2 -> catch-all
    check(land(C2, [1, 2]) > land(C1, [1, 2]), 'abstention on a wrong pixel raises land-cover mIoU (W3)')
    check(abs(coverage(C1, [1, 2], 0) - 100.0) < 1e-9 and abs(coverage(C2, [1, 2], 0) - 90.0) < 1e-9, 'coverage')
    # conf_grid equals tau_oracle.confusion_at, with and without a sink column
    from tau_oracle import confusion_at
    for nc, bg in ((5, 0), (4, 4)):
        H = rs.integers(0, 5, (3, nc, nc, NBINS))
        taus = rs.random((7, nc))
        G = conf_grid(H, edges_of(taus), bg)
        ok = all(np.array_equal(G[g, t], confusion_at(H[t], taus[g], bg, NBINS)) for g in range(7) for t in range(3))
        check(ok, 'conf_grid == confusion_at (nc %d, bg %d)' % (nc, bg))
    # boot_terms: zero for identical arms, point estimate is the identity row
    u = dict(ev=['a_1', 'b_1', 'c_1'], real=[1, 2], A={'x': rs.integers(0, 9, (3, 3, 3)), 'y': rs.integers(0, 9, (3, 3, 3))})
    sb_keys = sb.scene_keys
    sb.scene_keys = lambda ds, t: list(t)
    try:
        r = boot_terms('toy', [u], [(1, 'x'), (-1, 'x')], M_LAND)
        check(abs(r['est']) < 1e-12 and abs(r['lo']) < 1e-12, 'boot_terms: identical arms give 0')
        r = boot_terms('toy', [u], [(1, 'x'), (-1, 'y')], M_LAND)
        pt = float(land(u['A']['x'].sum(0), [1, 2]) - land(u['A']['y'].sum(0), [1, 2]))
        check(abs(r['est'] - pt) < 1e-9, 'boot_terms: estimate is the point difference')
    finally:
        sb.scene_keys = sb_keys
    lo, hi = hier([np.full(50, 2.0), np.full(50, 2.0), np.full(50, 2.0)])
    check(lo == 2.0 and hi == 2.0, 'hier: constant boots give a point interval')
    # clean masks on a toy layout
    lay = {'a': (0, 0, 0), 'b': (0, 1, 1), 'c': (0, 3, 3), 'd': (1, 0, 1)}
    blocks = {'a': 'B0', 'b': 'B0', 'c': 'B1', 'd': 'B2'}
    m1, m2 = clean_masks(['b', 'c', 'd', 'z'], ['a'], lay, blocks)
    check(m1.tolist() == [False, True, True, False] and m2.tolist() == [False, True, True, False],
          'clean masks: neighbour excluded, other component kept, unplaced excluded')
    m1, m2 = clean_masks(['b'], ['zz'], lay, dict(blocks, zz='uzz'))
    check(m1.tolist() == [True] and m2.tolist() == [True], 'clean masks: an unplaced labelled tile is left out (A1)')
    print('REVISION-CPU-SELFTEST PASS')


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    r = sp.add_parser('run')
    r.add_argument('--out', required=True)
    r.add_argument('--only', nargs='+', default=DATASETS)
    r.add_argument('--workers', type=int, default=6)
    c = sp.add_parser('card')
    c.add_argument('--dir', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', required=True)
    a = p.parse_args()
    {'selftest': selftest, 'run': cmd_run, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
