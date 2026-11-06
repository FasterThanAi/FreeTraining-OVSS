"""Stage 0 ceiling checks for a learned decision layer on SAM 3 (prereg/predict_stage0_ceiling.md). CPU, numpy only.

Two questions, both on recorded caches, before anything is trained:
  concept  Does the class CONCEPT carry a class's local-precision curve across datasets (same method)?
           If it does, a text-conditioned decision layer can calibrate an unseen dataset from the class name.
  probe    Do label-free per-pixel features (top-2 scores, margin, entropy, presence, 9x9 neighbourhood) predict
           whether SAM 3's winning class is correct better than the top score alone, and is there mIoU room above
           the peeking-oracle per-class threshold (in-domain probe = ceiling; leave-one-dataset-out = transfer)?

    python scripts/stage0_ceiling.py selftest                                   # synthetic, must PASS first
    python scripts/stage0_ceiling.py check                                      # workstation pre-flight, ~1 min
    python scripts/stage0_ceiling.py concept --cells ~/outputs/amortcal/cells --json results/stage0/concept.json
    python scripts/stage0_ceiling.py probe --work ~/outputs/stage0 --json results/stage0/probe.json
    python scripts/stage0_ceiling.py score --dir results/stage0 --md results/stage0/SCORECARD.md
"""
import argparse
import glob
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from amortcal import J, NB, coarse, curve_err, load_cells, pav, tau_from_curve  # noqa: E402

FAIR = Path(__file__).resolve().parent.parent / 'results' / 'fair'
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
METHOD = 'SegEarth-OV3'
SEED = 0
PER_DS = 300_000             # training pixels sampled per dataset (spread evenly over its tiles)
R_BOX = 4                    # 9x9 neighbourhood on the evaluation grid
LAM = 1.0                    # ridge on the standardised logistic coefficients
AUC_BINS = 1000
AUC_MIN = 1000               # a class enters the AUC mean with >= 1000 correct and >= 1000 wrong winning pixels
VA_TOL = 0.02
PV = {'potsdam', 'vaihingen'}
N_PERM = 200                 # concept shuffles within each cell (S1's control)

# The concept map is fixed here, before any curve is read. Primary: identical names after singularisation, plus the
# two ISPRS renamings SegEarth-OV3's own vocabulary makes (impervious_surface -> road, low_vegetation -> grass).
CONCEPT = {'building': 'building', 'buildings': 'building', 'road': 'road', 'impervious_surface': 'road',
           'tree': 'tree', 'trees': 'tree', 'car': 'car', 'cars': 'car', 'grass': 'grass',
           'low_vegetation': 'grass', 'water': 'water'}
# Extended (descriptive only): near-synonyms a text encoder would also place together.
CONCEPT_EXT = dict(CONCEPT, forest='tree', vegetation='grass', pavement='road', sea='water', barren='barren',
                   **{'bare soil': 'barren'})

FEATS = ['s1', 's2', 'margin', 'entropy', 'pres_win', 'pres_maxreal', 'loc_s1', 'loc_same', 'loc_margin']
SETS = {'PL': list(range(9)), 'P': list(range(6))}


def check_printer(ok):
    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m, flush=True)
        ok.append(bool(c))
    return check


# ============================================================================ S0-1: concept transfer of the curve
def curve_table(cells, names_of, cmap):
    """One row per (cell, real class): the class's isotonic local-precision curve on all of the cell's tiles."""
    rows = []
    for cl in cells:
        names = names_of[(cl['dataset'], cl['method'])]
        for c in cl['real']:
            n = cl['H_all'][:, c, :].sum(0).astype(float)
            w = coarse(n)
            if w.sum() == 0:
                continue
            tp = coarse(cl['H_all'][c, c, :].astype(float))
            with np.errstate(invalid='ignore', divide='ignore'):
                q = np.where(w > 0, tp / w, 0.0)
            rows.append(dict(dataset=cl['dataset'], method=cl['method'], c=int(c), name=names[c],
                             concept=cmap.get(names[c].lower()), q=pav(q, w), w=w))
    return rows


def concept_transfer(rows, exclude_pv=True):
    """For every row with a concept: predict its curve as the mean of the SAME method's same-concept curves on the
    other datasets (concept), or of all that method's curves on the other datasets (pooled), or the identity."""
    out = []
    for t in rows:
        if t['concept'] is None:
            continue

        def src_ok(s):
            if s['method'] != t['method'] or s['dataset'] == t['dataset']:
                return False
            return not (exclude_pv and {s['dataset'], t['dataset']} == PV)
        src = [s for s in rows if src_ok(s)]
        same = [s for s in src if s['concept'] == t['concept']]
        if not same:
            continue
        qc = np.mean([s['q'] for s in same], 0)
        qp = np.mean([s['q'] for s in src], 0)
        qi = (np.arange(J) + 0.5) / J
        out.append(dict(dataset=t['dataset'], method=t['method'], c=t['c'], name=t['name'], concept=t['concept'],
                        n_src=len(same), src=sorted({s['dataset'] for s in same}),
                        err_concept=curve_err(qc, t['q'], t['w']), err_pooled=curve_err(qp, t['q'], t['w']),
                        err_identity=curve_err(qi, t['q'], t['w']), qc=qc, qp=qp))
    return out


def concept_gain(cells, tr):
    """Descriptive: thresholds from the transferred concept curve (zero target labels) on each cell's draws."""
    from amortcal import land_of
    by = {}
    for r in tr:
        by.setdefault((r['dataset'], r['method']), []).append(r)
    res = []
    for cl in cells:
        rs = by.get((cl['dataset'], cl['method']))
        if not rs:
            continue
        g = dict(concept=[], pooled=[])
        for Hev in cl['H_ev']:
            for arm in g:
                taus = np.full(cl['nc'], cl['tau'])
                for r in rs:
                    n = Hev[:, r['c'], :].sum(0).astype(float)
                    taus[r['c']] = tau_from_curve(r['qc'] if arm == 'concept' else r['qp'], n)
                g[arm].append(land_of(Hev, taus, cl['bg'], cl['real']))
        A, B = float(np.mean(cl['A_land'])), float(np.mean(cl['B_land']))
        res.append(dict(dataset=cl['dataset'], method=cl['method'], n_classes=len(rs), A=A, B=B,
                        concept=float(np.mean(g['concept'])), pooled=float(np.mean(g['pooled']))))
    return res


def summarise_concept(tr):
    if not tr:
        return dict(n=0)
    ec = np.array([r['err_concept'] for r in tr])
    ep = np.array([r['err_pooled'] for r in tr])
    ei = np.array([r['err_identity'] for r in tr])
    per = {}
    for k in sorted({r['concept'] for r in tr}):
        rk = [r for r in tr if r['concept'] == k]
        per[k] = dict(n=len(rk), concept=float(np.median([r['err_concept'] for r in rk])),
                      pooled=float(np.median([r['err_pooled'] for r in rk])))
    return dict(n=len(tr), med_concept=float(np.median(ec)), med_pooled=float(np.median(ep)),
                med_identity=float(np.median(ei)), frac_concept_better=float((ec < ep).mean()), per_concept=per)


def perm_ratios(rows, exclude_pv=True, n=N_PERM, seed=SEED):
    """The concept/pooled median-error ratio with each cell's concept labels shuffled among its own classes."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, r in enumerate(rows):
        if r['concept'] is not None:
            groups.setdefault((r['dataset'], r['method']), []).append(i)
    out = []
    for _ in range(n):
        rr = [dict(r) for r in rows]
        for idx in groups.values():
            for i, c in zip(idx, rng.permutation([rows[i]['concept'] for i in idx])):
                rr[i]['concept'] = c
        sm = summarise_concept(concept_transfer(rr, exclude_pv))
        out.append(sm['med_concept'] / sm['med_pooled'] if sm.get('n') else float('nan'))
    return np.array(out)


def names_from_records(fair_dir):
    out = {}
    for f in sorted(glob.glob(f'{fair_dir}/*.json')):
        r = json.loads(Path(f).read_text())
        out[(r['dataset'], r['name'])] = [str(x) for x in r['classes']]
    return out


def cmd_concept(a):
    cells = load_cells(a.cells)
    if not cells:
        raise SystemExit(f'⛔ no cells under {a.cells} (they are built by scripts/amortcal.py build)')
    names_of = names_from_records(a.fair_dir)
    miss = [(c['dataset'], c['method']) for c in cells if (c['dataset'], c['method']) not in names_of]
    if miss:
        raise SystemExit(f'⛔ cells with no fair record (class names unknown): {miss}')
    for c in cells:
        if len(names_of[(c['dataset'], c['method'])]) != c['nc']:
            raise SystemExit(f'⛔ {c["dataset"]}/{c["method"]}: {c["nc"]} classes in the cell, '
                             f'{len(names_of[(c["dataset"], c["method"])])} names in the record')
    out = dict(n_cells=len(cells))
    for tag, cmap, pv in (('primary', CONCEPT, True), ('with_pv', CONCEPT, False), ('extended', CONCEPT_EXT, True)):
        rows = curve_table(cells, names_of, cmap)
        tr = concept_transfer(rows, exclude_pv=pv)
        out[tag] = dict(summary=summarise_concept(tr),
                        targets=[{k: v for k, v in r.items() if k not in ('qc', 'qp')} for r in tr])
        if tag == 'primary':
            pr = perm_ratios(rows)
            s0 = out[tag]['summary']
            obs = s0['med_concept'] / s0['med_pooled'] if s0.get('n') else float('nan')
            out[tag]['perm'] = dict(n=N_PERM, ratio=obs, p5=float(np.nanpercentile(pr, 5)),
                                    p=float((1 + np.sum(pr <= obs)) / (1 + np.sum(np.isfinite(pr)))))
            out[tag]['gain'] = concept_gain(cells, tr)
            out[tag]['summary_sam3'] = summarise_concept([r for r in tr if r['method'] == METHOD])
        s = out[tag]['summary']
        print(f'  {tag}: {s.get("n", 0)} targets; median curve error concept {s.get("med_concept", float("nan")):.3f}'
              f' / pooled {s.get("med_pooled", float("nan")):.3f} / identity {s.get("med_identity", float("nan")):.3f}',
              flush=True)
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(out, indent=1))
    print('CONCEPT DONE')


# ============================================================================ S0-2/3: the per-pixel probe
def box_mean(a, r=R_BOX):
    """Mean over the (2r+1)^2 window, clipped at the tile edge (mean over the in-tile part)."""
    h, w = a.shape
    S = np.zeros((h + 1, w + 1))
    S[1:, 1:] = np.asarray(a, np.float64).cumsum(0).cumsum(1)
    y0, y1 = np.clip(np.arange(h) - r, 0, h), np.clip(np.arange(h) + r + 1, 0, h)
    x0, x1 = np.clip(np.arange(w) - r, 0, w), np.clip(np.arange(w) + r + 1, 0, w)
    tot = S[y1][:, x1] - S[y0][:, x1] - S[y1][:, x0] + S[y0][:, x0]
    return tot / ((y1 - y0)[:, None] * (x1 - x0)[None, :])


def features(L, spres, real):
    """L (nc, h, w) final scores on the evaluation grid; spres (n_views, nc) class presence. Label-free.
    Returns pred (h, w), s1 (h, w), F (h, w, 9) in the order of FEATS."""
    nc = L.shape[0]
    pred = L.argmax(0)
    s1 = np.take_along_axis(L, pred[None], 0)[0]
    Lm = L.copy()
    np.put_along_axis(Lm, pred[None], -np.inf, 0)
    s2 = Lm.max(0) if nc > 1 else np.zeros_like(s1)
    Lc = np.clip(L, 0, None)
    tot = Lc.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        P = Lc / tot
        ent = -np.where(P > 0, P * np.log(P), 0.0).sum(0) / math.log(max(nc, 2))
    ent = np.where(tot > 0, ent, 1.0)
    pres = np.nanmax(np.asarray(spres, np.float64), 0)
    pres_win = pres[pred]
    pmr = np.full(s1.shape, float(np.max(pres[real])))
    same = np.zeros(s1.shape)
    for c in range(nc):
        m = pred == c
        if m.any():
            same[m] = box_mean(m.astype(np.float64))[m]
    F = np.stack([s1, s2, s1 - s2, ent, pres_win, pmr, box_mean(s1), same, box_mean(s1 - s2)], -1)
    return pred, s1, F


def expand(F, consts, which):
    """Linear terms, all squares and pairwise products of the chosen base features, plus the two per-dataset
    constants (log #classes, published tau)."""
    B = np.asarray(F, np.float64)[:, which]
    iu = np.triu_indices(B.shape[1])
    Q = B[:, iu[0]] * B[:, iu[1]]
    C = np.broadcast_to(np.asarray(consts, np.float64), (len(B), 2))
    return np.concatenate([B, Q, C], 1).astype(np.float32)


class Logit:
    """Weighted ridge logistic regression by Newton (IRLS); columns standardised on the training set."""

    def __init__(self, X, y, w, lam=LAM, iters=40, chunk=200_000):
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float64)
        w = np.asarray(w, np.float64)
        w = w * (len(w) / w.sum())
        self.mu = (X.astype(np.float64) * w[:, None]).sum(0) / w.sum()
        var = ((X.astype(np.float64) - self.mu) ** 2 * w[:, None]).sum(0) / w.sum()
        self.sd = np.sqrt(var)
        self.sd[self.sd < 1e-9] = np.inf          # a constant column (e.g. tau in-domain) carries nothing
        d = X.shape[1] + 1
        R = lam * np.eye(d)
        R[-1, -1] = 0.0
        beta = np.zeros(d)
        for it in range(iters):
            g = R @ beta
            Hm = R.copy()
            for s in range(0, len(X), chunk):
                Z = self._z(X[s:s + chunk])
                p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
                ws = w[s:s + chunk]
                g += Z.T @ (ws * (p - y[s:s + chunk]))
                Hm += (Z * (ws * p * (1 - p))[:, None]).T @ Z
            step = np.linalg.solve(Hm, g)
            beta -= step
            if np.max(np.abs(step)) < 1e-7:
                break
        self.beta, self.iters = beta, it + 1

    def _z(self, X):
        Z = (np.asarray(X, np.float64) - self.mu) / self.sd
        return np.c_[Z, np.ones(len(Z))]

    def __call__(self, X, chunk=500_000):
        out = np.empty(len(X))
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = 1 / (1 + np.exp(-np.clip(self._z(X[s:s + chunk]) @ self.beta, -30, 30)))
        return out


def auc_from_hist(h):
    """h (bins, 2): counts of wrong (col 0) and correct (col 1) pixels per score bin; ties count one half."""
    neg, pos = h[:, 0].astype(float), h[:, 1].astype(float)
    if pos.sum() == 0 or neg.sum() == 0:
        return float('nan')
    above = np.concatenate([np.cumsum(pos[::-1])[::-1][1:], [0.0]])
    return float((neg * (above + 0.5 * pos)).sum() / (pos.sum() * neg.sum()))


def perfect_confusion(H, bg):
    """Every wrongly-won real pixel abstains to the catch-all, every correct one is kept: the abstention ceiling."""
    nc = H.shape[0]
    C2 = H.sum(2)
    C = np.zeros((nc, max(nc, bg + 1)), np.int64)
    for p in range(nc):
        if p == bg:
            C[:, bg] += C2[:, p]
            continue
        C[p, p] += C2[p, p]
        off = C2[:, p].copy()
        off[p] = 0
        C[:, bg] += off
    return C


def both(C, real):
    from tau_oracle import per_class_iou
    v = per_class_iou(C)
    return float(np.nanmean(v[real])), float(np.nanmean(v))


def resolve_cache(rec, alt_root, ds):
    cache = Path(rec['cache']).expanduser()
    if not cache.is_dir() and alt_root:
        for root in str(alt_root).split(':'):
            alt = Path(root).expanduser() / f'{ds}_{rec["name"]}' / 'cache'
            if alt.is_dir():
                return alt
    return cache if cache.is_dir() else None


def dataset_setup(ds, fair_dir, alt_root):
    """The record, the cache, every tile and the recorded draws' evaluation tiles (gate V0: digests)."""
    from fair_eval import cache_stride, digest, draw_split, stems_of
    import labels
    rec = json.loads((Path(fair_dir) / f'{ds}_{METHOD}.json').read_text())
    cache = resolve_cache(rec, alt_root, ds)
    if cache is None:
        raise SystemExit(f'⛔ {ds}: no cache at {rec["cache"]} (or under {alt_root})')
    LB = labels.from_cache(str(cache))
    nc, bg = LB.n, LB.bg - 1
    if bg != rec['bg'] or nc != len(rec['classes']):
        raise SystemExit(f'⛔ {ds}: cache has {nc} classes / catch-all {bg}; record {len(rec["classes"])} / {rec["bg"]}')
    cs = cache_stride(str(cache))
    if rec['grid_stride'] % cs:
        raise SystemExit(f'⛔ {ds}: grid {rec["grid_stride"]} not a multiple of the cache stride {cs}')
    files = stems_of(str(cache), rec['split'].get('exclude_re'))
    stems = sorted(files)
    ev_files = {s: None for s in stems}
    sep = bool(rec['split'].get('separate_cal'))
    sp = SimpleNamespace(calib=rec['calib'], **{k: rec['split'].get(k) for k in
                                               ('stratify_re', 'group_re', 'group_block')})
    sp.group_block = sp.group_block or 0
    evs = []
    for srec in rec['seeds']:
        if sep:
            ev = sorted(ev_files)                 # draw_split, separate calibration cache: every evaluation tile
        else:
            cal, ev, _ = draw_split(ev_files, ev_files, True, sp, srec['seed'])
            if digest(cal) != srec['cal_digest']:
                raise SystemExit(f'⛔ V0: {ds} seed {srec["seed"]}: calibration digest differs from the record')
        if digest(ev) != srec['ev_digest']:
            raise SystemExit(f'⛔ V0: {ds} seed {srec["seed"]}: evaluation digest differs from the record')
        evs.append(set(ev))
    return dict(rec=rec, cache=str(cache), files=files, stems=stems, nc=nc, bg=bg, real=list(rec['real']),
                tau=float(rec['tau']), k=rec['grid_stride'] // cs, evs=evs,
                consts=[math.log(nc), float(rec['tau'])])


def load_tile_full(f, k, nc):
    from fair_eval import load_tile
    L, gt = load_tile(f, k)
    with np.load(f) as z:
        if 'spres' not in z.files:
            raise SystemExit(f'⛔ G-pres: {Path(f).name} has no spres')
        sp = np.asarray(z['spres'], np.float64)
    if sp.ndim != 2 or sp.shape[1] != nc or not np.all(np.isfinite(np.nanmax(sp, 0))):
        raise SystemExit(f'⛔ G-pres: {Path(f).name}: presence missing or not finite for some class '
                         f'(shape {sp.shape}); the segmentor was not instrumented for this cache')
    return L, gt, sp


def cmd_sample(S, ds, work):
    """Pass 1: PER_DS training pixels per dataset, spread evenly over its tiles; seeded per (dataset, tile)."""
    dst = Path(work) / f'samples_{ds}.npz'
    if dst.exists():
        return
    per = int(math.ceil(PER_DS / len(S['stems'])))
    Fs, ys = [], []
    isreal = np.isin(np.arange(S['nc']), S['real'])
    for i, s in enumerate(S['stems']):
        L, gt, sp = load_tile_full(S['files'][s], S['k'], S['nc'])
        pred, _, F = features(L, sp, S['real'])
        el = np.flatnonzero(((gt > 0) & isreal[pred]).ravel())
        if len(el) == 0:
            continue
        rng = np.random.default_rng([SEED, int(hashlib.sha1(ds.encode()).hexdigest()[:8], 16), i])
        pick = rng.choice(el, min(per, len(el)), replace=False)
        Fs.append(F.reshape(-1, F.shape[-1])[pick].astype(np.float32))
        ys.append((pred.ravel()[pick] == gt.ravel()[pick] - 1).astype(np.int8))
        if (i + 1) % 500 == 0:
            print(f'    sample {ds}: {i + 1}/{len(S["stems"])}', flush=True)
    np.savez_compressed(dst, F=np.concatenate(Fs), y=np.concatenate(ys), consts=np.array(S['consts']))
    print(f'  sampled {ds}: {sum(len(y) for y in ys)} pixels, {np.mean(np.concatenate(ys)):.3f} correct', flush=True)


def train(work, use, which):
    Xs, ys, ws = [], [], []
    for ds in use:
        z = np.load(Path(work) / f'samples_{ds}.npz')
        X = expand(z['F'], z['consts'], which)
        Xs.append(X)
        ys.append(z['y'].astype(np.float64))
        ws.append(np.full(len(X), 1.0 / len(X)))           # every training dataset carries equal weight
    return Logit(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws))


def cmd_eval(S, ds, work, dsets):
    """Pass 2 for one held-out dataset: histograms of the top score and of each probe's p(correct), per draw."""
    from resolve_test import tile_hist
    from tau_cv import fit as fit_tau
    dst = Path(work) / f'probe_{ds}.json'
    if dst.exists():
        return json.loads(dst.read_text())
    others = [d for d in dsets if d != ds]
    models = {'lodo_PL': (train(work, others, SETS['PL']), SETS['PL']),
              'lodo_P': (train(work, others, SETS['P']), SETS['P']),
              'in_PL': (train(work, [ds], SETS['PL']), SETS['PL'])}
    nc, bg, real = S['nc'], S['bg'], S['real']
    isreal = np.isin(np.arange(nc), real)
    keys = ['s1'] + list(models)
    Hd = [{k: np.zeros((nc, nc, NB), np.int64) for k in keys} for _ in S['evs']]
    Ha = {k: np.zeros((nc, AUC_BINS, 2), np.int64) for k in keys}
    for i, s in enumerate(S['stems']):
        L, gt, sp = load_tile_full(S['files'][s], S['k'], nc)
        pred, s1, F = features(L, sp, real)
        m = gt > 0
        g, pr = gt[m] - 1, pred[m]
        Hs, _ = tile_hist(L, gt)
        mine = np.bincount(g * nc + pr, minlength=nc * nc).reshape(nc, nc)
        if not np.array_equal(mine, Hs.sum(2)):
            raise SystemExit(f'⛔ G-hist: {ds}/{s}: our argmax disagrees with tile_hist')
        sc = {'s1': s1[m]}
        Xm = F[m]
        for k, (mod, which) in models.items():
            p = mod(expand(Xm, S['consts'], which))
            sc[k] = np.where(isreal[pr], p, 1.0)
        tile_H = {'s1': Hs}
        for k in models:
            b = np.clip((sc[k] * NB).astype(np.int64), 0, NB - 1)
            tile_H[k] = np.bincount((g * nc + pr) * NB + b, minlength=nc * nc * NB).reshape(nc, nc, NB)
        for di, ev in enumerate(S['evs']):
            if s in ev:
                for k in keys:
                    Hd[di][k] += tile_H[k]
        e = isreal[pr]
        y = (pr == g)[e].astype(np.int64)
        for k in keys:
            b = np.clip((sc[k][e] * AUC_BINS).astype(np.int64), 0, AUC_BINS - 1)
            Ha[k] += np.bincount((pr[e] * AUC_BINS + b) * 2 + y, minlength=nc * AUC_BINS * 2).reshape(nc, AUC_BINS, 2)
        if (i + 1) % 500 == 0:
            print(f'    eval {ds}: {i + 1}/{len(S["stems"])}', flush=True)
    from tau_oracle import confusion_at
    ident = (np.arange(J) + 0.5) / J
    draws = []
    for di, srec in enumerate(S['rec']['seeds']):
        H = Hd[di]
        A_land, A_full = both(confusion_at(H['s1'], np.full(nc, S['tau']), bg, NB), real)
        if abs(A_land - srec['A_land']) > VA_TOL:
            raise SystemExit(f'⛔ VA: {ds} seed {srec["seed"]}: A_land {A_land:.3f} vs record {srec["A_land"]:.3f}')
        r = dict(seed=srec['seed'], A_rec=srec['A_land'], B_rec=srec['B_land'], A=A_land, A_full=A_full)
        for k in keys:
            t = fit_tau(H[k], bg, NB, rounds=3, objective='real')
            r[f'O_{k}'], r[f'O_{k}_full'] = both(confusion_at(H[k], t, bg, NB), real)
        for k in ('s1', 'lodo_PL'):
            t = np.zeros(nc)
            for c in real:
                t[c] = tau_from_curve(ident, H[k][:, c, :].sum(0).astype(float))
            r[f'Z_{k}'], r[f'Z_{k}_full'] = both(confusion_at(H[k], t, bg, NB), real)
        r['W'], r['W_full'] = both(perfect_confusion(H['s1'], bg), real)
        draws.append(r)
    auc = {}
    for c in real:
        h = Ha['s1'][c]
        if h[:, 1].sum() >= AUC_MIN and h[:, 0].sum() >= AUC_MIN:
            auc[S['rec']['classes'][c]] = {k: auc_from_hist(Ha[k][c]) for k in keys}
    out = dict(dataset=ds, n_tiles=len(S['stems']), n_ev=[len(e) for e in S['evs']], draws=draws, auc=auc,
               iters={k: m[0].iters for k, m in models.items()},
               coef_lodo_PL=models['lodo_PL'][0].beta.tolist())
    dst.write_text(json.dumps(out, indent=1))
    print(f'  {ds}: A {np.mean([d["A"] for d in draws]):.2f} | O_s1 {np.mean([d["O_s1"] for d in draws]):.2f} | '
          f'O_in {np.mean([d["O_in_PL"] for d in draws]):.2f} | O_lodo {np.mean([d["O_lodo_PL"] for d in draws]):.2f}'
          f' | Z {np.mean([d["Z_lodo_PL"] for d in draws]):.2f} | W {np.mean([d["W"] for d in draws]):.2f}', flush=True)
    return out


def cmd_check(a):
    """One-minute pre-flight on the workstation: records, caches, draws (V0), and presence on sampled tiles."""
    for ds in a.datasets.split(','):
        S = dataset_setup(ds, a.fair_dir, a.alt_root)
        st = S['stems']
        for s in sorted({st[0], st[len(st) // 2], st[-1]}):
            L, gt, sp = load_tile_full(S['files'][s], S['k'], S['nc'])
        print(f'  ✅ {ds}: {S["cache"]}, {len(st)} tiles, grid k={S["k"]}, ev {[len(e) for e in S["evs"]]}, '
              f'logits {tuple(L.shape)}, spres {tuple(sp.shape)} finite', flush=True)
    cells = sorted(Path(a.cells).expanduser().glob('*.npz'))
    print(f'  {"✅" if len(cells) == 49 else "⛔"} {len(cells)} amortcal cells under {a.cells} (49 recorded)')
    if len(cells) != 49:
        raise SystemExit('⛔ the concept test needs the 49 recorded cells (scripts/amortcal.py build)')
    print('STAGE0-CHECK PASS')


def cmd_probe(a):
    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    dsets = a.datasets.split(',')
    setups = {}
    for ds in dsets:
        setups[ds] = dataset_setup(ds, a.fair_dir, a.alt_root)
        print(f'  {ds}: {len(setups[ds]["stems"])} tiles, grid k={setups[ds]["k"]}, ev {[len(e) for e in setups[ds]["evs"]]}'
              f' (V0 ok)', flush=True)
    for ds in dsets:
        cmd_sample(setups[ds], ds, work)
    res = {ds: cmd_eval(setups[ds], ds, work, dsets) for ds in dsets}
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(dict(per=res, datasets=dsets, per_ds=PER_DS, r_box=R_BOX,
                                                         feats=FEATS, lam=LAM), indent=1))
    print('PROBE DONE')


# ============================================================================ score (from the prediction list)
def mean_of(d, k):
    return float(np.mean([x[k] for x in d['draws']]))


def dauc(d, k):
    v = [x[k] - x['s1'] for x in d['auc'].values()]
    return float(np.mean(v)) if v else float('nan')


def predictions(C, P):
    ds = P['datasets']
    per = P['per']
    s = C['primary']['summary']
    c1 = {d: mean_of(per[d], 'O_in_PL') - mean_of(per[d], 'O_s1') for d in ds}
    c2 = {d: mean_of(per[d], 'O_lodo_PL') - mean_of(per[d], 'O_s1') for d in ds}
    s2 = {d: dauc(per[d], 'lodo_PL') for d in ds}
    zg = {d: mean_of(per[d], 'Z_lodo_PL') - mean_of(per[d], 'A_rec') for d in ds}
    lab = {d: mean_of(per[d], 'B_rec') - mean_of(per[d], 'A_rec') for d in ds}
    fmt = lambda v: ', '.join(f'{d} {x:+.2f}' for d, x in v.items())  # noqa: E731
    fmt3 = lambda v: ', '.join(f'{d} {x:+.3f}' for d, x in v.items())  # noqa: E731
    pm = C['primary'].get('perm', {})
    s1_ok = (s.get('n', 0) > 0 and s['med_concept'] <= 0.10 and s['med_concept'] <= 0.75 * s['med_pooled']
             and pm.get('ratio', 1) <= pm.get('p5', -1))
    return [
        ('S1', '⭐', 'the class concept carries the curve across sensors: median concept-curve error ≤ 0.10 AND ≤ 0.75 × '
         'the pooled-curve error AND the ratio below the 5th percentile of 200 within-cell concept shuffles (same '
         'method, Potsdam↔Vaihingen pairs excluded)',
         (f'{s["n"]} targets; concept {s["med_concept"]:.3f}, pooled {s["med_pooled"]:.3f} '
          f'(0.75 × = {0.75 * s["med_pooled"]:.3f}), identity {s["med_identity"]:.3f}; ratio {pm.get("ratio", float("nan")):.2f}'
          f' vs shuffle p5 {pm.get("p5", float("nan")):.2f} (p = {pm.get("p", float("nan")):.3f})') if s.get('n') else 'no targets',
         s1_ok),
        ('C1', '⭐', 'there is room above the peeking per-class threshold: in-domain probe O_in − O_s1 ≥ +1.0 on ≥ 3 of 5',
         fmt(c1), sum(v >= 1.0 for v in c1.values()) >= 3),
        ('C2', '', 'the room transfers: leave-one-dataset-out probe O_lodo − O_s1 ≥ +1.0 on ≥ 3 of 5',
         fmt(c2), sum(v >= 1.0 for v in c2.values()) >= 3),
        ('S2', '', 'the features separate right from wrong beyond the top score: within-class ΔAUC (LODO probe − s1) '
         '≥ +0.03 on ≥ 3 of 5', fmt3(s2), sum(v >= 0.03 for v in s2.values()) >= 3),
        ('Z', '', 'zero target labels beat the published τ: Z − A > 0 on ≥ 4 of 5 AND median ≥ 0.5 × median(B − A)',
         fmt(zg) + f'; median {np.median(list(zg.values())):+.2f} vs {0.5 * np.median(list(lab.values())):+.2f}',
         sum(v > 0 for v in zg.values()) >= 4 and np.median(list(zg.values())) >= 0.5 * np.median(list(lab.values()))),
    ]


def branch(ok):
    L = []
    if not ok['C1']:
        L.append('C1 ⛔: a decision layer on SAM 3\'s score maps has no room even in-domain with peeking thresholds. '
                 'Stage 1 on score maps is CLOSED. A revival needs image features and its own pre-registered ceiling.')
    elif not ok['C2']:
        L.append('C1 ✅ C2 ⛔: room exists in-domain but does not transfer. Stage 1 would be few-label; it must first '
                 'beat lever 1 at equal labels under its own pre-registration. No zero-label claim.')
    else:
        L.append('C1 ✅ C2 ✅: next, the Stage 1 pre-registration: a small trained layer on the score maps, leave one '
                 'dataset out, unseen-class hold-out, label curve, cost row.')
    L.append('S1 ✅: the class-name embedding goes into Stage 1.' if ok['S1'] else
             'S1 ⛔: the class concept does not carry calibration across sensors; Stage 1 cannot rely on the class name '
             'for it.')
    L.append('Z ✅: a zero-label candidate; it gets its own pre-registration with the logit-adjustment comparison.'
             if ok['Z'] else 'Z ⛔: label-free calibration stays closed, now also for per-pixel probes.')
    return L


def cmd_score(a):
    d = Path(a.dir).expanduser()
    C = json.loads((d / 'concept.json').read_text())
    P = json.loads((d / 'probe.json').read_text())
    pr = predictions(C, P)
    ok = {k: o for k, _, _, _, o in pr}
    L = ['# Stage 0 ceiling checks: scorecard (prereg/predict_stage0_ceiling.md)', '',
         'Generated by `scripts/stage0_ceiling.py score` from the prediction list. SegEarth-OV3 caches for the probe; '
         'all amortcal cells for the concept test. mIoU is land-cover (real-class) unless marked full.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += [f'| {k} | {st} | {p} | {m} | {"✅" if o else "⛔"} |' for k, st, p, m, o in pr]
    L += ['', '**Branches:**', ''] + [f'- {b}' for b in branch(ok)]
    L += ['', '## Probe, per dataset (mean of the three recorded draws)', '',
          '| dataset | A rec | A ours | B rec | O_s1 | O_in | O_lodo | O_lodo (P only) | Z_s1 | Z_lodo | W (perfect abstention) |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for ds in P['datasets']:
        p = P['per'][ds]
        L.append(f'| {ds} | ' + ' | '.join(f'{mean_of(p, k):.2f}' for k in
                 ('A_rec', 'A', 'B_rec', 'O_s1', 'O_in_PL', 'O_lodo_PL', 'O_lodo_P', 'Z_s1', 'Z_lodo_PL', 'W')) + ' |')
    L += ['', 'Full mIoU (catch-all included; DLRSD has none, so full = real-class there):', '',
          '| dataset | A | O_s1 | O_in | O_lodo | Z_lodo | W |', '|---|---|---|---|---|---|---|']
    for ds in P['datasets']:
        p = P['per'][ds]
        L.append(f'| {ds} | ' + ' | '.join(f'{mean_of(p, k):.2f}' for k in
                 ('A_full', 'O_s1_full', 'O_in_PL_full', 'O_lodo_PL_full', 'Z_lodo_PL_full', 'W_full')) + ' |')
    L += ['', '## Within-class AUC (winning pixels, correct vs wrong; all tiles of the held-out dataset)', '',
          '| dataset | class | s1 | LODO probe | LODO probe (P only) | in-domain probe |', '|---|---|---|---|---|---|']
    for ds in P['datasets']:
        for c, v in P['per'][ds]['auc'].items():
            L.append(f'| {ds} | {c} | {v["s1"]:.3f} | {v["lodo_PL"]:.3f} | {v["lodo_P"]:.3f} | {v["in_PL"]:.3f} |')
    L += ['', '## Concept transfer of the curve (S1)', '', '| run | targets | concept | pooled | identity | concept better |',
          '|---|---|---|---|---|---|']
    for tag in ('primary', 'with_pv', 'extended'):
        s = C[tag]['summary']
        if s.get('n'):
            L.append(f'| {tag} | {s["n"]} | {s["med_concept"]:.3f} | {s["med_pooled"]:.3f} | {s["med_identity"]:.3f} '
                     f'| {100 * s["frac_concept_better"]:.0f}% |')
    s3 = C['primary'].get('summary_sam3', {})
    if s3.get('n'):
        L.append(f'| primary, SegEarth-OV3 only | {s3["n"]} | {s3["med_concept"]:.3f} | {s3["med_pooled"]:.3f} | '
                 f'{s3["med_identity"]:.3f} | {100 * s3["frac_concept_better"]:.0f}% |')
    L += ['', 'Per concept (primary, medians):', '', '| concept | targets | concept | pooled |', '|---|---|---|---|']
    for k, v in C['primary']['summary'].get('per_concept', {}).items():
        L.append(f'| {k} | {v["n"]} | {v["concept"]:.3f} | {v["pooled"]:.3f} |')
    g = C['primary'].get('gain', [])
    if g:
        gc = np.array([r['concept'] - r['A'] for r in g])
        gp = np.array([r['pooled'] - r['A'] for r in g])
        gl = np.array([r['B'] - r['A'] for r in g])
        L += ['', f'Descriptive: thresholds from the transferred concept curve on {len(g)} cells: gain over A median '
              f'{np.median(gc):+.2f} (positive on {int((gc > 0).sum())}), pooled curve {np.median(gp):+.2f}, '
              f'labelled lever 1 {np.median(gl):+.2f}.']
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().write_text(txt)


# ============================================================================ self-test (synthetic)
def synth_records(root, rng, beta, sink_ds='d5', tiles=40, side=64):
    """Five fake datasets as --cache-full caches plus fair records. A pixel's correctness depends on its top score
    and, with weight beta, on the presence of its winning class: beta = 0 is the null (s1 carries everything)."""
    from fair_eval import digest, draw_split
    fair = Path(root) / 'fair'
    fair.mkdir(parents=True, exist_ok=True)
    nc = 4
    for di, ds in enumerate(['d1', 'd2', 'd3', 'd4', 'd5']):
        sink = ds == sink_ds
        classes = ['a', 'b', 'c', 'd'] if sink else ['background', 'a', 'b', 'c']
        bg = 4 if sink else 0
        real = list(range(4)) if sink else [1, 2, 3]
        cache = Path(root) / ds / 'cache'
        cache.mkdir(parents=True, exist_ok=True)
        (cache / '_meta.json').write_text(json.dumps(dict(stride=1, bg_idx=bg)))
        tau = 0.3
        pix = []
        for t in range(tiles):
            L = rng.uniform(0, 1, (nc, side, side)) ** 2
            pres = rng.uniform(0.05, 1.0, nc)
            pred = L.argmax(0)
            s1 = L.max(0)
            logit = (s1 - 0.4) / 0.12 + beta * (pres[pred] - 0.5) / 0.12
            correct = rng.uniform(0, 1, s1.shape) < 1 / (1 + np.exp(-logit))
            other = (pred + rng.integers(1, nc, s1.shape)) % nc
            gt = np.where(correct, pred, other) + 1
            gt[rng.uniform(0, 1, gt.shape) < 0.03] = 0                       # some no-data
            L16 = L.astype(np.float16)
            np.savez_compressed(cache / f'{ds}_t{t:03d}.npz', logits=L16, gt=gt.astype(np.uint8),
                                spres=pres[None].astype(np.float32), classes=np.array(classes),
                                conf=L16.max(0), pred=L16.argmax(0).astype(np.uint8))
            pix.append((f'{ds}_t{t:03d}', L16.astype(np.float32)[:, ::2, ::2], gt[::2, ::2]))
        split = dict(group_re=None, group_block=0, stratify_re=None, exclude_re=None, separate_cal=False)
        stems = sorted(p[0] for p in pix)
        files = {s: None for s in stems}
        sp = SimpleNamespace(calib=10, stratify_re=None, group_re=None, group_block=0)
        seeds = []
        for seed in range(3):
            cal, ev, _ = draw_split(files, files, True, sp, seed)
            # brute-force A on the evaluation tiles: an independent per-pixel computation of the segmentor's rule
            inter, union = np.zeros(nc), np.zeros(nc)
            for s, L, gt in pix:
                if s not in ev:
                    continue
                m = gt > 0
                pr, cf = L.argmax(0)[m], L.max(0)[m]
                b = np.clip((cf * NB).astype(int), 0, NB - 1)
                fin = np.where((pr != bg) & (b >= int(np.rint(tau * NB))), pr, bg)
                g = gt[m] - 1
                for c in range(nc):
                    inter[c] += np.sum((g == c) & (fin == c))
                    union[c] += np.sum((g == c) | (fin == c))
            A = float(np.nanmean(100 * inter[real] / np.maximum(union[real], 1)))
            seeds.append(dict(seed=seed, cal_digest=digest(cal), ev_digest=digest(ev), A_land=A, B_land=A + 1.0))
        rec = dict(name=METHOD, dataset=ds, tau=tau, classes=classes, bg=bg, real=real, calib=10, objective='real',
                   split=split, cache=str(cache), cal_cache=None, grid_stride=2, seeds=seeds)
        (fair / f'{ds}_{METHOD}.json').write_text(json.dumps(rec))
    return str(fair)


def synth_cells(rng, linked, n_methods=2):
    """amortcal-style cells whose curve midpoint is set by the class CONCEPT (linked) or drawn per cell."""
    cells, names_of = [], {}
    concepts = {'building': 0.35, 'road': 0.5, 'tree': 0.65, 'car': 0.8}
    dsn = ['potsdam', 'vaihingen', 'loveda', 'uavid', 'dlrsd']
    bins = (np.arange(NB) + 0.5) / NB
    for ds in dsn:
        for mth in [f'm{i}' for i in range(n_methods)]:
            names = ['clutter', 'building', 'road', 'tree', 'car']
            nc = len(names)
            H = np.zeros((nc, nc, NB), np.int64)
            for c in range(1, nc):
                loc = rng.uniform(0.3, 0.7)
                dens = np.exp(-0.5 * ((bins - loc) / 0.15) ** 2)
                mid = concepts[names[c]] if linked else rng.uniform(0.2, 0.9)
                q = 1 / (1 + np.exp(-(bins - mid) / 0.05))
                cnt = rng.poisson(dens / dens.sum() * 200000)
                tp = rng.binomial(cnt, q)
                H[c, c] += tp
                H[0, c] += cnt - tp
            cells.append(dict(dataset=ds, method=mth, nc=nc, bg=0, real=[1, 2, 3, 4], tau=0.5, H_all=H, H_ev=[H],
                              A_land=[0.0], B_land=[0.0]))
            names_of[(ds, mth)] = names
    return cells, names_of


def selftest(a):
    global PER_DS, AUC_MIN
    ok = []
    check = check_printer(ok)
    rng = np.random.default_rng(0)
    # box mean
    x = rng.uniform(0, 1, (13, 17))
    bf = np.array([[x[max(i - 4, 0):i + 5, max(j - 4, 0):j + 5].mean() for j in range(17)] for i in range(13)])
    check(np.allclose(box_mean(x), bf), 'box_mean equals the brute-force 9x9 mean at the edges and inside')
    # features
    L = rng.uniform(0, 1, (5, 11, 9)).astype(np.float32)
    sp = rng.uniform(0, 1, (2, 5))
    pred, s1, F = features(L, sp, [1, 2, 3, 4])
    srt = np.sort(L, 0)
    P = L / L.sum(0)
    ent = -(P * np.log(P)).sum(0) / np.log(5)
    same_bf = np.array([[np.mean(pred[max(i - 4, 0):i + 5, max(j - 4, 0):j + 5] == pred[i, j]) for j in range(9)]
                        for i in range(11)])
    pres = sp.max(0)
    check(np.allclose(F[..., 0], srt[-1]) and np.allclose(F[..., 1], srt[-2]) and np.allclose(F[..., 3], ent)
          and np.allclose(F[..., 4], pres[pred]) and np.allclose(F[..., 5], pres[1:].max())
          and np.allclose(F[..., 7], same_bf),
          'features: top-2, entropy, winner presence (max over views), max real presence, same-argmax share')
    # expansion
    E = expand(F.reshape(-1, 9)[:3], [1.0, 0.3], SETS['PL'])
    check(E.shape == (3, 9 + 45 + 2) and np.allclose(E[:, 9], F.reshape(-1, 9)[:3, 0] ** 2, atol=1e-6),
          f'quadratic expansion: {E.shape[1]} columns for the 9-feature set')
    # logistic regression recovers a known model
    X = rng.normal(0, 1, (60000, 3)).astype(np.float32)
    bt = np.array([1.5, -2.0, 0.5])
    y = (rng.uniform(0, 1, 60000) < 1 / (1 + np.exp(-(X @ bt + 0.3)))).astype(float)
    m = Logit(X, y, np.ones(len(y)))
    b0 = m.beta[3] - float((m.beta[:3] * m.mu / m.sd).sum())
    check(np.allclose(m.beta[:3] / m.sd, bt, atol=0.08) and abs(b0 - 0.3) < 0.08,
          f'IRLS recovers known coefficients ({np.round(m.beta[:3] / m.sd, 2).tolist()} vs {bt.tolist()})')
    # AUC from histograms equals the exact rank AUC
    sc = rng.uniform(0, 1, 5000)
    yy = rng.uniform(0, 1, 5000) < sc
    pos, neg = sc[yy], sc[~yy]
    exact = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    h = np.zeros((AUC_BINS, 2))
    np.add.at(h, (np.clip((sc * AUC_BINS).astype(int), 0, AUC_BINS - 1), yy.astype(int)), 1)
    check(abs(auc_from_hist(h) - exact) < 2e-3, f'histogram AUC {auc_from_hist(h):.4f} vs exact {exact:.4f}')
    # perfect abstention dominates every threshold
    from tau_oracle import confusion_at
    Hs = rng.integers(0, 50, (4, 4, NB))
    W = both(perfect_confusion(Hs, 0), [1, 2, 3])[0]
    best = max(both(confusion_at(Hs, np.full(4, t), 0, NB), [1, 2, 3])[0] for t in np.linspace(0, 1, 21))
    check(W >= best - 1e-9, f'perfect abstention {W:.2f} ≥ best global threshold {best:.2f}')

    # S0-1 on synthetic cells
    for linked in (True, False):
        cells, names_of = synth_cells(np.random.default_rng(5), linked)
        tr = concept_transfer(curve_table(cells, names_of, CONCEPT), exclude_pv=True)
        s = summarise_concept(tr)
        if linked:
            rows = curve_table(cells, names_of, CONCEPT)
            pr = perm_ratios(rows, n=50)
            ratio = s['med_concept'] / s['med_pooled']
            check(s['med_concept'] < 0.5 * s['med_pooled'] and s['med_concept'] < 0.05 and ratio < np.percentile(pr, 5),
                  f'concept transfer finds a concept-carried curve (concept {s["med_concept"]:.3f}, '
                  f'pooled {s["med_pooled"]:.3f}; ratio {ratio:.2f} < shuffle p5 {np.percentile(pr, 5):.2f})')
            check(not any(r['dataset'] in PV and (PV - {r['dataset']}) & set(r['src']) for r in tr),
                  'Potsdam↔Vaihingen pairs are excluded in the primary run')
            check(all(r['n_src'] == 4 for r in tr if r['dataset'] not in PV)
                  and all(r['n_src'] == 3 for r in tr if r['dataset'] in PV) and len(tr) == 5 * 2 * 4,
                  'sources: the same method on the other datasets (4, or 3 for an ISPRS target), 40 targets')
        else:
            # one small draw is noisy; five draws of six methods each
            sm = [summarise_concept(concept_transfer(curve_table(*synth_cells(np.random.default_rng(20 + i), False, 6),
                                                                 CONCEPT), exclude_pv=True)) for i in range(5)]
            ratio = np.mean([x['med_concept'] / x['med_pooled'] for x in sm])
            rows0 = curve_table(*synth_cells(np.random.default_rng(20), False, 6), CONCEPT)
            s0 = summarise_concept(concept_transfer(rows0, exclude_pv=True))
            pr0 = perm_ratios(rows0, n=50)
            r0 = s0['med_concept'] / s0['med_pooled']
            check(ratio > 0.85 and r0 > np.percentile(pr0, 5),
                  f'no false signal when curves are per cell (concept / pooled error {ratio:.2f} over 5 draws; '
                  f'one draw {r0:.2f} is not below its shuffle p5 {np.percentile(pr0, 5):.2f})')

    # S0-2/3 end to end on fake caches (real code path: records, digests, load_tile, tile_hist, draws, VA)
    keep = (PER_DS, AUC_MIN)
    PER_DS, AUC_MIN = 20000, 200
    res = {}
    try:
        for beta in (2.0, 0.0):
            root = Path(tempfile.mkdtemp(prefix='stage0_'))
            try:
                fair = synth_records(root, np.random.default_rng(11), beta)
                ns = SimpleNamespace(work=str(root / 'work'), json=str(root / 'probe.json'), fair_dir=fair,
                                     alt_root=None, datasets='d1,d2,d3,d4,d5')
                cmd_probe(ns)
                res[beta] = json.loads(Path(ns.json).read_text())
            finally:
                shutil.rmtree(root, ignore_errors=True)
    finally:
        PER_DS, AUC_MIN = keep
    lk, nl = res[2.0]['per'], res[0.0]['per']
    va = all(abs(d['A'] - d['A_rec']) < 1e-6 for p in list(lk.values()) + list(nl.values()) for d in p['draws'])
    check(va, 'gate VA: our histogram path reproduces a brute-force per-pixel A on every draw (incl. a sink dataset)')
    da_l = [dauc(lk[d], 'lodo_PL') for d in lk]
    da_n = [dauc(nl[d], 'lodo_PL') for d in nl]
    check(min(da_l) > 0.03, f'presence-linked correctness: LODO ΔAUC > 0.03 on all 5 ({np.round(da_l, 3).tolist()})')
    check(max(abs(v) for v in da_n) < 0.01, f'null (s1 carries everything): |ΔAUC| < 0.01 ({np.round(da_n, 3).tolist()})')
    gl = [mean_of(lk[d], 'O_lodo_PL') - mean_of(lk[d], 'O_s1') for d in lk]
    gn = [mean_of(nl[d], 'O_lodo_PL') - mean_of(nl[d], 'O_s1') for d in nl]
    check(min(gl) > 1.0 and max(gn) < 0.5,
          f'oracle-threshold room: linked {np.round(gl, 2).tolist()} > 1.0, null {np.round(gn, 2).tolist()} < 0.5')
    check(all(mean_of(lk[d], 'W') >= mean_of(lk[d], 'O_in_PL') - 1e-9 for d in lk),
          'perfect abstention bounds every probe on every dataset')
    # concept and score commands end to end (cells written in amortcal's format, class names from records)
    root = Path(tempfile.mkdtemp(prefix='stage0c_'))
    try:
        cells, names_of = synth_cells(np.random.default_rng(5), True)
        (root / 'cells').mkdir()
        (root / 'fair').mkdir()
        for cl in cells:
            np.savez_compressed(root / 'cells' / f'{cl["dataset"]}__{cl["method"]}.npz', H_all=cl['H_all'],
                                H_ev=np.stack(cl['H_ev']), A_land=cl['A_land'], B_land=cl['B_land'],
                                meta=json.dumps({k: cl[k] for k in ('dataset', 'method', 'nc', 'bg', 'real', 'tau')}))
            (root / 'fair' / f'{cl["dataset"]}_{cl["method"]}.json').write_text(json.dumps(
                dict(dataset=cl['dataset'], name=cl['method'], classes=names_of[(cl['dataset'], cl['method'])])))
        cmd_concept(SimpleNamespace(cells=str(root / 'cells'), fair_dir=str(root / 'fair'), json=str(root / 'concept.json')))
        (root / 'probe.json').write_text(json.dumps(res[2.0]))
        cmd_score(SimpleNamespace(dir=str(root), md=str(root / 'SC.md')))
        txt = (root / 'SC.md').read_text()
        rows = [ln for ln in txt.splitlines() if ln.startswith('| S1 ') or ln.startswith('| C1 ') or ln.startswith('| C2 ')
                or ln.startswith('| S2 ') or ln.startswith('| Z ')]
        check(len(rows) == 5 and all(ln.rstrip().endswith('✅ |') for ln in rows),
              'concept + score run end to end; on the linked synthetic data every prediction reads ✅')
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print('STAGE0-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('concept')
    p.add_argument('--cells', required=True)
    p.add_argument('--fair-dir', default=str(FAIR))
    p.add_argument('--json', required=True)
    p = sub.add_parser('probe')
    p.add_argument('--work', required=True)
    p.add_argument('--json', required=True)
    p.add_argument('--fair-dir', default=str(FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p = sub.add_parser('check')
    p.add_argument('--fair-dir', default=str(FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p.add_argument('--cells', default='~/outputs/amortcal/cells')
    p = sub.add_parser('score')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    a = ap.parse_args()
    {'selftest': selftest, 'check': cmd_check, 'concept': cmd_concept, 'probe': cmd_probe, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
