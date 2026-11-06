"""Learned zero-target-label calibration across datasets (prereg/predict_amortcal.md). CPU, numpy only.

A class's local-precision curve q_c(b) is predicted from its UNLABELLED score statistics by a model trained on the
other datasets' labelled cells (leave one dataset out). The threshold follows from the curve by the threshold law
(IoU-optimal tau from q and K = N(0)), and is scored on each recorded draw's evaluation tiles against the recorded
A (published tau) and B (lever 1 on 200 labelled tiles).

    python scripts/amortcal.py selftest                                      # synthetic, must PASS first
    python scripts/amortcal.py build --alt-root ~/outputs/resolve_hist --out ~/outputs/amortcal/cells
    python scripts/amortcal.py fit --cells ~/outputs/amortcal/cells --json results/amortcal/amortcal.json
    python scripts/amortcal.py score --json results/amortcal/amortcal.json --md results/amortcal/SCORECARD.md
"""
import argparse
import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NB, J = 200, 20                  # fine bins (the caches), coarse bins (the curve)
K_NN = 10
RIDGE = 1.0
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
SAM3 = ('SegEarth-OV3', 'ProC-SAM3')
VA_TOL = 0.02


# ============================================================================ the method (pure numpy)
def pav(y, w):
    """Weighted isotonic (non-decreasing) regression by pool-adjacent-violators. y, w 1-D; w >= 0."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    out = y.copy()
    idx = np.where(w > 0)[0]
    if len(idx) == 0:
        return np.full_like(y, np.nan)
    vals, wts, cnt = [], [], []
    for i in idx:
        vals.append(y[i]); wts.append(w[i]); cnt.append([i])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            ww = wts[-2] + wts[-1]
            cc = cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v], [ww], [cc]
    fit = np.full(len(y), np.nan)
    for v, cc in zip(vals, cnt):
        fit[cc] = v
    # empty bins take the nearest fitted value (monotone: carry forward, then back-fill the start)
    last = np.nan
    for i in range(len(y)):
        if np.isnan(fit[i]):
            fit[i] = last
        else:
            last = fit[i]
    first = fit[~np.isnan(fit)][0]
    fit[np.isnan(fit)] = first
    out[:] = fit
    return out


def coarse(v):
    return v.reshape(*v.shape[:-1], J, NB // J).sum(-1)


def class_stats(H, c, tau):
    """H (nc, nc, NB) summed over tiles, c a real class. Returns (features, n_fine, q_coarse_raw, w_coarse)."""
    n = H[:, c, :].sum(0).astype(float)                   # pixels c wins, per fine bin: label-free
    tot = H.sum((0, 1)).astype(float)                     # all pixels' top-score bins (any class)
    nC, totC = coarse(n), coarse(tot)
    s = max(n.sum(), 1.0)
    edge = int(np.rint(tau * NB))
    f = np.concatenate([nC / s, totC / max(totC.sum(), 1.0),
                        [np.log10(max(n.sum(), 1.0) / max(tot.sum(), 1.0)), n[:edge].sum() / s,
                         np.log(H.shape[0]), tau]])
    tp = coarse(H[c, c, :].astype(float))                 # target only: label-derived
    with np.errstate(invalid='ignore', divide='ignore'):
        q = np.where(nC > 0, tp / nC, np.nan)
    return f, n, q, nC


def tau_from_curve(qc, n):
    """Threshold law: tau maximising TP/(N + K - TP), q per coarse bin, n per fine bin, K = N(0)."""
    qf = np.repeat(np.asarray(qc, float), NB // J)
    N = np.concatenate([np.cumsum(n[::-1])[::-1], [0.0]])          # N[t] = pixels at bins >= t, t = 0..NB
    TP = np.concatenate([np.cumsum((qf * n)[::-1])[::-1], [0.0]])
    K = N[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(N + K - TP > 0, TP / (N + K - TP), 0.0)
    return int(np.argmax(iou)) / NB


def curve_err(qhat, qiso, w):
    return float(np.sum(w * np.abs(qhat - qiso)) / max(w.sum(), 1e-12))


class KNN:
    def __init__(self, X, Y, k=K_NN):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.X, self.Y, self.k = (X - self.mu) / self.sd, Y, min(k, len(X))

    def __call__(self, x):
        d = np.sqrt((((x - self.mu) / self.sd - self.X) ** 2).sum(1))
        return self.Y[np.argsort(d, kind='stable')[:self.k]].mean(0)


class Ridge:
    def __init__(self, X, Y, lam=RIDGE):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        R = lam * np.eye(Z.shape[1])
        R[-1, -1] = 0.0
        self.B = np.linalg.solve(Z.T @ Z + R, Z.T @ Y)

    def __call__(self, x):
        y = np.r_[(x - self.mu) / self.sd, 1.0] @ self.B
        return pav(np.clip(y, 0, 1), np.ones(J))


# ============================================================================ evaluation over cells
def land_of(H, taus, bg, real):
    from tau_oracle import confusion_at, per_class_iou
    return float(np.nanmean(per_class_iou(confusion_at(H.astype(np.int64), np.asarray(taus, float), bg, NB))[real]))


def train_rows(cells, keep):
    X, Y = [], []
    for cl in cells:
        if not keep(cl):
            continue
        for c in cl['real']:
            f, _, q, w = class_stats(cl['H_all'], c, cl['tau'])
            if w.sum() == 0:
                continue
            X.append(f)
            Y.append(pav(np.nan_to_num(q), w))
    return np.array(X), np.array(Y)


def eval_cell(cl, models):
    """Mean over the cell's draws: land-cover mIoU per arm and curve error per arm."""
    out = {k: dict(land=[], err=[]) for k in list(models) + ['oracle']}
    for Hev in cl['H_ev']:
        taus = {k: np.full(cl['nc'], cl['tau']) for k in out}
        errs = {k: [] for k in out}
        for c in cl['real']:
            f, n, q, w = class_stats(Hev, c, cl['tau'])
            if w.sum() == 0:
                continue
            qiso = pav(np.nan_to_num(q), w)
            for k, m in models.items():
                qh = m(f)
                taus[k][c] = tau_from_curve(qh, n)
                errs[k].append(curve_err(qh, qiso, w))
            taus['oracle'][c] = tau_from_curve(qiso, n)
            errs['oracle'].append(0.0)
        for k in out:
            out[k]['land'].append(land_of(Hev, taus[k], cl['bg'], cl['real']))
            out[k]['err'].append(float(np.mean(errs[k])) if errs[k] else float('nan'))
    return {k: dict(land=float(np.mean(v['land'])), err=float(np.mean(v['err']))) for k, v in out.items()}


def identity_model(f):
    return (np.arange(J) + 0.5) / J


def lodo(cells, train_filter=None, test_filter=None):
    res = []
    for ds in sorted({c['dataset'] for c in cells}):
        keep = lambda cl, ds=ds: cl['dataset'] != ds and (train_filter is None or train_filter(cl))  # noqa: E731
        X, Y = train_rows(cells, keep)
        if len(X) < K_NN:
            continue
        models = dict(knn=KNN(X, Y), ridge=Ridge(X, Y), N0=identity_model, N1=lambda f, m=Y.mean(0): m)
        for cl in cells:
            if cl['dataset'] != ds or (test_filter is not None and not test_filter(cl)):
                continue
            r = eval_cell(cl, models)
            res.append(dict(dataset=ds, method=cl['method'], A=float(np.mean(cl['A_land'])),
                            B=float(np.mean(cl['B_land'])), n_train=len(X), **{k: v for k, v in r.items()}))
    return res


# ============================================================================ self-test (synthetic)
def synth_cell(rng, dataset, method, nc=5, tiles=40, linked=True):
    """Cells whose curves are a known function of a label-free feature: class c's score distribution has a
    location m; its local precision is a logistic in the score with midpoint m (linked) or an independent
    random midpoint (linked=False: the features carry no information about the curve)."""
    H = np.zeros((tiles, nc, nc, NB), np.int64)
    bins = (np.arange(NB) + 0.5) / NB
    for c in range(1, nc):
        m = rng.uniform(0.25, 0.75)
        dens = np.exp(-0.5 * ((bins - m) / 0.12) ** 2)
        dens /= dens.sum()
        mid = m if linked else rng.uniform(0.15, 0.85)
        q = 1 / (1 + np.exp(-(bins - mid) / 0.06))
        for t in range(tiles):
            cnt = rng.poisson(dens * 3000)
            tp = rng.binomial(cnt, q)
            H[t, c, c] += tp
            H[t, 0, c] += cnt - tp                         # the wrong pixels: truly class 0
            H[t, c, 0] += rng.poisson(dens * 300)          # some of c lost to class 0
    Hs = H.sum(0)
    ev = [H[:tiles // 2].sum(0)]
    real = list(range(1, nc))
    A = land_of(ev[0], np.full(nc, 0.5), 0, real)
    return dict(dataset=dataset, method=method, nc=nc, bg=0, real=real, tau=0.5, H_all=Hs, H_ev=ev,
                A_land=[A], B_land=[A])


def selftest(a):
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    # PAV
    y = np.array([0.1, 0.3, 0.2, 0.5, np.nan, 0.4])
    w = np.array([1, 1, 1, 1, 0, 1.0])
    p = pav(np.nan_to_num(y), w)
    check(np.all(np.diff(p) >= -1e-12) and abs(p[1] - 0.25) < 1e-12 and abs(p[3] - 0.45) < 1e-12,
          f'PAV is monotone and pools violators ({np.round(p, 3).tolist()})')
    # threshold rule = swept optimum when given the TRUE fine curve and TRUE K (here K = N(0) by construction)
    rng = np.random.default_rng(0)
    n = rng.integers(0, 1000, NB).astype(float)
    qf = np.sort(rng.uniform(0, 1, NB))
    qf_c = coarse(qf * n) / np.maximum(coarse(n), 1)
    t_rule = tau_from_curve(qf_c, n)
    best, bt = -1, None
    qstep = np.repeat(qf_c, NB // J)
    for t in range(NB + 1):
        N, TP = n[t:].sum(), (qstep * n)[t:].sum()
        iou = TP / (N + n.sum() - TP) if N + n.sum() - TP > 0 else 0
        if iou > best + 1e-15:
            best, bt = iou, t / NB
    check(abs(t_rule - bt) < 1e-12, f'threshold rule equals a brute-force sweep ({t_rule} vs {bt})')
    # learning: five synthetic datasets, curves a function of the score distribution's location
    rng = np.random.default_rng(2)
    cells = [synth_cell(rng, ds, f'm{i}') for ds in ('d1', 'd2', 'd3', 'd4', 'd5') for i in range(4)]
    res = lodo(cells)
    e = {k: np.mean([r[k]['err'] for r in res]) for k in ('knn', 'ridge', 'N0', 'N1')}
    check(e['knn'] < 0.5 * min(e['N0'], e['N1']),
          f'kNN learns the feature-to-curve map: held-out err {e["knn"]:.3f} < half of both nulls '
          f'(N0 {e["N0"]:.3f}, N1 {e["N1"]:.3f})')
    rng = np.random.default_rng(4)
    big = [synth_cell(rng, ds, f'm{i}') for ds in ('d1', 'd2', 'd3', 'd4', 'd5') for i in range(12)]
    e12 = np.mean([r['knn']['err'] for r in lodo(big)])
    check(e12 < e['knn'], f'and its error falls with more training cells ({e["knn"]:.3f} at 4 per dataset, '
          f'{e12:.3f} at 12)')
    g = np.mean([r['knn']['land'] - r['oracle']['land'] for r in res])
    check(abs(g) < 1.0, f'kNN thresholds land within 1 mIoU of the true-curve thresholds (Δ {g:+.2f})')
    # a null map: curves independent of the features -> kNN must not look accurate (no false signal)
    rng = np.random.default_rng(3)
    cells0 = [synth_cell(rng, ds, f'm{i}', linked=False) for ds in ('d1', 'd2', 'd3', 'd4', 'd5') for i in range(4)]
    r0 = lodo(cells0)
    e0 = {k: np.mean([r[k]['err'] for r in r0]) for k in ('knn', 'N1')}
    check(e0['knn'] > 0.05 and e0['knn'] > 0.8 * e0['N1'],
          f'no false signal when curves do not follow the features (knn {e0["knn"]:.3f}, pooled N1 {e0["N1"]:.3f})')
    # LODO never trains on the held-out dataset
    check(all(r['n_train'] == 4 * 4 * 4 for r in res), 'LODO trains on the other four datasets only (64 class-curves)')
    print('AMORTCAL-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


# ============================================================================ build (workstation, CPU)
def cmd_build(a):
    from fair_eval import digest, draw_split
    from label_value import load_hists
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    gates, absent = {}, []
    for ds in DATASETS:
        recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f'{a.fair_dir}/{ds}_*.json'))]
        ref_gt = None
        for rec in recs:
            m = rec['name']
            dst = out / f'{ds}__{m}.npz'
            if dst.exists():
                continue
            sep = bool(rec['split'].get('separate_cal'))
            d = load_hists(rec, a.alt_root, ds)
            dc = load_hists(rec, a.alt_root, ds, 'cal_cache') if (sep and d is not None) else None
            if d is None or (sep and dc is None):
                absent.append(f'{ds}/{m}')
                print(f'  absent: {ds}/{m}', flush=True)
                continue
            ev_files = {s: None for s in d['stems']}
            cal_files = {s: None for s in dc['stems']} if sep else ev_files
            H = d['H'] if not sep else np.concatenate([d['H'], dc['H']])
            stems = d['stems'] + (dc['stems'] if sep else [])
            gts = dict(zip(stems, d['gt'] + (dc['gt'] if sep else [])))
            idx = {s: i for i, s in enumerate(stems)}
            sp = SimpleNamespace(calib=rec['calib'], **{k: rec['split'].get(k) for k in
                                                       ('stratify_re', 'group_re', 'group_block')})
            sp.group_block = sp.group_block or 0
            H_ev, A_land, B_land = [], [], []
            for srec in rec['seeds']:
                cal, ev, _ = draw_split(cal_files, ev_files, not sep, sp, srec['seed'])
                if digest(cal) != srec['cal_digest'] or digest(ev) != srec['ev_digest']:
                    raise SystemExit(f'⛔ V0: {ds}/{m} seed {srec["seed"]} does not reproduce the recorded draw')
                he = H[[idx[s] for s in ev]].sum(0, dtype=np.int64)
                a_ = land_of(he, np.full(d['nc'], rec['tau']), rec['bg'], rec['real'])
                if abs(a_ - srec['A_land']) > VA_TOL:
                    raise SystemExit(f'⛔ VA: {ds}/{m} seed {srec["seed"]}: A_land {a_:.3f} vs record {srec["A_land"]:.3f}')
                gates[f'{ds}/{m}/{srec["seed"]}'] = round(a_ - srec['A_land'], 4)
                H_ev.append(he)
                A_land.append(srec['A_land'])
                B_land.append(srec['B_land'])
            g = {s: gts[s] for s in stems}
            if ref_gt is None:
                ref_gt = g
            else:
                bad = sum(g.get(s) != ref_gt.get(s) for s in ref_gt if s in g)
                if bad:
                    raise SystemExit(f'⛔ VB: {ds}/{m} ground truth differs on {bad} tiles')
            # the cell's labelled training form uses its EVALUATION-cache tiles (for separate-cal datasets the
            # val split) plus, where separate, the calibration split
            np.savez_compressed(dst, H_all=H.sum(0, dtype=np.int64), H_ev=np.stack(H_ev), A_land=A_land, B_land=B_land,
                                meta=json.dumps(dict(dataset=ds, method=m, nc=d['nc'], bg=rec['bg'], real=rec['real'],
                                                     tau=rec['tau'], n_tiles=len(stems), recached=d['recached'])))
            va = max(abs(gates[f'{ds}/{m}/{sr["seed"]}']) for sr in rec['seeds'])
            print(f'  {ds}/{m}: {len(stems)} tiles, VA max |Δ| {va:.4f}', flush=True)
            del d, dc, H
    (out / '_build.json').write_text(json.dumps(dict(absent=absent, va=gates), indent=1))
    print(f'absent: {absent}')
    print('BUILD DONE')


def load_cells(path):
    cells = []
    for f in sorted(Path(path).expanduser().glob('*.npz')):
        z = np.load(f)
        m = json.loads(str(z['meta']))
        cells.append(dict(**m, H_all=z['H_all'], H_ev=list(z['H_ev']), A_land=list(z['A_land']),
                          B_land=list(z['B_land'])))
    return cells


def cmd_fit(a):
    cells = load_cells(a.cells)
    if not cells:
        raise SystemExit('⛔ no cells (run build first)')
    print(f'{len(cells)} cells: ' + ', '.join(f'{d} {sum(c["dataset"] == d for c in cells)}' for d in DATASETS))
    main = lodo(cells)
    clip_only = lambda cl: cl['method'] not in SAM3 and cl['method'] != 'ConInfer'  # noqa: E731
    xb = lodo(cells, train_filter=clip_only, test_filter=lambda cl: cl['method'] in SAM3)
    res = dict(main=main, cross_backbone=xb, n_cells=len(cells), k=K_NN, ridge=RIDGE, J=J)
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(res, indent=1))
    print('FIT DONE')


def cmd_score(a):
    R = json.loads(Path(a.json).expanduser().read_text())
    M = R['main']
    ds_ = [d for d in DATASETS if any(r['dataset'] == d for r in M)]
    L = ['# Learned zero-target-label calibration: scorecard (prereg/predict_amortcal.md)', '',
         f'{len(M)} cells, leave one dataset out, kNN k = {R["k"]}. Land-cover mIoU, mean of the three recorded draws.', '',
         '| dataset | cells | curve err kNN / ridge / N0 / N1 | gain over A: kNN / ridge / N0 / N1 / oracle-curve | labelled B − A |',
         '|---|---|---|---|---|']
    per = {}
    for d in ds_:
        rs = [r for r in M if r['dataset'] == d]
        e = {k: float(np.mean([r[k]['err'] for r in rs])) for k in ('knn', 'ridge', 'N0', 'N1')}
        gn = {k: float(np.mean([r[k]['land'] - r['A'] for r in rs])) for k in ('knn', 'ridge', 'N0', 'N1', 'oracle')}
        per[d] = e
        L.append(f'| {d} | {len(rs)} | ' + ' / '.join(f'{e[k]:.3f}' for k in ('knn', 'ridge', 'N0', 'N1')) + ' | '
                 + ' / '.join(f'{gn[k]:+.2f}' for k in ('knn', 'ridge', 'N0', 'N1', 'oracle')) + ' | '
                 + f'{np.mean([r["B"] - r["A"] for r in rs]):+.2f} |')
    gain = np.array([r['knn']['land'] - r['A'] for r in M])
    lab = np.array([r['B'] - r['A'] for r in M])
    xb = R['cross_backbone']
    xg = [r['knn']['land'] - r['A'] for r in xb]
    P = [('P1', 'curve error ≤ 0.05 on ≥ 3 of 5 held-out datasets',
          f'{sum(per[d]["knn"] <= 0.05 for d in ds_)} of {len(ds_)}', sum(per[d]['knn'] <= 0.05 for d in ds_) >= 3),
         ('P2', 'gain over A > 0 on ≥ 2/3 of cells AND median gain ≥ 0.5 × median (B − A)',
          f'{int((gain > 0).sum())} of {len(gain)}; median {np.median(gain):+.2f} vs {0.5 * np.median(lab):+.2f}',
          (gain > 0).mean() >= 2 / 3 and np.median(gain) >= 0.5 * np.median(lab)),
         ('P3', 'kNN curve error < N0 and < N1 on ≥ 4 of 5',
          f'{sum(per[d]["knn"] < min(per[d]["N0"], per[d]["N1"]) for d in ds_)} of {len(ds_)}',
          sum(per[d]['knn'] < min(per[d]['N0'], per[d]['N1']) for d in ds_) >= 4),
         ('P4', 'trained on CLIP cells only: gain > 0 on ≥ 4 of the 7 SAM 3-family cells',
          (f'{sum(g > 0 for g in xg)} of {len(xg)} (' + ', '.join(f'{r["dataset"]}/{r["method"]} {g:+.2f}' for r, g in zip(xb, xg)) + ')')
          if xg else 'not scorable: no SAM 3-family cell loaded',
          sum(g > 0 for g in xg) >= 4),
         ('P5', 'cells with gain < −1.0 ≤ 10%', f'{int((gain < -1).sum())} of {len(gain)}', (gain < -1).mean() <= 0.10)]
    L += ['', '| | prediction | measured | |', '|---|---|---|---|']
    L += [f'| {k} | {p} | {m} | {"✅" if o else "⛔"} |' for k, p, m, o in P]
    ok = {k: o for k, _, _, o in P}
    if not ok['P1'] and not ok['P2']:
        br = 'P1 ⛔ P2 ⛔: zero-target-label learned calibration is CLOSED with a measured bound. No second model is tried.'
    elif ok['P2']:
        br = ('P2 ✅: a zero-target-label method. Next: text embeddings, unseen-class hold-out, label-budget curve, cost; '
              'read UGDMoE and TMPA before any novelty sentence.')
    else:
        br = 'P2 ⛔ P1 ✅: the curve is right but the K or bin approximation loses it; see the oracle-curve column.'
    L += ['', f'**Branch:** {br}', '', '| dataset | method | A | B | kNN | ridge | N0 | oracle-curve | kNN err |',
          '|---|---|---|---|---|---|---|---|---|']
    L += [f'| {r["dataset"]} | {r["method"]} | {r["A"]:.2f} | {r["B"]:.2f} | {r["knn"]["land"]:.2f} | '
          f'{r["ridge"]["land"]:.2f} | {r["N0"]["land"]:.2f} | {r["oracle"]["land"]:.2f} | {r["knn"]["err"]:.3f} |' for r in M]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('build')
    p.add_argument('--fair-dir', default=str(Path(__file__).resolve().parent.parent / 'results' / 'fair'))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p.add_argument('--out', required=True)
    p = sub.add_parser('fit')
    p.add_argument('--cells', required=True)
    p.add_argument('--json', required=True)
    p = sub.add_parser('score')
    p.add_argument('--json', required=True)
    p.add_argument('--md')
    a = ap.parse_args()
    {'selftest': selftest, 'build': cmd_build, 'fit': cmd_fit, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
