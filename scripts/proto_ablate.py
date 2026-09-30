"""Three questions about the prototype head, on the caches proto_head.py already built. CPU only.

Pre-registration: prereg/predict_prototype_ablations.md

  A  head ALONE    published tau, no per-class tau, no scale: does the head work without the levers?
  T  tile curve    prototypes from n = 5, 10, 25, 50, 100 calibration tiles (3 draws each)
  Z  zero labels   prototypes from SAM 3's OWN confident predictions (no label read), alpha
                   transferred from the other dataset: a fully label-free version on the target

Every arm reuses proto_head.analyse's folds, paired pixel subsample and exact held-out
evaluation, so the 'full' set must reproduce the recorded proto_head run (gate G1).

    python scripts/proto_ablate.py --feat ~/outputs/feat_potsdam --sep ~/outputs/sep_potsdam \\
        --out ~/outputs/proto_potsdam --tau 0.1 --alpha-fixed 16 \\
        --md results/proto/potsdam_ablate.md --json results/proto/potsdam_ablate.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto_head as ph                                               # noqa: E402

NS = [5, 10, 25, 50, 100]
DRAWS = 3
PSEUDO_TOP = 0.30          # per class: the 30% most confident pixels SAM 3 assigns to it


def pseudo_prototypes(text_list, vis_list, nc):
    """No label is read. Per class c: of the calibration pixels whose text argmax is c,
    keep those at or above that class's 70th percentile of winning score, and average.
    Returns P and the classes that got no pixel (their cosine column is neutralised)."""
    import feature_screen as fs
    Tx = np.concatenate(text_list).astype(np.float32)
    F = np.concatenate(vis_list).astype(np.float32)
    pl = Tx.argmax(1)
    conf = Tx.max(1)
    keep = np.zeros(len(pl), bool)
    for c in range(nc):
        m = pl == c
        if m.any():
            keep |= m & (conf >= np.quantile(conf[m], 1 - PSEUDO_TOP))
    P = fs.prototypes(F[keep], pl[keep] + 1, nc)
    missing = [c for c in range(nc) if not (pl[keep] == c).any()]
    return P, missing, pl, keep


def neutralise(C, missing, nc):
    """A class with no prototype gets the mean cosine of the others: no push either way."""
    if missing:
        others = [c for c in range(nc) if c not in missing]
        C[:, missing] = C[:, others].mean(1, keepdims=True)
    return C


def tile_cos(out, sep_dir, stem, P_all, stride, torch):
    """proto_head.cos_maps for every prototype set at once, float16-rounded as the cache is."""
    import feature_screen as fs
    z = np.load(sep_dir / 'T' / f'{stem}.npz')
    gt = z['gt'].astype(np.int32)
    ys, xs = np.nonzero(gt > 0)
    yx = np.stack([ys * stride, xs * stride], 1)
    v = np.load(out / 'vis' / f'{stem}.npz')
    W_, H_ = (int(x) for x in v['size'])
    f = fs.sample_map(v['vis'].astype(np.float32), yx, H_, W_, torch)
    return fs.cosines(f, P_all).astype(np.float16).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--sep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tau', type=float, required=True, help='the published threshold')
    ap.add_argument('--alpha-fixed', type=int, required=True,
                    help='alpha fitted on the OTHER dataset (label-free arm): Potsdam 16, Vaihingen 32')
    ap.add_argument('--group-re', default=None)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--subsample', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ref-json', default=None, help='the proto_head run the full set must reproduce')
    ap.add_argument('--lever-sets', default='full,n25_d0,n25_d1,n25_d2,pseudo',
                    help='sets that also get lever 2 (the slow part)')
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    import torch
    import feature_screen as fs
    from vocab_calibrate import fast_fit_tau, W_GRID, full_and_real
    from argmax_reorder import hist_at, fit_scale
    from tau_oracle import confusion_at, NBINS

    feat, sep_dir, out = (Path(p).expanduser() for p in (args.feat, args.sep, args.out))
    if not (out / 'vis' / '_done').is_file():
        raise SystemExit('⛔ run proto_head.py run first (no vis/_done)')
    fmeta = json.loads((feat / 'meta.json').read_text())
    smeta = json.loads((sep_dir / 'T' / '_meta.json').read_text())
    classes, bg, stride = fmeta['classes'], int(fmeta['bg']), int(smeta.get('stride', 2))
    nc = len(classes)
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    # ---------------- prototype sets
    cal = fmeta['cal']
    px = {s: np.load(feat / 'pixels' / f'{s}.npz') for s in cal}
    sm = {s: np.load(feat / 'sam3' / f'{s}.npz') for s in cal}
    g_of = {s: px[s]['gt'] for s in cal}
    v_of = {s: sm[s]['vis'].astype(np.float32) for s in cal}
    sets, missing = {}, {}
    sets['full'] = fs.prototypes(np.concatenate([v_of[s] for s in cal]),
                                 np.concatenate([g_of[s] for s in cal]), nc)
    for n in NS:
        for d in range(DRAWS):
            pick = np.random.default_rng(1000 * n + d).choice(len(cal), min(n, len(cal)), replace=False)
            sub = [cal[i] for i in sorted(pick)]
            sets[f'n{n}_d{d}'] = fs.prototypes(np.concatenate([v_of[s] for s in sub]),
                                               np.concatenate([g_of[s] for s in sub]), nc)
    P, miss, pl, keep = pseudo_prototypes([sm[s]['text'] for s in cal], [v_of[s] for s in cal], nc)
    sets['pseudo'] = P
    missing['pseudo'] = miss
    gall = np.concatenate([g_of[s] for s in cal])                # read ONLY to report purity
    lab = gall > 0
    log(f'prototype sets: {len(sets)}  (full = {len(cal)} calibration tiles; curve n = {NS} x '
        f'{DRAWS} draws; pseudo = no labels)')
    log(f'pseudo-labels: {int(keep.sum())} of {len(keep)} calibration pixels kept '
        f'(top {int(100 * PSEUDO_TOP)}% per predicted class); purity against the labels, '
        f'for the record only: {100 * (pl[keep & lab] + 1 == gall[keep & lab]).mean():.1f}%'
        + (f'; classes with no pseudo pixel: {[classes[c] for c in miss]}' if miss else ''))
    for n in NS:                                             # a class absent from a small draw
        for d in range(DRAWS):
            k = f'n{n}_d{d}'
            missing[k] = [c for c in range(nc) if not np.any(sets[k][c])]
    names = list(sets)
    P_all = np.concatenate([sets[k] for k in names])         # (nsets*nc, 256)
    col = {k: slice(i * nc, (i + 1) * nc) for i, k in enumerate(names)}
    lever_sets = [s for s in args.lever_sets.split(',') if s]
    for s in lever_sets:
        if s not in sets:
            raise SystemExit(f'--lever-sets: unknown set {s!r}')

    # ---------------- the SAME folds and paired subsample as proto_head.analyse
    files = sorted((sep_dir / 'T').glob('*.npz'))
    stems = [f.stem for f in files]
    T = len(stems)
    folds = ph.make_folds(stems, args.seed, args.folds, args.group_re, log)
    prng = np.random.default_rng(args.seed + 1000)
    X, G, Cz = [], [], []
    t0 = time.time()
    for i in range(T):
        z = np.load(files[i])
        gt = z['gt'].astype(np.int32)
        m = gt > 0
        nv = int(m.sum())
        sel = prng.choice(nv, min(args.subsample, nv), replace=nv < args.subsample) if nv else []
        G.append(gt[m][sel] if nv else np.zeros(0, np.int32))
        X.append(z['logits'][:, m].T[sel].astype(np.float32) if nv else np.zeros((0, nc), np.float32))
        Cz.append(tile_cos(out, sep_dir, stems[i], P_all, stride, torch)[sel].astype(np.float16)
                  if nv else np.zeros((0, len(P_all)), np.float16))
        if (i + 1) % 100 == 0 or i + 1 == T:
            print(f'  cosines {i + 1}/{T}  {(time.time() - t0) / (i + 1):.2f} s/tile', flush=True)
    cat = lambda L, idx: np.concatenate([L[j] for j in idx])
    ones = np.ones(nc)
    tau_pub = np.full(nc, args.tau)
    obj = lambda H, t: full_and_real(confusion_at(H, t, bg, NBINS), bg)[1]

    def cz(Cblock, k):
        return neutralise(Cblock[:, col[k]].astype(np.float32), missing.get(k, []), nc)

    # ---------------- folds
    keys = ['A', 'B', 'C'] + [f'{k}|{r}' for k in names for r in ('Ap', 'Bp', 'Af')] + \
        [f'{k}|Cp' for k in lever_sets]
    R = {k: [] for k in keys}
    RR = {k: [] for k in keys}
    AL = {k: [] for k in names}
    for fk in range(args.folds):
        te = folds[fk]
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != fk])
        Xtr, Gtr, Ctr_all = cat(X, tr), cat(G, tr), cat(Cz, tr)
        tB = fast_fit_tau(hist_at(Xtr, Gtr, ones, nc, NBINS), bg, NBINS, rounds=3)
        wC, _ = fit_scale(Xtr, Gtr, bg, nc, NBINS, W_GRID, 'real', 3, 3, verbose=False)
        tC = fast_fit_tau(hist_at(Xtr, Gtr, wC, nc, NBINS), bg, NBINS, rounds=3)
        fit = {}
        for k in names:
            Ctr = cz(Ctr_all, k)
            bA = bB = None
            for al in ph.ALPHAS:
                H = ph.hist_split(Xtr, Ctr, Gtr, ones, al, nc, NBINS)
                sa = obj(H, tau_pub)                                  # head alone
                t = fast_fit_tau(H, bg, NBINS, rounds=3)
                sb = obj(H, t)                                        # head + lever 1
                if bA is None or sa > bA[0] + 1e-9:
                    bA = (sa, al)
                if bB is None or sb > bB[0] + 1e-9:
                    bB = (sb, al, t)
            f = dict(aA=bA[1], aB=bB[1], tBp=bB[2])
            if k in lever_sets:
                f['wCp'] = ph.fit_scale_split(Xtr, Ctr, Gtr, bB[1], bg, nc)
                f['tCp'] = fast_fit_tau(ph.hist_split(Xtr, Ctr, Gtr, f['wCp'], bB[1], nc, NBINS),
                                        bg, NBINS, rounds=3)
            fit[k] = f
            AL[k].append((bA[1], bB[1]))
        # exact evaluation over every cached pixel of the held-out fold
        Hs = {kk: np.zeros((nc, nc, NBINS), np.int64) for kk in keys}
        for j in te:
            z = np.load(files[j])
            gt = z['gt'].astype(np.int32)
            m = gt > 0
            if not m.any():
                continue
            L = z['logits'][:, m].T.astype(np.float32)
            g = gt[m]
            Cj_all = tile_cos(out, sep_dir, stems[j], P_all, stride, torch)
            Hs['A'] += hist_at(L, g, ones, nc, NBINS)
            Hs['C'] += hist_at(L, g, wC, nc, NBINS)
            for k in names:
                Cj, f = cz(Cj_all, k), fit[k]
                Hs[f'{k}|Ap'] += ph.hist_split(L, Cj, g, ones, f['aA'], nc, NBINS)
                Hs[f'{k}|Bp'] += ph.hist_split(L, Cj, g, ones, f['aB'], nc, NBINS)
                Hs[f'{k}|Af'] += ph.hist_split(L, Cj, g, ones, args.alpha_fixed, nc, NBINS)
                if k in lever_sets:
                    Hs[f'{k}|Cp'] += ph.hist_split(L, Cj, g, f['wCp'], f['aB'], nc, NBINS)
        Hs['B'] = Hs['A']
        for key in keys:
            if key == 'A':
                t = tau_pub
            elif key == 'B':
                t = tB
            elif key == 'C':
                t = tC
            else:
                k, r = key.split('|')
                t = {'Ap': tau_pub, 'Af': tau_pub, 'Bp': fit[k]['tBp'], 'Cp': fit[k].get('tCp')}[r]
            f_, r_, _ = full_and_real(confusion_at(Hs[key], t, bg, NBINS), bg)
            R[key].append(f_)
            RR[key].append(r_)
        log(f'fold {fk + 1}: T  A {R["A"][-1]:.2f} B {R["B"][-1]:.2f} C {R["C"][-1]:.2f}   '
            f'full: alone {R["full|Ap"][-1]:.2f} (alpha {fit["full"]["aA"]})  '
            f'C\' {R["full|Cp"][-1] if "full|Cp" in R else float("nan"):.2f}   '
            f'pseudo, label-free: {R["pseudo|Af"][-1]:.2f}')

    # ---------------- report
    def stat(x):
        x = np.asarray(x, float)
        sd = x.std(ddof=1)
        return x.mean(), sd, int((x > 0).sum()), bool(x.mean() - 2 * sd > 0 and (x > 0).all())

    def diff(k, base):
        return np.array(R[k]) - np.array(R[base]), np.array(RR[k]) - np.array(RR[base])

    res = {}
    for k in names:
        res[k] = {'alone': diff(f'{k}|Ap', 'A'), 'lever1': diff(f'{k}|Bp', 'B'),
                  'fixed_alpha_alone': diff(f'{k}|Af', 'A')}
        if k in lever_sets:
            res[k]['both'] = diff(f'{k}|Cp', 'C')

    log('\n## Gates\n')
    g1 = None
    if args.ref_json:
        ref = json.loads(Path(args.ref_json).read_text())
        dBp = np.abs(np.array(R['full|Bp']) - np.array(ref['R']['Bp'])).max()
        dCp = (np.abs(np.array(R['full|Cp']) - np.array(ref['R']['Cp'])).max()
               if 'full|Cp' in R else float('nan'))
        dA = np.abs(np.array(R['A']) - np.array(ref['R']['A'])).max()
        g1 = bool(max(dBp, dCp, dA) <= 0.02 and [a for _, a in AL['full']] == ref['alphas'])
        log(f'- G1 the full set reproduces the recorded proto_head run: max |Δ| A {dA:.3f}, '
            f'B\' {dBp:.3f}, C\' {dCp:.3f}; alphas {[a for _, a in AL["full"]]} vs '
            f'{ref["alphas"]} {"✅" if g1 else "⛔ STOP -- read nothing below"}')
    else:
        log('- G1 not checked (no --ref-json)')
    log('- H1 alpha = 0 is the pipeline: asserted in proto_head tests')

    log('\n## A. The head ALONE: published tau, no per-class tau, no scale\n')
    log('| prototypes | alpha (per fold) | Δ full mIoU | sd | folds + | gate | catch-all-excluded |')
    log('|---|---|---|---|---|---|---|')
    for k in ('full', 'pseudo'):
        d, dr = res[k]['alone']
        m_, sd, p_, g_ = stat(d)
        log(f'| {k} | {[a for a, _ in AL[k]]} | {m_:+.2f} | {sd:.2f} | {p_}/5 | '
            f'{"✅" if g_ else "⛔"} | {dr.mean():+.2f} |')
    log('\n## Z. Fully label-free on this dataset: pseudo prototypes, alpha transferred '
        f'({args.alpha_fixed}), published tau, no levers\n')
    log('| prototypes | Δ full mIoU | sd | folds + | gate | catch-all-excluded |')
    log('|---|---|---|---|---|---|')
    for k in ('full', 'pseudo'):
        d, dr = res[k]['fixed_alpha_alone']
        m_, sd, p_, g_ = stat(d)
        tag = ' ⭐ **no label read**' if k == 'pseudo' else ' (labelled prototypes, same alpha)'
        log(f'| {k}{tag} | {m_:+.2f} | {sd:.2f} | {p_}/5 | {"✅" if g_ else "⛔"} | {dr.mean():+.2f} |')
    log('\n## T. Tile curve (mean over draws; each draw is a paired 5-fold gain)\n')
    log('| prototype tiles | ⭐ head alone, alpha transferred (labels used = these tiles ONLY) '
        '| head alone, alpha fitted | head + lever 1 | head + both levers |')
    log('|---|---|---|---|---|')
    curve = {}
    for n in NS + ['full']:
        ks = [f'n{n}_d{d}' for d in range(DRAWS)] if n != 'full' else ['full']
        a_ = np.mean([res[k]['alone'][0].mean() for k in ks])
        af_ = np.mean([res[k]['fixed_alpha_alone'][0].mean() for k in ks])
        b_ = np.mean([res[k]['lever1'][0].mean() for k in ks])
        cs = [res[k]['both'][0].mean() for k in ks if 'both' in res[k]]
        c_ = np.mean(cs) if cs else float('nan')
        curve[str(n)] = dict(alone_fixed=af_, alone=a_, lever1=b_, both=c_)
        lab_n = len(cal) if n == 'full' else n
        log(f'| {lab_n}{" (full)" if n == "full" else ""} | {af_:+.2f} | {a_:+.2f} | {b_:+.2f} | '
            + (f'{c_:+.2f} |' if cs else '— |'))
    if 'pseudo' in lever_sets:
        d, dr = res['pseudo']['both']
        m_, sd, p_, g_ = stat(d)
        log(f'\npseudo prototypes, alpha fitted, both levers: C\' − C {m_:+.2f} ± {sd:.2f}, {p_}/5, '
            f'excluded {dr.mean():+.2f}')

    # ---------------- predictions, scored from the list (prereg/predict_prototype_ablations.md)
    fA = stat(res['full']['alone'][0])
    fC = res['full']['both'][0].mean() if 'both' in res['full'] else float('nan')
    z1 = stat(res['pseudo']['fixed_alpha_alone'][0])
    pC = res['pseudo']['both'][0].mean() if 'both' in res['pseudo'] else float('nan')
    preds = [
        ('A1', 'head alone (labelled prototypes) clears the gate', fA[3],
         f'{fA[0]:+.2f} ± {fA[1]:.2f}, {fA[2]}/5'),
        ('A2', 'head alone gains more than head on top of both levers', fA[0] > fC,
         f'{fA[0]:+.2f} vs {fC:+.2f}'),
        ('T1', '25 tiles keep ≥ 80% of the full-set gain on top of both levers',
         curve['25']['both'] >= 0.8 * fC, f'{curve["25"]["both"]:+.2f} vs {fC:+.2f}'),
        ('T2', '5 labelled tiles IN TOTAL (alpha transferred, no levers) keep ≥ 50% of the '
         'full-set gain under the same rule',
         curve['5']['alone_fixed'] >= 0.5 * curve['full']['alone_fixed'],
         f'{curve["5"]["alone_fixed"]:+.2f} vs {curve["full"]["alone_fixed"]:+.2f}'),
        ('Z1', 'fully label-free head alone clears the gate', z1[3],
         f'{z1[0]:+.2f} ± {z1[1]:.2f}, {z1[2]}/5'),
        ('Z2', 'pseudo prototypes + both levers keep ≥ 50% of the labelled gain', pC >= 0.5 * fC,
         f'{pC:+.2f} vs {fC:+.2f}'),
    ]
    log('\n## Predictions (scored from the prereg list, per dataset)\n')
    for pid, text, ok, val in preds:
        log(f'- **{pid}** {text}: **{"HOLDS" if ok else "FAILS"}** ({val})')
    if g1 is False:
        log('\n⛔ **G1 FAILED: the full set does not reproduce the recorded run. None of the '
            'above is readable until that is explained.**')

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(lines) + '\n')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(
            R=R, RR=RR, alphas={k: AL[k] for k in AL}, curve=curve, g1=g1,
            predictions={p: bool(ok) for p, _, ok, _ in preds},
            pseudo_missing=[classes[c] for c in missing['pseudo']]), indent=1, default=float))


if __name__ == '__main__':
    main()
