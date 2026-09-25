"""Choose each class's WORDS on the calibration tiles, together with the two levers.

    # P1 -- the 5-fold headline, every tile scored exactly once (CPU, ~1-2 h)
    python scripts/vocab_calibrate.py --cache ~/outputs/loveda_words/cache \
        --md results/vocab/loveda_vocab_cv.md --json results/vocab/loveda_vocab_cv.json

    # P2 -- fit on the recorded 200 calibration tiles, write configs for eval.py
    python scripts/vocab_calibrate.py --cache ~/outputs/loveda_words/cache \
        --deploy-json results/explainer/loveda.json \
        --cfg-dir ~/SegEarth-OV-3/configs --split-out ~/splits/loveda_vocabcal_heldout.txt \
        --md results/vocab/loveda_vocab_deploy.md --json results/vocab/loveda_vocab_deploy.json

Pre-registration: prereg/predict_vocabulary_calibration.md (07508de). Every
choice below is the one written there.

The rule
--------
A vocabulary gives each class a SET of words from its pool. A class's score is
the max over its words' channels -- the segmentor's own synonym collapse -- so
any vocabulary is arithmetic on the per-word cache (cache_word_scores.py).

Stage 1  vocabulary + lever 1.  Start from the published vocabulary. For each
         class in turn (catch-all included -- it is outside the objective, but
         its words change which class wins), try EVERY non-empty subset of its
         pool; for each trial refit per-class tau (tau_cv.fit, 3 rounds) and
         score real-class mIoU on the calibration pixels. Keep a subset only on
         strict improvement. <= 3 passes, early stop.
Stage 2  lever 2 on the chosen vocabulary: argmax_reorder.fit_scale, defaults.

Why the threshold is refitted inside every vocabulary trial: more words means
a higher max, which behaves like a LOWER threshold (PROMPT_ENSEMBLE_RESULTS §3).
Refitting tau in each trial means a subset is kept for what its words FIND, not
for how much they lower the effective bar. Control R tests what is left.

Rungs, all evaluated EXACTLY over every cached pixel of the held-out tiles:
  A  published vocabulary, published tau          B  published, per-class tau
  C  published, per-class tau + scale (current)   V  CALIBRATED vocabulary, per-class tau
  VC calibrated, tau + scale                      O  vocabulary AND tau chosen on the
                                                     evaluation fold itself (ceiling, P1 only)
Every tau and w is fitted on the same calibration-pixel subsample, so B and V
differ in the vocabulary alone.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tau_oracle import confusion_at, per_class_iou, NBINS        # noqa: E402
from tau_cv import fit as _fit_tau, obj_miou                     # noqa: E402
import argmax_reorder as _ar                                     # noqa: E402
from argmax_reorder import hist_at, fit_scale                    # noqa: E402

RUNGS = ['A', 'B', 'C', 'V', 'VC', 'O']
W_GRID = np.round(np.exp(np.linspace(np.log(0.40), np.log(2.50), 11)), 3)


# --------------------------------------------------------------------------- #
def subsets(ix):
    """Every non-empty subset of `ix`, as sorted tuples, small first."""
    ix = sorted(ix)
    return [s for k in range(1, len(ix) + 1) for s in itertools.combinations(ix, k)]


def compose(X, vocab):
    """(n, n_words) -> (n, n_classes) float32: max over each class's words."""
    return np.stack([X[:, list(v)].max(1) for v in vocab], 1).astype(np.float32)


def fast_fit_tau(H, bg, nbins, rounds=6, objective='real'):
    """tau_cv.fit, vectorised -- IDENTICAL output for objective='real'
    (test_vocab_calibrate.py checks it on random histograms, sinks included).

    With the argmax fixed, a real class's IoU depends on its own tau alone
    (SEPARABILITY_RESULTS), so all 201 candidates of a coordinate step are
    scored at once from suffix sums instead of one confusion matrix each. The
    search order, the global start, the (score, tau) tie-break and the 1e-9
    strict-improvement rule are tau_cv.fit's own."""
    if objective != 'real':
        raise ValueError('fast_fit_tau implements objective="real" only')
    nc = H.shape[0]
    H = np.asarray(H, np.int64)
    real = [c for c in range(nc) if c != bg]
    gt_tot = H.sum((1, 2))
    tp = np.zeros((nc, nbins + 1), np.int64)
    kept = np.zeros((nc, nbins + 1), np.int64)
    for c in range(nc):
        tp[c, :nbins] = np.cumsum(H[c, c, ::-1])[::-1]
        kept[c, :nbins] = np.cumsum(H[:, c, :].sum(0)[::-1])[::-1]
    den = gt_tot[:, None] + kept - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(den > 0, 100.0 * tp / np.where(den > 0, den, 1), np.nan)
    R = iou[real]
    grid = np.arange(nbins + 1) / nbins

    def obj(M):
        out = np.zeros(M.shape[0])
        ok = np.isfinite(M).any(1)
        with np.errstate(invalid='ignore'):
            out[ok] = np.nanmean(M[ok], axis=1)
        return out

    def pick(sc):
        return max(range(nbins + 1), key=lambda k: (sc[k], grid[k]))

    g = obj(R.T)
    k0 = pick(g)
    best, taus = g[k0], np.full(nc, grid[k0])
    cur = np.full(len(real), k0)
    for _ in range(rounds):
        moved = False
        for j, c in enumerate(real):
            M = np.tile(R[np.arange(len(real)), cur], (nbins + 1, 1))
            M[:, j] = R[j]
            sc = obj(M)
            k = pick(sc)
            if sc[k] > best + 1e-9:
                best, cur[j], moved = sc[k], k, True
                taus[c] = grid[k]
        if not moved:
            break
    return taus


# fit_scale refits tau inside every w trial through argmax_reorder's own name;
# point it at the identical fast version (objective is always 'real' here).
_ar.fit_tau = fast_fit_tau


def fit_tau(H, bg):
    return fast_fit_tau(H, bg, NBINS, rounds=3, objective='real')


def score(C, G, w, bg):
    nc = C.shape[1]
    H = hist_at(C, G, w, nc, NBINS)
    t = fit_tau(H, bg)
    return obj_miou(confusion_at(H, t, bg, NBINS), bg, 'real'), t


def search_vocab(X, G, pool_idx, start, bg, rounds=3, log=None):
    """Stage 1. Coordinate ascent over classes, exhaustive over each class's
    subsets, tau refitted in every trial."""
    vocab = [tuple(sorted(v)) for v in start]
    C = compose(X, vocab)
    nc = C.shape[1]
    ones = np.ones(nc)
    best, taus = score(C, G, ones, bg)
    for r in range(rounds):
        moved = False
        for c in range(nc):
            keep_col = C[:, c].copy()
            for s in subsets(pool_idx[c]):
                if s == vocab[c]:
                    continue
                C[:, c] = X[:, list(s)].max(1)
                sc, tt = score(C, G, ones, bg)
                if sc > best + 1e-9:
                    best, taus, vocab[c], moved = sc, tt, s, True
                    keep_col = C[:, c].copy()
            C[:, c] = keep_col
        if log:
            log(f'      stage-1 pass {r + 1}: objective {best:.4f}')
        if not moved:
            break
    return vocab, taus, best


def full_and_real(C, bg):
    v = per_class_iou(C)
    real = [c for c in range(len(v)) if c != bg]
    return float(np.nanmean(v)), float(np.nanmean(v[real])), v


# --------------------------------------------------------------------------- #
def load(files, W, nsub, seed, refs, tau, bg, nc):
    """One pass: a pixel subsample of every word channel (for the searches), and
    exact stride-level gates for every reference vocabulary."""
    rng = np.random.default_rng(seed + 1000)
    T = len(files)
    X = np.zeros((T, nsub, W), np.float16)
    G = np.zeros((T, nsub), np.int32)
    gates = {n: np.zeros((nc, nc), np.int64) for n in refs}
    fullgate = {n: np.zeros((nc, nc), np.int64) for n in refs}
    empty = 0
    for i, f in enumerate(files):
        z = np.load(f)
        L, gt = z['words'], z['gt'].astype(np.int32)
        if L.shape[0] != W:
            raise SystemExit(f'{f.name}: {L.shape[0]} word channels, expected {W}')
        for n in refs:
            if f'gate_{n}' in z.files:
                fullgate[n] += z[f'gate_{n}']
        m = gt > 0
        nv = int(m.sum())
        if nv == 0:
            empty += 1
            continue
        flat = L[:, m].T
        g = gt[m]
        for n, v in refs.items():
            Hn = hist_at(compose(flat, v), g, np.ones(nc), nc, NBINS)
            gates[n] += confusion_at(Hn, np.full(nc, tau), bg, NBINS)
        sel = rng.choice(nv, nsub, replace=nv < nsub)
        X[i], G[i] = flat[sel], g[sel]
        if (i + 1) % 200 == 0 or i + 1 == T:
            print(f'  loaded {i + 1}/{T}', flush=True)
    if empty:
        print(f'  note: {empty} tiles have no labelled pixels')
    return X, G, gates, fullgate


def rows(X, G, idx):
    x, g = X[idx].reshape(-1, X.shape[2]), G[idx].reshape(-1)
    k = g > 0
    return x[k], g[k]


def fit_all(Xc, Gc, pool_idx, pub, bg, nc, log):
    """Everything fitted on one set of calibration pixels."""
    ones = np.ones(nc)
    Cp = compose(Xc, pub)
    tB = fit_tau(hist_at(Cp, Gc, ones, nc, NBINS), bg)
    log('    lever 2 on the published vocabulary')
    fit_scale.at_edge = {'max': [], 'min': []}
    wC, _ = fit_scale(Cp, Gc, bg, nc, NBINS, W_GRID, 'real', 3, 3, verbose=False)
    tC = fit_tau(hist_at(Cp, Gc, wC, nc, NBINS), bg)
    log('    stage 1: vocabulary + tau')
    V, tV, _ = search_vocab(Xc, Gc, pool_idx, pub, bg, log=log)
    Cv = compose(Xc, V)
    log('    stage 2: lever 2 on the chosen vocabulary')
    wVC, _ = fit_scale(Cv, Gc, bg, nc, NBINS, W_GRID, 'real', 3, 3, verbose=False)
    tVC = fit_tau(hist_at(Cv, Gc, wVC, nc, NBINS), bg)
    return dict(tB=tB, wC=wC, tC=tC, V=V, tV=tV, wVC=wVC, tVC=tVC)


def rung_params(p, pub, tau, nc):
    """rung -> (vocab, w, tau vector)."""
    ones = np.ones(nc)
    out = {'A': (pub, ones, np.full(nc, tau)), 'B': (pub, ones, p['tB']),
           'C': (pub, p['wC'], p['tC']), 'V': (p['V'], ones, p['tV']),
           'VC': (p['V'], p['wVC'], p['tVC'])}
    if 'O' in p:
        out['O'] = (p['O'], ones, p['tO'])
    return out


def exact_eval(files, owner_of, params_by_group, groups, nc, W, bg):
    """Stream the cache once. Tile i is scored under ITS group's parameters.
    Returns {group: {rung: confusion}}."""
    EX = {g: {r: np.zeros((nc, nc, NBINS), np.int64) for r in params_by_group[g]}
          for g in groups}
    for i, f in enumerate(files):
        g = owner_of[i]
        if g is None:
            continue
        z = np.load(f)
        L, gt = z['words'], z['gt'].astype(np.int32)
        m = gt > 0
        if not m.any():
            continue
        flat, gg = L[:, m].T, gt[m]
        cache = {}
        for r, (v, w, _) in params_by_group[g].items():
            key = (tuple(v), tuple(np.round(w, 6)))
            if key not in cache:
                cache[key] = hist_at(compose(flat, v), gg, w, nc, NBINS)
            EX[g][r] += cache[key]
        if (i + 1) % 200 == 0 or i + 1 == len(files):
            print(f'  exact {i + 1}/{len(files)}', flush=True)
    return {g: {r: confusion_at(EX[g][r], params_by_group[g][r][2], bg, NBINS)
                for r in EX[g]} for g in groups}


def vocab_names(v, words):
    return [[words[i] for i in s] for s in v]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='a cache_word_scores.py output dir')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--subsample', type=int, default=10000, help='px/tile for the searches')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--controls', type=int, default=20, help='control R draws per fold')
    ap.add_argument('--limit', type=int, default=0, help='smoke test only')
    ap.add_argument('--deploy-json', default=None,
                    help='P2: a json with `cal_stems` (the recorded 200 calibration tiles)')
    ap.add_argument('--cfg-dir', default=None, help='P2: SegEarth-OV-3/configs')
    ap.add_argument('--split-out', default=None, help='P2: held-out stems for ann_file')
    ap.add_argument('--tag', default='vocabcal')
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    cdir = Path(args.cache).expanduser()
    # cache_word_scores.py writes _gates.json only after its LAST tile, so its
    # absence means the cache is incomplete or still being written. Reading a
    # half-written cache gives a plausible table from the wrong set of tiles.
    if not (cdir / '_meta.json').is_file() or not (cdir / '_gates.json').is_file():
        raise SystemExit(f'⛔ {cdir} is not a finished cache_word_scores.py output '
                         f'(no _meta.json / _gates.json). If the cache run is still going, '
                         f'wait for its GATES line, then re-run.')
    meta = json.loads((cdir / '_meta.json').read_text())
    P = json.loads(Path(meta['pool_file']).expanduser().read_text()) \
        if Path(meta['pool_file']).expanduser().is_file() else None
    words, owner = meta['words'], meta['owner']
    classes, bg, tau = meta['classes'], int(meta['bg']), float(meta['tau'])
    nc, W = len(classes), len(words)
    pool_idx = [[i for i, o in enumerate(owner) if o == c] for c in range(nc)]
    pos = {w: i for i, w in enumerate(words)}
    refs_named = (P or {}).get('reference_vocabularies') or meta.get('reference_vocabularies')
    if not refs_named or 'published' not in refs_named:
        raise SystemExit('the pool file must carry reference_vocabularies.published')
    refs = {n: [tuple(sorted(pos[w] for w in v[c])) for c in classes]
            for n, v in refs_named.items()}
    pub = refs['published']
    recorded = (P or {}).get('recorded_eval', {})

    files = sorted(f for f in cdir.glob('*.npz') if not f.name.endswith('.tmp.npz'))
    if args.limit:
        files = files[:args.limit]
        print(f'⚠️ --limit {args.limit}: smoke test only')
    T = len(files)
    stems = [f.stem for f in files]
    out_lines = []

    def log(s=''):
        print(s, flush=True)
        out_lines.append(s)

    log(f'# Vocabulary calibration -- {meta.get("pool_file")}\n')
    log(f'{T} tiles, {W} words, stride {meta.get("stride")}, published tau {tau}, '
        f'subsample {args.subsample} px/tile, seed {args.seed}\n')

    # P1 fold draw mirrors argmax_reorder.py: its own stream, before loading.
    _frng = np.random.default_rng(args.seed)
    order = _frng.permutation(T)
    X, G, gates, fullgate = load(files, W, args.subsample, args.seed, refs, tau, bg, nc)

    # ------------------------------------------------------------ gates
    log('## Gates (published tau, every tile)\n')
    log('| vocabulary | full resolution (cache run) | stride cache | recorded eval.py |')
    log('|---|---|---|---|')
    gate_ok = True
    for n in refs:
        fm = full_and_real(fullgate[n], bg)[0] if fullgate[n].sum() else float('nan')
        sm = full_and_real(gates[n], bg)[0]
        r = recorded.get(n)
        tol = 0.10 if n == 'published' else 0.15
        ok = r is None or (abs(fm - r) <= tol if np.isfinite(fm) else abs(sm - r) <= tol)
        gate_ok &= ok or bool(args.limit)
        log(f'| {n} | {fm:.2f} | {sm:.2f} | {"—" if r is None else f"{r:.2f}"} '
            f'{"" if r is None else ("✅" if ok else "⛔")} |')
    log('')
    if not gate_ok:
        log('⛔ A GATE FAILED: composition by max does not reproduce a recorded run. '
            'Per the pre-registration nothing below may be quoted.')

    # ------------------------------------------------------------ P2 deploy
    if args.deploy_json:
        return deploy(args, files, stems, X, G, pool_idx, pub, words, classes, bg, tau,
                      nc, W, log, out_lines, gate_ok)

    # ------------------------------------------------------------ P1 5-fold
    folds = np.array_split(order, args.folds)
    fold_of = np.empty(T, np.int64)
    for k, te in enumerate(folds):
        fold_of[te] = k
    params, ctrl, sub_gate = {}, [], []
    for k in range(args.folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
        log(f'### fold {k + 1}  ({len(tr)} calibration / {len(te)} evaluation tiles)')
        Xc, Gc = rows(X, G, tr)
        Xe, Ge = rows(X, G, te)
        p = fit_all(Xc, Gc, pool_idx, pub, bg, nc, log)
        log('    ceiling O: vocabulary and tau chosen on the EVALUATION fold')
        p['O'], p['tO'], _ = search_vocab(Xe, Ge, pool_idx, pub, bg, log=log)
        params[k] = p
        log('    V = ' + '; '.join(f'{classes[c]}: {"+".join(words[i] for i in p["V"][c])}'
                                     for c in range(nc)))

        # subsample gate (G5): B - A from a subsample-fitted tau vs an exact-fitted one
        ones = np.ones(nc)
        He = hist_at(compose(Xe, pub), Ge, ones, nc, NBINS)
        sub_gate.append(full_and_real(confusion_at(He, p['tB'], bg, NBINS), bg)[0]
                        - full_and_real(confusion_at(He, np.full(nc, tau), bg, NBINS), bg)[0])

        # control R: random subsets of the SAME sizes, tau refit on calibration
        crng = np.random.default_rng(args.seed + 5000 + k)
        sizes = [len(v) for v in p['V']]
        Hv = hist_at(compose(Xe, p['V']), Ge, ones, nc, NBINS)
        v_score = full_and_real(confusion_at(Hv, p['tV'], bg, NBINS), bg)[0]
        draws = []
        for _ in range(args.controls):
            R = [tuple(sorted(crng.choice(pool_idx[c], sizes[c], replace=False)))
                 for c in range(nc)]
            tR = fit_tau(hist_at(compose(Xc, R), Gc, ones, nc, NBINS), bg)
            HR = hist_at(compose(Xe, R), Ge, ones, nc, NBINS)
            draws.append(full_and_real(confusion_at(HR, tR, bg, NBINS), bg)[0])
        # control R+ (amendment 1): the SAME arity change per class -- keep the
        # published set, drop as many published words as V dropped and add as
        # many non-published words as V added, all at random. R alone can be
        # beaten by "published words + noise words", because its random draws
        # usually lose the published words' real signal.
        draws_p = []
        for _ in range(args.controls):
            Rp = []
            for c in range(nc):
                P0, V0 = set(pub[c]), set(p['V'][c])
                n_drop, n_add = len(P0 - V0), len(V0 - P0)
                others = [i for i in pool_idx[c] if i not in P0]
                keep = set(crng.choice(sorted(P0), len(P0) - n_drop, replace=False)) \
                    if n_drop else set(P0)
                add = set(crng.choice(others, n_add, replace=False)) if n_add else set()
                Rp.append(tuple(sorted(keep | add)))
            tR = fit_tau(hist_at(compose(Xc, Rp), Gc, ones, nc, NBINS), bg)
            HR = hist_at(compose(Xe, Rp), Ge, ones, nc, NBINS)
            draws_p.append(full_and_real(confusion_at(HR, tR, bg, NBINS), bg)[0])
        ctrl.append((v_score, np.array(draws), np.array(draws_p)))
        log(f'    control R : V {v_score:.2f} on the held-out subsample; random same-size '
            f'subsets mean {np.mean(draws):.2f}, p95 {np.percentile(draws, 95):.2f}')
        log(f'    control R+: same arity change at random, mean {np.mean(draws_p):.2f}, '
            f'p95 {np.percentile(draws_p, 95):.2f}\n')

    log('exact evaluation pass (every cached pixel, each tile under its own fold):')
    byg = {k: rung_params(params[k], pub, tau, nc) for k in range(args.folds)}
    CM = exact_eval(files, list(fold_of), byg, range(args.folds), nc, W, bg)

    # ------------------------------------------------------------ report
    res = {r: np.array([full_and_real(CM[k][r], bg)[0] for k in range(args.folds)]) for r in RUNGS}
    rres = {r: np.array([full_and_real(CM[k][r], bg)[1] for k in range(args.folds)]) for r in RUNGS}
    log('\n## P1 -- five folds, exact on the held-out tiles\n')
    log('| fold | A | B | C | V | VC | O (ceiling) |')
    log('|---|---|---|---|---|---|---|')
    for k in range(args.folds):
        log(f'| {k + 1} | ' + ' | '.join(f'{res[r][k]:.2f}' for r in RUNGS) + ' |')

    def row(name, a, b, d=res):
        x = d[a] - d[b]
        s = x.std(ddof=1) if len(x) > 1 else 0.0
        gate = (x.mean() - 2 * s > 0) and (x > 0).all()
        return name, x, s, gate

    comps = [row('B − A  (lever 1)', 'B', 'A'), row('C − B  (lever 2)', 'C', 'B'),
             row('⭐ V − B  (vocabulary, with lever 1)', 'V', 'B'),
             row('⭐ VC − C  (vocabulary, on top of both levers)', 'VC', 'C'),
             row('VC − A  (everything)', 'VC', 'A'),
             row('O − B  (peeking ceiling)', 'O', 'B')]
    log('\n| comparison | mean | sd | folds + | mean−2sd | gate | catch-all-excluded mean |')
    log('|---|---|---|---|---|---|---|')
    summary = {}
    for (name, x, s, gate), (a, b) in zip(comps, [('B', 'A'), ('C', 'B'), ('V', 'B'),
                                                  ('VC', 'C'), ('VC', 'A'), ('O', 'B')]):
        xr = rres[a] - rres[b]
        tag = '—' if a == 'O' else ('✅' if gate else '⛔')
        log(f'| {name} | {x.mean():+.2f} | {s:.2f} | {(x > 0).sum()}/{len(x)} | '
            f'{x.mean() - 2 * s:+.2f} | {tag} | {xr.mean():+.2f} |')
        summary[f'{a}-{b}'] = dict(mean=float(x.mean()), sd=float(s), folds=x.tolist(),
                                   gate=bool(gate), real_mean=float(xr.mean()))

    # per class, pooled over folds
    pooled = {r: sum(CM[k][r] for k in range(args.folds)) for r in RUNGS}
    pc = {r: per_class_iou(pooled[r]) for r in RUNGS}
    log('\n### per class (pooled over the five held-out folds)\n')
    log('| class | A | B | C | V | VC | V − B | VC − C |')
    log('|---|---|---|---|---|---|---|---|')
    for c in range(nc):
        log(f'| {classes[c]} | ' + ' | '.join(f'{pc[r][c]:.2f}' for r in ['A', 'B', 'C', 'V', 'VC'])
            + f' | {pc["V"][c] - pc["B"][c]:+.2f} | {pc["VC"][c] - pc["C"][c]:+.2f} |')

    # chosen words
    log('\n### the chosen vocabulary, fold by fold\n')
    log('| class | published | ' + ' | '.join(f'fold {k + 1}' for k in range(args.folds)) + ' |')
    log('|---|---|' + '---|' * args.folds)
    for c in range(nc):
        log(f'| {classes[c]} | {", ".join(words[i] for i in pub[c])} | '
            + ' | '.join(', '.join(words[i] for i in params[k]['V'][c]) for k in range(args.folds))
            + ' |')

    # ------------------------------------------------------------ predictions
    VB, VCC, OB = summary['V-B'], summary['VC-C'], summary['O-B']
    soil = pos.get('soil')
    barren = classes.index('barren') if 'barren' in classes else None
    n_soil = sum(soil in params[k]['V'][barren] for k in range(args.folds)) \
        if soil is not None and barren is not None else None
    # STRICT: a vocabulary that only TIES random same-size subsets carries no
    # content -- its gain is arity (a max over more channels wins argmax ties).
    # test_vocab_calibrate.py builds exactly that case from pure-noise words.
    beats = [int(v > np.percentile(d, 95) + 1e-9) for v, d, _ in ctrl]
    beats_p = [int(v > np.percentile(d, 95) + 1e-9) for v, _, d in ctrl]
    sg = np.array(sub_gate)
    exB = res['B'] - res['A']
    log('\n## Gates G4-G5\n')
    log(f'- G4 lever 1 B − A {exB.mean():+.2f} ± {exB.std(ddof=1):.2f} and lever 2 C − B '
        f'{summary["C-B"]["mean"]:+.2f} ± {summary["C-B"]["sd"]:.2f}; recorded +1.16 ± 0.15 / '
        f'+1.16 ± 0.19 (full resolution, 40k px/tile)')
    log(f'- G5 subsample vs exact B − A, max |Δ| over folds '
        f'{np.abs(sg - exB).max():.3f} (bar 0.15) '
        f'{"✅" if np.abs(sg - exB).max() <= 0.15 else "⛔"}')
    log('\n## Predictions (prereg/predict_vocabulary_calibration.md)\n')
    log(f'- **V1** V − B clears the gate: **{"HOLDS" if VB["gate"] else "FAILS"}** '
        f'({VB["mean"]:+.2f} ± {VB["sd"]:.2f}; predicted +0.6, range +0.2 to +1.5)')
    log(f'- **V2** O − B < +3.0: **{"HOLDS" if OB["mean"] < 3.0 else "FAILS"}** ({OB["mean"]:+.2f})')
    if n_soil is not None:
        log(f'- **V3** `barren` keeps `soil` in ≥ 4/5 folds: '
            f'**{"HOLDS" if n_soil >= 4 else "FAILS"}** ({n_soil}/{args.folds})')
    v4 = VCC['mean'] > 0 and VCC['mean'] < VB['mean']
    log(f'- **V4** 0 < VC − C < V − B: **{"HOLDS" if v4 else "FAILS"}** '
        f'(VC − C {VCC["mean"]:+.2f}, V − B {VB["mean"]:+.2f})')
    log(f'- **V5** V beats control R p95 in ≥ 4/5 folds: '
        f'**{"HOLDS" if sum(beats) >= 4 else "FAILS"}** ({sum(beats)}/{args.folds})')
    log(f'- **V5+** (amendment 1) V beats control R+ p95 in ≥ 4/5 folds: '
        f'**{"HOLDS" if sum(beats_p) >= 4 else "FAILS"}** ({sum(beats_p)}/{args.folds})'
        f' -- the arity check that decides what a V1 pass means')
    closed = (not VB['gate']) and (not VCC['gate'])
    log(f'\n**CLOSURE (V1 and VC − C both fail): {"FIRES" if closed else "does not fire"}**')
    if not gate_ok:
        log('\n⛔ Gates G1-G3 failed above -- this whole report is void.')

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(out_lines) + '\n')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(
            summary=summary, gates_ok=gate_ok, V5_beats=beats, V5plus_beats=beats_p,
            folds=[dict(V=vocab_names(params[k]['V'], words), O=vocab_names(params[k]['O'], words),
                        wC=params[k]['wC'].tolist(), wVC=params[k]['wVC'].tolist(),
                        tB=params[k]['tB'].tolist(), tV=params[k]['tV'].tolist(),
                        tVC=params[k]['tVC'].tolist()) for k in range(args.folds)],
            control=[dict(V=v, draws=d.tolist(), draws_plus=dp.tolist()) for v, d, dp in ctrl]), indent=1))


# --------------------------------------------------------------------------- #
CFG = '''# GENERATED by scripts/vocab_calibrate.py (P2) -- do not hand-edit.
# Rung {rung}: {what}
# Fitted on the {ncal} calibration tiles of {deploy}; evaluated on the {nheld}
# DISJOINT tiles listed in ann_file. Predicted from the stride-{stride} cache: mIoU {pred:.2f}.
# prereg/predict_vocabulary_calibration.md, gate V6: eval.py within 0.15 of this.
_base_ = './{base}'

model = dict(
{cls_line}    prob_thd=[{thd}],
{scale_line})

test_dataloader = dict(dataset=dict(ann_file='{split}'))
'''


def deploy(args, files, stems, X, G, pool_idx, pub, words, classes, bg, tau, nc, W, log,
           out_lines, gate_ok):
    d = json.loads(Path(args.deploy_json).read_text())
    cal_set = set(d['cal_stems'])
    missing = cal_set - set(stems)
    if missing:
        raise SystemExit(f'{len(missing)} calibration stems are not in the cache')
    cal = np.array([i for i, s in enumerate(stems) if s in cal_set])
    held = np.array([i for i, s in enumerate(stems) if s not in cal_set])
    log(f'## P2 -- deployment: {len(cal)} calibration tiles from {args.deploy_json}, '
        f'{len(held)} held out\n')
    Xc, Gc = rows(X, G, cal)
    p = fit_all(Xc, Gc, pool_idx, pub, bg, nc, log)
    owner_of = [None] * len(files)
    for i in held:
        owner_of[i] = 0
    rp = rung_params(p, pub, tau, nc)
    CM = exact_eval(files, owner_of, {0: rp}, [0], nc, W, bg)[0]
    pred = {r: full_and_real(CM[r], bg) for r in rp}
    log('\n| rung | predicted mIoU | catch-all-excluded |')
    log('|---|---|---|')
    for r in rp:
        log(f'| {r} | {pred[r][0]:.2f} | {pred[r][1]:.2f} |')
    log('\nV − B {:+.2f} · VC − C {:+.2f} · VC − A {:+.2f}'.format(
        pred['V'][0] - pred['B'][0], pred['VC'][0] - pred['C'][0], pred['VC'][0] - pred['A'][0]))
    log('\nchosen vocabulary:')
    for c in range(nc):
        log(f'  {classes[c]:<14} {", ".join(words[i] for i in p["V"][c])}'
            f'   (published: {", ".join(words[i] for i in pub[c])})')

    if args.cfg_dir and args.split_out:
        cd = Path(args.cfg_dir).expanduser()
        sp = Path(args.split_out).expanduser()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text('\n'.join(sorted(stems[i] for i in held)) + '\n')
        cls_name = f'cls_loveda_{args.tag}.txt'
        (cd / cls_name).write_text('\n'.join(','.join(words[i] for i in v) for v in p['V']) + '\n')
        what = {'B': 'published vocabulary, per-class tau',
                'C': 'published vocabulary, per-class tau + class_scale',
                'V': 'CALIBRATED vocabulary, per-class tau',
                'VC': 'CALIBRATED vocabulary, per-class tau + class_scale'}
        runs = [f'python eval.py ./configs/cfg_loveda.py '
                f'--cfg-options test_dataloader.dataset.ann_file={sp}']
        for r in ['B', 'C', 'V', 'VC']:
            v, w, t = rp[r]
            name = f'cfg_loveda_{args.tag}_{r}.py'
            (cd / name).write_text(CFG.format(
                rung=r, what=what[r], ncal=len(cal), deploy=args.deploy_json, nheld=len(held),
                stride=json.loads((Path(args.cache).expanduser() / '_meta.json').read_text())['stride'],
                pred=pred[r][0], base='cfg_loveda.py',
                cls_line=(f"    classname_path='./configs/{cls_name}',\n" if r in ('V', 'VC') else ''),
                thd=', '.join(f'{x:.3f}' for x in t),
                scale_line=('' if r in ('B', 'V') else
                            '    class_scale=[' + ', '.join(f'{x:.4f}' for x in w) + '],\n'),
                split=sp))
            runs.append(f'python eval.py ./configs/{name}')
        log(f'\nwrote {cls_name}, four configs and {sp}. From ~/SegEarth-OV-3:')
        for r in runs:
            log('    ' + r)

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text('\n'.join(out_lines) + '\n')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(
            gates_ok=gate_ok, pred={r: pred[r][:2] for r in pred},
            V=vocab_names(p['V'], words), wC=p['wC'].tolist(), wVC=p['wVC'].tolist(),
            tB=p['tB'].tolist(), tC=p['tC'].tolist(), tV=p['tV'].tolist(),
            tVC=p['tVC'].tolist()), indent=1))


if __name__ == '__main__':
    main()
