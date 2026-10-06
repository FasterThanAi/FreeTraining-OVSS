"""
Idea 2 — label-free per-class thresholds from the AGREEMENT of independent pipelines.

WHY. Per-class τ needs the local precision curve q(b) of each class (THRESHOLD_LAW §10–11),
to about ±0.05. No single-model statistic reaches it (§12: best 0.111), and moving a curve
between regions fails because the class-conditional scores themselves move (LABEL_SHIFT_RESULTS).
So the curve has to be estimated ON THE TARGET, WITHOUT LABELS.

THE IDEA. We already have three pipelines with unrelated backbones on the same tiles:
SAM 3 (SegEarth-OV3), CLIP + SimFeatUp (SegEarth-OV) and CLIP + DINOv3 (ConInfer). Treat them
as three noisy annotators and fit a Dawid–Skene model (Dawid & Skene 1979) to their votes on the
UNLABELLED target: latent class g, prior π, one confusion matrix Θ_k[g, vote] per model.
For a TARGET model k, the posterior of g given the OTHER two models' votes is a soft label that
does not use k's own score, so

    H_exp[g, p_k, b_k] = Σ_{w_a, w_b} T_k[p_k, b_k, w_a, w_b] · P(g | w_a, w_b)

is a first estimate of k's labelled histogram. It is biased (it ignores what k's own score says
about g), so k's (pred, bin) is added as a FOURTH annotator with its own confusion matrix
Θ_k[g, p, b], fitted by EM with the other parameters held (`refine`); the resulting
N(p,b)·P(g | p, b, w_a, w_b) is the estimated histogram, and τ is refit on it with `fit`.
Unbiased if the target's errors are conditionally independent of the other two given g — the
assumption that decides the idea, and the P* arm below measures it directly.

A vote is (argmax class, confidence quartile), 4 bins per model: two below the model's published
τ and two above, split at the label-free median of each side. So a thresholded vote is
recoverable (bins 0–1 → catch-all) and the alphabet is 4·nc per model.

ARMS, all on the SAME held-out tiles in each of 5 folds (Δ against A on those tiles):

  A     published τ                                                       baseline
  DS    τ fitted on H_exp with the Dawid–Skene posterior    ⭐ the method, label-free
  CONS  τ fitted on pixels where the other two thresholded votes agree,
        their shared class as the pseudo-label                             label-free baseline
  P*    the same EM with π and the other two models' confusion matrices taken from the LABELS
        ⛔ the CEILING of the idea. If P* fails, the models' errors are correlated given the
        class and no estimator of π or Θ can help.
  M     τ fitted on 200 labelled tiles from the other folds               what labels buy
  O     τ fitted on the evaluation tiles themselves               ⛔ peeking upper bound

Dawid–Skene is fitted TRANSDUCTIVELY on each evaluation fold's unlabelled votes, as it would be
in deployment (you have the target imagery, not its labels).

    python scripts/agreement_calibration.py --name LoveDA \
        --cache sam3=~/outputs/loveda_full_all/cache:0.5 \
        --cache segov=~/outputs/segearthov_loveda/cache:0.3 \
        --cache coninfer=~/outputs/coninfer_loveda_full/cache:0.8 \
        --md out.md --json out.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, NBINS         # noqa: E402
from tau_cv import fit                                            # noqa: E402

Q = 4                 # confidence bins per vote
SCALE = 1e9           # soft histograms -> integer counts for confusion_at
COARSE = 10           # bins pooled for the curve-error diagnostic


# ------------------------------------------------------------------ Dawid–Skene
def dawid_skene(V, nc, A, iters=500, tol=1e-9, eps=1e-3):
    """V: (A, A, A) counts over the three models' votes (alphabet A = nc*Q).
    Returns π (nc,) and Θ list of (nc, A). Initialised from the majority of the
    argmax-class component, which anchors the latent class identities."""
    idx = np.array(np.nonzero(V)).T                       # (n, 3) observed triples
    w = V[tuple(idx.T)].astype(np.float64)
    cls = idx // Q                                         # argmax class of each vote
    post = np.full((len(idx), nc), eps)
    for k in range(3):
        post[np.arange(len(idx)), cls[:, k]] += 1.0
    post /= post.sum(1, keepdims=True)
    prev = None
    for _ in range(iters):
        pi = (post * w[:, None]).sum(0)
        pi = (pi + eps) / (pi + eps).sum()
        th = []
        for k in range(3):
            t = np.full((nc, A), eps)
            np.add.at(t.T, idx[:, k], post * w[:, None])
            th.append(t / t.sum(1, keepdims=True))
        lp = np.log(pi)[None, :] + sum(np.log(th[k][:, idx[:, k]].T) for k in range(3))
        lp -= lp.max(1, keepdims=True)
        post = np.exp(lp)
        post /= post.sum(1, keepdims=True)
        ll = pi
        if prev is not None and np.abs(ll - prev).sum() < tol:
            break
        prev = ll
    return pi, th


def posterior_pair(pi, th_a, th_b):
    """P(g | w_a, w_b) as (A, A, nc) under conditional independence."""
    p = pi[None, None, :] * th_a.T[:, None, :] * th_b.T[None, :, :]
    s = p.sum(-1, keepdims=True)
    return np.divide(p, s, out=np.zeros_like(p), where=s > 0)


def expected_hist(T, post):
    """T: (p, b, w_a, w_b) counts for the target; post: (w_a, w_b, g). -> (g, p, b) float.
    ⚠️ Biased as an estimate of the labelled histogram: it ignores what the target's own
    score says about g. Used only for the consensus arm and to initialise `refine`."""
    return np.einsum('pbxy,xyg->gpb', T.astype(np.float64), post)


def refine(T, pi, th_a, th_b, iters=200, tol=1e-7, eps=1e-12):
    """Dawid–Skene with the TARGET as a fourth annotator whose alphabet is its own
    (pred, bin): estimate Θ_k[g, p, b] by EM with π, Θ_a, Θ_b held fixed, then return the
    expected labelled histogram N(p,b,w)·P(g | p,b,w_a,w_b) summed over w.
    Consistent under conditional independence; `expected_hist` alone is not."""
    Tf = T.astype(np.float64)
    ab = th_a.T[:, None, :] * th_b.T[None, :, :]          # (w_a, w_b, g)
    prior = pi[None, None, :] * ab
    H = np.einsum('pbxy,xyg->gpb', Tf, prior / np.maximum(prior.sum(-1, keepdims=True), eps))
    prev = None
    for _ in range(iters):
        n = H.sum((1, 2), keepdims=True)
        thk = H / np.maximum(n, eps)                       # Θ_k[g, p, b]
        # E-step: P(g | p,b,w) ∝ π_g Θ_a Θ_b Θ_k ; accumulate Σ_w T · post
        num = prior[None, None] * np.moveaxis(thk, 0, -1)[:, :, None, None, :]   # p,b,x,y,g
        post = num / np.maximum(num.sum(-1, keepdims=True), eps)
        H = np.einsum('pbxy,pbxyg->gpb', Tf, post)
        if prev is not None and np.abs(H - prev).sum() / H.sum() < tol:
            break
        prev = H
    return H


def to_int(H):
    s = H.sum()
    return np.rint(H / s * SCALE).astype(np.int64) if s > 0 else H.astype(np.int64)


# ------------------------------------------------------------------ loading
def parse_cache(s):
    name, _, rest = s.partition('=')
    path, _, tau = rest.rpartition(':')
    return name, Path(path).expanduser(), float(tau)


def vote_edges(files, tau, nbins_sample=40, px=20000, seed=0):
    """Label-free medians of conf below and above τ, on a sample of tiles."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), min(nbins_sample, len(files)), replace=False)
    lo, hi = [], []
    for i in pick:
        c = np.load(files[i])['conf'].astype(np.float32).ravel()
        c = c[rng.choice(c.size, min(px, c.size), replace=False)]
        lo.append(c[c < tau]); hi.append(c[c >= tau])
    lo, hi = np.concatenate(lo), np.concatenate(hi)
    return (float(np.median(lo)) if lo.size else tau / 2,
            float(np.median(hi)) if hi.size else (1 + tau) / 2)


def votes(pred, conf, tau, edges, nc):
    q = np.where(conf < tau, np.where(conf < edges[0], 0, 1), np.where(conf < edges[1], 2, 3))
    return np.clip(pred, 0, nc - 1) * Q + q


def thresholded(w, bg):
    """class of a vote after the published threshold."""
    c = w // Q
    return np.where(w % Q < 2, bg, c)


# ------------------------------------------------------------------ diagnostics
def curve_error(Hest, Htrue, real):
    """Mean |q̂(b) − q(b)| over real classes, bins pooled by COARSE, weighted by the
    true count of pixels the class wins in that bin. q(b) = P(gt = c | pred = c, bin b)."""
    num = den = 0.0
    nb = Htrue.shape[2] // COARSE
    for c in real:
        def q(H):
            col = H[:, c, :].astype(np.float64).reshape(H.shape[0], nb, COARSE).sum(-1)
            n = col.sum(0)
            return np.divide(col[c], n, out=np.full(nb, np.nan), where=n > 0), n
        qe, _ = q(Hest)
        qt, n = q(Htrue)
        ok = np.isfinite(qe) & np.isfinite(qt) & (n > 0)
        num += (np.abs(qe - qt)[ok] * n[ok]).sum()
        den += n[ok].sum()
    return num / den if den else float('nan')


def scores(C, bg):
    v = per_class_iou(C)
    return float(np.nanmean(v)), float(np.nanmean([v[c] for c in range(len(v)) if c != bg])), v


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', action='append', required=True,
                    help='name=path:published_tau, exactly three')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--calib', type=int, default=200, help='labelled tiles for arm M')
    ap.add_argument('--objective', choices=['all', 'real'], default='real')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default='agreement')
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    if len(a.cache) != 3:
        raise SystemExit('give exactly three --cache name=path:tau')
    M = [parse_cache(s) for s in a.cache]
    names = [m[0] for m in M]

    LBs = [labels.from_cache(m[1]) for m in M]
    if len({L.n for L in LBs}) != 1 or len({L.bg for L in LBs}) != 1:
        raise SystemExit(f'class count or catch-all differ: {[str(L) for L in LBs]}')
    for L in LBs[1:]:
        if L.names != LBs[0].names:
            print(f'  ⚠️ class names differ, paired by index: {LBs[0].names} vs {L.names}')
    LB = LBs[0]
    nc, bg = LB.n, LB.bg - 1
    real = [c for c in range(nc) if c != bg]
    A = nc * Q

    sets = [{p.stem: p for p in m[1].glob('*.npz')} for m in M]
    common = sorted(set(sets[0]) & set(sets[1]) & set(sets[2]))
    smallest = min(len(s) for s in sets)
    print(f'  {a.name}: tiles {[len(s) for s in sets]}, common {len(common)}')
    if len(common) < 0.99 * smallest:
        raise SystemExit(f'only {len(common)} of {smallest} tiles are shared by name; fatal')
    edges = [vote_edges([sets[k][t] for t in common], M[k][2], seed=a.seed + k) for k in range(3)]
    for k in range(3):
        print(f'  {names[k]}: τ {M[k][2]} | vote edges {edges[k][0]:.3f} / {edges[k][1]:.3f}')

    rng = np.random.default_rng(a.seed)
    fold_of = rng.permutation(len(common)) % a.folds
    F = a.folds
    G = np.zeros((F, nc, A, A, A), np.int64)               # gt × three votes
    T = np.zeros((F, 3, nc, NBINS, A, A), np.int64)        # target p, b × others' votes
    H = np.zeros((F, 3, nc, nc, NBINS), np.int64)          # true labelled hist per target
    Ht = [np.zeros((len(common), nc, nc, NBINS), np.int32) for _ in range(3)]
    bad = 0
    for i, t in enumerate(common):
        Z = [np.load(sets[k][t]) for k in range(3)]
        gts = [z['gt'] for z in Z]
        if any(g.shape != gts[0].shape or not np.array_equal(g, gts[0]) for g in gts[1:]):
            bad += 1
            continue
        gt = gts[0].astype(np.int64)
        m = gt > 0
        g = gt[m] - 1
        f = fold_of[i]
        W, P, B = [], [], []
        for k in range(3):
            conf = Z[k]['conf'].astype(np.float32)[m]
            pred = np.clip(Z[k]['pred'].astype(np.int64)[m], 0, nc - 1)
            W.append(votes(pred, conf, M[k][2], edges[k], nc))
            P.append(pred)
            B.append(np.clip((conf * NBINS).astype(np.int64), 0, NBINS - 1))
        G[f] += np.bincount(((g * A + W[0]) * A + W[1]) * A + W[2],
                            minlength=nc * A ** 3).reshape(nc, A, A, A)
        for k in range(3):
            o = [j for j in range(3) if j != k]
            T[f, k] += np.bincount(((P[k] * NBINS + B[k]) * A + W[o[0]]) * A + W[o[1]],
                                   minlength=nc * NBINS * A * A).reshape(nc, NBINS, A, A)
            h = np.bincount((g * nc + P[k]) * NBINS + B[k],
                            minlength=nc * nc * NBINS).reshape(nc, nc, NBINS)
            H[f, k] += h
            Ht[k][i] = h
        if (i + 1) % 200 == 0 or i + 1 == len(common):
            print(f'  {i + 1}/{len(common)}')
    if bad > 0.01 * len(common):
        raise SystemExit(f'{bad} of {len(common)} tiles have different gt across caches; fatal')
    if bad:
        print(f'  ⚠️ {bad} tiles with differing gt skipped')

    # --- error correlation between annotators, WITHIN each true class (labels, diagnostic only).
    # Marginal correlation is inflated by classes that are hard for every model; the
    # Dawid–Skene assumption is independence GIVEN the class, so that is what is measured.
    Gall = G.sum(0).astype(np.float64)
    gg, w0, w1, w2 = np.indices(Gall.shape)
    err = [thresholded(w, bg) != gg for w in (w0, w1, w2)]
    phi = {}
    for x, y in ((0, 1), (0, 2), (1, 2)):
        tot = wsum = 0.0
        for c in range(nc):
            Gc = Gall[c]
            n = Gc.sum()
            if n == 0:
                continue
            ex, ey = (Gc * err[x][c]).sum() / n, (Gc * err[y][c]).sum() / n
            exy = (Gc * (err[x][c] & err[y][c])).sum() / n
            den = np.sqrt(ex * (1 - ex) * ey * (1 - ey))
            if den > 0:
                tot += n * (exy - ex * ey) / den
                wsum += n
        phi[f'{names[x]}~{names[y]}'] = float(tot / wsum) if wsum else float('nan')

    arms = ['A', 'DS', 'CONS', 'P*', 'M', 'O']
    out = {}
    for k in range(3):
        o = [j for j in range(3) if j != k]
        pub = np.full(nc, M[k][2])
        res = {r: {'full': [], 'real': [], 'pc': []} for r in arms}
        cerr = {'DS': [], 'CONS': [], 'P*': []}
        pis = []
        for f in range(F):
            ev = fold_of == f
            Hev = H[f, k]
            # Dawid–Skene on this fold's unlabelled votes
            pi, th = dawid_skene(G[f].sum(0), nc, A)
            pis.append((pi, Hev.sum((1, 2)) / max(Hev.sum(), 1)))
            Tk = T[f, k]
            Hds = refine(Tk, pi, th[o[0]], th[o[1]])
            # oracle: π and the other two confusion matrices taken from the labels
            Gl = G[f].astype(np.float64)
            pil = Gl.sum((1, 2, 3)) / Gl.sum()
            thl = []
            for j in o:
                t = Gl.sum(axis=tuple(x for x in (1, 2, 3) if x != 1 + j))
                thl.append((t + 1e-6) / (t + 1e-6).sum(1, keepdims=True))
            Hps = refine(Tk, pil, thl[0], thl[1])
            # consensus pseudo-labels
            ca = thresholded(np.arange(A), bg)
            agree = ca[:, None] == ca[None, :]
            pc = np.zeros((A, A, nc))
            xa, xb = np.nonzero(agree)
            pc[xa, xb, ca[xa]] = 1.0
            Hcs = expected_hist(Tk, pc)
            for nm, He in (('DS', Hds), ('CONS', Hcs), ('P*', Hps)):
                cerr[nm].append(curve_error(He, Hev, real))
            # matched arm: calib labelled tiles from the other folds
            pool = np.nonzero(~ev)[0]
            cal = rng.choice(pool, min(a.calib, len(pool)), replace=False)
            Hcal = Ht[k][cal].sum(0).astype(np.int64)
            Tx = {'A': pub,
                  'DS': fit(to_int(Hds), bg, NBINS, objective=a.objective),
                  'CONS': fit(to_int(Hcs), bg, NBINS, objective=a.objective),
                  'P*': fit(to_int(Hps), bg, NBINS, objective=a.objective),
                  'M': fit(Hcal, bg, NBINS, objective=a.objective),
                  'O': fit(Hev, bg, NBINS, objective=a.objective)}
            line = []
            for r in arms:
                fu, rl, v = scores(confusion_at(Hev, Tx[r], bg, NBINS), bg)
                res[r]['full'].append(fu); res[r]['real'].append(rl); res[r]['pc'].append(v)
                line.append(f'{r} {rl:.2f}')
            print(f'  target {names[k]} fold {f + 1}: ' + ' | '.join(line))
        rows = []
        for r in arms[1:]:
            dr = np.array(res[r]['real']) - np.array(res['A']['real'])
            df = np.array(res[r]['full']) - np.array(res['A']['full'])
            rows.append(dict(arm=r, d_real=float(dr.mean()), sd_real=float(dr.std(ddof=1)),
                             d_full=float(df.mean()), sd_full=float(df.std(ddof=1)),
                             pos=int((dr > 0).sum()),
                             curve_err=float(np.mean(cerr[r])) if r in cerr else None))
        pc = {r: np.nanmean(np.array(res[r]['pc']) - np.array(res['A']['pc']), 0) for r in arms}
        out[names[k]] = dict(A_real=float(np.mean(res['A']['real'])),
                             A_full=float(np.mean(res['A']['full'])), rows=rows,
                             pc={r: [float(x) for x in pc[r]] for r in arms[1:]},
                             prior_l1=float(np.mean([np.abs(p - t).sum() for p, t in pis])))

    # ------------------------------------------------------------------ report
    md = [f'# Agreement calibration — {a.name}\n',
          f'- models: ' + ', '.join(f'**{n}** (τ {M[k][2]})' for k, n in enumerate(names))
          + f' · {len(common) - bad} shared tiles · {F} folds · objective `{a.objective}` · '
          f'M uses {a.calib} labelled tiles\n',
          '## Error correlation between models, within class (φ of thresholded-vote errors; labels used)\n',
          '| pair | φ |', '|---|---|'] + [f'| {p} | {v:+.3f} |' for p, v in phi.items()]
    for n in names:
        R = {r['arm']: r for r in out[n]['rows']}
        md += [f'\n## Target: {n} — Δ vs published τ on the same held-out tiles\n',
               f'Rung A land cover **{out[n]["A_real"]:.2f}**, full {out[n]["A_full"]:.2f}. '
               f'DS prior L1 error {out[n]["prior_l1"]:.3f}.\n',
               '| arm | uses on the target | Δ land cover | Δ full | folds + | curve error |',
               '|---|---|---|---|---|---|']
        uses = {'DS': '⭐ unlabelled votes of the other two (Dawid–Skene)',
                'CONS': 'unlabelled: other two agree', 'P*': '⛔ labelled π and Θ of the other two',
                'M': f'{a.calib} labelled tiles', 'O': '⛔ evaluation labels'}
        for r in arms[1:]:
            x = R[r]
            ce = f'{x["curve_err"]:.3f}' if x['curve_err'] is not None else '—'
            md.append(f'| **{r}** | {uses[r]} | **{x["d_real"]:+.2f}** ± {x["sd_real"]:.2f} | '
                      f'{x["d_full"]:+.2f} ± {x["sd_full"]:.2f} | {x["pos"]}/{F} | {ce} |')
        md += ['\n| class | ' + ' | '.join(arms[1:]) + ' |', '|---' * len(arms) + '|']
        for c in range(nc):
            md.append(f'| {LB.names[c]}{" *(catch-all)*" if c == bg else ""} | '
                      + ' | '.join(f'{out[n]["pc"][r][c]:+.2f}' for r in arms[1:]) + ' |')
    text = '\n'.join(md)
    print('\n' + text)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(text)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(dict(name=a.name, phi=phi, targets=out),
                                                        indent=1))
    for n in names:
        R = {r['arm']: r for r in out[n]['rows']}
        print(f'SUMMARY | {a.name} | target {n} | A {out[n]["A_real"]:.2f} | '
              + ' | '.join(f'{r} {R[r]["d_real"]:+.2f}' for r in arms[1:])
              + f' | curve err DS {R["DS"]["curve_err"]:.3f} P* {R["P*"]["curve_err"]:.3f}')


if __name__ == '__main__':
    main()
