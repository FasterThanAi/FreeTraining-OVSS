"""
Label-shift threshold transfer: fit per-class τ for a NEW region with ZERO labels there.

WHY. Per-class τ works everywhere it is fitted on the distribution it is evaluated on, and
fails when it is moved: LoveDA rural→urban −1.11, urban→rural −0.40, train→val −0.12
(WEEK3 §9b/§9e). The label-free route to the threshold is closed because nothing estimates
the local precision curve q(b) to ±0.05 without labels (THRESHOLD_LAW_RESULTS §11–12).

THE IDEA. Under LABEL SHIFT the class proportions change between regions but each class's
score behaviour does not: P(pred, bin | gt) is the same in source and target. Then the whole
target histogram is determined by the source class-conditionals and the target class priors:

    H_t[g, p, b]  ∝  π_t(g) · P_s(p, b | g)

and π_t can be estimated from UNLABELLED target predictions (maximum-likelihood label shift,
Saerens et al. 2002; or BBSE, Lipton et al. 2018). Refit τ on the reconstructed H_t with the
SAME `fit` used everywhere else. Every quantity on the target side is label-free except the
oracle rows, which are marked.

ARMS, all scored on the SAME held-out target tiles within a draw:

  A     published τ                                               (baseline)
  S     τ fitted on all labelled SOURCE tiles, copied             (what fails today)
  R*    reweighted source, TRUE target priors      ⛔ oracle priors — the CEILING of the idea
  Rm    reweighted source, priors by MLLS-EM on unlabelled target   ⭐ the method
  Rb    reweighted source, priors by BBSE on unlabelled target
  M     τ fitted on N labelled TARGET tiles (the matched protocol)  (what labels buy)
  O     τ fitted on the evaluation tiles themselves  ⛔ peeking oracle (upper bound)

R* is the kill test: if even the TRUE priors cannot recover the target thresholds, label shift
is the wrong model of the shift and no prior estimator can help. Its TV distance between the
reconstructed and the true target histogram measures how badly P(p,b|g) moved.

⚠️ The unlabelled target marginal is taken over pixels with valid ground truth (mask > 0),
to match the evaluation pixels. That uses the no-data mask, not the class labels.

    # one cache split by a domain map (LoveDA urban / rural)
    python scripts/label_shift_transfer.py --cache ~/outputs/loveda_full_all/cache \
        --map ~/splits/loveda_domain.txt --src rural --dst urban --tau 0.5 --md out.md
    # two caches (train -> val, Potsdam -> Vaihingen)
    python scripts/label_shift_transfer.py --src-cache A --dst-cache B --tau 0.1 --md out.md
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, NBINS         # noqa: E402
from tau_cv import per_tile_hists, fit                            # noqa: E402

SCALE = 1e9          # reconstructed histograms are scaled to integer counts for confusion_at


# ------------------------------------------------------------------ the estimators
def conditionals(Hs):
    """P_s(p, b | g) as (nc, nc*nbins); rows of absent classes are zero."""
    nc = Hs.shape[0]
    flat = Hs.reshape(nc, -1).astype(np.float64)
    n = flat.sum(1, keepdims=True)
    return np.divide(flat, n, out=np.zeros_like(flat), where=n > 0), n.ravel() > 0


def priors_true(Hd):
    g = Hd.sum((1, 2)).astype(np.float64)
    return g / g.sum()


def priors_mlls(Hd, P, present, iters=2000, tol=1e-10):
    """Maximum-likelihood label shift (EM on a mixture with KNOWN components).
    Uses only the target's (pred, bin) marginal — no target labels."""
    q = Hd.sum(0).reshape(-1).astype(np.float64)
    q = q / q.sum()
    nc = P.shape[0]
    pi = np.where(present, 1.0, 0.0)
    pi /= pi.sum()
    for _ in range(iters):
        w = pi[:, None] * P                       # (nc, Z)
        den = w.sum(0)
        post = np.divide(w, den, out=np.zeros_like(w), where=den > 0)
        new = (post * q).sum(1)
        new = np.where(present, new, 0.0)
        new /= new.sum()
        if np.abs(new - pi).sum() < tol:
            pi = new
            break
        pi = new
    return pi


def priors_bbse(Hd, Hs, present):
    """Black-box shift estimation on the hard prediction: solve C π = q, C[p, g] = P_s(p | g)."""
    nc = Hs.shape[0]
    Cg = Hs.sum(2).astype(np.float64)             # (g, p)
    n = Cg.sum(1, keepdims=True)
    C = np.divide(Cg, n, out=np.zeros_like(Cg), where=n > 0).T   # (p, g)
    q = Hd.sum((0, 2)).astype(np.float64)
    q /= q.sum()
    cols = np.where(present)[0]
    sol, *_ = np.linalg.lstsq(C[:, cols], q, rcond=None)
    pi = np.zeros(nc)
    pi[cols] = np.clip(sol, 0, None)
    return pi / pi.sum() if pi.sum() > 0 else np.where(present, 1.0, 0) / present.sum()


def reconstruct(P, pi, nc, nbins):
    """Expected target histogram under label shift, as integer counts."""
    H = (pi[:, None] * P) * SCALE
    return np.rint(H).astype(np.int64).reshape(nc, nc, nbins)


def tv(Ha, Hb, coarse=10):
    """Total variation between two (g, p, bin) histograms, bins pooled by `coarse` so that
    sampling noise in a sparse 200-bin histogram does not dominate. Read it against the
    no-shift FLOOR (the same reconstruction built from held-in target tiles)."""
    def f(H):
        nc, _, nb = H.shape
        x = H.astype(np.float64).reshape(nc, nc, nb // coarse, coarse).sum(-1).ravel()
        return x / x.sum()
    return 0.5 * np.abs(f(Ha) - f(Hb)).sum()


# ------------------------------------------------------------------ loading
def list_tiles(cache, exclude_re=None):
    files = sorted(Path(cache).expanduser().glob('*.npz'))
    if exclude_re:
        rx = re.compile(exclude_re)
        files = [f for f in files if not rx.search(f.stem)]
    if not files:
        raise SystemExit(f'no .npz under {cache}')
    return files


def read_map(path):
    m = {}
    for line in Path(path).expanduser().read_text().splitlines():
        if line.strip():
            k, _, v = line.partition('\t')
            m[k.strip()] = v.strip().lower()
    return m


def scores(C, bg):
    v = per_class_iou(C)
    full = float(np.nanmean(v))
    real = float(np.nanmean([v[c] for c in range(len(v)) if c != bg]))
    return full, real, v


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', help='one cache, split by --map into --src / --dst')
    ap.add_argument('--map', help='tile<TAB>domain file')
    ap.add_argument('--src', help='source domain name (with --map)')
    ap.add_argument('--dst', help='target domain name (with --map)')
    ap.add_argument('--src-cache')
    ap.add_argument('--dst-cache')
    ap.add_argument('--src-exclude-re', default=None)
    ap.add_argument('--dst-exclude-re', default=None)
    ap.add_argument('--tau', type=float, required=True, help='published τ (rung A)')
    ap.add_argument('--calib', type=int, default=200, help='target tiles for the matched arm M')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--objective', choices=['all', 'real'], default='real')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default=None, help='label for the report')
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    if a.cache:
        if not (a.map and a.src and a.dst):
            raise SystemExit('--cache needs --map, --src and --dst')
        files = list_tiles(a.cache)
        m = read_map(a.map)
        miss = [f.stem for f in files if f.stem not in m]
        if miss:
            raise SystemExit(f'{len(miss)} tiles missing from {a.map} (e.g. {miss[:3]}); fatal')
        sfiles = [f for f in files if m[f.stem] == a.src.lower()]
        dfiles = [f for f in files if m[f.stem] == a.dst.lower()]
        LB = labels.from_cache(a.cache)
        name = a.name or f'{Path(a.cache).parent.name}: {a.src} → {a.dst}'
    else:
        if not (a.src_cache and a.dst_cache):
            raise SystemExit('give --cache/--map/--src/--dst or --src-cache/--dst-cache')
        sfiles = list_tiles(a.src_cache, a.src_exclude_re)
        dfiles = list_tiles(a.dst_cache, a.dst_exclude_re)
        LB = labels.from_cache(a.src_cache)
        LD = labels.from_cache(a.dst_cache)
        if LB.n != LD.n or LB.bg != LD.bg:
            raise SystemExit(f'class lists differ: {LB} vs {LD}')
        if LB.names != LD.names:
            print(f'  ⚠️ class names differ, paired by index: {LB.names} vs {LD.names}')
        name = a.name or f'{Path(a.src_cache).parent.name} → {Path(a.dst_cache).parent.name}'
    if not sfiles or not dfiles:
        raise SystemExit(f'empty side: {len(sfiles)} source, {len(dfiles)} target tiles')
    if len(dfiles) <= a.calib:
        raise SystemExit(f'target has {len(dfiles)} tiles, not more than --calib {a.calib}')
    nc, bg = LB.n, LB.bg - 1
    real = [c for c in range(nc) if c != bg]
    print(f'  {name}\n  classes: {LB}\n  source {len(sfiles)} tiles | target {len(dfiles)} tiles\n')

    PS = per_tile_hists(sfiles, nc, NBINS)
    PD = per_tile_hists(dfiles, nc, NBINS)
    Hs = PS.sum(0).astype(np.int64)
    P, present = conditionals(Hs)
    if not present.all():
        print(f'  ⚠️ classes absent from the source: '
              f'{[LB.names[c] for c in range(nc) if not present[c]]} — their prior cannot be moved')
    tau_S = fit(Hs, bg, NBINS, objective=a.objective)
    pub = np.full(nc, a.tau)
    rng = np.random.default_rng(a.seed)

    arms = ['A', 'S', 'R*', 'Rm', 'Rb', 'M', 'O']
    res = {k: {'full': [], 'real': [], 'pc': []} for k in arms}
    prior_err = {'Rm': [], 'Rb': [], 'S': []}
    tv_star, tv_floor = [], []
    taus_rec = {k: [] for k in ('S', 'R*', 'Rm', 'M', 'O')}
    pis = {'true': [], 'Rm': [], 'Rb': []}
    for r in range(a.repeats):
        perm = rng.permutation(len(dfiles))
        cal, ev = perm[:a.calib], perm[a.calib:]
        Hev = PD[ev].sum(0).astype(np.int64)
        Hcal = PD[cal].sum(0).astype(np.int64)
        pi_t = priors_true(Hev)
        pi_m = priors_mlls(Hev, P, present)
        pi_b = priors_bbse(Hev, Hs, present)
        pi_s = priors_true(Hs)
        prior_err['Rm'].append(np.abs(pi_m - pi_t).sum())
        prior_err['Rb'].append(np.abs(pi_b - pi_t).sum())
        prior_err['S'].append(np.abs(pi_s - pi_t).sum())
        pis['true'].append(pi_t); pis['Rm'].append(pi_m); pis['Rb'].append(pi_b)
        Rstar = reconstruct(P, pi_t, nc, NBINS)
        tv_star.append(tv(Rstar, Hev))
        Pc, presc = conditionals(Hcal)
        tv_floor.append(tv(reconstruct(Pc, pi_t * presc / (pi_t * presc).sum(), nc, NBINS), Hev))
        T = {'A': pub, 'S': tau_S,
             'R*': fit(Rstar, bg, NBINS, objective=a.objective),
             'Rm': fit(reconstruct(P, pi_m, nc, NBINS), bg, NBINS, objective=a.objective),
             'Rb': fit(reconstruct(P, pi_b, nc, NBINS), bg, NBINS, objective=a.objective),
             'M': fit(Hcal, bg, NBINS, objective=a.objective),
             'O': fit(Hev, bg, NBINS, objective=a.objective)}
        for k in taus_rec:
            taus_rec[k].append(T[k])
        line = []
        for k in arms:
            f, rl, v = scores(confusion_at(Hev, T[k], bg, NBINS), bg)
            res[k]['full'].append(f); res[k]['real'].append(rl); res[k]['pc'].append(v)
            line.append(f'{k} {rl:.2f}')
        print(f'  draw {r + 1}: land cover ' + ' | '.join(line))

    def d(k, met):
        x = np.array(res[k][met]) - np.array(res['A'][met])
        return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0), int((x > 0).sum())

    rows = []
    md = [f'# Label-shift threshold transfer — {name}\n',
          f'- source **{len(sfiles)}** labelled tiles · target **{len(dfiles)}** tiles '
          f'(matched arm M uses {a.calib} of them; the rest are evaluated) · published τ '
          f'**{a.tau}** · objective `{a.objective}` · {a.repeats} draws\n',
          '## Result — Δ against the published τ on the same held-out target tiles\n',
          '| arm | what it uses on the target | Δ land cover | Δ full | draws + |',
          '|---|---|---|---|---|']
    uses = {'S': 'nothing (source τ copied)', 'R*': '⛔ true class priors (oracle)',
            'Rm': '⭐ unlabelled predictions only (MLLS)', 'Rb': 'unlabelled predictions only (BBSE)',
            'M': f'{a.calib} labelled tiles', 'O': '⛔ the evaluation labels (peeking)'}
    for k in arms[1:]:
        mr, sr, pr = d(k, 'real')
        mf, sf, _ = d(k, 'full')
        rows.append(dict(arm=k, d_real=mr, sd_real=sr, d_full=mf, sd_full=sf, pos=pr))
        md.append(f'| **{k}** | {uses[k]} | **{mr:+.2f}** ± {sr:.2f} | {mf:+.2f} ± {sf:.2f} '
                  f'| {pr}/{a.repeats} |')
    md.append(f'\nRung A absolute: land cover **{np.mean(res["A"]["real"]):.2f}**, '
              f'full **{np.mean(res["A"]["full"]):.2f}**.')

    def gap(k):
        s, mm, x = d('S', 'real')[0], d('M', 'real')[0], d(k, 'real')[0]
        return (x - s) / (mm - s) if abs(mm - s) > 0.25 else float('nan')
    md += ['\n## The kill test and the method\n',
           f'- **Label-shift fit (TV between reconstructed and true target histogram, '
           f'true priors): {np.mean(tv_star):.4f}** against a no-shift floor of '
           f'**{np.mean(tv_floor):.4f}** (same reconstruction from {a.calib} held-in TARGET tiles). '
           f'Near the floor = label shift holds; far above it = the classes LOOK different.',
           f'- Prior error (L1): source priors as-is **{np.mean(prior_err["S"]):.3f}**, '
           f'MLLS **{np.mean(prior_err["Rm"]):.3f}**, BBSE **{np.mean(prior_err["Rb"]):.3f}**.',
           f'- Share of the copy→matched gap closed: R* **{gap("R*"):.0%}**, '
           f'Rm **{gap("Rm"):.0%}**, Rb **{gap("Rb"):.0%}** '
           f'(nan when matched and copied differ by < 0.25).']

    pt, pm, pb = (np.mean(pis[k], 0) for k in ('true', 'Rm', 'Rb'))
    ps = priors_true(Hs)
    md += ['\n## Class priors (mean over draws)\n',
           '| class | source | target (true) | MLLS | BBSE |', '|---|---|---|---|---|']
    for c in range(nc):
        md.append(f'| {LB.names[c]}{" *(catch-all)*" if c == bg else ""} | {ps[c]:.3f} | '
                  f'{pt[c]:.3f} | {pm[c]:.3f} | {pb[c]:.3f} |')

    md += ['\n## Per-class Δ IoU vs A (mean over draws)\n',
           '| class | S | R* | Rm | M | O |', '|---|---|---|---|---|---|']
    pc = {k: np.nanmean(np.array(res[k]['pc']) - np.array(res['A']['pc']), 0) for k in arms}
    for c in range(nc):
        md.append(f'| {LB.names[c]}{" *(catch-all)*" if c == bg else ""} | '
                  + ' | '.join(f'{pc[k][c]:+.2f}' for k in ('S', 'R*', 'Rm', 'M', 'O')) + ' |')

    md += ['\n## Fitted τ (mean over draws, real classes)\n',
           '| class | S | R* | Rm | M | O |', '|---|---|---|---|---|---|']
    for c in real:
        md.append(f'| {LB.names[c]} | '
                  + ' | '.join(f'{np.mean([t[c] for t in taus_rec[k]]):.3f}'
                               for k in ('S', 'R*', 'Rm', 'M', 'O')) + ' |')

    text = '\n'.join(md)
    print('\n' + text)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(text)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(dict(
            name=name, tau=a.tau, src_tiles=len(sfiles), dst_tiles=len(dfiles),
            calib=a.calib, repeats=a.repeats, tv_star=float(np.mean(tv_star)),
            tv_floor=float(np.mean(tv_floor)),
            prior_l1={k: float(np.mean(v)) for k, v in prior_err.items()},
            A_real=float(np.mean(res['A']['real'])), A_full=float(np.mean(res['A']['full'])),
            rows=rows), indent=1))
    print(f'SUMMARY | {name} | A {np.mean(res["A"]["real"]):.2f} | '
          + ' | '.join(f'{r["arm"]} {r["d_real"]:+.2f}' for r in rows)
          + f' | TV* {np.mean(tv_star):.4f} (floor {np.mean(tv_floor):.4f}) | prior L1 MLLS {np.mean(prior_err["Rm"]):.3f}')


if __name__ == '__main__':
    main()
