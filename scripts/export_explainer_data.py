"""Export the small tables the explainer PDF draws its figures from.

READ-ONLY. It writes nothing but `<out>.npz` and `<out>.json`: no config, no split
file, nothing under ~/SegEarth-OV-3, and it never touches the cache.

WHY IT EXISTS. `explainer/` explains, for the project guide, how the per-class
threshold (lever 1) and the per-class scale (lever 2) are computed on each dataset.
Its graphs need the (gt, pred, score-bin) histograms and the fitted vectors, which
live only in the caches on the workstation. This re-runs the fit EXACTLY as the
deployment scripts did -- same seed, same order of random draws, same functions
imported from them, not re-implemented -- and saves:

    H_*        (gt, pred, bin) histograms, 200 bins. Every IoU-vs-threshold curve,
               every local-precision curve and every confusion matrix in the PDF
               is arithmetic on these.
    tau_B      lever-1 thresholds (no scale)
    w, tau_C   lever-2 scales and the thresholds re-fitted under them
    sens       objective as a function of each class's scale, the others held at
               the fitted vector -- the curve the scale search climbs

Two modes, matching the two ways the method was deployed:

  deploy     one cache split into calibration / held-out tiles.
             Mirrors scripts/reorder_deploy.py (LoveDA, Potsdam, DLRSD).
  transfer   fit on one cache, evaluate on another.
             Mirrors scripts/scale_transfer.py (UAVid train -> val).

⭐ SELF-CHECK. It prints the same predicted mIoU rows the original scripts printed.
If they differ from the recorded values, the split or the fit is not the one that
was deployed, and the export must not be used. Recorded values:

    LoveDA   deploy   47.64 / 47.66 / 49.27 (subsampled rung 3)   results/week4/reorder_deploy.md
    Potsdam  deploy   see results/week4/reorder_deploy_potsdam.md
    DLRSD    deploy   37.33 / 39.09 / 44.45                       DLRSD_RESULTS.md §1
    UAVid    transfer 56.87 / 57.91 / 63.55                       UAVID_RESULTS.md §17
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                        # noqa: E402
import folds as foldlib                                              # noqa: E402
from tau_oracle import confusion_at, per_class_iou, miou, NBINS      # noqa: E402
from tau_cv import fit as fit_tau                                    # noqa: E402
from argmax_reorder import hist_at, fit_scale, load_full, score_w    # noqa: E402


def exact_hists(files, groups, w, nc):
    """EXACT (every labelled pixel) histograms at scale w, one per tile group.

    `groups` maps a name to a set of file indices. One pass over the cache.
    """
    out = {k: np.zeros((nc, nc, NBINS), np.int64) for k in groups}
    member = {}
    for k, idx in groups.items():
        for i in idx:
            member.setdefault(int(i), []).append(k)
    for i, f in enumerate(files):
        ks = member.get(i)
        if not ks:
            continue
        z = np.load(f)
        gt = z['gt'].astype(np.int32)
        m = gt > 0
        if not m.any():
            continue
        flat = z['logits'].astype(np.float32)[:, m].T
        H = hist_at(flat, gt[m], w, nc, NBINS)
        for k in ks:
            out[k] += H
        if (i + 1) % 200 == 0 or i + 1 == len(files):
            print(f'    {i + 1}/{len(files)}')
    return out


def sensitivity(S, G, w, bg, nc, grid, objective, tau_rounds):
    """sens[c, k]: objective with w_c = grid[k], every other class at the fit."""
    sens = np.zeros((nc, len(grid)))
    for c in range(nc):
        for k, g in enumerate(grid):
            t = w.copy()
            t[c] = g
            sens[c, k] = score_w(S, G, t, bg, nc, NBINS, objective, tau_rounds)[0]
        print(f'    sensitivity {c + 1}/{nc}')
    return sens


def w_grid(a):
    return np.round(np.exp(np.linspace(np.log(a.w_min), np.log(a.w_max), a.w_steps)), 3)


def save(out, meta, arrays):
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), **arrays)
    out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    kb = out.with_suffix('.npz').stat().st_size / 1024
    print(f'\n  wrote {out.with_suffix(".npz")} ({kb:.0f} KB) and {out.with_suffix(".json")}')


def deploy(a):
    """Mirror of reorder_deploy.main -- keep the order of rng calls identical."""
    grid = w_grid(a)
    LB = labels.from_cache(a.cache)
    nc, bg = LB.n, LB.bg - 1
    files = sorted(Path(a.cache).expanduser().glob('*.npz'))
    T = len(files)
    print(f'  {LB}\n  {T} tiles | tau {a.tau} | calib {a.calib} | seed {a.seed}')

    rng = np.random.default_rng(a.seed)
    S, G, PT = load_full(files, a.subsample, nc, NBINS, rng)
    if a.stratify_re:
        sid, _ = foldlib.parse_keys(files, a.stratify_re, '--stratify-re')
        cal, held = foldlib.stratified_draw(sid, a.calib, T, rng)
    else:
        idx = rng.permutation(T)
        cal, held = idx[:a.calib], idx[a.calib:]

    Scal, Gcal = S[cal].reshape(-1, nc), G[cal].reshape(-1)
    Shel, Ghel = S[held].reshape(-1, nc), G[held].reshape(-1)
    ones = np.ones(nc)

    H_cal = PT[cal].sum(0).astype(np.int64)
    H_held = PT[held].sum(0).astype(np.int64)
    H_all = PT.sum(0).astype(np.int64)
    del PT
    tau_B = fit_tau(H_cal, bg, NBINS, objective=a.objective)
    print('\n  fitting the scale (this is the slow step):')
    w, _ = fit_scale(Scal, Gcal, bg, nc, NBINS, grid, a.objective, a.w_rounds, a.tau_rounds)
    at_edge = getattr(fit_scale, 'at_edge', {})
    tau_C = fit_tau(hist_at(Scal, Gcal, w, nc, NBINS), bg, NBINS, objective=a.objective)

    # the three rows reorder_deploy printed, recomputed the same way
    Hh_w_sub = hist_at(Shel, Ghel, w, nc, NBINS)
    Hh_sub = hist_at(Shel, Ghel, ones, nc, NBINS)
    m_pub = miou(confusion_at(H_held, np.full(nc, a.tau), bg, NBINS))
    m_tau = miou(confusion_at(H_held, tau_B, bg, NBINS))
    m_all_sub = miou(confusion_at(Hh_w_sub, tau_C, bg, NBINS))
    m_tau_sub = miou(confusion_at(Hh_sub, tau_B, bg, NBINS))
    m_all_dbi = m_tau + (m_all_sub - m_tau_sub)

    print('\n  exact pass under the fitted scale:')
    ex = exact_hists(files, {'cal': cal, 'held': held}, w, nc)
    m_all_exact = miou(confusion_at(ex['held'], tau_C, bg, NBINS))

    sens = (sensitivity(Scal, Gcal, w, bg, nc, grid, a.objective, a.tau_rounds)
            if not a.no_sens else np.zeros((0, 0)))

    print('\n  ===== SELF-CHECK: compare with the recorded deployment =====')
    print(f'  A published tau        {m_pub:6.2f}')
    print(f'  B per-class tau        {m_tau:6.2f}')
    print(f'  C + scale (subsampled) {m_all_sub:6.2f}   debiased {m_all_dbi:6.2f}   '
          f'exact {m_all_exact:6.2f}')
    for i, n in enumerate(LB.names):
        print(f'    {n:<14} w {w[i]:6.3f}   tau_B {tau_B[i]:.3f}   tau_C {tau_C[i]:.3f}')

    meta = dict(mode='deploy', name=a.name, cache=str(a.cache), classes=LB.names,
                bg=int(bg), sink=bool(LB.sink), tau=a.tau, seed=a.seed,
                calib=int(len(cal)), held=int(len(held)), tiles=T,
                objective=a.objective, subsample=a.subsample,
                stratify_re=a.stratify_re, w_grid=grid.tolist(),
                w=w.tolist(), tau_B=tau_B.tolist(), tau_C=tau_C.tolist(),
                at_edge={k: [int(x) for x in v] for k, v in at_edge.items()},
                pred=dict(A=m_pub, B=m_tau, C_sub=m_all_sub, C_debiased=m_all_dbi,
                          C_exact=m_all_exact),
                cal_stems=sorted(files[i].stem for i in cal))
    save(a.out, meta, dict(H_all_w1=H_all, H_cal_w1=H_cal, H_held_w1=H_held,
                           H_cal_w=ex['cal'], H_held_w=ex['held'],
                           w=w, tau_B=tau_B, tau_C=tau_C, w_grid=grid, sens=sens))


def pick(cache, exclude_re):
    files = sorted(Path(cache).expanduser().glob('*.npz'))
    if exclude_re:
        files = [f for f in files if not re.search(exclude_re, f.stem)]
    if not files:
        raise SystemExit(f'no usable .npz under {cache}')
    return files


def transfer(a):
    """Mirror of scale_transfer.main arms A-C -- same seed offsets."""
    grid = np.round(np.exp(np.linspace(np.log(0.40), np.log(2.50), 11)), 3)
    LS, LD = labels.from_cache(a.src_cache), labels.from_cache(a.dst_cache)
    if LS.names != LD.names or LS.bg != LD.bg:
        raise SystemExit(f'class lists differ:\n  {LS.names}\n  {LD.names}')
    nc, bg = LD.n, LD.bg - 1
    src, dst = pick(a.src_cache, a.src_exclude_re), pick(a.dst_cache, None)
    if {f.name for f in src} & {f.name for f in dst}:
        raise SystemExit('src and dst share filenames')
    print(f'  {LD}\n  src {len(src)} tiles, dst {len(dst)} tiles')
    ones = np.ones(nc)

    S, G, PT = load_full(src, a.subsample, nc, NBINS, np.random.default_rng(a.seed + 1000))
    H_src = PT.sum(0).astype(np.int64)
    del PT
    Sf, Gf = S.reshape(-1, nc), G.ravel()
    tau_B = fit_tau(hist_at(Sf, Gf, ones, nc, NBINS), bg, NBINS,
                    rounds=a.tau_rounds, objective=a.objective)
    print('\n  fitting the scale on src (this is the slow step):')
    w, tau_C = fit_scale(Sf, Gf, bg, nc, NBINS, grid, a.objective, a.w_rounds, a.tau_rounds)
    at_edge = getattr(fit_scale, 'at_edge', {})

    print('\n  exact pass over dst:')
    all_dst = np.arange(len(dst))
    H_dst = exact_hists(dst, {'d': all_dst}, ones, nc)['d']
    H_dst_w = exact_hists(dst, {'d': all_dst}, w, nc)['d']
    H_src_w = hist_at(Sf, Gf, w, nc, NBINS)                  # subsampled, for curves
    m = [miou(confusion_at(H_dst, np.full(nc, a.tau), bg, NBINS)),
         miou(confusion_at(H_dst, tau_B, bg, NBINS)),
         miou(confusion_at(H_dst_w, tau_C, bg, NBINS))]

    sens = (sensitivity(Sf, Gf, w, bg, nc, grid, a.objective, a.tau_rounds)
            if not a.no_sens else np.zeros((0, 0)))

    print('\n  ===== SELF-CHECK: compare with the recorded transfer =====')
    for k, v in zip('ABC', m):
        print(f'  {k} {v:6.2f}')
    for i, n in enumerate(LD.names):
        print(f'    {n:<16} w {w[i]:6.3f}   tau_B {tau_B[i]:.3f}   tau_C {tau_C[i]:.3f}')

    meta = dict(mode='transfer', name=a.name, src_cache=str(a.src_cache),
                dst_cache=str(a.dst_cache), classes=LD.names, bg=int(bg),
                sink=bool(LD.sink), tau=a.tau, seed=a.seed, src_tiles=len(src),
                dst_tiles=len(dst), src_exclude_re=a.src_exclude_re,
                objective=a.objective, subsample=a.subsample, w_grid=grid.tolist(),
                w=w.tolist(), tau_B=tau_B.tolist(), tau_C=tau_C.tolist(),
                at_edge={k: [int(x) for x in v] for k, v in at_edge.items()},
                pred=dict(A=m[0], B=m[1], C_exact=m[2]))
    save(a.out, meta, dict(H_cal_w1=H_src, H_cal_w=H_src_w, H_held_w1=H_dst,
                           H_held_w=H_dst_w, w=w, tau_B=tau_B, tau_C=tau_C,
                           w_grid=grid, sens=sens))


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:                                        # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='mode', required=True)

    d = sp.add_parser('deploy', help='one cache, calibration/held-out split')
    d.add_argument('--cache', required=True)
    d.add_argument('--tau', type=float, required=True)
    d.add_argument('--calib', type=int, default=200)
    d.add_argument('--stratify-re', default=None)
    d.add_argument('--w-min', type=float, default=0.40)
    d.add_argument('--w-max', type=float, default=2.50)
    d.add_argument('--w-steps', type=int, default=11)

    t = sp.add_parser('transfer', help='fit on one cache, evaluate on another')
    t.add_argument('--src-cache', required=True)
    t.add_argument('--dst-cache', required=True)
    t.add_argument('--tau', type=float, required=True)
    t.add_argument('--src-exclude-re', default=None)

    for p in (d, t):
        p.add_argument('--name', required=True)
        p.add_argument('--out', required=True, help='path WITHOUT extension')
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--subsample', type=int, default=40000)
        p.add_argument('--objective', choices=['all', 'real'], default='real')
        p.add_argument('--w-rounds', type=int, default=3)
        p.add_argument('--tau-rounds', type=int, default=3)
        p.add_argument('--no-sens', action='store_true',
                       help='skip the per-class sensitivity curves (the slowest part)')
    a = ap.parse_args()
    t0 = time.time()
    (deploy if a.mode == 'deploy' else transfer)(a)
    print(f'  done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
