"""
Does per-class SCALING before the argmax buy anything over per-class thresholds?

THE GAP THIS TARGETS, in the paper's own words. Our method fits one threshold per
class, and Sec.~method now proves that rule is COMPLETE -- but complete *given the
argmax*. Every per-class monotone recalibration composed with a global threshold
collapses to a per-class threshold vector, so nothing that acts after the argmax
can do better. What acts BEFORE it is a strictly larger family, and we have never
tested it.

The mass sitting there is not small:

    error type                          LoveDA    reachable by per-class tau?
    below threshold                      94.0%    yes
    catch-all won the argmax              6.0%    NO
    confused with another real class      9.9%    NO   <- never attacked
                                         of all real-class pixels

`forest -> agricultural` alone is 23.8M pixels and `water -> agricultural` 19.3M
(WEEK1 §8.1). No threshold vector can touch either: lowering a threshold cannot
change which class won.

THE RULE. Fit a per-class scale w and a per-class threshold tau together:

    pred = argmax_c ( w_c * s_c )        <- w acts here, and ONLY here
    keep pred if s_pred >= tau_pred, else catch-all

⭐ `conf` deliberately stays the RAW score s, not the scaled one. That is not an
arbitrary choice, it is what makes the experiment interpretable: a scale applied
after the argmax is monotone, so it folds into tau and buys nothing (that is
exactly the completeness argument). Thresholding the raw score therefore isolates
w to the reorderings, and the comparison below measures the reorderings alone.

⚠️ HONESTY ABOUT NOVELTY. Per-class logit scaling is not a new idea -- it is prior
correction / logit adjustment from the long-tail literature. What is untested is
whether it helps a TRAINING-FREE open-vocabulary pipeline at the same supervision
budget, and whether it adds anything ON TOP OF per-class thresholds. Report it as
that, exactly as we report per-class thresholds as a known technique whose
completeness for this decision is the contribution.

THREE RUNGS, so the question is answerable:

    A  published tau, w = 1            the baseline
    B  fitted tau,    w = 1            OUR CURRENT METHOD
    C  fitted tau,    fitted w         this experiment

⭐ **The result is C minus B, not C minus A.** C beating A proves nothing -- B
already does that. Anyone reading only the C-vs-A number would credit the
thresholds to the scaling.

WHY IT NEEDS THE FULL CACHE. The (gt, pred, conf-bin) histogram is a sufficient
statistic only while `pred` is fixed. Here w changes the argmax, so the histogram
must be rebuilt per candidate w and the per-class score stack is required:

    python scripts/measure_discard_rate.py --tau 0.5 --cache-full \\
        --sample 500 --seed 0 --out ~/outputs/loveda_full

⚠️ ~24 GB for all 1669 LoveDA tiles, so use --sample. §7c ran the vocabulary
intervention on a 500-tile draw for the same reason.

⚠️ PIXEL SUBSAMPLING, AND ITS GATE. Searching over w means rebuilding histograms
hundreds of times, which is not affordable over every pixel. We subsample pixels
per tile for the search. That is only legitimate if the subsample reproduces the
full-pixel answer, so rung B is computed BOTH ways -- exactly, from per-tile
histograms over all pixels, and from the subsample -- and the run refuses to
report C unless they agree. Same discipline as verify_perclass_tau.py.

    python scripts/argmax_reorder.py --cache ~/outputs/loveda_full/cache \\
        --tau 0.5 --md ~/outputs/week4/argmax_reorder.md
"""
import argparse
import sys
from pathlib import Path

import re
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, miou, NBINS   # noqa: E402
import folds as foldlib                                          # noqa: E402
from tau_cv import fit as fit_tau, obj_miou                       # noqa: E402
from tau_domain import read_map                                   # noqa: E402


# --------------------------------------------------------------------------- #
def load_full(files, nsub, nc, nbins, rng):
    """One pass over the cache. Returns a pixel subsample for the w search, and
    per-tile EXACT histograms at w=1 for the gate.

    The exact histograms cost nothing extra here -- we already have the stack in
    memory for each tile -- and they are what makes the subsample checkable.
    """
    T = len(files)
    S = np.zeros((T, nsub, nc), np.float32)
    G = np.zeros((T, nsub), np.int32)
    PT = np.zeros((T, nc, nc, nbins), np.int32)
    short = 0

    for i, f in enumerate(files):
        z = np.load(f)
        if 'logits' not in z.files:
            raise SystemExit(
                f'{f.name} has no `logits` key. This experiment needs the full '
                f'per-class score stack, which only --cache-full writes:\n\n'
                f'    python scripts/measure_discard_rate.py --cache-full ...\n')
        L = z['logits'].astype(np.float32)          # (N, H, W)
        gt = z['gt'].astype(np.int32)               # mask values, 0 = no-data
        m = gt > 0
        n_valid = int(m.sum())
        if n_valid == 0:
            continue

        flat = L[:, m].T                            # (n_valid, N)
        g = gt[m]

        # ---- exact per-tile histogram at w = 1 (the current method's statistic)
        pred = np.argmax(flat, axis=1)
        conf = flat[np.arange(len(pred)), pred]
        b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
        idx = (g - 1) * nc * nbins + pred * nbins + b
        PT[i] = np.bincount(idx, minlength=nc * nc * nbins).reshape(nc, nc, nbins)

        # ---- pixel subsample for the w search
        if n_valid >= nsub:
            sel = rng.choice(n_valid, nsub, replace=False)
        else:
            sel = rng.choice(n_valid, nsub, replace=True)   # tiny tiles only
            short += 1
        S[i], G[i] = flat[sel], g[sel]

        if (i + 1) % 50 == 0 or i + 1 == T:
            print(f'  {i + 1}/{T}')
    if short:
        print(f'  note: {short} tiles had fewer than {nsub} labelled pixels and '
              f'were sampled with replacement')
    return S, G, PT


def hist_at(S, G, w, nc, nbins, chunk=2_000_000):
    """(gt, pred, conf-bin) histogram under a per-class scale w.

    `pred` uses the SCALED scores; `conf` uses the RAW score, so w is confined to
    the argmax. See the module docstring -- a post-argmax scale is monotone and
    would just reparameterise tau.

    ⚠️ Chunked. `S * w` is a full copy of the score stack, and at 150k px/tile on
    a 9-class dataset that is 1.7 GB per call inside a coordinate-ascent loop
    that calls it hundreds of times. Chunking caps the temporary at roughly
    chunk x nc x 4 bytes and changes nothing else -- histograms add.
    """
    H = np.zeros(nc * nc * nbins, np.int64)
    n = len(S)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        blk = S[s:e]
        pred = np.argmax(blk * w, axis=1)
        conf = blk[np.arange(e - s), pred]
        b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
        H += np.bincount((G[s:e] - 1) * nc * nbins + pred * nbins + b,
                         minlength=nc * nc * nbins)
    return H.reshape(nc, nc, nbins)


def score_w(S, G, w, bg, nc, nbins, objective, rounds):
    """Best achievable objective at this w: refit tau underneath it."""
    H = hist_at(S, G, w, nc, nbins)
    taus = fit_tau(H, bg, nbins, rounds=rounds, objective=objective)
    return obj_miou(confusion_at(H, taus, bg, nbins), bg, objective), taus


def fit_scale(S, G, bg, nc, nbins, grid, objective, rounds, tau_rounds, verbose=True):
    """Coordinate ascent on w, with tau refitted inside every evaluation.

    Renormalised to geometric mean 1 after each pass: only the RATIOS of w matter
    to an argmax, so without this the vector drifts and becomes unreadable.
    """
    w = np.ones(nc)
    best, taus = score_w(S, G, w, bg, nc, nbins, objective, tau_rounds)
    if verbose:
        print(f'    w = 1 baseline objective {best:.4f}')
    for r in range(rounds):
        moved = False
        for c in range(nc):
            cur = w[c]
            for cand in grid:
                if cand == cur:
                    continue
                trial = w.copy()
                trial[c] = cand
                sc, tt = score_w(S, G, trial, bg, nc, nbins, objective, tau_rounds)
                if sc > best + 1e-9:
                    best, w, taus, moved = sc, trial, tt, True
        # ⭐ Record which classes finished this round ON a search boundary,
        # BEFORE renormalisation moves them off the grid values. A class the
        # fit pushes to the edge of the range wants to go further, so the gain
        # reported for it is a lower bound. Stored on the function rather than
        # returned, so the signature used by reorder_deploy / scale_transfer is
        # unchanged.
        g = np.asarray(grid, float)
        fit_scale.at_edge = {'max': [c for c in range(nc) if w[c] >= g.max() - 1e-9],
                             'min': [c for c in range(nc) if w[c] <= g.min() + 1e-9]}
        w = w / float(np.exp(np.mean(np.log(w))))       # geometric mean -> 1
        best, taus = score_w(S, G, w, bg, nc, nbins, objective, tau_rounds)
        if verbose:
            print(f'    round {r + 1}: objective {best:.4f}  '
                  f'w = [{", ".join(f"{x:.2f}" for x in w)}]')
        if not moved:
            break
    return w, taus


# --------------------------------------------------------------------------- #
def main():
    # These runs take tens of minutes and are usually piped to `tee`, which
    # makes Python block-buffer stdout -- so progress vanishes and a healthy
    # job looks hung. Line-buffer explicitly rather than relying on `-u`.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='a --cache-full cache (needs `logits`)')
    ap.add_argument('--tau', type=float, required=True, help="the published threshold")
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--subsample', type=int, default=40000,
                    help='labelled pixels kept per tile for the w search')
    ap.add_argument('--objective', choices=['all', 'real'], default='real')
    ap.add_argument('--w-rounds', type=int, default=3)
    ap.add_argument('--w-min', type=float, default=0.40,
                    help='lower end of the class-scale search. Default 0.40 is '
                         'the range every recorded result used.')
    ap.add_argument('--w-max', type=float, default=2.50,
                    help='upper end of the class-scale search. ⚠️ On DLRSD '
                         '`ship` and `mobile home` finish at the 2.50 ceiling, '
                         'so the fit may want more than the grid allows.')
    ap.add_argument('--w-steps', type=int, default=11,
                    help='log-spaced grid points. Defaults 0.40/2.50/11 '
                         'reproduce the original grid exactly. To widen the '
                         'range at the SAME resolution (step ratio ~1.20), use '
                         '--w-min 0.10 --w-max 10 --w-steps 27.')
    ap.add_argument('--tau-rounds', type=int, default=3,
                    help='tau coordinate-ascent passes INSIDE the w search; the '
                         'reported fits use the full 6')
    ap.add_argument('--gate', type=float, default=0.15,
                    help='max |mIoU| disagreement between the subsample and the '
                         'exact histograms before the run refuses to report C')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    # <<< SUBSTITUTION TEST: restrict the run to one stratum of the cache.
    # The claim under test ("where the threshold collects a lot, the scale
    # collects little") is post-hoc over three datasets. LoveDA's own domains
    # give two more points for free -- the full cache already exists -- and
    # they carry the widest tau-gain contrast in the project (rural +2.77 vs
    # urban +0.10, WEEK3 §9e), so they are a sharp directional test.
    ap.add_argument('--map', default=None,
                    help='tile\tdomain file from confound_split.py --make-map')
    ap.add_argument('--domain', default=None,
                    help='keep only tiles whose --map domain is this')
    ap.add_argument('--control', type=int, default=0, metavar='N',
                    help='ignore --domain; draw N tiles at random instead. The '
                         'noise floor for a stratum of that size (§9f used the '
                         'same device). Use --seed to vary the draw.')
    ap.add_argument('--sizes', type=int, nargs='*', default=None,
                    help='ALSO run a calibration learning curve at these sizes. '
                         'The combined rule fits 2N-1 parameters where thresholds '
                         'alone fit N-1, so the ~200-tile figure measured for τ '
                         'does NOT carry over and has to be re-measured.')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--no-exact-eval', action='store_true',
                    help='skip the exact evaluation pass. Faster, but then the '
                         'result rests on the subsample and its gate.')
    ap.add_argument('--exclude-re', default=None,
                    help='drop cache files whose stem matches this REGEX. UAVid '
                         'train ships 400 augmented copies among 600 frames; an '
                         'image and its own mirror on opposite sides of a fold '
                         'is the same pixels twice.')
    ap.add_argument('--group-re', default=None,
                    help='REGEX defining a SCENE; tiles sharing a match stay in '
                         'the same fold. UAVid is video -- 10 consecutive frames '
                         'per flight -- and a frame-level split inflated lever 1 '
                         'by +0.54 mIoU before this was caught (@UAVID_RESULTS '
                         '§8). Example: "([a-z]+[0-9]*)(?=[-_][0-9]+$)"')
    ap.add_argument('--stratify-re', default=None,
                    help='the OPPOSITE of --group-re: tiles sharing a match are '
                         'SPREAD EVENLY across folds. For datasets whose groups '
                         'carry different CLASSES rather than near-duplicate '
                         'views -- on DLRSD `airplane`, `dock` and `tanks` each '
                         'occur in one of the 21 scene categories, so holding a '
                         'category out leaves them with no calibration pixels. '
                         'Mutually exclusive with --group-re. '
                         'Example: --stratify-re "^([a-z]+)"')
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None,
                    help='write absolute per-class IoU per fold at rungs A/B/C '
                         '(exact pass only), for cross-pipeline audits')
    args = ap.parse_args()

    if args.group_re and args.stratify_re:
        raise SystemExit('⛔ --group-re and --stratify-re are opposite '
                         'corrections: one keeps matching tiles together, the '
                         'other spreads them apart. Pick the one the data calls '
                         'for -- see scripts/folds.py.')

    LB = labels.from_cache(args.cache)
    nc, bg = LB.n, LB.bg - 1
    print(f'  classes: {LB}')

    files = sorted(Path(args.cache).expanduser().glob('*.npz'))
    if args.exclude_re:
        _ex = re.compile(args.exclude_re)
        _n0 = len(files)
        files = [f for f in files if not _ex.search(f.stem)]
        if not files:
            raise SystemExit(f'--exclude-re {args.exclude_re!r} removed all {_n0}')
        print(f'  --exclude-re {args.exclude_re!r}: dropped {_n0 - len(files)} '
              f'of {_n0} tiles')
    if args.limit:
        files = files[:args.limit]

    # <<< SUBSTITUTION TEST. --domain and --control are mutually exclusive: one
    # selects a stratum, the other measures what a stratum of that size does by
    # chance. Running both at once would silently report a random subset under a
    # domain's name.
    if args.domain and args.control:
        raise SystemExit('--domain and --control are mutually exclusive.')
    if args.domain:
        if not args.map:
            raise SystemExit('--domain needs --map.')
        stems = [f.stem for f in files]
        doms = read_map(args.map, stems)
        want = args.domain.strip().lower()
        seen = sorted(set(doms))
        if want not in seen:
            raise SystemExit(f'domain `{want}` not in the map; found {seen}.')
        files = [f for f, d in zip(files, doms) if d == want]
        print(f'  --domain {want}: {len(files)} of {len(stems)} tiles')
    elif args.control:
        if args.control > len(files):
            raise SystemExit(f'--control {args.control} > {len(files)} tiles.')
        pick = np.random.default_rng(args.seed + 7777).choice(
            len(files), size=args.control, replace=False)
        files = [files[i] for i in sorted(pick)]
        print(f'  --control: {len(files)} tiles drawn at random (seed '
              f'{args.seed}) — this is a NOISE FLOOR, not a stratum')

    T = len(files)
    if not T:
        raise SystemExit(f'no .npz under {args.cache}')
    print(f'{T} tiles | published τ = {args.tau} | subsample {args.subsample} px/tile\n')

    # ⚠️ A cache being written by a concurrent measure_discard_rate.py run reads
    # as a valid but MIXED set of tiles and produces a plausible-looking table.
    # That happened on OpenEarthMap: 1225 files where the split has 384, with the
    # baseline landing 25 mIoU below its published value.
    #
    # But a RECENT mtime is not the signal -- `cp` of a perfectly good cache
    # leaves every file seconds old, and the first version of this check refused
    # to run on exactly that. A check that fires when nothing is wrong stops
    # being read (WEEK3 §11). What actually distinguishes a live writer is that
    # the file set keeps CHANGING, so sample it twice.
    import time

    def snapshot():
        fs = list(Path(args.cache).expanduser().glob('*.npz'))
        return len(fs), max((f.stat().st_mtime for f in fs), default=0.0)

    n0, t0 = snapshot()
    if time.time() - t0 < 600:
        print(f'  cache last modified {int(time.time() - t0)}s ago — checking '
              f'whether it is still being written...')
        time.sleep(4)
        n1, t1 = snapshot()
        if (n1, t1) != (n0, t0):
            raise SystemExit(
                f'\n⛔ THE CACHE IS BEING WRITTEN RIGHT NOW.\n'
                f'   {n0} files -> {n1} in 4 seconds (newest mtime moved '
                f'{t1 - t0:.1f}s).\n'
                f'   Reading it would mix tiles from two runs and produce a\n'
                f'   plausible table from the wrong data. Wait for the writer to\n'
                f'   finish, then re-run.\n')
        print(f'  ...stable at {n0} files. Recent but not being written — '
              f'proceeding.')

    # ⚠️ Draw the fold partition BEFORE loading, from its own stream, so it does
    # NOT depend on --subsample. It did: load_full consumes randomness in
    # proportion to nsub, so raising the subsample silently reshuffled the folds.
    # The 40k and 150k OpenEarthMap runs were therefore not comparable -- rung A,
    # which does not involve the subsample at all, moved 41.0-46.0 in one and
    # 39.6-49.8 in the other, purely because the tiles had been repartitioned.
    # Two settings of one knob must differ in that knob alone.
    #
    # This changes the partition relative to runs before 5 Sep 2026. Recorded
    # results from those runs stand as measured on their own partitions.
    _frng = np.random.default_rng(args.seed)
    order = _frng.permutation(T)
    # <<< GROUPED FOLDS. Correlated tiles must not straddle a fold: video frames
    # from one flight are near-duplicates, so a frame-level split lets the fit
    # memorise the scene it is scored on. Measured cost of getting this wrong on
    # UAVid lever 1: +0.54 mIoU and two flipped folds.
    _gid = None
    if args.group_re:
        _pat = re.compile(args.group_re)
        _keys = []
        for f in files:
            m = _pat.search(f.stem)
            if m is None:
                raise SystemExit(f'--group-re {args.group_re!r} matched nothing '
                                 f'on {f.stem!r} -- every tile must have a group')
            _keys.append(m.group(1) if m.groups() else m.group(0))
        _uniq = sorted(set(_keys))
        if len(_uniq) < args.folds:
            raise SystemExit(f'{len(_uniq)} groups is fewer than {args.folds} folds')
        _pos = {g: i for i, g in enumerate(_uniq)}
        _gid = np.array([_pos[k] for k in _keys])
        print(f'  grouping: {len(_uniq)} groups from {T} tiles '
              f'(sizes {np.bincount(_gid).min()}-{np.bincount(_gid).max()}), '
              f'folds are group-disjoint')
    rng = np.random.default_rng(args.seed + 1000)
    S, G, PT = load_full(files, args.subsample, nc, NBINS, rng)
    # ⛔ With the defaults this is bit-identical to the original hardcoded grid
    # (0.40, 2.50, 11), so every recorded lever-2 number reproduces.
    if not (0 < args.w_min < 1 < args.w_max) or args.w_steps < 3:
        raise SystemExit('⛔ the w grid must straddle 1: 0 < --w-min < 1 < --w-max, '
                         '--w-steps >= 3')
    grid = np.round(np.exp(np.linspace(np.log(args.w_min), np.log(args.w_max),
                                       args.w_steps)), 3)
    print(f'\n  w grid ({len(grid)} points, step ratio '
          f'{(args.w_max / args.w_min) ** (1 / (args.w_steps - 1)):.3f}): {list(grid)}\n')
    edge_hits = []

    _sid = None
    if args.stratify_re:
        _sid, _suniq = foldlib.parse_keys(files, args.stratify_re, '--stratify-re')
        print(foldlib.describe(_suniq, _sid, T, args.folds))

    # ⛔ The plain and grouped branches are UNCHANGED, and `order` above is
    # still drawn unconditionally, so a run using neither flag consumes
    # randomness exactly as before.
    if _gid is None and _sid is None:
        folds = np.array_split(order, args.folds)
    elif _sid is not None:
        folds = foldlib.stratified(_sid, args.folds, _frng)
        print(f'  fold sizes: {[len(f) for f in folds]}')
    else:
        _gof = np.empty(_gid.max() + 1, dtype=int)
        for _k, _part in enumerate(np.array_split(
                _frng.permutation(_gid.max() + 1), args.folds)):
            _gof[_part] = _k
        _own = _gof[_gid]
        folds = [np.where(_own == _k)[0] for _k in range(args.folds)]
        if any(len(f) == 0 for f in folds):
            raise SystemExit('a group-disjoint fold came out empty; use fewer folds')
        print(f'  fold sizes: {[len(f) for f in folds]}')
    rows, gate_rows = [], []

    for k in range(args.folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
        print(f'fold {k + 1}:')

        # ---------- exact, all pixels: rungs A and B (the current method)
        Htr = PT[tr].sum(0).astype(np.int64)
        Hte = PT[te].sum(0).astype(np.int64)
        tau_b_exact = fit_tau(Htr, bg, NBINS, objective=args.objective)
        A_exact = miou(confusion_at(Hte, np.full(nc, args.tau), bg, NBINS))
        B_exact = miou(confusion_at(Hte, tau_b_exact, bg, NBINS))

        # ---------- subsample: rung B again (the gate), then rung C
        Str, Gtr = S[tr].reshape(-1, nc), G[tr].reshape(-1)
        Ste, Gte = S[te].reshape(-1, nc), G[te].reshape(-1)
        ones = np.ones(nc)
        Hs_tr = hist_at(Str, Gtr, ones, nc, NBINS)
        Hs_te = hist_at(Ste, Gte, ones, nc, NBINS)
        tau_b_sub = fit_tau(Hs_tr, bg, NBINS, objective=args.objective)
        A_sub = miou(confusion_at(Hs_te, np.full(nc, args.tau), bg, NBINS))
        B_sub = miou(confusion_at(Hs_te, tau_b_sub, bg, NBINS))
        gate_rows.append((k + 1, B_exact - A_exact, B_sub - A_sub))

        fit_scale.at_edge = {'max': [], 'min': []}
        w, _ = fit_scale(Str, Gtr, bg, nc, NBINS, grid, args.objective,
                         args.w_rounds, args.tau_rounds)
        edge_hits.append(dict(fit_scale.at_edge))
        Hc_tr = hist_at(Str, Gtr, w, nc, NBINS)
        tau_c = fit_tau(Hc_tr, bg, NBINS, objective=args.objective)
        Hc_te = hist_at(Ste, Gte, w, nc, NBINS)
        C_sub = miou(confusion_at(Hc_te, tau_c, bg, NBINS))

        pc = per_class_iou(confusion_at(Hc_te, tau_c, bg, NBINS)) \
            - per_class_iou(confusion_at(Hs_te, tau_b_sub, bg, NBINS))
        rows.append((k + 1, A_sub, B_sub, C_sub, w.copy(), tau_c.copy(), pc))
        print(f'    A {A_sub:.2f}   B {B_sub:.2f}   C {C_sub:.2f}   '
              f'(C−B {C_sub - B_sub:+.2f})\n')

    # ---------------- phase 2: evaluate rung C EXACTLY, over every pixel
    #
    # ⭐ The subsample exists to make the w SEARCH affordable; it was never needed
    # for the evaluation. Rungs A and B are already exact (from the per-tile
    # histograms), and rung C can be too -- one more pass over the cache,
    # accumulating each tile's exact histogram at ITS OWN fold's fitted w. That
    # is 5 histograms built in a single read, not 5 reads.
    #
    # This matters where folds are small: on OpenEarthMap each evaluation fold is
    # ~77 tiles, so the subsample carried 3M pixels against LoveDA's 13M and the
    # gate failed at 0.199. With all three rungs exact the gate stops governing
    # the result and becomes a diagnostic of the fit alone.
    exact = None
    if not args.no_exact_eval:
        print('\nexact evaluation pass (all pixels, per-fold w):')
        fold_of = np.empty(T, np.int64)
        for k, te in enumerate(folds):
            fold_of[te] = k
        EX = np.zeros((args.folds, nc, nc, NBINS), np.int64)
        for i, f in enumerate(files):
            z = np.load(f)
            L = z['logits'].astype(np.float32)
            gt = z['gt'].astype(np.int32)
            m = gt > 0
            if not m.any():
                continue
            EX[fold_of[i]] += hist_at(L[:, m].T, gt[m], rows[fold_of[i]][4],
                                      nc, NBINS)
            if (i + 1) % 50 == 0 or i + 1 == T:
                print(f'  {i + 1}/{T}')
        exact = []
        PCABS = []
        for k in range(args.folds):
            te = folds[k]
            Hte = PT[te].sum(0).astype(np.int64)
            a_ = miou(confusion_at(Hte, np.full(nc, args.tau), bg, NBINS))
            b_ = miou(confusion_at(Hte, fit_tau(
                PT[np.concatenate([folds[j] for j in range(args.folds) if j != k])]
                .sum(0).astype(np.int64), bg, NBINS, objective=args.objective),
                bg, NBINS))
            c_ = miou(confusion_at(EX[k], rows[k][5], bg, NBINS))
            pcx = per_class_iou(confusion_at(EX[k], rows[k][5], bg, NBINS)) \
                - per_class_iou(confusion_at(Hte, fit_tau(
                    PT[np.concatenate([folds[j] for j in range(args.folds)
                                       if j != k])].sum(0).astype(np.int64),
                    bg, NBINS, objective=args.objective), bg, NBINS))
            exact.append((k + 1, a_, b_, c_, pcx))
            # <<< AUDIT: absolute per-class IoU at every rung, for --json. Read-only.
            _tb = fit_tau(PT[np.concatenate([folds[j] for j in range(args.folds)
                                             if j != k])].sum(0).astype(np.int64),
                          bg, NBINS, objective=args.objective)
            PCABS.append(dict(
                fold=k + 1,
                A=per_class_iou(confusion_at(Hte, np.full(nc, args.tau), bg, NBINS)).tolist(),
                B=per_class_iou(confusion_at(Hte, _tb, bg, NBINS)).tolist(),
                C=per_class_iou(confusion_at(EX[k], rows[k][5], bg, NBINS)).tolist(),
                w=np.asarray(rows[k][4]).tolist(), tau_c=np.asarray(rows[k][5]).tolist()))
            print(f'  fold {k + 1} exact: A {a_:.2f}  B {b_:.2f}  C {c_:.2f}  '
                  f'(C−B {c_ - b_:+.2f})')
        rows = [(e[0], e[1], e[2], e[3], r[4], r[5], e[4])
                for e, r in zip(exact, rows)]

    if args.json and exact is not None:
        import json as _json
        _p = Path(args.json).expanduser()
        _p.parent.mkdir(parents=True, exist_ok=True)
        _p.write_text(_json.dumps(dict(cache=str(args.cache), tau=args.tau,
                                       seed=args.seed, classes=list(LB.names),
                                       bg=int(bg), folds=PCABS), indent=1))
        print(f'  per-class json -> {_p}')
    gains_ba = np.array([r[2] - r[1] for r in rows])
    gains_cb = np.array([r[3] - r[2] for r in rows])
    pcs = np.nanmean(np.array([r[6] for r in rows]), axis=0)

    # ---------------- the gate
    ge = np.array([g[1] for g in gate_rows])
    gs = np.array([g[2] for g in gate_rows])
    disc = float(np.max(np.abs(ge - gs)))
    passed = disc <= args.gate

    md = ['# Per-class scaling before the argmax\n',
          f'- cache: `{args.cache}`  |  tiles: **{T}**  |  classes: **{nc}**, '
          # ⛔ `+`, not adjacency. An f-string followed by a parenthesised
          # expression is a CALL, not implicit concatenation -- Python warns
          # "'str' object is not callable" and then raises TypeError at runtime.
          + ('no catch-all class (unscored sink)' if LB.catch_all is None
             else f'catch-all `{LB.catch_all}`'),
          f'- published τ: **{args.tau}**  |  {args.folds}-fold  |  objective '
          f'**`{args.objective}`**  |  subsample **{args.subsample}** px/tile\n',
          'Rule: `pred = argmax_c (w_c · s_c)`, then keep `pred` if '
          '`s_pred ≥ τ_pred`. The threshold reads the **raw** score, so `w` is '
          'confined to the argmax — a scale applied afterwards is monotone and '
          'would merely reparameterise τ.\n',
          '| rung | thresholds | scale | what it is |', '|---|---|---|---|',
          f'| **A** | published {args.tau} | 1 | the baseline |',
          '| **B** | fitted | 1 | **our current method** |',
          '| **C** | fitted | fitted | this experiment |',
          '\n⭐ **The result is C − B.** C − A proves nothing: B already delivers '
          'that.\n',
          '## Gate: does the pixel subsample reproduce the exact answer?\n',
          'Rung B computed two ways — exactly over every pixel from per-tile '
          'histograms, and from the subsample the `w` search uses. The `w` result '
          'is only readable if these agree.\n',
          '| fold | B−A exact | B−A subsample | difference |', '|---|---|---|---|']
    for k, e, s_ in gate_rows:
        md.append(f'| {k} | {e:+.2f} | {s_:+.2f} | {e - s_:+.2f} |')
    if exact is not None:
        md.append('\n⭐ **All three rungs below are evaluated EXACTLY, over every '
                  'pixel.** The subsample is used only to search for `w`, so this '
                  'gate is now a diagnostic of the search, not a condition on the '
                  'result.\n')
    if exact is not None:
        md.append(f'\nLargest disagreement **{disc:.3f}** mIoU against a bar of '
                  f'{args.gate:.2f}. ' +
                  ('✅ The search subsample tracks the exact answer.\n' if passed else
                   '⚠️ **The search subsample does not track the exact answer.** The '
                   'results below are unaffected — they are exact — but `w` was '
                   'SEARCHED on this subsample, so the fit saw a noisier objective '
                   'than the one it is scored against. If the fitted scales are also '
                   'unstable, raising `--subsample` is the first thing to try.\n'))
    else:
        md.append(f'\nLargest disagreement **{disc:.3f}** mIoU against a bar of '
                  f'{args.gate:.2f}. ' +
                  ('✅ **Gate passed** — the subsample is a valid instrument here.\n'
                   if passed else
                   '⛔ **GATE FAILED.** Rung C rests on the subsample in this mode, '
                   'so nothing below can be attributed to `w` rather than to '
                   'sampling noise. Re-run without `--no-exact-eval`.\n'))

    A_mean = float(np.mean([r[1] for r in rows]))
    md += ['## Result\n',
           f'⚠️ **Rung A averages {A_mean:.2f} mIoU.** That is the published baseline '
           "on these tiles — check it against the dataset's known value before "
           'reading anything below. A cache holding the wrong tiles produces a '
           'complete and plausible table.\n',
           '| fold | A published τ | B per-class τ | C + scaling | **C − B** |',
           '|---|---|---|---|---|']
    for k, a, b, c, *_ in rows:
        md.append(f'| {k} | {a:.2f} | {b:.2f} | {c:.2f} | **{c - b:+.2f}** |')
    md += [f'\n- **B − A = {gains_ba.mean():+.2f} ± {gains_ba.std(ddof=1):.2f}** '
           f'— the existing method, reproduced here as a sanity check.',
           f'- **C − B = {gains_cb.mean():+.2f} ± {gains_cb.std(ddof=1):.2f}** '
           f'— what the argmax reordering adds, '
           f'{int((gains_cb > 0).sum())}/{args.folds} folds positive, '
           f'range {gains_cb.min():+.2f} to {gains_cb.max():+.2f}.\n']

    md += ['## Fitted scales, per fold\n',
           '| fold | ' + ' | '.join(LB.names) + ' |',
           '|---' * (nc + 1) + '|']
    for k, _, _, _, w, _, _ in rows:
        md.append(f'| {k} | ' + ' | '.join(f'{x:.2f}' for x in w) + ' |')
    W = np.array([r[4] for r in rows])
    md.append('| **mean** | ' + ' | '.join(f'**{x:.2f}**' for x in W.mean(0)) + ' |')
    md.append('| **sd** | ' + ' | '.join(f'{x:.2f}' for x in W.std(0, ddof=1)) + ' |')
    md.append('\nValues are renormalised to geometric mean 1, since only ratios '
              'affect an argmax. A class above 1 wins more argmaxes than before; '
              'below 1, fewer.\n')
    # ⭐ Search-boundary check. A class that finishes ON the edge of the grid
    # wants to move further than the search allows, so its scale -- and the
    # gain -- is censored. Counted in the final round of each fold, before
    # renormalisation shifts values off the grid.
    from collections import Counter as _C
    _hi = _C(c for e in edge_hits for c in e.get('max', []))
    _lo = _C(c for e in edge_hits for c in e.get('min', []))
    md.append(f'## Search boundary — grid {grid.min():.2f} to {grid.max():.2f}, '
              f'{len(grid)} points\n')
    if _hi or _lo:
        md.append('| class | folds at the CEILING | folds at the FLOOR |')
        md.append('|---|---|---|')
        for c in sorted(set(_hi) | set(_lo), key=lambda c: -(_hi[c] + _lo[c])):
            md.append(f'| `{LB.names[c]}` | {_hi[c]}/{len(edge_hits)} | '
                      f'{_lo[c]}/{len(edge_hits)} |')
        # ⛔ The suggested re-run must be WIDER THAN THE RANGE JUST USED. A fixed
        # example text told a 0.10-10 run to re-run at 0.10-10, which reads as an
        # instruction and is a no-op. Widen each end by 4x at the same step ratio.
        _lo_s, _hi_s = round(args.w_min / 4, 3), round(args.w_max * 4, 1)
        _r = (args.w_max / args.w_min) ** (1 / (args.w_steps - 1))
        _steps = int(round(np.log(_hi_s / _lo_s) / np.log(_r))) + 1
        # ⛔ The grid MUST contain 1.0 -- w = 1 is the published rule, and a grid
        # that skips it cannot return "leave this class alone". Nudge the count
        # until it does (checked for the default and the wide range).
        for _k in range(_steps, _steps + 12):
            _g = np.exp(np.linspace(np.log(_lo_s), np.log(_hi_s), _k))
            if np.min(np.abs(_g - 1.0)) < 1e-9:
                _steps = _k
                break
        md.append(f'\n⚠️ **{len(set(_hi) | set(_lo))} class(es) finished on a '
                  f'boundary in at least one fold**, so the search range is '
                  f'binding there and C − B may be an UNDERESTIMATE. A wider run '
                  f'at the same step would be `--w-min {_lo_s} --w-max {_hi_s} '
                  f'--w-steps {_steps}`. ⚠️ Wider is NOT automatically better: on '
                  f'LoveDA 0.10-10 gave +0.97 ± 0.75 against 0.40-2.50\'s '
                  f'+1.16 ± 0.19, with the fitted scales spreading 145%. Check '
                  f'the stability line below before re-running.\n')
    else:
        md.append('✅ **No class finished on either boundary in any fold** — the '
                  'range is not binding.\n')
    # ⭐ Added after the first real run, as a DIAGNOSTIC rather than a hypothesis:
    # the fold-to-fold spread of the fitted parameters separates "the fit is
    # unstable" from "the fit is stable and the evaluation folds are small". Those
    # need opposite responses and the first version could not tell them apart.
    rel = W.std(0, ddof=1) / np.maximum(np.abs(W.mean(0)), 1e-9)
    # ⚠️ The gate is over the REAL classes only, and the catch-all is reported
    # beside it rather than folded in.
    #
    # This is a post-hoc change, made after Potsdam, so here is the reason --
    # which is about the objective, not about that result. Under
    # `--objective real` the fit does not score the catch-all at all. Its scale
    # is therefore only WEAKLY IDENTIFIED: it moves the objective indirectly, via
    # which pixels it takes from real classes, and nothing pins it down beyond
    # that. Large fold-to-fold variance there is expected and carries no
    # information about whether the real-class fit is stable. On Potsdam the
    # catch-all spread 51% while every real class sat between 2.6% and 15.3%,
    # and gating on the former would have discarded a result the latter supports.
    ridx = [c for c in range(nc) if c != bg]
    worst = float(np.max(rel[ridx]))
    bg_rel = float(rel[bg]) if bg < nc else float('nan')
    md.append(f'Largest relative spread across the **real** classes: '
              f'**{100 * worst:.1f}%** '
              f'(`{LB.names[ridx[int(np.argmax(rel[ridx]))]]}`); the catch-all '
              f'`{LB.catch_all}` spreads {100 * bg_rel:.1f}%. '
              + ('' if bg_rel <= worst else
                 ('⚠️ The catch-all is the least stable, which is expected: '
                  '`--objective real` does not score it, so its scale is only '
                  'weakly identified and its spread is not evidence about the fit. ')
                 if args.objective == 'real' else
                 ('⚠️ The catch-all is the least stable. Under `--objective all` it '
                  'IS scored, so this spread is not explained by identifiability; '
                  'read it as instability of the catch-all fit. ')) +
              ('⭐ **The fitted scales are stable**, so any scatter in the gains is '
               'evaluation noise from small folds rather than an unstable fit — '
               'which points at a larger cache, not at abandoning the rule.\n'
               if worst < 0.15 else
               '⚠️ **The fitted scales move substantially between folds**, which is '
               'what overfitting looks like. Treat the gain as unproven regardless '
               'of its sign.\n'))

    md += ['## Mean per-class Δ IoU, C over B\n', '| class | Δ |', '|---|---|']
    for c in range(nc):
        if np.isfinite(pcs[c]):
            md.append(f'| {LB.names[c]}{" *(catch-all)*" if c == bg else ""} | '
                      f'**{pcs[c]:+.2f}** |')

    # ---------------- verdict
    m, sd = gains_cb.mean(), gains_cb.std(ddof=1)
    allpos = bool((gains_cb > 0).all())
    md.append('\n## Verdict\n')
    # ⚠️ The stability diagnostic and the verdict must not disagree. An earlier
    # version printed "adds +3.54" directly beneath its own warning that the
    # fitted scales moved 39% between folds. If the parameters are not stable,
    # the sign of the gain is not evidence of anything.
    unstable = worst >= 0.15
    clears = (m - 2 * sd > 0) and allpos
    # ⚠️ ORDER MATTERS, and the first version had it backwards. Parameter
    # instability vetoed the verdict BEFORE the gain was considered.
    #
    # Those are different things. Overfitting shows up as an unstable GAIN:
    # each fold fits a different rule and the held-out increment scatters.
    # Unstable PARAMETERS with a rock-steady gain is a different situation --
    # coordinate ascent on a coupled objective reaching equivalent optima by
    # different routes, i.e. the parameterisation is not unique. That is benign,
    # and it is what Potsdam shows: `road` spreads 15.3% while the increment is
    # +4.86 +- 0.35 over five folds with a range of 0.74.
    #
    # So: instability vetoes only when the gain does NOT clear. When the gain
    # clears, it is reported with the non-uniqueness stated. Post-hoc, but the
    # argument is about what the two statistics mean, not about this result.
    if not passed and exact is None:
        md.append('⛔ **Unreadable — the subsampling gate failed.** Fix that before '
                  'interpreting anything above.\n')
    elif clears:
        md += [f'⭐ **Scaling before the argmax adds {m:+.2f} ± {sd:.2f} mIoU over '
               f'per-class thresholds alone**, every fold positive '
               f'(range {gains_cb.min():+.2f} to {gains_cb.max():+.2f}), and '
               f'mean − 2·sd = {m - 2 * sd:+.2f}.\n',
               'That is the family the completeness argument explicitly does *not* '
               'cover, so it extends the method rather than restating it. Before it '
               'is written up: (1) verify end-to-end in the segmentor, as §9c did '
               'for per-class τ — a cached-histogram result is a prediction until '
               'the pipeline reproduces it; (2) read the per-class table, since a '
               'gain carried by one class in an unweighted mean is not the same '
               'claim as a broad one.\n']
        if unstable:
            md.append(f'⚠️ The fitted scales for the real classes spread up to '
                      f'{100 * worst:.0f}% across folds while the increment holds to '
                      f'±{sd:.2f}. That is **non-uniqueness, not overfitting** — '
                      'different scale vectors reaching equivalent optima on a '
                      'coupled objective. Report the gain; do not present any single '
                      'fitted vector as *the* answer.\n')
    elif unstable:
        md += [f'⛔ **Not readable: the fitted scales move {100 * worst:.0f}% between '
               f'folds.** The measured increment is {m:+.2f} ± {sd:.2f}, and its sign '
               'is not evidence either way while the parameters are this unstable — '
               'each fold is fitting a different rule.\n',
               'Two causes to separate, in order. **(1) A partial or mixed cache** '
               'produces exactly this signature — compare rung A above against the '
               "dataset's published baseline first. **(2) A search subsample too "
               'thin to fit against**: `w` is searched on the subsample even though '
               'it is scored exactly, so a failed gate above and unstable scales '
               'here are the same problem, and `--subsample` is the lever.\n']
    elif allpos and m > 0:
        md += [f'⚠️ **Promising, not established: {m:+.2f} ± {sd:.2f} mIoU over '
               f'per-class thresholds, every fold positive** '
               f'(range {gains_cb.min():+.2f} to {gains_cb.max():+.2f}).\n',
               'Every fold positive is real evidence — under a sign test that is '
               f'1 in {2 ** args.folds}. But the spread covers zero '
               f'(mean − 2·sd = {m - 2 * sd:+.2f}), which is the bar this project '
               'uses elsewhere, so this does not yet clear it. **Do not write it up '
               'as a result at this width.** Two things close it, in order: a larger '
               'cache so the folds stop being small, and an end-to-end run in the '
               'segmentor as §9c did for per-class τ.\n',
               '⭐ Check the fitted-scale stability table above before anything else. '
               'If the scales agree across folds while the gains scatter, the *fit* '
               'is stable and the *evaluation* is noisy — which argues for more '
               'evaluation tiles rather than against the effect.\n']
    elif m > 0 and not allpos:
        md.append(f'⚠️ **Positive on average ({m:+.2f} ± {sd:.2f}) but not on every '
                  f'fold** ({int((gains_cb > 0).sum())}/{args.folds}). With '
                  f'{nc - 1} extra parameters fitted on the same tiles, that is the '
                  'signature of overfitting rather than of a mechanism. Report it as '
                  'inconclusive, or re-run with a larger calibration budget before '
                  'claiming it.\n')
    else:
        md += [f'⛔ **Scaling before the argmax buys nothing: {m:+.2f} ± {sd:.2f} '
               f'mIoU over per-class thresholds.**\n',
               'A clean and useful negative. The completeness argument in the method '
               'section says per-class τ is everything available *after* the argmax; '
               'this says the obvious way to attack what lies *before* it does not '
               'pay either, at this supervision budget. State it as bounding the '
               'larger family, not as a failed attempt.\n']

    md.append(
        (f'\n⭐ Every rung above is evaluated **exactly, over all pixels**; the '
         f'subsample drove only the search for `w`.\n' if exact is not None else
         f'\n⚠️ Rungs B and C are compared on **identical subsampled pixels**, so '
         f'the difference is the rule and not the sample. Rung B is also reported '
         f'exactly above; the exact five-fold value is **{ge.mean():+.2f}**.\n'))

    # ---------------- calibration learning curve, both rules
    if args.sizes:
        print('\ncalibration learning curve:')
        md += ['\n## How many labelled tiles does each rule need?\n',
               'Fit on *n* randomly drawn tiles, evaluate on the rest, '
               f'{args.repeats} draws each. Both rules see the SAME draw, so the '
               'columns are comparable row by row.\n',
               '⚠️ This is the question a doubled parameter count forces: the '
               '~200-tile figure in the paper was measured for thresholds alone '
               f'({nc - 1} parameters). The combined rule fits {2 * nc - 1}.\n',
               '| tiles | τ only | + scale | **increment** | worst increment |',
               '|---|---|---|---|---|']
        for sz in args.sizes:
            if sz >= T:
                continue
            db, dc = [], []
            for r in range(args.repeats):
                pm = rng.permutation(T)
                tr, te = pm[:sz], pm[sz:]
                Str2, Gtr2 = S[tr].reshape(-1, nc), G[tr].reshape(-1)
                Ste2, Gte2 = S[te].reshape(-1, nc), G[te].reshape(-1)
                Hs_tr2 = hist_at(Str2, Gtr2, ones, nc, NBINS)
                Hs_te2 = hist_at(Ste2, Gte2, ones, nc, NBINS)
                tb = fit_tau(Hs_tr2, bg, NBINS, objective=args.objective)
                base = miou(confusion_at(Hs_te2, np.full(nc, args.tau), bg, NBINS))
                mb = miou(confusion_at(Hs_te2, tb, bg, NBINS))
                w2, _ = fit_scale(Str2, Gtr2, bg, nc, NBINS, grid, args.objective,
                                  args.w_rounds, args.tau_rounds, verbose=False)
                tc = fit_tau(hist_at(Str2, Gtr2, w2, nc, NBINS), bg, NBINS,
                             objective=args.objective)
                mc = miou(confusion_at(hist_at(Ste2, Gte2, w2, nc, NBINS), tc,
                                       bg, NBINS))
                db.append(mb - base)
                dc.append(mc - base)
            db, dc = np.array(db), np.array(dc)
            inc = dc - db
            md.append(f'| {sz} | {db.mean():+.2f} | {dc.mean():+.2f} | '
                      f'**{inc.mean():+.2f}** | {inc.min():+.2f} |')
            print(f'  {sz:>5} tiles: τ {db.mean():+.2f}   +scale {dc.mean():+.2f}   '
                  f'increment {inc.mean():+.2f} (worst {inc.min():+.2f})')
        md.append('\n⭐ Read the **increment** column, not the absolute ones. The '
                  'question is the size at which the scale starts paying for its '
                  'extra parameters — and whether that is larger than the figure '
                  'the paper currently quotes for thresholds alone.\n')

    text = '\n'.join(md) + '\n'
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f'wrote {p}')


if __name__ == '__main__':
    main()
