"""Is SCENE-ADAPTIVE calibration worth anything? Measure the ceiling before building it.

WHY THIS SCRIPT EXISTS. The method fits ONE threshold vector and ONE scale vector
per dataset and applies them to every tile. That is visibly wrong on some scenes:
on DLRSD `pavement` is weighted 0.829 -- right on average, wrong on the 89 of 100
parking-lot tiles that really are pavement -- and 769 of 2100 tiles get worse.
"Scene-adaptive parameters" has sat in the objectives since the proposal.

⭐ THE PROJECT'S OWN RULE APPLIES: compute what PERFECT knowledge would be worth
BEFORE building anything (`DROP_CATCHALL_RESULTS.md` -- an idea with an equally
good mechanism story died in two minutes of CPU). This script is that ceiling.

THE LADDER, all scored on the SAME held-out tiles with a pooled confusion matrix:

    A  published tau, no scale                     the baseline
    C  ONE (w, tau) fitted on the calibration split       the method today
    G  ONE (w, tau) PER GROUP, fitted on that group's calibration tiles
                                                   deployable IF the scene type
                                                   is known at inference
  ⭐ O  per-tile ORACLE SELECTION among {C} ∪ {G_g}: each held-out tile is given
       whichever existing vector scores best ON ITS OWN LABELS
                                                   the ceiling for choosing
                                                   between known vectors
    T  per-tile ORACLE THRESHOLDS on top of C's scale
                                                   the ceiling for adapting the
                                                   thresholds alone

⛔ O and T PEEK AT THE EVALUATION LABELS. They are upper bounds, never results.
The honest reading is the gap: if O − C is small, scene-adaptive selection cannot
pay however cleverly the scene is recognised, and the objective closes with a
number instead of another failed rule (`WEEK3` §9d/§9f bound the label-free side
already).

    python scripts/scene_oracle.py --cache ~/outputs/dlrsd_full/cache --tau 0.1 \\
        --group-re '^([a-z]+)' --calib 400 --seed 0 \\
        --md ~/outputs/dlrsd/scene_oracle.md
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, miou, NBINS   # noqa: E402
from tau_cv import fit as fit_tau                                 # noqa: E402
from argmax_reorder import hist_at, fit_scale, load_full          # noqa: E402
import folds as foldlib                                           # noqa: E402


def conf_of(S, G, w, taus, bg, nc):
    """Exact confusion matrix for one (w, tau) on a pixel block."""
    return confusion_at(hist_at(S, G, w, nc, NBINS), taus, bg, NBINS)


def fit_pair(S, G, bg, nc, grid, objective, w_rounds, tau_rounds, verbose=False):
    """Fit (w, tau) on a block of pixels -- the same routine the method uses."""
    w, _ = fit_scale(S, G, bg, nc, NBINS, grid, objective, w_rounds, tau_rounds,
                     verbose=verbose)
    taus = fit_tau(hist_at(S, G, w, nc, NBINS), bg, NBINS, objective=objective)
    return w, taus


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='a --cache-full cache (needs `logits`)')
    ap.add_argument('--tau', type=float, required=True, help='the published threshold')
    ap.add_argument('--group-re', required=True,
                    help="scene group from the tile stem, e.g. '^([a-z]+)' for DLRSD's "
                         "21 UC Merced categories, or a domain regex for LoveDA")
    ap.add_argument('--exclude-re', default=None,
                    help='drop cache files whose stem matches this REGEX. The '
                         'UAVid Kaggle repack ships 200 real train frames plus '
                         '400 augmented copies (flipped*/shifted*); an original '
                         'and its own mirror on opposite sides of the '
                         'calibration split is the same pixels twice. Example: '
                         '--exclude-re "_(flipped|shifted)"')
    ap.add_argument('--calib', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--subsample', type=int, default=40000)
    ap.add_argument('--objective', choices=['all', 'real'], default='real')
    ap.add_argument('--w-rounds', type=int, default=3)
    ap.add_argument('--tau-rounds', type=int, default=3)
    ap.add_argument('--w-min', type=float, default=0.40)
    ap.add_argument('--w-max', type=float, default=2.50)
    ap.add_argument('--w-steps', type=int, default=11)
    ap.add_argument('--min-group-calib', type=int, default=5,
                    help='a group with fewer calibration tiles than this keeps the '
                         'global vector: fitting 34 parameters on 3 tiles is noise, '
                         'and the ceiling should not be flattered by it')
    ap.add_argument('--suppress', default='1e-6',
                    help='comma-separated factors for the absent classes in rung M. '
                         '1e-6 is HARD suppression (the class cannot win); 0.1 or 0.3 '
                         'merely demote it, so a scene that does contain it can still '
                         'recover it. Per-category, hard suppression costs whole '
                         'classes (DLRSD `beach` loses 4 of 6 GT classes).')
    ap.add_argument('--err-rates', default=None,
                    help='comma-separated extra error rates for rung E, e.g. '
                         '"0.05,0.2,0.4". They cost one extra confusion matrix each '
                         'and give the curve a single --err-rate cannot.')
    ap.add_argument('--err-rate', type=float, default=0.10,
                    help='rung E: this fraction of tiles is given the WRONG scene '
                         'group, simulating a scene classifier of that error rate. '
                         'The per-scene rule is only deployable if it survives one.')
    ap.add_argument('--md', default=None)
    args = ap.parse_args()

    LB = labels.from_cache(args.cache)
    nc, bg = LB.n, LB.bg - 1
    print(f'  classes: {LB}')
    grid = np.round(np.exp(np.linspace(np.log(args.w_min), np.log(args.w_max),
                                       args.w_steps)), 3)
    sup_factors = [float(x) for x in args.suppress.split(',') if x.strip()]

    files = sorted(Path(args.cache).expanduser().glob('*.npz'))
    if args.exclude_re:
        _ex = re.compile(args.exclude_re)
        _before = len(files)
        files = [f for f in files if not _ex.search(f.stem)]
        if not files:
            raise SystemExit(f'--exclude-re {args.exclude_re!r} removed every '
                             f'one of the {_before} cache files')
        print(f'  --exclude-re {args.exclude_re!r}: dropped '
              f'{_before - len(files)} of {_before} tiles')
    T = len(files)
    if args.calib >= T:
        raise SystemExit(f'⛔ --calib {args.calib} but the cache holds {T} tiles')
    # ⭐ Same parser the folds use, so a group here is the same object a
    # stratified draw would see -- and it raises on a stem the regex misses.
    sid, uniq = foldlib.parse_keys(files, args.group_re, '--group-re')
    groups = [uniq[i] for i in sid]
    print(f'  {T} tiles, {len(uniq)} scene groups: {", ".join(uniq[:8])}'
          f'{" ..." if len(uniq) > 8 else ""}')

    rng = np.random.default_rng(args.seed)
    # ⭐ Stratified calibration draw, as reorder_deploy does: a group missing from
    # the calibration split cannot be fitted, and a class living in one group
    # (DLRSD `airplane`, `dock`, `tanks`) would have no pixels at all.
    cal_idx, held_idx = foldlib.stratified_draw(sid, args.calib, T, rng)
    cal = np.zeros(T, bool)
    cal[cal_idx] = True
    held = ~cal
    print(f'  calibration {cal.sum()} · held out {held.sum()}')

    S, G, PT = load_full(files, args.subsample, nc, NBINS, rng)
    Scal, Gcal = S[cal].reshape(-1, nc), G[cal].reshape(-1)
    ones = np.ones(nc)

    # ---------------------------------------------------------------- rung C
    print('\nfitting the global vector (rung C):')
    w_all, tau_all = fit_pair(Scal, Gcal, bg, nc, grid, args.objective,
                              args.w_rounds, args.tau_rounds, verbose=True)

    # ---------------------------------------------------------------- rung G
    print('\nfitting one vector per scene group (rung G):')
    per_group, fell_back = {}, []
    for g in uniq:
        sel = cal & np.array([x == g for x in groups])
        if sel.sum() < args.min_group_calib:
            per_group[g] = (w_all, tau_all)
            fell_back.append(f'{g} ({int(sel.sum())})')
            continue
        Sg, Gg = S[sel].reshape(-1, nc), G[sel].reshape(-1)
        per_group[g] = fit_pair(Sg, Gg, bg, nc, grid, args.objective,
                                args.w_rounds, args.tau_rounds)
        print(f'    {g}: {int(sel.sum())} tiles')
    if fell_back:
        print(f'  ⚠️ too few calibration tiles, kept the global vector: '
              f'{", ".join(fell_back)}')

    # ------------------------------------------------ evaluate every arm, exactly
    idx_held = np.flatnonzero(held)
    # ⛔ THE WIDTH IS NOT ALWAYS nc + 1. `confusion_at` allocates
    # (nc, max(nc, bg + 1)): a dataset whose discard target is an unscored SINK
    # needs the extra column (DLRSD, bg = 17 = nc), and one whose catch-all is a
    # real class does NOT (Potsdam, bg = 5 < nc = 6). Hardcoding nc + 1 crashed
    # on Potsdam with "(6,7) vs (6,6)" after 40 minutes of fitting.
    W = max(nc, bg + 1)
    CA = np.zeros((nc, W), np.int64)
    CC = np.zeros_like(CA)
    CG = np.zeros_like(CA)
    CM = np.zeros_like(CA)
    CS = np.zeros_like(CA)
    CMs = {f: np.zeros_like(CA) for f in sup_factors}
    CP = np.zeros_like(CA)
    CE = np.zeros_like(CA)
    CO = np.zeros_like(CA)
    CT = np.zeros_like(CA)
    err_rates = [args.err_rate] + [float(x) for x in (args.err_rates or '').split(',')
                                   if x.strip()]
    CEs = {r: np.zeros_like(CA) for r in err_rates}
    erng = np.random.default_rng(args.seed + 2)
    sup_px = all_px = 0
    picked_global = 0
    tile_gain = []

    cands = [('global', w_all, tau_all)] + [(g, *per_group[g]) for g in uniq]
    tau_grid = np.arange(NBINS + 1) / NBINS

    # ⭐ CONTROL M -- is the per-group gain just KNOWING WHICH CLASSES OCCUR?
    # A scene category has a narrow class palette (DLRSD `agricultural` tiles
    # hold three classes of seventeen), so a per-group fit can encode presence
    # rather than calibration. M keeps the GLOBAL vector and merely suppresses
    # the classes absent from that group's CALIBRATION tiles. If M reproduces
    # most of G, the finding is vocabulary restriction per scene, not
    # scene-adaptive calibration -- a different claim with a different citation.
    present = {}
    for g in uniq:
        sel = cal & np.array([x == g for x in groups])
        seen = np.unique(G[sel].reshape(-1))
        keep = np.zeros(nc, bool)
        keep[[c - 1 for c in seen if 1 <= c <= nc]] = True
        present[g] = ({f: np.where(keep, w_all, f) for f in sup_factors},
                      tau_all, int(keep.sum()), keep)
    print('  classes present per group (from calibration tiles): '
          + ', '.join(f'{g} {present[g][2]}' for g in uniq[:6])
          + (' ...' if len(uniq) > 6 else ''))

    # ⭐ RUNG P -- the palette from the TILE'S OWN labels instead of from 19
    # calibration tiles. It peeks, and it separates two different failures: a
    # palette that is wrong because the scene varies, from one that is wrong
    # because 19 tiles did not show every class the category contains.
    # ⭐ RUNG E -- the same per-scene rule with a scene classifier that is wrong
    # `--err-rate` of the time. A rule that needs a perfect scene label is not a
    # rule; control S says a wrong vector costs more than the right one gains.
    # ⭐ CONTROL S -- the WRONG group's vector. If a per-group vector is doing
    # scene-specific work, handing a tile another scene's vector should hurt;
    # if it merely encodes "fit on fewer classes", a wrong one may still help.
    srng = np.random.default_rng(args.seed + 1)
    wrong = {g: uniq[int(srng.integers(0, len(uniq) - 1))] for g in uniq}
    for g in uniq:                      # never the tile's own group
        if wrong[g] == g:
            wrong[g] = uniq[(uniq.index(g) + 1) % len(uniq)]

    for n, i in enumerate(idx_held, 1):
        Si, Gi = S[i], G[i]
        CA += conf_of(Si, Gi, ones, np.full(nc, args.tau), bg, nc)
        c_glob = conf_of(Si, Gi, w_all, tau_all, bg, nc)
        CC += c_glob
        CG += conf_of(Si, Gi, *per_group[groups[i]], bg, nc)
        for f in sup_factors:
            CMs[f] += conf_of(Si, Gi, present[groups[i]][0][f],
                              present[groups[i]][1], bg, nc)
        CM = CMs[sup_factors[0]]
        CS += conf_of(Si, Gi, *per_group[wrong[groups[i]]], bg, nc)
        seen_t = np.unique(Gi)
        keep_t = np.zeros(nc, bool)
        keep_t[[c - 1 for c in seen_t if 1 <= c <= nc]] = True
        CP += conf_of(Si, Gi, np.where(keep_t, w_all, 1e-6), tau_all, bg, nc)
        u = erng.random()
        for r in err_rates:
            # ⭐ ONE draw shared by every rate, so the curve is nested: a tile
            # misclassified at 10% is also misclassified at 20%. Independent
            # draws would add noise between points that is not error rate.
            ge = wrong[groups[i]] if u < r else groups[i]
            CEs[r] += conf_of(Si, Gi, *per_group[ge], bg, nc)
        CE = CEs[args.err_rate]
        sup_px += int(np.isin(Gi, np.flatnonzero(~present[groups[i]][3]) + 1).sum())
        all_px += int(Gi.size)

        # ⭐ O: give this tile the best EXISTING vector, chosen on its own labels.
        best, best_c, best_name = -1e9, None, None
        for name, w, t in cands:
            c = conf_of(Si, Gi, w, t, bg, nc)
            sc = miou(c)
            if sc > best:
                best, best_c, best_name = sc, c, name
        CO += best_c
        picked_global += best_name == 'global'
        tile_gain.append(best - miou(c_glob))

        # T: per-tile oracle THRESHOLDS on top of the global scale. Coordinate
        # ascent over the same 201-value grid, on this tile's own labels.
        H = hist_at(Si, Gi, w_all, nc, NBINS)
        t_tile = tau_all.copy()
        cur = miou(confusion_at(H, t_tile, bg, NBINS))
        for c in range(nc):
            if c == bg:
                continue
            sc, st = max((miou(confusion_at(
                H, np.where(np.arange(nc) == c, t, t_tile), bg, NBINS)), t)
                for t in tau_grid)
            if sc > cur + 1e-9:
                cur, t_tile[c] = sc, st
        CT += confusion_at(H, t_tile, bg, NBINS)

        if n % 100 == 0 or n == len(idx_held):
            print(f'    {n}/{len(idx_held)}')

    rows = [('A', 'published τ, no scale', CA),
            ('C', 'one (w, τ) for the dataset — the method', CC),
            ('G', 'one (w, τ) per scene group — deployable if the scene is known', CG),
            ('M', 'CONTROL: global (w, τ), classes absent from the group suppressed', CM),
            ('S', 'CONTROL: the WRONG group\'s vector', CS),
            ('P', '⛔ ORACLE palette: classes absent from THIS TILE suppressed', CP),
            ('E', f'per-scene vectors with a scene classifier wrong '
                  f'{100 * args.err_rate:.0f}% of the time', CE),
            ('O', '⛔ ORACLE: best existing vector per tile', CO),
            ('T', '⛔ ORACLE: per-tile thresholds on the global scale', CT)]
    m = {k: miou(C) for k, _, C in rows}

    md = ['# Scene-adaptive calibration — the ceiling, before building anything', '',
          f'- cache: `{args.cache}` | tiles: **{T}** | groups: **{len(uniq)}** '
          f'(`{args.group_re}`)',
          f'- calibration **{int(cal.sum())}**, held out **{int(held.sum())}** '
          f'(seed {args.seed}) | published τ **{args.tau}** | objective '
          f'**`{args.objective}`**', '',
          'Every arm is evaluated on the **same held-out tiles**, pooled over pixels.',
          '', '| rung | what it is | mIoU | vs C |', '|---|---|---|---|']
    for k, what, _ in rows:
        d = '' if k == 'C' else f'{m[k] - m["C"]:+.2f}'
        md.append(f'| **{k}** | {what} | **{m[k]:.2f}** | {d} |')

    gap_o, gap_g, gap_t = m['O'] - m['C'], m['G'] - m['C'], m['T'] - m['C']
    gap_m, gap_s = m['M'] - m['C'], m['S'] - m['C']
    gap_p, gap_e = m['P'] - m['C'], m['E'] - m['C']
    tile_gain = np.asarray(tile_gain)
    md += ['',
           f'- **G − C = {gap_g:+.2f}** — what a *deployable* per-scene rule gains, '
           f'with no peeking.',
           f'- ⛔ **O − C = {gap_o:+.2f}** — the CEILING for choosing among known '
           f'vectors per tile, with the evaluation labels in hand.',
           f'- ⛔ **T − C = {gap_t:+.2f}** — the ceiling for adapting only the '
           f'thresholds, per tile.',
           f'- ⭐ **M − C = {gap_m:+.2f}** — the same GLOBAL vector with each '
           f'group\'s absent classes suppressed. **{100 * gap_m / gap_g:.0f}% of '
           f'G\'s gain** if the ratio is meaningful, and it needs no per-group '
           f'fitting at all — only knowledge of which classes occur in the scene.'
           if gap_g > 0.05 else f'- M − C = {gap_m:+.2f}',
           f'- ⚠️ **S − C = {gap_s:+.2f}** — the WRONG group\'s vector. A gain '
           f'here means the per-group vectors are not scene-specific; a loss '
           f'means they are.',
           f'- ⭐ **G − M = {m["G"] - m["M"]:+.2f}** — what per-scene FITTING adds '
           f'once the class palette is already known. This is the scene-adaptive '
           f'calibration claim, separated from the vocabulary claim.',
           f'- ⛔ **P − C = {gap_p:+.2f}** — the palette taken from each tile\'s own '
           f'labels, so it bounds the group palette ({gap_m:+.2f}).',
           ('- ⭐ **suppression strength**: '
            + ' · '.join(f'x{f:g} → {miou(CMs[f]) - m["C"]:+.2f}' for f in sup_factors)
            + '. A factor below 1 DEMOTES an absent class instead of removing it, so '
              'a scene that does contain it can still recover it.'
            if len(sup_factors) > 1 else ''),
           ('- ⚠️ **scene-classifier error curve**: '
            + ' · '.join(f'{100 * r:.0f}% → {miou(CEs[r]) - m["C"]:+.2f}'
                         for r in sorted(err_rates))
            if len(err_rates) > 1 else ''),
           f'- ⚠️ **E − C = {gap_e:+.2f}** — the same rule with a scene classifier '
           f'wrong {100 * args.err_rate:.0f}% of the time. '
           f'{100 * sup_px / max(all_px, 1):.2f}% of held-out pixels belong to a '
           f'class its own group palette suppresses.',
           f'- The oracle keeps the global vector on **{100 * picked_global / len(idx_held):.1f}%** '
           f'of tiles; on the rest the per-tile gain is mean **{tile_gain[tile_gain > 0].mean() if (tile_gain > 0).any() else 0:.2f}** '
           f'and max **{tile_gain.max():.2f}** per-tile mIoU.', '']

    # ⛔ A GUARD, added 22 Sep after UAVid printed "per-scene calibration pays
    # (+0.39)" on a run whose own error curve PEAKED ABOVE it (5% error -> +0.49).
    # Rung E hands a fraction of tiles the WRONG scene vector, so it can only be an
    # upper bound on rung G if the scene label carries information. When E beats G
    # it does not, and gap_g is noise. Fifth "tables right, prose wrong" in this
    # project -- see `WEEK3` §11.
    err_best = max((miou(CEs[r]) - m['C'] for r in err_rates), default=gap_e)
    err_noise = len(err_rates) > 1 and err_best >= gap_g - 1e-9

    # ⭐ The verdict is a decision rule, not an opinion: a ceiling this experiment
    # cannot beat is a closed objective.
    if gap_o < 0.5:
        md += [f'## ⛔ Verdict — scene-adaptive selection is CLOSED at {gap_o:+.2f}', '',
               'A per-tile oracle handed the best of the vectors already fitted gains '
               f'**{gap_o:+.2f}** mIoU. That is an upper bound with the evaluation '
               'labels in hand, so no scene classifier, clustering or confidence rule '
               'can do better. **The objective closes with a number rather than '
               'another failed label-free rule** (`WEEK3` §9d/§9f bound that side '
               'already).']
    elif gap_o >= 0.5 and gap_g < 0.25:
        md += [f'## ⚠️ Verdict — headroom exists ({gap_o:+.2f}) but the deployable '
               f'rule does not reach it ({gap_g:+.2f})', '',
               'Knowing the true scene group is worth little, while an oracle choosing '
               'per tile is worth more — so the useful signal is finer than the scene '
               'label. ⚠️ That is the same shape as §9f: the headroom is real and the '
               'selector is the missing piece, which is exactly what the label-free '
               'bound says is hard. Do not start building until a candidate selector '
               'is named in advance.']
    elif err_noise:
        md += [f'## ⛔ Verdict — G − C = {gap_g:+.2f} is NOISE, not a gain', '',
               'Rung **E gives a fraction of tiles the WRONG scene vector and still '
               f'scores {err_best:+.2f}, at or above rung G itself**. E can only be an '
               'upper bound on G if the scene label carries information, so here it '
               f'does not. The per-group vectors do genuinely differ — rung S is '
               f'{gap_s:+.2f} — but which of them suits a given tile is close to '
               'arbitrary at this scale. ⛔ **Do not report G − C as a deployable '
               'gain.** ⚠️ It carries no error bar either: this is one calibration '
               'draw, not a 5-fold, and the project gate is `mean − 2·sd > 0`.']
    else:
        md += [f'## ⭐ Verdict — per-scene calibration pays ({gap_g:+.2f}) against a '
               f'ceiling of {gap_o:+.2f}', '',
               '**Rung G uses no evaluation labels**, so this is a deployable gain '
               'wherever the scene type is known (or predictable). Next: verify it end '
               'to end, and check whether a cheap scene classifier reproduces the '
               'grouping.']

    md += ['', '## Per-class IoU', '',
           '| class | A | C | G | O *(oracle)* |', '|---|---|---|---|---|']
    pc = {k: per_class_iou(C) for k, _, C in rows}
    for c in range(nc):
        md.append(f'| {LB.names[c]} | {pc["A"][c]:.2f} | {pc["C"][c]:.2f} | '
                  f'{pc["G"][c]:.2f} | {pc["O"][c]:.2f} |')
    md += ['', '⚠️ **O is a GREEDY oracle**: each tile is given the vector that '
           'maximises *its own* mIoU, which is not the same as maximising the '
           'pooled dataset mIoU (the metric does not separate across tiles). It is '
           'therefore a good approximation rather than the exact best assignment — '
           'read it as "roughly what per-scene selection could buy", and note that '
           'a small O − C still closes the question, since a greedy oracle handed '
           'the labels should not be near zero if real headroom existed.', '',
           '⛔ **O and T peek at the evaluation labels and are never results.** '
           'They bound what any scene-adaptive rule could achieve; only A, C and G '
           'are deployable.', '',
           '⚠️ Rungs are computed from the 40000-px/tile subsample used throughout '
           'this project for `w` searches. Differences between arms are measured on '
           'identical pixels, so the comparison is unaffected; the absolute level '
           'carries the subsample offset (@ARGMAX_SCALING_RESULTS.md).']

    text = '\n'.join(md)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + '\n')
        print(f'\nwrote {p}')


if __name__ == '__main__':
    main()
