"""Realistic evaluation, one method on one dataset: the published setting against an
equal-budget calibration, on calibration draws shared by every method.

Protocol: prereg/predict_realistic_eval.md. For each split seed:

  calibration  N labelled tiles (default 200), drawn EXACTLY as student_distill.py draws
               them (same RNG, same group-disjoint / stratified / random branch), so the
               same seed gives the same tiles as the recorded SegFormer students.
  evaluation   every other tile (group-disjoint: every scene that gave a calibration tile
               is removed from evaluation).

  A  the method's published decision: argmax, one global threshold tau
  B  + per-class threshold, fitted on the N calibration tiles      (lever 1)
  C  + per-class scale before the argmax, fitted on the same tiles (lever 2)

All three are scored EXACTLY on every evaluation pixel. For B and C it also counts, against
A, the real-class pixels each rule recovers from the discard, how many of those are correct,
and how many it newly discards (identity checked: discard_A - recovered + newly == discard_X).

Writes one JSON per (method, dataset); `fair_compare.py` pairs them, refusing unless the
draws and the ground truth are identical across methods.

    python scripts/fair_eval.py --cache ~/outputs/fair/loveda_sclip/cache --name SCLIP \
        --dataset loveda --tau 0.3 --group-block 100 --json results/fair/loveda_SCLIP.json
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, NBINS         # noqa: E402
from tau_cv import fit as fit_tau                                 # noqa: E402
from argmax_reorder import hist_at, fit_scale                     # noqa: E402


def stems_of(d, exclude_re):
    fs = {f.stem: f for f in sorted(Path(d).expanduser().glob('*.npz'))}
    if not fs:
        raise SystemExit(f'no .npz under {d}; fatal')
    if exclude_re:
        ex = re.compile(exclude_re)
        fs = {k: v for k, v in fs.items() if not ex.search(k)}
        if not fs:
            raise SystemExit(f'--exclude-re {exclude_re!r} removed every tile of {d}; fatal')
    return fs


def draw_split(cal_files, ev_files, same, a, seed):
    """Copy of student_distill.py's split (same RNG calls in the same order). Returns (cal, ev)."""
    rs = np.random.default_rng(seed)
    if a.stratify_re:
        if not same:
            raise SystemExit('--stratify-re only applies when calibration and evaluation share one cache')
        rx = re.compile(a.stratify_re)
        strata = {}
        for st_ in sorted(cal_files):
            m = rx.search(st_)
            if not m:
                raise SystemExit(f'--stratify-re matches no stratum in tile {st_!r}; fatal')
            strata.setdefault(m.group(1), []).append(st_)
        keys = sorted(strata)
        per, extra = divmod(a.calib, len(keys))
        bonus = set(rs.permutation(keys)[:extra].tolist())
        cal = []
        for k in keys:
            take = per + (k in bonus)
            if take > len(strata[k]):
                raise SystemExit(f'stratum {k} has {len(strata[k])} tiles, {take} requested; fatal')
            cal += rs.choice(strata[k], take, replace=False).tolist()
        cal = sorted(cal)
        ev = sorted(set(ev_files) - set(cal))
        how = f'stratified, {len(keys)} strata'
    elif a.group_re or a.group_block or getattr(a, 'group_map', None):
        if not same:
            raise SystemExit('--group-re/--group-block only apply when calibration and evaluation '
                             'share one cache')
        rx = re.compile(a.group_re) if a.group_re else None

        gmap = getattr(a, 'group_map', None)

        def grp(s):
            if gmap is not None:      # prereg/predict_calibration_draws.md: stem -> spatial unit
                if s not in gmap:
                    raise SystemExit(f'--group-map has no group for tile {s!r}; fatal')
                return gmap[s]
            if rx:
                m = rx.search(s)
                if not m:
                    raise SystemExit(f'--group-re matches no group in tile {s!r}; fatal')
                return m.group(1)
            return str(int(re.sub(r'\D', '', s)) // a.group_block)
        groups = {}
        for s in sorted(cal_files):
            groups.setdefault(grp(s), []).append(s)
        if len(groups) < 3:
            raise SystemExit(f'only {len(groups)} groups found; fatal')
        cal, used = [], []
        for gname in rs.permutation(sorted(groups)):
            if len(cal) >= a.calib:
                break
            members = groups[gname]
            take = a.calib - len(cal)
            cal += members if len(members) <= take else rs.choice(members, take, replace=False).tolist()
            used.append(gname)
        cal = sorted(cal)
        ev = sorted(s for g, m in groups.items() if g not in used for s in m)
        how = f'group-disjoint, calibration from {len(used)} of {len(groups)} groups'
    else:
        cal = sorted(rs.choice(sorted(cal_files), a.calib, replace=False).tolist())
        ev = sorted(set(ev_files) - (set(cal) if same else set()))
        how = 'random tiles' if same else 'separate calibration cache'
    if len(ev) < 20:
        raise SystemExit(f'only {len(ev)} evaluation tiles left; fatal')
    return cal, ev, how


def digest(names):
    return hashlib.sha1('\n'.join(names).encode()).hexdigest()[:16]


def cache_stride(d):
    m = Path(d).expanduser() / '_meta.json'
    meta = json.loads(m.read_text()) if m.is_file() else {}
    if 'stride' not in meta:
        # caches written by measure_discard_rate.py before 15 Oct carry no stride; a stride-4 cache
        # read as stride 1 lands on a 16x coarser grid (caught on UAVid by fair_compare's gt_digest)
        print(f'  ⚠️ {d}: no stride recorded in _meta.json, assuming 1 '
              f'(scripts/set_cache_stride.py records the true one)')
    return int(meta.get('stride', 1) or 1)


def load_tile(f, k=1):
    """k: extra subsample so every method lands on the same evaluation grid (--grid-stride)."""
    z = np.load(f)
    if 'logits' not in z.files:
        raise SystemExit(f'{f.name} has no `logits`: this protocol needs a --cache-full cache; fatal')
    L = z['logits'][:, ::k, ::k].astype(np.float32)
    gt = z['gt'][::k, ::k].astype(np.int32)
    return L, gt


def decide(pred, conf, edges, bg, nbins):
    """The segmentor's rule on binned confidence, identical to confusion_at."""
    b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, len(edges) - 1)])
    return np.where(keep, pred, bg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True, help='evaluation cache (--cache-full)')
    ap.add_argument('--cal-cache', default=None,
                    help='separate calibration cache (Vaihingen train, UAVid train); default: --cache')
    ap.add_argument('--name', required=True, help='method name, e.g. SCLIP')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--tau', type=float, default=None,
                    help="the method's published threshold (default: prob_thd from the cache's _meta.json)")
    ap.add_argument('--calib', type=int, default=200)
    ap.add_argument('--split-seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--group-re', default=None)
    ap.add_argument('--group-block', type=int, default=0)
    ap.add_argument('--stratify-re', default=None)
    ap.add_argument('--exclude-re', default=None)
    ap.add_argument('--subsample', type=int, default=40000, help='px per calibration tile for the w search')
    ap.add_argument('--objective', choices=['real', 'all'], default='real')
    ap.add_argument('--w-min', type=float, default=0.40)
    ap.add_argument('--w-max', type=float, default=2.50)
    ap.add_argument('--w-steps', type=int, default=11)
    ap.add_argument('--w-rounds', type=int, default=3)
    ap.add_argument('--tau-rounds', type=int, default=3)
    ap.add_argument('--grid-stride', type=int, default=1,
                    help='score every method on the pixel grid arr[::K, ::K] of the original tile. A '
                         'cache written with --cache-stride s is further subsampled by K/s, so caches '
                         'of different strides land on IDENTICAL pixels (fair_compare checks the '
                         'ground truth digest). K must be a multiple of every cache stride.')
    ap.add_argument('--expect', type=float, default=None,
                    help='eval.py full mIoU of this method on ALL tiles of --cache (gate, ±0.15)')
    ap.add_argument('--json', required=True)
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    if a.stratify_re and (a.group_re or a.group_block):
        raise SystemExit('--stratify-re and --group-re/--group-block are opposite corrections')

    LB = labels.from_cache(a.cache)
    nc, bg = LB.n, LB.bg - 1
    real = [i for i in range(nc) if i != bg]
    ev_files = stems_of(a.cache, a.exclude_re)
    same = a.cal_cache is None or Path(a.cal_cache).expanduser() == Path(a.cache).expanduser()
    cal_files = ev_files if same else stems_of(a.cal_cache, a.exclude_re)
    if not same:
        LBc = labels.from_cache(a.cal_cache)
        if LBc.n != LB.n or LBc.bg != LB.bg:
            raise SystemExit('calibration and evaluation caches have different classes; fatal')
        if set(ev_files) & set(cal_files):
            raise SystemExit('tile names occur in both caches; fatal')
    meta = Path(a.cache).expanduser() / '_meta.json'
    meta = json.loads(meta.read_text()) if meta.is_file() else {}
    if a.tau is None:
        if meta.get('prob_thd') is None:
            raise SystemExit('no --tau and no prob_thd in the cache _meta.json; fatal')
        a.tau = float(meta['prob_thd'])
        print(f'  τ {a.tau} read from the cache _meta.json')
    elif meta.get('prob_thd') is not None and abs(float(meta['prob_thd']) - a.tau) > 1e-9:
        raise SystemExit(f'--tau {a.tau} differs from the prob_thd {meta["prob_thd"]} the cache was '
                         f'written with; fatal (pass the published value, or omit --tau)')
    print(f'{a.name} on {a.dataset}: {nc} classes, catch-all/sink index {bg}, τ {a.tau}, '
          f'{len(ev_files)} eval-cache tiles' + ('' if same else f', {len(cal_files)} calibration-cache tiles'))

    splits = []
    for s in a.split_seeds:
        cal, ev, how = draw_split(cal_files, ev_files, same, a, s)
        splits.append(dict(seed=s, cal=cal, ev=ev, how=how))
        print(f'  seed {s}: {how}; {len(cal)} calibration, {len(ev)} evaluation tiles')

    # ---- pass 1: every tile of the evaluation cache -> exact w=1 histogram (rungs A, B and the
    # full-split gate); calibration tiles -> pixel subsample for the w search.
    def path(s):
        return ev_files[s] if s in ev_files else cal_files[s]

    kf = {}
    for d in [a.cache] + ([] if same else [a.cal_cache]):
        cs = cache_stride(d)
        if a.grid_stride % cs:
            raise SystemExit(f'--grid-stride {a.grid_stride} is not a multiple of the stride {cs} of {d}; fatal')
        kf[str(Path(d).expanduser())] = a.grid_stride // cs
    def kof(s):
        return kf[str(Path(a.cache).expanduser())] if s in ev_files else kf[str(Path(a.cal_cache).expanduser())]
    print(f'  evaluation grid: every {a.grid_stride}th pixel; extra subsample per cache {list(kf.values())}')
    need_sub = sorted({s for sp in splits for s in sp['cal']})
    all_tiles = sorted(set(ev_files) | set(need_sub))
    idx = {s: i for i, s in enumerate(all_tiles)}
    PT = np.zeros((len(all_tiles), nc, nc, NBINS), np.int64)
    sub = {}
    rng = np.random.default_rng(12345)
    gt_hash = {}
    for i, s in enumerate(all_tiles):
        L, gt = load_tile(path(s), kof(s))
        if L.shape[0] != nc:
            raise SystemExit(f'{s}: {L.shape[0]} score channels, {nc} classes; fatal')
        gt_hash[s] = hashlib.sha1(gt.tobytes()).hexdigest()[:12]
        m = gt > 0
        if not m.any():
            continue
        flat, g = L[:, m].T, gt[m]
        PT[i] = hist_at(flat, g, np.ones(nc), nc, NBINS)
        if s in need_sub:
            n = len(g)
            sel = rng.choice(n, a.subsample, replace=n < a.subsample)
            sub[s] = (flat[sel], g[sel])
        if (i + 1) % 250 == 0 or i + 1 == len(all_tiles):
            print(f'  pass 1: {i + 1}/{len(all_tiles)}')

    edges_A = np.clip(np.rint(np.full(nc, a.tau) * NBINS).astype(int), 0, NBINS)
    allH = PT[[idx[s] for s in ev_files]].sum(0)
    A_all = per_class_iou(confusion_at(allH, np.full(nc, a.tau), bg, NBINS))
    full_A = float(np.nanmean(A_all))
    print(f'  rung A over all {len(ev_files)} eval-cache tiles: full {full_A:.2f} | land cover '
          f'{float(np.nanmean(A_all[real])):.2f}')
    gate = None
    if a.expect is not None:
        gate = abs(full_A - a.expect) <= 0.15
        print(f'  gate: eval.py {a.expect:.2f} vs cache {full_A:.2f} -> {"✅" if gate else "⛔ FAIL"}')

    grid = np.exp(np.linspace(np.log(a.w_min), np.log(a.w_max), a.w_steps))
    if not np.isclose(grid, 1.0).any():
        raise SystemExit('the w grid must contain 1.0 (the published rule); use an odd --w-steps')
    for sp in splits:
        Hcal = PT[[idx[s] for s in sp['cal']]].sum(0)
        sp['tau_b'] = fit_tau(Hcal, bg, NBINS, rounds=a.tau_rounds, objective=a.objective)
        S = np.concatenate([sub[s][0] for s in sp['cal'] if s in sub])
        G = np.concatenate([sub[s][1] for s in sp['cal'] if s in sub])
        w, _ = fit_scale(S, G, bg, nc, NBINS, grid, a.objective, a.w_rounds, a.tau_rounds, verbose=False)
        sp['w'] = w
        sp['edge'] = {k: [LB.names[c] for c in v] for k, v in fit_scale.at_edge.items()}
        sp['tau_c'] = fit_tau(hist_at(S, G, w, nc, NBINS), bg, NBINS, rounds=a.tau_rounds,
                              objective=a.objective)
        print(f'  seed {sp["seed"]}: w = [{", ".join(f"{x:.2f}" for x in w)}]')

    # ---- pass 2: evaluation tiles, exact rung C and the recovery accounting for B and C
    for sp in splits:
        sp['HC'] = np.zeros((nc, nc, NBINS), np.int64)
        sp['rec'] = {r: dict(real=0, disc_A=0, disc=0, recovered=0, recovered_correct=0, newly=0)
                     for r in 'BC'}
        sp['ev_set'] = set(sp['ev'])
        sp['eB'] = np.clip(np.rint(np.asarray(sp['tau_b']) * NBINS).astype(int), 0, NBINS)
        sp['eC'] = np.clip(np.rint(np.asarray(sp['tau_c']) * NBINS).astype(int), 0, NBINS)
    ev_union = sorted({s for sp in splits for s in sp['ev']})
    for i, s in enumerate(ev_union):
        L, gt = load_tile(path(s), kof(s))
        m = gt > 0
        if not m.any():
            continue
        flat, g = L[:, m].T, gt[m] - 1
        p1 = flat.argmax(1)
        c1 = flat[np.arange(len(p1)), p1]
        dA = decide(p1, c1, edges_A, bg, NBINS)
        isreal = g != bg
        for sp in splits:
            if s not in sp['ev_set']:
                continue
            sp['HC'] += hist_at(flat, gt[m], sp['w'], nc, NBINS)
            pw = (flat * sp['w']).argmax(1)
            cw = flat[np.arange(len(pw)), pw]
            for r, d in (('B', decide(p1, c1, sp['eB'], bg, NBINS)), ('C', decide(pw, cw, sp['eC'], bg, NBINS))):
                q = sp['rec'][r]
                da, dx = (dA == bg) & isreal, (d == bg) & isreal
                q['real'] += int(isreal.sum())
                q['disc_A'] += int(da.sum())
                q['disc'] += int(dx.sum())
                rec = da & ~dx
                q['recovered'] += int(rec.sum())
                q['recovered_correct'] += int((rec & (d == g)).sum())
                q['newly'] += int((dx & ~da).sum())
        if (i + 1) % 250 == 0 or i + 1 == len(ev_union):
            print(f'  pass 2: {i + 1}/{len(ev_union)}')

    out_seeds = []
    for sp in splits:
        Hev = PT[[idx[s] for s in sp['ev']]].sum(0)
        IA = per_class_iou(confusion_at(Hev, np.full(nc, a.tau), bg, NBINS))
        IB = per_class_iou(confusion_at(Hev, sp['tau_b'], bg, NBINS))
        IC = per_class_iou(confusion_at(sp['HC'], sp['tau_c'], bg, NBINS))
        for r, q in sp['rec'].items():
            if q['disc_A'] - q['recovered'] + q['newly'] != q['disc']:
                raise SystemExit(f'recovery identity broken for rung {r}, seed {sp["seed"]}; fatal')
        row = dict(seed=sp['seed'], how=sp['how'], n_cal=len(sp['cal']), n_ev=len(sp['ev']),
                   cal_digest=digest(sp['cal']), ev_digest=digest(sp['ev']),
                   gt_digest=digest([gt_hash[s] for s in sorted(set(sp['cal']) | set(sp['ev']))]),
                   A=IA.tolist(), B=IB.tolist(), C=IC.tolist(),
                   tau_b=np.asarray(sp['tau_b']).tolist(), tau_c=np.asarray(sp['tau_c']).tolist(),
                   w=np.asarray(sp['w']).tolist(), w_edge=sp['edge'], recovery=sp['rec'])
        for r, I in (('A', IA), ('B', IB), ('C', IC)):
            row[f'{r}_full'] = float(np.nanmean(I))
            row[f'{r}_land'] = float(np.nanmean(I[real]))
        out_seeds.append(row)
        print(f'  seed {sp["seed"]}: land cover A {row["A_land"]:.2f} | B {row["B_land"]:.2f} | '
              f'C {row["C_land"]:.2f}  (full {row["A_full"]:.2f} / {row["B_full"]:.2f} / {row["C_full"]:.2f})')

    res = dict(name=a.name, dataset=a.dataset, tau=a.tau, classes=LB.names, bg=bg, real=real,
               calib=a.calib, objective=a.objective, w_range=[a.w_min, a.w_max, a.w_steps],
               split=dict(group_re=a.group_re, group_block=a.group_block, stratify_re=a.stratify_re,
                          exclude_re=a.exclude_re, separate_cal=not same),
               cache=str(a.cache), cal_cache=a.cal_cache, cache_meta=meta, grid_stride=a.grid_stride,
               full_A_all_tiles=full_A, expect=a.expect, gate_ok=gate, seeds=out_seeds)
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(res, indent=1))
    mean = {k: np.mean([r[k] for r in out_seeds]) for k in ('A_land', 'B_land', 'C_land', 'A_full', 'C_full')}
    line = (f'FAIR | {a.dataset} | {a.name} | land cover A {mean["A_land"]:.2f} B {mean["B_land"]:.2f} '
            f'C {mean["C_land"]:.2f} | full A {mean["A_full"]:.2f} C {mean["C_full"]:.2f} | '
            f'gate {"-" if gate is None else ("ok" if gate else "FAIL")}')
    print(line)
    if a.md:
        Path(a.md).expanduser().write_text(line + '\n')


if __name__ == '__main__':
    main()
