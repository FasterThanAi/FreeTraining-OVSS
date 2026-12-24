"""The equal-calibration protocol for one method on one dataset.

For each calibration draw (default 3 draws of 200 labelled tiles):
  A  the method's published decision: argmax, then the catch-all below one global tau
  B  + one threshold per class, fitted on the calibration tiles               (lever 1)
  C  + one scale per class before the argmax, fitted on the same tiles        (lever 2)
All three are scored exactly on every evaluation pixel. With scene grouping, calibration takes
whole scenes and every scene that gave a calibration tile is removed from evaluation.

Draws depend only on the tile names and the seed, so two methods run on the same tiles with the
same options get identical draws; `eqcal compare` refuses to pair runs whose draws or ground truth
differ.
"""
import hashlib
import re

import numpy as np

from . import core, stats
from .core import NBINS


def digest(names):
    return hashlib.sha1('\n'.join(names).encode()).hexdigest()[:16]


def scene_key(name, scene_re=None, scene_block=0):
    if scene_re:
        m = re.search(scene_re, name)
        if not m:
            raise SystemExit(f'--scene-re {scene_re!r} matches no scene in tile {name!r}; fatal')
        return m.group(1)
    if scene_block:
        return str(int(re.sub(r'\D', '', name)) // scene_block)
    return name


def draw_split(cal_names, ev_names, same, calib, seed, scene_re=None, scene_block=0, stratify_re=None):
    """Calibration / evaluation split for one seed. The RNG calls are those of the project's
    fair_eval.py, so a seed gives the same tiles there and here."""
    rs = np.random.default_rng(seed)
    if stratify_re:
        if not same:
            raise SystemExit('--stratify-re needs calibration and evaluation in one tile set')
        rx = re.compile(stratify_re)
        strata = {}
        for s in sorted(cal_names):
            m = rx.search(s)
            if not m:
                raise SystemExit(f'--stratify-re matches no stratum in tile {s!r}; fatal')
            strata.setdefault(m.group(1), []).append(s)
        keys = sorted(strata)
        per, extra = divmod(calib, len(keys))
        bonus = set(rs.permutation(keys)[:extra].tolist())
        cal = []
        for k in keys:
            take = per + (k in bonus)
            if take > len(strata[k]):
                raise SystemExit(f'stratum {k} has {len(strata[k])} tiles, {take} requested; fatal')
            cal += rs.choice(strata[k], take, replace=False).tolist()
        cal = sorted(cal)
        ev = sorted(set(ev_names) - set(cal))
        how = f'stratified, {len(keys)} strata'
    elif scene_re or scene_block:
        if not same:
            raise SystemExit('scene-disjoint draws need calibration and evaluation in one tile set')
        groups = {}
        for s in sorted(cal_names):
            groups.setdefault(scene_key(s, scene_re, scene_block), []).append(s)
        if len(groups) < 3:
            raise SystemExit(f'only {len(groups)} scenes found; fatal')
        cal, used = [], []
        for g in rs.permutation(sorted(groups)):
            if len(cal) >= calib:
                break
            mem = groups[g]
            take = calib - len(cal)
            cal += mem if len(mem) <= take else rs.choice(mem, take, replace=False).tolist()
            used.append(g)
        cal = sorted(cal)
        ev = sorted(s for g, m in groups.items() if g not in used for s in m)
        how = f'scene-disjoint, calibration from {len(used)} of {len(groups)} scenes'
    else:
        cal = sorted(rs.choice(sorted(cal_names), calib, replace=False).tolist())
        ev = sorted(set(ev_names) - (set(cal) if same else set()))
        how = 'random tiles' if same else 'separate calibration set'
    if len(ev) < 20:
        raise SystemExit(f'only {len(ev)} evaluation tiles left; fatal')
    return cal, ev, how


def run(ev_set, cal_set=None, tau=None, calib=200, seeds=(0, 1, 2), scene_re=None, scene_block=0,
        stratify_re=None, subsample=40000, kind='real', w_min=0.40, w_max=2.50, w_steps=11,
        w_rounds=3, tau_rounds=3, grid_stride=1, log=print):
    """Returns (result dict, per-tile arrays dict). See README for the fields."""
    same = cal_set is None
    cal_set = ev_set if same else cal_set
    if not same and (cal_set.nc != ev_set.nc or cal_set.bg != ev_set.bg):
        raise SystemExit('calibration and evaluation tile sets have different classes; fatal')
    if not same and set(ev_set.names) & set(cal_set.names):
        raise SystemExit('tile names occur in both the calibration and the evaluation set; fatal')
    if tau is None:
        if ev_set.tau is None:
            raise SystemExit('no --tau and no published threshold in the tile metadata; fatal')
        tau = float(ev_set.tau)
    elif ev_set.tau is not None and abs(float(ev_set.tau) - tau) > 1e-9:
        raise SystemExit(f'--tau {tau} differs from the threshold {ev_set.tau} the tiles were written '
                         f'with; fatal (pass the published value, or omit --tau)')
    nc, bg = ev_set.nc, ev_set.bg
    real = [i for i in range(nc) if i != bg]
    grid = np.exp(np.linspace(np.log(w_min), np.log(w_max), w_steps))
    if not np.isclose(grid, 1.0).any():
        raise SystemExit('the scale grid must contain 1.0 (the published rule); use an odd --w-steps')
    for ts in {id(ev_set): ev_set, id(cal_set): cal_set}.values():
        if grid_stride % ts.stride:
            raise SystemExit(f'--grid-stride {grid_stride} is not a multiple of the stride {ts.stride} '
                             f'of {ts.dir}; fatal')
    ev_names, cal_names = ev_set.names, cal_set.names
    splits = []
    for s in seeds:
        cal, ev, how = draw_split(cal_names, ev_names, same, calib, s, scene_re, scene_block, stratify_re)
        splits.append(dict(seed=s, cal=cal, ev=ev, how=how))
        log(f'  draw {s}: {how}; {len(cal)} calibration, {len(ev)} evaluation tiles')

    ev_lookup = set(ev_names)

    def src(n):
        return ev_set if n in ev_lookup else cal_set

    def load(n):
        t = src(n)
        return t.load(n, grid_stride // t.stride)

    need_sub = sorted({n for sp in splits for n in sp['cal']})
    all_tiles = sorted(set(ev_names) | set(need_sub))
    idx = {n: i for i, n in enumerate(all_tiles)}
    PT = np.zeros((len(all_tiles), nc, nc, NBINS), np.int64)
    sub, gt_hash = {}, {}
    rng = np.random.default_rng(12345)
    for i, n in enumerate(all_tiles):
        S, G, gt = load(n)
        gt_hash[n] = hashlib.sha1(gt.tobytes()).hexdigest()[:12]
        if not len(G):
            continue
        PT[i] = core.hist_at(S, G, np.ones(nc), nc)
        if n in need_sub:
            sel = rng.choice(len(G), subsample, replace=len(G) < subsample)
            sub[n] = (S[sel], G[sel])
        if (i + 1) % 250 == 0 or i + 1 == len(all_tiles):
            log(f'  pass 1: {i + 1}/{len(all_tiles)}')

    tA = np.full(nc, tau)
    ev_idx = [idx[n] for n in ev_names]
    A_all = core.per_class_iou(core.confusion_at(PT[ev_idx].sum(0), tA, bg))
    for sp in splits:
        Hcal = PT[[idx[n] for n in sp['cal']]].sum(0)
        sp['tau_b'] = core.fit_tau(Hcal, bg, rounds=tau_rounds, kind=kind)
        S = np.concatenate([sub[n][0] for n in sp['cal'] if n in sub])
        G = np.concatenate([sub[n][1] for n in sp['cal'] if n in sub])
        w, _, edge = core.fit_scale(S, G, bg, nc, grid, kind=kind, rounds=w_rounds, tau_rounds=tau_rounds)
        sp['w'], sp['edge'] = w, {k: [ev_set.classes[c] for c in v] for k, v in edge.items()}
        sp['tau_c'] = core.fit_tau(core.hist_at(S, G, w, nc), bg, rounds=tau_rounds, kind=kind)
        log(f'  draw {sp["seed"]}: w = [{", ".join(f"{x:.2f}" for x in w)}]')

    ncol = max(nc, bg + 1)
    n_ev = len(ev_names)
    CA = np.stack([core.confusion_at(PT[idx[n]], tA, bg) for n in ev_names])       # (n_ev, nc, ncol)
    CB = np.zeros((len(splits), n_ev, nc, ncol), np.int64)
    CC = np.zeros_like(CB)
    inev = np.zeros((len(splits), n_ev), bool)
    pos = {n: j for j, n in enumerate(ev_names)}
    for k, sp in enumerate(splits):
        sp['rec'] = {r: dict(real=0, disc_A=0, disc=0, recovered=0, recovered_correct=0, newly=0)
                     for r in 'BC'}
        sp['eB'], sp['eC'] = core.edges_of(sp['tau_b']), core.edges_of(sp['tau_c'])
        sp['set'] = set(sp['ev'])
    eA = core.edges_of(tA)
    ev_union = sorted({n for sp in splits for n in sp['ev']})
    for i, n in enumerate(ev_union):
        S, G, _ = load(n)
        if not len(G):
            continue
        g0 = G - 1
        p1 = S.argmax(1)
        c1 = S[np.arange(len(p1)), p1]
        dA = core.decide(p1, c1, eA, bg)
        isreal = g0 != bg
        j = pos[n]
        for k, sp in enumerate(splits):
            if n not in sp['set']:
                continue
            inev[k, j] = True
            CB[k, j] = core.confusion_at(PT[idx[n]], sp['tau_b'], bg)
            CC[k, j] = core.tile_confusion(S, G, sp['w'], sp['tau_c'], bg, nc)
            pw = (S * sp['w']).argmax(1)
            cw = S[np.arange(len(pw)), pw]
            for r, d in (('B', core.decide(p1, c1, sp['eB'], bg)), ('C', core.decide(pw, cw, sp['eC'], bg))):
                q = sp['rec'][r]
                da, dx = (dA == bg) & isreal, (d == bg) & isreal
                q['real'] += int(isreal.sum())
                q['disc_A'] += int(da.sum())
                q['disc'] += int(dx.sum())
                rec = da & ~dx
                q['recovered'] += int(rec.sum())
                q['recovered_correct'] += int((rec & (d == g0)).sum())
                q['newly'] += int((dx & ~da).sum())
        if (i + 1) % 250 == 0 or i + 1 == len(ev_union):
            log(f'  pass 2: {i + 1}/{len(ev_union)}')

    # ---- statistics: one method's score with tiles and with scenes as the unit (rung A, all tiles)
    scenes = [scene_key(n, scene_re, scene_block) for n in ev_names]
    su = {s: i for i, s in enumerate(sorted(set(scenes)))}
    sid = np.array([su[s] for s in scenes])
    land = stats.land_of(bg)
    est, se_t, _ = stats.jackknife(CA, np.arange(n_ev), land)
    _, se_s, Gs = stats.jackknife(CA, sid, land)
    grouped = bool(scene_re or scene_block)
    st = dict(A_land_all=est, se_tile=se_t, se_scene=se_s, n_scenes=Gs,
              deff=(se_s / se_t) ** 2 if se_t > 0 else None, grouped=grouped,
              ci_scene=list(stats.interval(est, se_s, Gs)) if Gs > 1 else None)

    out_seeds = []
    for k, sp in enumerate(splits):
        Hev = PT[[idx[n] for n in sp['ev']]].sum(0)
        IA = core.per_class_iou(core.confusion_at(Hev, tA, bg))
        IB = core.per_class_iou(core.confusion_at(Hev, sp['tau_b'], bg))
        IC = core.per_class_iou(CC[k, inev[k]].sum(0))
        for r, q in sp['rec'].items():
            if q['disc_A'] - q['recovered'] + q['newly'] != q['disc']:
                raise SystemExit(f'recovery identity broken for rung {r}, draw {sp["seed"]}; fatal')
        row = dict(seed=sp['seed'], how=sp['how'], n_cal=len(sp['cal']), n_ev=len(sp['ev']),
                   cal_digest=digest(sp['cal']), ev_digest=digest(sp['ev']),
                   gt_digest=digest([gt_hash[n] for n in sorted(set(sp['cal']) | set(sp['ev']))]),
                   A=IA.tolist(), B=IB.tolist(), C=IC.tolist(),
                   tau_b=np.asarray(sp['tau_b']).tolist(), tau_c=np.asarray(sp['tau_c']).tolist(),
                   w=np.asarray(sp['w']).tolist(), w_edge=sp['edge'], recovery=sp['rec'])
        for r, I in (('A', IA), ('B', IB), ('C', IC)):
            row[f'{r}_full'] = float(np.nanmean(I))
            row[f'{r}_land'] = float(np.nanmean(I[real]))
        out_seeds.append(row)
        log(f'  draw {sp["seed"]}: land cover A {row["A_land"]:.2f} | B {row["B_land"]:.2f} | '
            f'C {row["C_land"]:.2f}  (full {row["A_full"]:.2f} / {row["B_full"]:.2f} / {row["C_full"]:.2f})')

    gt_tot = CA.sum((0, 2))
    res = dict(tool='eqcal', name=ev_set.method, dataset=ev_set.dataset, tau=tau, classes=ev_set.classes,
               bg=bg, sink=bg == nc, real=real, calib=calib, objective=kind, w_range=[w_min, w_max, w_steps],
               split=dict(scene_re=scene_re, scene_block=scene_block, stratify_re=stratify_re,
                          separate_cal=not same),
               tiles=ev_set.names, n_ev_tiles=n_ev, grid_stride=grid_stride,
               full_A_all_tiles=float(np.nanmean(A_all)), land_A_all_tiles=float(np.nanmean(A_all[real])),
               A_all=A_all.tolist(),
               gt_share=(gt_tot / max(gt_tot.sum(), 1)).tolist(),
               stats=st, seeds=out_seeds)
    arrays = dict(CA=CA, CB=CB, CC=CC, inev=inev, sid=sid, tiles=np.array(ev_names))
    return res, arrays
