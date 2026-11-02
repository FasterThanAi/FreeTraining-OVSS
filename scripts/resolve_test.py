"""
Benchmark resolvability -- how many independent observations does a remote-sensing segmentation
benchmark hold, and which published method-to-method steps does it resolve?

prereg/predict_resolvability.md fixes every definition and bar; this file only implements it.

THE QUESTION. A reported mIoU is a ratio of pixel counts summed over tiles, and the tiles come in
scenes (14 Potsdam images, 17 Vaihingen areas, 7 UAVid val flights). Nobody reports an
uncertainty, and when anyone does, the unit is the tile or the pixel. If the population a reader
cares about is NEW SCENES, the unit is the scene, and the uncertainty is larger by the design
effect. This script measures that, per method, and for every pair of methods on IDENTICAL pixels.

WHAT IT COMPUTES, per dataset, on each method's PUBLISHED decision rule (rung A):
  * mIoU (land cover primary, full secondary), re-derived from the cache on the fair-eval grid,
    gated against the all-tile figure fair_eval.py recorded (same code path, so within 0.05);
  * delete-one-group jackknife SE at two units, TILE and SCENE, with a t_(G-1) interval;
    design effect DEFF = (SE_scene / SE_tile)^2;
  * the same for every PAIRED difference between two methods (same tiles, same draws), and the
    minimum detectable effect at 80% power, MDE = (t_.975 + t_.80) * SE_scene(diff);
  * a scene bootstrap (2000 draws) for ranking stability: how often each adjacent pair in the
    full-data ranking keeps its order.

⛔ IDENTICAL PIXELS OR NOTHING. Every method is read on the grid fair_eval.py scored it on, and
the ground truth of every tile is hashed: one differing tile between two methods is fatal.

    python scripts/resolve_test.py --dataset potsdam --fair-json 'results/fair/potsdam_*.json' \\
        --scene-re '^(\\d+_\\d+)_' --expect-scenes 14 --json results/resolve/potsdam.json \\
        --md results/resolve/potsdam.md
"""
import argparse
import glob
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NBINS = 200
# Published method-to-method STEPS, (older, newer), Δ = newer − older. Fixed in the
# pre-registration. Where a faithful '-pub' variant exists (residual kept, reproduces
# SegEarth-OV's Table 1) it is used; otherwise the default variant (DLRSD has no '-pub').
STEPS = [('MaskCLIP', 'SCLIP'), ('SCLIP', 'GEM'), ('GEM', 'ClearCLIP'), ('ClearCLIP', 'NACLIP'),
         ('NACLIP', 'SegEarth-OV'), ('SegEarth-OV', 'ConInfer'), ('SegEarth-OV3', 'ProC-SAM3')]
CROSS = [('SegEarth-OV', 'SegEarth-OV3'), ('ConInfer', 'SegEarth-OV3')]   # backbone-generation gaps


# ----------------------------------------------------------------------------- t distribution
def _betacf(a, b, x, iters=300, eps=1e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    p = 0.5 * betai(df / 2.0, 0.5, x)
    return 1 - p if t > 0 else p


def t_ppf(q, df):
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------- metric
def iou_batch(C, real):
    """C: (..., nc, ncol) confusion(s). Returns land-cover and full mIoU, each (...)."""
    nc = C.shape[-2]
    d = np.arange(nc)
    tp = C[..., d, d].astype(float)
    row = C.sum(-1).astype(float)
    col = C[..., :, :nc].sum(-2).astype(float)
    den = row + col - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(den > 0, 100.0 * tp / den, np.nan)
    land = np.nanmean(iou[..., real], -1)
    full = np.nanmean(iou, -1)
    return land, full


def jackknife(Cg, real):
    """Cg: (M, G, nc, ncol) per-group confusions. Returns leave-one-group-out metrics
    (M, G) for land and full, plus the full-data values (M,)."""
    tot = Cg.sum(1)                                          # (M, nc, ncol)
    loo = tot[:, None] - Cg                                  # (M, G, nc, ncol)
    l_loo, f_loo = iou_batch(loo, real)
    l_all, f_all = iou_batch(tot, real)
    return l_loo, f_loo, l_all, f_all


def jk_se(theta_loo):
    """Delete-one jackknife SE along the last axis."""
    G = theta_loo.shape[-1]
    m = np.nanmean(theta_loo, -1, keepdims=True)
    return np.sqrt((G - 1) / G * np.nansum((theta_loo - m) ** 2, -1))


def group_sums(C, gid, G):
    out = np.zeros((C.shape[0], G) + C.shape[2:], C.dtype)
    for g in range(G):
        out[:, g] = C[:, gid == g].sum(1)
    return out


# ----------------------------------------------------------------------------- analysis
def analyse(C, sid, names, real, boot=2000, seed=0):
    """C: (M, n_tiles, nc, ncol) per-tile confusions on identical tiles; sid: scene id per tile."""
    M, n = C.shape[:2]
    S = int(sid.max()) + 1
    tid = np.arange(n)
    res = dict(methods=names, tiles=n, scenes=S)
    unit = {}
    for lev, gid, G in (('tile', tid, n), ('scene', sid, S)):
        Cg = C if lev == 'tile' else group_sums(C, gid, G)
        l_loo, f_loo, l_all, f_all = jackknife(Cg, real)
        unit[lev] = dict(G=G, l_loo=l_loo, f_loo=f_loo)
        res['land'], res['full'] = l_all.tolist(), f_all.tolist()
    per = {}
    for i, m in enumerate(names):
        r = {}
        for key in ('l', 'f'):
            se_t = float(jk_se(unit['tile'][key + '_loo'][i]))
            se_s = float(jk_se(unit['scene'][key + '_loo'][i]))
            r[key] = dict(se_tile=se_t, se_scene=se_s,
                          deff=(se_s / se_t) ** 2 if se_t > 0 else float('nan'))
        per[m] = r
    res['per_method'] = per
    tq_t = t_ppf(0.975, max(n - 1, 1))
    tq_s, tq_p = t_ppf(0.975, max(S - 1, 1)), t_ppf(0.80, max(S - 1, 1))
    pairs = {}
    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            row = {}
            for key, base in (('l', res['land']), ('f', res['full'])):
                d = base[j] - base[i]                          # names[j] - names[i]
                se_t = float(jk_se(unit['tile'][key + '_loo'][j] - unit['tile'][key + '_loo'][i]))
                se_s = float(jk_se(unit['scene'][key + '_loo'][j] - unit['scene'][key + '_loo'][i]))
                row[key] = dict(delta=d, se_tile=se_t, se_scene=se_s,
                                ci_tile=[d - tq_t * se_t, d + tq_t * se_t],
                                ci_scene=[d - tq_s * se_s, d + tq_s * se_s],
                                resolved_tile=bool(abs(d) > tq_t * se_t),
                                resolved_scene=bool(abs(d) > tq_s * se_s),
                                mde_scene=(tq_s + tq_p) * se_s,
                                scenes_for_1pt=S * ((tq_s + tq_p) * se_s / 1.0) ** 2)
            pairs[f'{names[i]}->{names[j]}'] = row
    res['pairs'] = pairs
    # ---- scene bootstrap: ranking stability (land cover)
    rng = np.random.default_rng(seed)
    Cs = group_sums(C, sid, S)                                 # (M, S, nc, ncol)
    W = rng.multinomial(S, np.full(S, 1.0 / S), size=boot).astype(np.float64)   # (B, S)
    Cb = np.einsum('bs,msij->mbij', W, Cs.astype(np.float64))
    lb, _ = iou_batch(Cb, real)                                # (M, B)
    order = np.argsort(-np.asarray(res['land']))
    adj = []
    for a, b in zip(order[:-1], order[1:]):
        adj.append(dict(higher=names[a], lower=names[b], gap=res['land'][a] - res['land'][b],
                        p_keep=float(np.mean(lb[a] > lb[b]))))
    res['ranking'] = dict(order=[names[k] for k in order], adjacent=adj)
    res['t'] = dict(tile_975=tq_t, scene_975=tq_s, scene_80=tq_p)
    return res


def step_cells(res):
    """The pre-registered STEPS and CROSS pairs present in this dataset (with '-pub' preference)."""
    have = set(res['methods'])

    def pick(m):
        return m + '-pub' if m + '-pub' in have else (m if m in have else None)
    cells = []
    for kind, lst in (('step', STEPS), ('cross', CROSS)):
        for old, new in lst:
            a, b = pick(old), pick(new)
            if a and b and f'{a}->{b}' in res['pairs']:
                cells.append(dict(kind=kind, older=a, newer=b, **{k: v for k, v in
                                                                  res['pairs'][f'{a}->{b}']['l'].items()}))
    return cells


# ----------------------------------------------------------------------------- cache I/O
def scene_ids(stems, scene_re, scene_block, per_tile, scene_map=None):
    if scene_map:       # prereg/predict_calibration_draws.md arm R: JSON {"map": {stem: scene}}
        M = json.loads(Path(scene_map).expanduser().read_text())['map']
        miss = [s for s in stems if s not in M]
        if miss:
            raise SystemExit(f'⛔ G0: scene map has no scene for {len(miss)} tiles, e.g. {miss[0]!r}')
        keys = [M[s] for s in stems]
    elif per_tile:
        keys = stems
    elif scene_block:
        keys = [str(int(re.sub(r'\D', '', s)) // scene_block) for s in stems]
    else:
        rx = re.compile(scene_re)
        keys = []
        for s in stems:
            m = rx.search(s)
            if m is None:
                raise SystemExit(f'⛔ G0: scene rule {scene_re!r} matched nothing on {s!r}')
            keys.append(m.group(1) if m.groups() else m.group(0))
    uniq = sorted(set(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    return np.array([pos[k] for k in keys]), uniq


def load_method(rec, nc_expect=None):
    """Per-tile rung-A confusions for one fair_eval record, on its recorded grid."""
    import labels
    from fair_eval import cache_stride, load_tile, stems_of
    from argmax_reorder import hist_at
    from tau_oracle import confusion_at
    cache = rec['cache']
    meta_p = Path(cache).expanduser() / '_meta.json'
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    if meta.get('hist_only'):
        return load_hist(rec, meta)
    LB = labels.from_cache(cache)
    nc, bg = LB.n, LB.bg - 1
    ncol = max(nc, bg + 1)
    files = stems_of(cache, rec['split'].get('exclude_re'))
    cs = cache_stride(cache)
    k = rec['grid_stride'] // cs
    if rec['grid_stride'] % cs:
        raise SystemExit(f'⛔ {rec["name"]}: grid {rec["grid_stride"]} not a multiple of stride {cs}')
    stems = sorted(files)
    C = np.zeros((len(stems), nc, ncol), np.int64)
    gh = []
    taus = np.full(nc, rec['tau'])
    for i, s in enumerate(stems):
        L, gt = load_tile(files[s], k)
        gh.append(hashlib.sha1(gt.tobytes()).hexdigest()[:12])
        m = gt > 0
        if m.any():
            H = hist_at(L[:, m].T, gt[m], np.ones(nc), nc, NBINS)
            C[i] = confusion_at(H, taus, bg, NBINS)
        if (i + 1) % 500 == 0 or i + 1 == len(stems):
            print(f'    {rec["name"]}: {i + 1}/{len(stems)}', flush=True)
    return dict(stems=stems, C=C, gt=gh, nc=nc, bg=bg, real=[c for c in range(nc) if c != bg])


def tile_hist(L, gt):
    """(gt, pred, bin) histogram and gt digest for one tile, from scores L (C, H, W) and labels gt
    (H, W; 0 = ignore, i+1 = class i), already on the evaluation grid. Scores are rounded to float16
    first, as a --cache-full cache stores them, so a hist-only cache equals what load_method derives
    from a full one. Shared by coninfer_cache.py --hist-only; asserted equal in test_resolve.py."""
    from argmax_reorder import hist_at
    L16 = np.asarray(L).astype(np.float16).astype(np.float32)
    g = np.asarray(gt).astype(np.int32)
    nc = L16.shape[0]
    m = g > 0
    H = hist_at(L16[:, m].T, g[m], np.ones(nc), nc, NBINS) if m.any() else np.zeros((nc, nc, NBINS), np.int64)
    return H, hashlib.sha1(g.tobytes()).hexdigest()[:12]


def load_hist(rec, meta):
    """A --hist-only cache (phase 2): per-tile histograms already on the fair-eval grid."""
    import labels
    from fair_eval import stems_of
    from tau_oracle import confusion_at
    cache = rec['cache']
    if int(meta.get('stride', 1)) != int(rec['grid_stride']):
        raise SystemExit(f'⛔ {rec["name"]}: hist cache stride {meta.get("stride")} != fair-eval grid '
                         f'{rec["grid_stride"]}; the pixels would differ')
    LB = labels.from_cache(cache)
    nc, bg = LB.n, LB.bg - 1
    files = stems_of(cache, rec['split'].get('exclude_re'))
    stems = sorted(files)
    C = np.zeros((len(stems), nc, max(nc, bg + 1)), np.int64)
    gh, taus = [], np.full(nc, rec['tau'])
    for i, s in enumerate(stems):
        z = np.load(files[s])
        C[i] = confusion_at(z['hist'].astype(np.int64), taus, bg, NBINS)
        gh.append(str(z['gt_digest']))
    print(f'    {rec["name"]}: {len(stems)} tiles from a hist-only cache')
    return dict(stems=stems, C=C, gt=gh, nc=nc, bg=bg, real=[c for c in range(nc) if c != bg])


def fmt(x, p=2):
    return '—' if x is None or not np.isfinite(x) else f'{x:.{p}f}'


def write_md(path, out):
    r = out['result']
    L = [f'# Resolvability — {out["dataset"]}', '',
         f'{r["tiles"]} tiles · {r["scenes"]} scenes ({out["scene_rule"]}) · methods: '
         f'{", ".join(r["methods"])}' + (f' · ⚠️ absent: {", ".join(out["absent"])}' if out['absent'] else ''),
         '', '## Per method (land cover, rung A)', '',
         '| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |', '|---|---|---|---|---|---|']
    for i, m in enumerate(r['methods']):
        pm = r['per_method'][m]['l']
        L.append(f'| {m} | {fmt(r["land"][i])} | {out["gates"][m]} | {fmt(pm["se_tile"], 3)} | '
                 f'{fmt(pm["se_scene"], 3)} | {fmt(pm["deff"])} |')
    L += ['', '## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)', '',
          '| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | '
          'MDE (scene) | scenes to resolve 1 pt |', '|---|---|---|---|---|---|---|---|']
    for c in out['cells']:
        L.append(f'| {c["kind"]} | {c["older"]} → {c["newer"]} | {fmt(c["delta"])} | '
                 f'[{fmt(c["ci_tile"][0])}, {fmt(c["ci_tile"][1])}] | [{fmt(c["ci_scene"][0])}, '
                 f'{fmt(c["ci_scene"][1])}] | {"✅" if c["resolved_tile"] else "⛔"} / '
                 f'{"✅" if c["resolved_scene"] else "⛔"} | {fmt(c["mde_scene"])} | '
                 f'{fmt(c["scenes_for_1pt"], 0)} |')
    L += ['', f'## Ranking stability (scene bootstrap, {out["boot"]} draws)', '',
          '| higher | lower | gap | P(order kept) |', '|---|---|---|---|']
    for a in r['ranking']['adjacent']:
        L.append(f'| {a["higher"]} | {a["lower"]} | {fmt(a["gap"])} | {fmt(a["p_keep"], 3)} |')
    Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(path).expanduser().write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--fair-json', required=True, help='glob of results/fair/<dataset>_*.json')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--scene-re')
    g.add_argument('--scene-block', type=int, default=0)
    g.add_argument('--scene-per-tile', action='store_true')
    g.add_argument('--scene-map', default=None, help='JSON {"map": {stem: scene}}')
    ap.add_argument('--expect-scenes', type=int, default=None)
    ap.add_argument('--alt-root', default=None,
                    help='phase 2: where a method\'s recorded cache is gone, use <alt-root>/<dataset>_<method>/cache '
                         '(a --hist-only re-cache). Gated against the same recorded all-tile mIoU.')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', required=True)
    ap.add_argument('--md', required=True)
    a = ap.parse_args()
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(a.fair_json))]
    recs = [r for r in recs if r.get('dataset') == a.dataset]
    if not recs:
        raise SystemExit(f'no fair_eval records for {a.dataset}')
    absent, got = [], []
    for r in recs:
        if not Path(r['cache']).expanduser().is_dir() and a.alt_root:
            alt = Path(a.alt_root).expanduser() / f'{a.dataset}_{r["name"]}' / 'cache'
            if alt.is_dir():
                print(f'  {r["name"]}: recorded cache gone, using the re-cache {alt}')
                r = dict(r, cache=str(alt), recached=True)
        if not Path(r['cache']).expanduser().is_dir():
            absent.append(r['name'])
            print(f'  absent (cache deleted?): {r["name"]} {r["cache"]}')
        else:
            got.append(r)
    if not got:
        raise SystemExit('⛔ no cache of any method is on disk')
    t0 = time.time()
    loaded, gates = [], {}
    for r in got:
        d = load_method(r)
        from tau_oracle import per_class_iou
        Ctot = d['C'].sum(0)
        full = float(np.nanmean(per_class_iou(Ctot)))
        ok = abs(full - r['full_A_all_tiles']) <= 0.05
        gates[r['name']] = f'{full:.2f} vs {r["full_A_all_tiles"]:.2f} {"✅" if ok else "⛔"}'
        print(f'  G2 {r["name"]}: full mIoU {full:.2f} vs fair_eval {r["full_A_all_tiles"]:.2f} '
              f'-> {"ok" if ok else "FAIL"}  ({time.time() - t0:.0f}s)')
        if not ok and r.get('recached'):
            # phase 2, G4: a re-cache that does not reproduce its recorded number is DROPPED and
            # reported; it cannot void the methods whose recorded caches survived
            print(f'  ⛔ G4: re-cached {r["name"]} does not reproduce its record; dropped')
            absent.append(r['name'] + ' (G4 failed)')
            continue
        if not ok:
            raise SystemExit(f'⛔ G2 failed for {r["name"]}: the per-tile path does not reproduce fair_eval')
        gates[r['name']] += ' (re-cached)' if r.get('recached') else ''
        loaded.append((r['name'], d))
    # ---- G3: identical tiles, identical ground truth, identical class space
    ref = loaded[0][1]
    for nm, d in loaded[1:]:
        if d['stems'] != ref['stems']:
            raise SystemExit(f'⛔ G3: {nm} has a different tile list from {loaded[0][0]}')
        if d['gt'] != ref['gt']:
            bad = sum(x != y for x, y in zip(d['gt'], ref['gt']))
            raise SystemExit(f'⛔ G3: {nm} ground truth differs on {bad} tiles from {loaded[0][0]}')
        if d['nc'] != ref['nc'] or d['bg'] != ref['bg']:
            raise SystemExit(f'⛔ G3: {nm} class space differs')
    sid, uniq = scene_ids(ref['stems'], a.scene_re, a.scene_block, a.scene_per_tile, a.scene_map)
    if a.expect_scenes is not None and len(uniq) != a.expect_scenes:
        raise SystemExit(f'⛔ G0: {len(uniq)} scenes, expected {a.expect_scenes}')
    print(f'  {len(ref["stems"])} tiles, {len(uniq)} scenes, {len(loaded)} methods; G3 identical ground truth ✅')
    names = [nm for nm, _ in loaded]
    C = np.stack([d['C'] for _, d in loaded])
    res = analyse(C, sid, names, ref['real'], a.boot, a.seed)
    out = dict(dataset=a.dataset, boot=a.boot, result=res, cells=step_cells(res), absent=absent, gates=gates,
               scene_rule=(a.scene_re or (f'map {a.scene_map}' if a.scene_map else
                                       (f'id // {a.scene_block}' if a.scene_block else 'per tile'))))
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(out, indent=1))
    write_md(a.md, out)
    print(f'RESOLVE {a.dataset}: {len(names)} methods, {len(out["cells"])} step/cross cells, '
          f'{len(absent)} absent | wrote {a.json}')


if __name__ == '__main__':
    main()
