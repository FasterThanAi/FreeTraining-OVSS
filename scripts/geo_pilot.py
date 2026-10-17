"""Direction G pilot (prereg/predict_geo_disparity.md): does a training-free open-vocabulary
pipeline perform systematically worse in some REGIONS of the world, beyond which classes those
regions contain? CPU only, from an existing (conf, pred, gt) cache.

Per region r (the city prefix of each OpenEarthMap tile name), for every real class c with at
least --min-px ground-truth pixels in r:

    e_r = mean_c [ IoU_c(region r) - IoU_c(all tiles) ]          (class-mix-adjusted effect)

so a region is not penalised for containing hard classes, only for doing worse ON its classes
than the same classes do everywhere. The test statistic is the spread S = sd_r(e_r); the null
re-deals tiles to regions at random with region sizes kept (--draws permutations). A region effect
exists iff S is above the null's 95th percentile.

    python scripts/geo_pilot.py --cache ~/outputs/oem_tau0.1/cache --tau 0.1 \
        --expect-regions 73 --expect-miou 44.16 --md results/geo/pilot_oem.md --json results/geo/pilot_oem.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                              # noqa: E402
from tau_cv import per_tile_hists                          # noqa: E402
from tau_oracle import NBINS, confusion_at, per_class_iou  # noqa: E402


def region_ids(stems, rx):
    keys = []
    for s in stems:
        m = re.search(rx, s)
        if m is None:
            raise SystemExit(f'⛔ G1: region rule {rx!r} matched nothing on {s!r}')
        keys.append(m.group(1))
    uniq = sorted(set(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    return np.array([pos[k] for k in keys]), uniq


def iou_rows(C):
    """IoU per class for a stack of confusions (..., nc, ncol); nan where the union is empty."""
    nc = C.shape[-2]
    d = np.arange(nc)
    tp = C[..., d, d].astype(float)
    gt = C.sum(-1)[..., :nc].astype(float)
    pr = C.sum(-2)[..., :nc].astype(float)
    den = gt + pr - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def effects(Ct, rid, G, real, min_px):
    """Class-mix-adjusted effect per region, by DIRECT STANDARDISATION.

    ⛔ A raw per-region IoU is confounded by the region's class mix: false positives arriving from
    abundant classes depress a rare class's IoU even when the model behaves identically everywhere
    (test_geo_pilot.py's 'class mix only' case fails without this). So each region's behaviour is
    taken as its row-conditional P(pred | gt = c, region), applied to the GLOBAL class counts, and
    the region's mIoU is read off that standardised confusion. A class the region holds fewer than
    min_px of keeps the global row, so it contributes no effect either way."""
    R = np.zeros((G,) + Ct.shape[1:], np.int64)
    np.add.at(R, rid, Ct)
    Cg = Ct.sum(0).astype(float)
    Ng = Cg.sum(1, keepdims=True)
    Pg = Cg / np.maximum(Ng, 1)
    rows = R.sum(-1).astype(float)                              # (G, nc) gt pixels per class
    own = np.zeros(rows.shape, bool)
    own[:, real] = rows[:, real] >= min_px
    P = np.where(own[..., None], R / np.maximum(rows, 1)[..., None], Pg[None])
    Cstd = P * Ng[None]
    glob = iou_rows(Cg)
    reg = iou_rows(Cstd)
    e = np.nanmean(reg[:, real], 1) - np.nanmean(glob[real])
    n = own.sum(1)
    return e, n, reg, glob, R


def spread(e, n, min_cls):
    v = e[(n >= min_cls) & np.isfinite(e)]
    return float(np.std(v, ddof=1)) if len(v) >= 3 else float('nan')


def analyse(Ct, rid, real, min_px=5000, min_cls=2, draws=2000, seed=0):
    G = int(rid.max()) + 1
    e, n, reg, glob, R = effects(Ct, rid, G, real, min_px)
    S = spread(e, n, min_cls)
    rng = np.random.default_rng(seed)
    null = np.empty(draws)
    for k in range(draws):
        pe, pn, *_ = effects(Ct, rng.permutation(rid), G, real, min_px)
        null[k] = spread(pe, pn, min_cls)
    null = null[np.isfinite(null)]
    p = float((1 + np.sum(null >= S)) / (1 + len(null)))
    ok = (n >= min_cls) & np.isfinite(e)
    q = np.sort(e[ok])
    worst = float(np.mean(q[:max(1, len(q) // 4)])) if len(q) else float('nan')
    return dict(S=S, p=p, null_p50=float(np.median(null)), null_p95=float(np.quantile(null, 0.95)),
                e=e, n=n, scored=int(ok.sum()), worst_quartile=worst, glob=glob, reg=reg, R=R)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tau', type=float, required=True, help='the published threshold (OEM 0.1)')
    ap.add_argument('--region-re', default=r'^(.*)_\d+$', help='group 1 = region (OEM: city prefix)')
    ap.add_argument('--expect-regions', type=int, default=None)
    ap.add_argument('--expect-miou', type=float, default=None, help='G0: recorded all-tile mIoU (±0.05)')
    ap.add_argument('--min-px', type=int, default=5000)
    ap.add_argument('--min-cls', type=int, default=2)
    ap.add_argument('--draws', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--md', required=True)
    ap.add_argument('--json', default=None)
    ap.add_argument('--list-regions', action='store_true',
                    help='print each region and its tile count under the region rule (and, for comparison, '
                         'a first-word rule), then stop. Reads FILE NAMES ONLY: no outcome is computed.')
    a = ap.parse_args()

    files = sorted(Path(a.cache).expanduser().glob('*.npz'))
    stems = [f.stem for f in files]
    if a.list_regions:
        rid, uniq = region_ids(stems, a.region_re)
        first = sorted({s.split('_')[0] for s in stems})
        print(f'{len(stems)} tiles | rule {a.region_re!r}: {len(uniq)} regions | first-word rule: {len(first)}')
        for i, u in enumerate(uniq):
            print(f'  {u:<28} {int((rid == i).sum())}')
        merged = {}
        for u in uniq:
            merged.setdefault(u.split('_')[0], []).append(u)
        print('  regions a first-word rule would merge:', {k: v for k, v in merged.items() if len(v) > 1} or 'none')
        return
    if not a.json:
        raise SystemExit('--json is required unless --list-regions')

    LB = labels.from_cache(a.cache)
    nc, bg = LB.n, LB.bg - 1
    H = per_tile_hists(files, nc, NBINS)
    taus = np.full(nc, a.tau)
    Ct = np.stack([confusion_at(h.astype(np.int64), taus, bg, NBINS) for h in H])
    full = float(np.nanmean(per_class_iou(Ct.sum(0))))
    print(f'  G0: all-tile mIoU {full:.2f}' + (f' vs recorded {a.expect_miou:.2f}' if a.expect_miou else ''))
    if a.expect_miou is not None and abs(full - a.expect_miou) > 0.05:
        raise SystemExit('⛔ G0 failed: the per-tile path does not reproduce the recorded baseline')
    rid, uniq = region_ids(stems, a.region_re)
    print(f'  G1: {len(stems)} tiles, {len(uniq)} regions')
    if a.expect_regions is not None and len(uniq) != a.expect_regions:
        raise SystemExit(f'⛔ G1 failed: {len(uniq)} regions, expected {a.expect_regions}')
    real = [c for c in range(nc) if c != bg]
    r = analyse(Ct, rid, real, a.min_px, a.min_cls, a.draws, a.seed)

    # descriptive correlates, label-derived and label-free (not scored)
    R = r['R']
    tot = R.sum((1, 2)).astype(float)
    bgshare = R[:, bg, :].sum(1) / np.maximum(tot, 1) if bg < nc else np.zeros(len(uniq))
    realgt = R[:, real, :].sum((1, 2)).astype(float)
    disc = R[:, real, bg].sum(1) / np.maximum(realgt, 1)
    ok = (r['n'] >= a.min_cls) & np.isfinite(r['e'])

    def rho(x, y):
        x, y = np.asarray(x)[ok], np.asarray(y)[ok]
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])

    verdict = ('⭐ region effect beyond class mix and tile noise (p < 0.05) -> phase 1 is pre-registered next'
               if r['p'] < 0.05 else
               '⛔ no region effect detectable at pilot scale (p >= 0.05) -> direction G closes per the prereg')
    out = dict(cache=a.cache, tau=a.tau, tiles=len(stems), regions=uniq, all_tile_miou=full,
               S=r['S'], p=r['p'], null_p50=r['null_p50'], null_p95=r['null_p95'], scored=r['scored'],
               worst_quartile_effect=r['worst_quartile'], rho_effect_bgshare=rho(r['e'], bgshare),
               rho_effect_discard=rho(r['e'], disc), verdict=verdict,
               per_region=[dict(region=u, tiles=int((rid == i).sum()), effect=None if not np.isfinite(r['e'][i]) else float(r['e'][i]),
                                classes=int(r['n'][i]), bg_share=float(bgshare[i]), discard=float(disc[i]))
                           for i, u in enumerate(uniq)])
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))
    L = ['# Direction G pilot — region effect, class-mix adjusted', '',
         f'`{a.cache}` · τ {a.tau} · {len(stems)} tiles · {len(uniq)} regions ({r["scored"]} scored, '
         f'≥ {a.min_cls} classes with ≥ {a.min_px} px) · all-tile mIoU {full:.2f}', '',
         '| | value |', '|---|---|',
         f'| spread of region effects S (IoU points) | **{r["S"]:.2f}** |',
         f'| permutation null median / p95 ({a.draws} draws) | {r["null_p50"]:.2f} / {r["null_p95"]:.2f} |',
         f'| p | **{r["p"]:.4f}** |',
         f'| mean effect of the worst quarter of regions | {r["worst_quartile"]:+.2f} |',
         f'| ρ(effect, catch-all share) *(descriptive)* | {out["rho_effect_bgshare"]:+.3f} |',
         f'| ρ(effect, discard rate) *(descriptive)* | {out["rho_effect_discard"]:+.3f} |',
         '', f'**Verdict (fixed in advance):** {verdict}', '',
         '| region | tiles | classes | effect | catch-all share | discard |', '|---|---|---|---|---|---|']
    order = np.argsort(np.where(np.isfinite(r['e']), r['e'], np.inf))
    for i in order:
        ef = r['e'][i]
        L.append(f'| {uniq[i]} | {int((rid == i).sum())} | {int(r["n"][i])} | '
                 f'{"—" if not np.isfinite(ef) else f"{ef:+.2f}"} | {bgshare[i]:.3f} | {disc[i]:.3f} |')
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    print(f'GEO S {r["S"]:.2f} null p95 {r["null_p95"]:.2f} p {r["p"]:.4f} | {verdict}')


if __name__ == '__main__':
    main()
