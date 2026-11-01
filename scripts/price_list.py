"""
The price list (prereg/predict_price_list.md): a label-free choice priced in labelled calibration tiles.

PRICE = the smallest n such that SegEarth-OV3 at the base setting, with its per-class threshold fitted on n tiles
(lever 1), reaches the free choice's land-cover mIoU at the published threshold on the same evaluation tiles.

    python scripts/price_list.py run --item P-ctx --base-json results/fair/potsdam_SegEarth-OV3.json \\
        --target ~/outputs/potsdam_ctx_full/cache --expect-full 62.07 --json results/price_list/P-ctx.json
    python scripts/price_list.py score --dir results/price_list --md results/price_list/SCORECARD.md

Reuses label_value.py's fit, curve and LEV reading, and fair_eval.py's draws (digests checked).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_value import (NS, REPS, BUDGET, boot_S, bracket, curve_of, fmt_lev, land, land_batch, lev, num,  # noqa: E402
                         pct, scene_weights)

ITEMS = ('P-ctx', 'V-ctx', 'U-word')
MAX_STEP_LEV = 116          # most expensive positive published step <= 200 (LABEL_VALUE_RESULTS.md, Potsdam GEM -> ClearCLIP)


def load_full(cache, stems, grid):
    """Per-tile w=1 histograms on the evaluation grid from a --cache-full cache."""
    from fair_eval import cache_stride, load_tile, stems_of
    from resolve_test import tile_hist
    cs = cache_stride(str(cache))
    if grid % cs:
        raise SystemExit(f'⛔ grid {grid} is not a multiple of the stride {cs} of {cache}')
    files = stems_of(str(cache), None)
    miss = [s for s in stems if s not in files]
    if miss:
        raise SystemExit(f'⛔ {len(miss)} tiles missing from {cache}, e.g. {miss[:3]}')
    out = {}
    for i, s in enumerate(stems):
        L, gt = load_tile(files[s], grid // cs)
        out[s] = tile_hist(L, gt)[0].astype(np.int32)
        if (i + 1) % 500 == 0:
            print(f'    {Path(cache).parent.name}: {i + 1}/{len(stems)}', flush=True)
    return out


def rephase(base_dir, target_dir, stems, grid):
    """A1: for tiles whose context window put them at an odd offset, re-read the stride-1 base at the pixel phase
    (row, col in {0,1}) whose labels equal the target's labelled block exactly. Exactly one phase must match.
    Returns {stem: (hist, (py, px))}."""
    from fair_eval import cache_stride, stems_of
    from resolve_test import tile_hist
    if cache_stride(str(base_dir)) != 1 or grid != 2 or cache_stride(str(target_dir)) != 2:
        raise SystemExit('⛔ A1 re-phasing needs a stride-1 base, a stride-2 target and grid 2')
    fb, ft = stems_of(str(base_dir), None), stems_of(str(target_dir), None)
    out = {}
    for s in stems:
        zb, T = np.load(fb[s]), np.load(ft[s])['gt'].astype(np.int32)
        G = zb['gt'].astype(np.int32)
        M = T > 0
        rows, cols = np.where(M.any(1))[0], np.where(M.any(0))[0]
        hits = set()
        for py in (0, 1):
            for px in (0, 1):
                gb = G[py::2, px::2]
                h, w = gb.shape
                if int(M.sum()) != int((gb > 0).sum()):
                    continue
                for r in range(max(0, rows[-1] - h + 1), min(rows[0], T.shape[0] - h) + 1):
                    for c in range(max(0, cols[-1] - w + 1), min(cols[0], T.shape[1] - w) + 1):
                        if np.array_equal(T[r:r + h, c:c + w], gb):
                            hits.add((py, px))
        if len(hits) != 1:
            raise SystemExit(f'⛔ A1: tile {s} matches the target at {len(hits)} pixel phases (exactly 1 required)')
        py, px = hits.pop()
        L = zb['logits'][:, py::2, px::2].astype(np.float32)
        out[s] = (tile_hist(L, G[py::2, px::2])[0].astype(np.int32), (py, px))
    return out


def run(a):
    import labels
    from fair_eval import digest, draw_split, stems_of
    from tau_oracle import confusion_at, per_class_iou
    rec = json.loads(Path(a.base_json).read_text())
    t0 = time.time()
    cache = Path(rec['cache']).expanduser()
    target = Path(a.target).expanduser()
    if not target.is_dir():
        out = dict(item=a.item, absent=str(target))
        Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).expanduser().write_text(json.dumps(out, indent=1))
        print(f'PRICE | {a.item} | target cache absent: {target}')
        return
    LB, LT = labels.from_cache(str(cache)), labels.from_cache(str(target))
    nc, bg = LB.n, LB.bg - 1
    if LT.n != nc or LT.bg - 1 != bg:
        raise SystemExit(f'⛔ target has {LT.n} classes / catch-all {LT.bg - 1}, base {nc} / {bg}')
    real = [c for c in range(nc) if c != bg]
    sep = bool(rec['split'].get('separate_cal'))
    exc = rec['split'].get('exclude_re')
    ev_files = stems_of(str(cache), exc)
    cal_dir = Path(rec['cal_cache']).expanduser() if sep else cache
    cal_files = stems_of(str(cal_dir), exc) if sep else ev_files
    sp = SimpleNamespace(calib=rec['calib'], stratify_re=rec['split'].get('stratify_re'),
                         group_re=rec['split'].get('group_re'), group_block=rec['split'].get('group_block') or 0)
    draws = []
    for srec in rec['seeds']:
        cal, ev, _ = draw_split(cal_files, ev_files, not sep, sp, srec['seed'])
        if digest(cal) != srec['cal_digest'] or digest(ev) != srec['ev_digest']:
            raise SystemExit(f'⛔ G1: seed {srec["seed"]} does not reproduce the recorded draw')
        draws.append(dict(seed=srec['seed'], cal=cal, ev=ev))
    boot = None
    if a.boot:   # prereg/predict_price_robustness.md
        boot = {dr['seed']: scene_weights(dr['ev'], dr['seed'], a.boot, a.scene_re, a.scene_block)[0] for dr in draws}
    ev_all = sorted({s for d in draws for s in d['ev']})
    cal_all = sorted({s for d in draws for s in d['cal']})
    Hb = load_full(cache, ev_all, rec['grid_stride'])
    Hb.update(load_full(cal_dir, [s for s in cal_all if s not in Hb], rec['grid_stride']))
    stems = sorted(Hb)
    d = dict(stems=stems, H=np.stack([Hb[s] for s in stems]), nc=nc, bg=bg)
    cv = curve_of(rec, d, draws, a.reps, NS, boot=boot)
    g0 = max(abs(c['vals'][0] - s['A_land']) for c, s in zip(cv, rec['seeds']))
    g2 = max(abs(c['vals'][NS.index(BUDGET)] - s['B_land']) for c, s in zip(cv, rec['seeds']))
    print(f'  G1 base: max|n=0 - A_land| {g0:.3f}, max|n=200 - B_land| {g2:.3f}  ({time.time() - t0:.0f}s)')
    if g0 > 0.05 or g2 > 0.05:
        raise SystemExit('⛔ G1 failed: the base curve does not reproduce fair_eval')
    # ---- target
    t_all = sorted(stems_of(str(target), None))
    Ht = load_full(target, t_all, rec['grid_stride'])
    bad = [s for s in ev_all if not np.array_equal(Ht[s].sum((1, 2)), Hb[s].sum((1, 2)))]
    phased = {}
    if bad and a.phase_match:
        print(f'  A1: {len(bad)} tiles off the pixel phase; re-reading the base at the matching phase')
        rp = rephase(cache, target, bad, rec['grid_stride'])
        for s, (h, ph) in rp.items():
            Hb[s] = h
            phased[s] = ph
        bad = [s for s in ev_all if not np.array_equal(Ht[s].sum((1, 2)), Hb[s].sum((1, 2)))]
        d = dict(stems=stems, H=np.stack([Hb[s] for s in stems]), nc=nc, bg=bg)
        cv = curve_of(rec, d, draws, a.reps, NS, boot=boot)
        print(f'  A1: re-phased {len(phased)} tiles (phases {sorted(set(phased.values()))}); curve re-read')
    if bad:
        raise SystemExit(f'⛔ G2: {len(bad)} evaluation tiles have different labelled pixels in the target, e.g. {bad[:3]}')
    print(f'  G2: per-class labelled pixel counts identical on all {len(ev_all)} evaluation tiles')
    tau = np.full(nc, rec['tau'])
    full_t = float(np.nanmean(per_class_iou(confusion_at(np.stack(list(Ht.values())).sum(0, dtype=np.int64),
                                                         tau, bg, 200))))
    g3 = abs(full_t - a.expect_full)
    print(f'  G3: target all-tile full mIoU {full_t:.2f} vs recorded {a.expect_full:.2f} (|Δ| {g3:.2f})')
    if g3 > 0.2:
        raise SystemExit('⛔ G3 failed: the target cache is not the recorded run')
    tgt = [land(np.stack([Ht[s] for s in dr['ev']]).sum(0, dtype=np.int64), tau, bg, real) for dr in draws]
    curve = list(np.mean([c['vals'] for c in cv], 0))
    target_mean = float(np.mean(tgt))
    price = lev(curve, target_mean)
    per = [lev(c['vals'], t) for c, t in zip(cv, tgt)]
    rob = None
    if boot is not None:
        bc = np.mean([c.pop('boot') for c in cv], 0)                                  # (B, len(NS))
        bt = np.mean([land_batch(boot_S(np.stack([Ht[s] for s in dr['ev']]), boot[dr['seed']]), tau, bg, real) for dr in draws], 0)
        pb = [lev(list(bc[b]), float(bt[b])) for b in range(bc.shape[0])]
        if not (pb[0] == price or (np.isinf(pb[0]) and np.isinf(price)) or abs(pb[0] - price) < 1e-6):
            raise SystemExit(f'⛔ R0: identity resample gives price {pb[0]} against {price}')
        rob = dict(boot=a.boot, price_ci=[pct(pb[1:], 2.5), pct(pb[1:], 97.5)],
                   price_boot=[(1e9 if np.isinf(v) else v) for v in pb],
                   gain_ci=[pct(bt[1:] - bc[1:, 0], 2.5), pct(bt[1:] - bc[1:, 0], 97.5)])
        print(f'  ROBUST: price 95% [{rob["price_ci"][0]:.1f}, {rob["price_ci"][1]:.1f}] '
              f'(1e9 = never), free-choice gain 95% [{rob["gain_ci"][0]:+.2f}, {rob["gain_ci"][1]:+.2f}]')
    sens = None
    if phased:   # A1 sensitivity: only the tiles that needed no re-phasing
        dr2 = [dict(dr, ev=[s for s in dr['ev'] if s not in phased]) for dr in draws]
        cv2 = curve_of(rec, d, dr2, a.reps, NS)
        t2 = [land(np.stack([Ht[s] for s in dr['ev']]).sum(0, dtype=np.int64), tau, bg, real) for dr in dr2]
        c2 = list(np.mean([c['vals'] for c in cv2], 0))
        sens = dict(n_tiles=len(dr2[0]['ev']), curve=c2, target=float(np.mean(t2)),
                    gain_free=float(np.mean(t2)) - c2[0], lever1_200=c2[-1] - c2[0], price=lev(c2, float(np.mean(t2))))
        print(f'  A1 sensitivity, {sens["n_tiles"]} aligned tiles only: free choice {sens["gain_free"]:+.2f}, '
              f'lever 1 @200 {sens["lever1_200"]:+.2f}, PRICE {fmt_lev(sens["price"])}')
    out = dict(item=a.item, dataset=rec['dataset'], base=str(cache), target_cache=str(target), ns=NS, reps=a.reps,
               curve=curve, per_draw=cv, target_per_draw=tgt, target=target_mean, gain_free=target_mean - curve[0],
               lever1_200=curve[-1] - curve[0], price=price, price_per_draw=per,
               rephased={s: list(v) for s, v in phased.items()}, aligned_only=sens, robust=rob,
               bracket=list(bracket(list(np.mean([c['vals'] for c in cv], 0)), target_mean)),
               gates=dict(G1=[g0, g2], G2='ok', G3=[full_t, a.expect_full]))
    p = Path(a.json).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f'PRICE | {a.item} | {rec["dataset"]} | free choice {out["gain_free"]:+.2f} land cover, no labels | '
          f'lever 1 @200 {out["lever1_200"]:+.2f} | PRICE {fmt_lev(price)} '
          f'(draws {", ".join(fmt_lev(x) for x in per)}) | curve {", ".join(f"{v:.2f}" for v in curve)}')


def score(a):
    res = {}
    for it in ITEMS:
        p = Path(a.dir) / f'{it}.json'
        if p.is_file():
            res[it] = json.loads(p.read_text())
    L = ['# The price list — scorecard (prereg/predict_price_list.md)', '',
         'PRICE = labelled calibration tiles SegEarth-OV3 needs (lever 1) to match a label-free choice on the same tiles.',
         '', '| item | dataset | gain of the free choice (land cover) | lever 1 with 200 tiles | PRICE | per draw |',
         '|---|---|---|---|---|---|']
    for it, r in res.items():
        if 'absent' in r:
            L.append(f'| {it} | — | target cache absent | | | |')
            continue
        L.append(f'| {it} | {r["dataset"]} | {r["gain_free"]:+.2f} | {r["lever1_200"]:+.2f} | **{fmt_lev(r["price"])}** | '
                 f'{", ".join(fmt_lev(x) for x in r["price_per_draw"])} |')
    ok = {it: (it in res and 'price' in res[it] and num(res[it]['price']) > BUDGET) for it in ITEMS}
    have = [it for it in ITEMS if it in res and 'price' in res[it]]
    q4 = bool(have) and all(num(res[it]['price']) > MAX_STEP_LEV for it in have)
    def m(it):
        return '⏳ not scored' if it not in have else ('✅' if ok[it] else '⛔')
    L += ['', '## Predictions', '', '| | prediction | |', '|---|---|---|',
          f'| Q1 ⭐ | PRICE(P-ctx) > 200 | {m("P-ctx")} |', f'| Q2 | PRICE(V-ctx) > 200 | {m("V-ctx")} |',
          f'| Q3 | PRICE(U-word) > 200 | {m("U-word")} |',
          f'| Q4 | every priced item > {MAX_STEP_LEV} (dearest positive published step ≤ 200) | '
          f'{"⏳ not scored" if not have else ("✅" if q4 else "⛔")} {len(have)} of 3 scored |', '']
    n_ok = sum(ok.values())
    if len(have) == 3:
        br = ('Q1–Q3 hold → headline: a published method step is worth a median of 12 labelled tiles; the free choices '
              'are each worth more than 200.' if n_ok == 3 else
              f'{n_ok} of 3 hold → reported item by item; the headline names only the items that hold.' if n_ok else
              'none holds → the free choices are worth less than the fair-eval budget; no headline.')
        L += [f'**Branch:** {br}', '']
    md = '\n'.join(L)
    Path(a.md).write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--item', required=True, choices=ITEMS + ('toy',))
    r.add_argument('--base-json', required=True)
    r.add_argument('--target', required=True)
    r.add_argument('--expect-full', type=float, required=True)
    r.add_argument('--reps', type=int, default=REPS)
    r.add_argument('--phase-match', action='store_true', help='A1: re-phase the base where the target sits at an odd offset')
    r.add_argument('--boot', type=int, default=0, help='prereg/predict_price_robustness.md: scene-bootstrap resamples')
    r.add_argument('--scene-re', default=None)
    r.add_argument('--scene-block', type=int, default=0)
    r.add_argument('--json', required=True)
    s = sub.add_parser('score')
    s.add_argument('--dir', required=True)
    s.add_argument('--md', required=True)
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else score(a)


if __name__ == '__main__':
    main()
