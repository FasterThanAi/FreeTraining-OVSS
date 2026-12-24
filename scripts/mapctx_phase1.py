"""Map-context phase 1: does SAM 3's own image feature locate the right view where scores could not?
Pre-registration: prereg/predict_mapctx_phase1.md. CPU only; needs the features cached by
scripts/mapctx_features.py and the same four score caches as phase 0 / 0b.

Same task as phase 0b (on a pixel where the tile view a and the context view c disagree, choose one),
three feature sets on identical training rows:
  S   the 18 label-free score/presence features of phase 0b                 (the control)
  I   SAM 3 `vision_features` of both views at the pixel, PCA to K each,
      plus their cosine and relative distance                               (image only)
  SI  S + I                                                                 (primary)
PCA is label-free and fitted on the dataset whose labels train the model (source only for X arms).

    python scripts/mapctx_phase1.py --selftest
    python scripts/mapctx_phase1.py \\
      --potsdam ~/outputs/potsdam_full/cache ~/outputs/potsdam_ctx_full/cache ~/outputs/mapctx_feat_potsdam \\
      --vaihingen ~/outputs/vaihingen_full/cache ~/outputs/vaihingen_ctx_full/cache ~/outputs/mapctx_feat_vaihingen \\
      --tau 0.1 --out results/mapctx/phase1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mapctx_arbiter import iter_aligned, features, Model          # noqa: E402
from mapctx_phase0 import confusion, ious, miou, oracle_pix         # noqa: E402

K = 32                  # PCA components per view (shared basis for both views)
MAX_ROWS = 600          # training rows per tile
PCA_ROWS = 100          # label-free rows per tile for the PCA basis
EPOCHS = 8
SETS = ('S', 'I', 'SI')
MODELS = (('mlp', 64), ('lr', 0))


# ------------------------------------------------------------------ feature sampling
def sample(F, y, x, H, W, nh, nw, r0=0, c0=0):
    """Bilinear sample of a (C, h, w) token map (a crop starting at token r0, c0 of an nh x nw grid that
    spans H x W pixels) at pixel centres (y + .5, x + .5). align_corners=False, border clamp. -> (n, C)"""
    C, h, w = F.shape
    u = np.clip((y + 0.5) / H * nh - 0.5 - r0, 0, h - 1)
    v = np.clip((x + 0.5) / W * nw - 0.5 - c0, 0, w - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.minimum(u0 + 1, h - 1), np.minimum(v0 + 1, w - 1)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    G = F.astype(np.float32)
    g = lambda a, b: G[:, a, b].T
    return (g(u0, v0) * (1 - du) * (1 - dv) + g(u0, v1) * (1 - du) * dv
            + g(u1, v0) * du * (1 - dv) + g(u1, v1) * du * dv)


def load_feat(fdir, stem, geom):
    """Returns sampler(i, j) -> (fa, fc) at grid cells (i, j), after checking the stored window."""
    p = fdir / 'feat' / f'{stem}.npz'
    if not p.exists():
        raise SystemExit(f'⛔ no feature file for {stem} in {fdir} (G-feat)')
    z = np.load(p)
    win, sc, th, tw = geom
    if tuple(int(v) for v in z['win']) != tuple(int(v) for v in win) or tuple(z['tile_hw']) != (th, tw):
        raise SystemExit(f'⛔ {stem}: stored window {tuple(z["win"])} differs from the context cache\'s {win} (G-feat)')
    fa, fc, cr = z['fa'], z['fc'], z['crop']
    _, _, ww, wh, ox, oy = win

    def at(i, j):
        y, x = i * sc, j * sc
        A = sample(fa, y, x, th, tw, fa.shape[1], fa.shape[2])
        B = sample(fc, oy + y, ox + x, wh, ww, int(cr[4]), int(cr[5]), int(cr[0]), int(cr[2]))
        return A, B
    return at


class PCA:
    def fit(self, Z):
        self.mu = Z.mean(0)
        _, _, Vt = np.linalg.svd(Z - self.mu, full_matrices=False)
        self.V = Vt[:K].T.astype(np.float32)
        return self

    def __call__(self, Z):
        return (Z - self.mu) @ self.V


def img_feats(A, B, pca):
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    cos = (A * B).sum(1) / (na * nb + 1e-6)
    rel = np.linalg.norm(A - B, axis=1) / (na + nb + 1e-6)
    return np.concatenate([pca(A), pca(B), cos[:, None], rel[:, None]], 1).astype(np.float32)


# ------------------------------------------------------------------ passes
def rows_of(f, gt):
    g = gt.astype(np.int64) - 1
    gd = g[f['dis']]
    ya, yc = f['pa'][f['dis']] == gd, f['pc'][f['dis']] == gd
    return ya, (ya ^ yc) & (gd >= 0)


def fit_pca(it, fdir, tau, bg, seed=0):
    rng = np.random.default_rng(seed)
    Z = []
    for s, grp, Lt, Lc, St, Sc, gt, geom in it:
        f = features(Lt, Lc, St, Sc, tau, bg)
        ii, jj = np.nonzero(f['dis'])
        if not len(ii):
            continue
        sel = rng.choice(len(ii), min(PCA_ROWS, len(ii)), replace=False)
        A, B = load_feat(fdir, s, geom)(ii[sel], jj[sel])
        Z += [A, B]
    return PCA().fit(np.concatenate(Z))


def collect(it, fdir, tau, bg, pca, seed=0):
    rng = np.random.default_rng(seed)
    Ss, Is, ys, gs = [], [], [], []
    for s, grp, Lt, Lc, St, Sc, gt, geom in it:
        f = features(Lt, Lc, St, Sc, tau, bg)
        ya, ok = rows_of(f, gt)
        idx = np.flatnonzero(ok)
        if len(idx) > MAX_ROWS:
            idx = rng.choice(idx, MAX_ROWS, replace=False)
        ii, jj = np.nonzero(f['dis'])
        A, B = load_feat(fdir, s, geom)(ii[idx], jj[idx])
        Ss.append(f['X'][idx]); Is.append(img_feats(A, B, pca)); ys.append(ya[idx]); gs += [grp] * len(idx)
    return np.concatenate(Ss), np.concatenate(Is), np.concatenate(ys), np.array(gs)


def build(S, I, which):
    return {'S': S, 'I': I, 'SI': np.concatenate([S, I], 1)}[which]


def apply(it, fdir, tau, bg, nc, arbiters, pcas, folds):
    """arbiters: name -> (set, pca key, model | dict fold->model | 'never' | 'oracle')."""
    conf = {k: np.zeros((nc, nc), np.int64) for k in ['c', 'Opix'] + list(arbiters)}
    for s, grp, Lt, Lc, St, Sc, gt, geom in it:
        f = features(Lt, Lc, St, Sc, tau, bg)
        g = gt.astype(np.int64) - 1
        conf['c'] += confusion(g, f['pc'], nc)
        conf['Opix'] += confusion(g, oracle_pix(f['pa'], f['pc'], g), nc)
        ii, jj = np.nonzero(f['dis'])
        A, B = load_feat(fdir, s, geom)(ii, jj) if len(ii) else (None, None)
        Ic = {k: (img_feats(A, B, p) if len(ii) else np.zeros((0, 2 * K + 2), np.float32)) for k, p in pcas.items()}
        for name, (which, pk, mdl) in arbiters.items():
            pred = f['pc'].copy()
            gd = g[f['dis']]
            if mdl == 'never':
                sw = np.zeros(len(ii), bool)
            elif mdl == 'oracle':
                sw = (f['pa'][f['dis']] == gd) & (f['pc'][f['dis']] != gd)
            else:
                m = mdl[folds[grp]] if isinstance(mdl, dict) else mdl
                X = build(f['X'], Ic[pk], which)
                sw = m.prob(X) > 0.5 if len(X) else np.zeros(0, bool)
            pd = pred[f['dis']]
            pd[sw] = f['pa'][f['dis']][sw]
            pred[f['dis']] = pd
            conf[name] += confusion(g, pred, nc)
    return conf


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--potsdam', nargs=3)
    ap.add_argument('--vaihingen', nargs=3)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--out', default='results/mapctx/phase1')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    paths = {'Potsdam': [Path(p).expanduser() for p in a.potsdam],
             'Vaihingen': [Path(p).expanduser() for p in a.vaihingen]}
    for ds, p in paths.items():
        if not (p[2] / '_done').exists():
            raise SystemExit(f'⛔ {ds}: feature cache {p[2]} is incomplete (no _done)')
    meta = {ds: json.loads((p[1] / '_meta.json').read_text()) for ds, p in paths.items()}
    classes = {ds: m['classes'] for ds, m in meta.items()}
    bgs = {ds: int(m['bg_idx']) for ds, m in meta.items()}
    nc = len(classes['Potsdam'])
    if len(classes['Vaihingen']) != nc or bgs['Potsdam'] != bgs['Vaihingen']:
        raise SystemExit('⛔ the two datasets must share the class count and catch-all index')
    it = lambda ds: iter_aligned(paths[ds][0], paths[ds][1], W=a.window, limit=a.limit, geom=True)
    pcas, data, models = {}, {}, {}
    for ds in paths:
        print(f'PCA {ds}')
        pcas[ds] = fit_pca(it(ds), paths[ds][2], a.tau, bgs[ds])
        print(f'collect {ds}')
        data[ds] = collect(it(ds), paths[ds][2], a.tau, bgs[ds], pcas[ds])
        print(f'  {len(data[ds][2]):,} rows, share "a right" {data[ds][2].mean():.3f}')
    for ds, (S, I, y, g) in data.items():
        ug = sorted(set(g.tolist()))
        fold = {gg: i % 2 for i, gg in enumerate(ug)}
        fv = np.array([fold[x] for x in g])
        models[(ds, 'folds')] = fold
        for which in SETS:
            X = build(S, I, which)
            for tag, h in MODELS:
                models[(ds, which, tag, 'full')] = Model(hidden=h, epochs=EPOCHS).fit(X, y)
                models[(ds, which, tag, 'fold')] = {f: Model(hidden=h, epochs=EPOCHS).fit(X[fv != f], y[fv != f])
                                                    for f in (0, 1)}
    other = {'Potsdam': 'Vaihingen', 'Vaihingen': 'Potsdam'}
    res = {}
    for ds in paths:
        arb = {'Gc_never': ('S', ds, 'never'), 'Go_oracle': ('S', ds, 'oracle')}
        for which in SETS:
            for tag, _ in MODELS:
                arb[f'W-{which}-{tag}'] = (which, ds, models[(ds, which, tag, 'fold')])
                arb[f'X-{which}-{tag}'] = (which, other[ds], models[(other[ds], which, tag, 'full')])
        print(f'apply {ds}')
        res[ds] = apply(it(ds), paths[ds][2], a.tau, bgs[ds], nc, arb,
                        {ds: pcas[ds], other[ds]: pcas[other[ds]]}, models[(ds, 'folds')])
    sc = {}
    for ds, conf in res.items():
        keep = [c for c in range(nc) if c != bgs[ds]]
        sc[ds] = {k: dict(full=miou(v), land=miou(v, keep), iou=ious(v).tolist()) for k, v in conf.items()}
    fmeta = {ds: json.loads((p[2] / 'meta.json').read_text()) for ds, p in paths.items()}
    write(sc, classes, fmeta, {ds: len(d[2]) for ds, d in data.items()}, a.out)


PHASE0B = {'Potsdam': 0.75, 'Vaihingen': 1.14}       # W-agn-lr − c, results/mapctx/phase0b.md
C_LAND = {'Potsdam': 71.10, 'Vaihingen': 75.08}


def verdicts(d, sc):
    P, V = 'Potsdam', 'Vaihingen'
    room = {ds: d[ds]['Opix'] for ds in d}
    mins = {ds: float(min(np.array(sc[ds]['X-SI-mlp']['iou']) - np.array(sc[ds]['c']['iou']))) for ds in sc}
    rows = [
        ('I1', '⭐ W-SI-mlp ≥ 40% of the Opix room, Potsdam', f"{d[P]['W-SI-mlp']:+.2f} of {room[P]:+.2f}",
         d[P]['W-SI-mlp'] >= 0.4 * room[P]),
        ('I2', 'W-SI-mlp ≥ 40% of the Opix room, Vaihingen', f"{d[V]['W-SI-mlp']:+.2f} of {room[V]:+.2f}",
         d[V]['W-SI-mlp'] >= 0.4 * room[V]),
        ('I3', 'image features add: W-SI-mlp − W-S-mlp ≥ +0.5, both',
         ', '.join(f"{ds} {d[ds]['W-SI-mlp'] - d[ds]['W-S-mlp']:+.2f}" for ds in d),
         all(d[ds]['W-SI-mlp'] - d[ds]['W-S-mlp'] >= 0.5 for ds in d)),
        ('I4', '⭐ zero target labels: X-SI-mlp − c ≥ +1.0, both directions',
         ', '.join(f"{ds} {d[ds]['X-SI-mlp']:+.2f}" for ds in d), all(d[ds]['X-SI-mlp'] >= 1.0 for ds in d)),
        ('I5', 'X-SI-mlp ≥ 50% of W-SI-mlp, both',
         ', '.join(f"{ds} {d[ds]['X-SI-mlp']:+.2f} / {d[ds]['W-SI-mlp']:+.2f}" for ds in d),
         all(d[ds]['W-SI-mlp'] > 0 and d[ds]['X-SI-mlp'] >= 0.5 * d[ds]['W-SI-mlp'] for ds in d)),
        ('I6', 'no class loses > 2.0 IoU under X-SI-mlp', ', '.join(f'{ds} {v:+.2f}' for ds, v in mins.items()),
         all(v >= -2.0 for v in mins.values()))]
    ok = {r[0]: r[3] for r in rows}
    if not ok['I1']:
        br = ('I1 ⛔ → neither scores nor SAM 3 image features locate the right view, even with target labels. '
              'Per-pixel view arbitration is closed; the phase-0 room is reported as an unreached ceiling. '
              'MapCtx continues only under a new pre-registration of a different mechanism, else the backup direction.')
    elif not ok['I4']:
        br = ('I1 ✅ I4 ⛔ → learnable with image features and target labels, but not transferable. Phase 2: '
              'label-free target adaptation (self-training where the views agree), gated on the I4 bar.')
    else:
        br = ('I1 ✅ I4 ✅ → a zero-target-label arbiter on two ISPRS datasets with identical prompts. Phase 2: a third, '
              'different-sensor dataset (LoveDA, reassembled val) before any claim, plus the cost table.')
    return rows, br


def write(sc, classes, fmeta, nrows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = {ds: {k: s[k]['land'] - s['c']['land'] for k in s} for ds, s in sc.items()}
    L = ['# Map-context phase 1 — does SAM 3\'s image feature locate the right view?\n',
         '`prereg/predict_mapctx_phase1.md`. Land-cover mIoU (full in brackets), change vs c. X = trained on the other '
         'dataset (zero target labels); W = same dataset, other half of its source images (target labels). '
         'S = phase-0b score features, I = SAM 3 image features, SI = both.\n', '## Gates\n']
    for ds, s in sc.items():
        c = s['c']['land']
        L.append(f"- {ds}: never = c **{abs(s['Gc_never']['land'] - c) < 1e-9}**; oracle = Opix "
                 f"**{abs(s['Go_oracle']['land'] - s['Opix']['land']) < 1e-9}**; c land {c:.2f} (phase 0: {C_LAND[ds]:.2f}, "
                 f"G-land **{abs(c - C_LAND[ds]) <= 0.01}**); "
                 f"W-S-lr {d[ds]['W-S-lr']:+.2f} (phase 0b W-agn-lr {PHASE0B[ds]:+.2f}, check ±0.40: "
                 f"**{abs(d[ds]['W-S-lr'] - PHASE0B[ds]) <= 0.40}**); {nrows[ds]:,} training rows")
    for ds, m in fmeta.items():
        L.append(f"- {ds} features: tile view {m.get('shape_tile')}, context view {m.get('shape_ctx')}, "
                 f"{m.get('n_tiles')} tiles, windows checked {m.get('windows_checked')}, "
                 f"{m.get('s_per_tile', 0):.2f} s/tile (two encoder passes), peak {m.get('peak_mem_mb', 0):.0f} MB, {m.get('gpu')}")
    arms = ['c'] + [f'{p}-{w}-{t}' for p in ('W', 'X') for w in SETS for t, _ in MODELS] + ['Opix']
    L += ['', '| arm | ' + ' | '.join(sc) + ' |', '|---|' + '---|' * len(sc)]
    for k in arms:
        L.append(f'| {k} | ' + ' | '.join(f"{s[k]['land']:.2f} ({s[k]['full']:.2f}), {d[ds][k]:+.2f}"
                                          for ds, s in sc.items()) + ' |')
    rows, br = verdicts(d, sc)
    L += ['', '## Predictions\n', '| | prediction | measured | |', '|---|---|---|---|']
    L += [f"| {k} | {t} | {m} | {'✅' if ok else '⛔'} |" for k, t, m, ok in rows]
    L += ['', f'**Branch:** {br}', '', '## Per-class IoU change vs c\n']
    for arm in ('W-SI-mlp', 'X-SI-mlp'):
        for ds, s in sc.items():
            dd = np.array(s[arm]['iou']) - np.array(s['c']['iou'])
            L.append(f"- {arm}, {ds}: " + ', '.join(f'{n} {v:+.2f}' for n, v in zip(classes[ds], dd)))
    out.with_suffix('.md').write_text('\n'.join(L) + '\n')
    out.with_suffix('.json').write_text(json.dumps(dict(scores=sc, deltas=d, branch=br, feature_meta=fmeta,
                                                        predictions=[r[:3] + (bool(r[3]),) for r in rows]),
                                                   indent=1, default=float))
    print('\n'.join(L))


def selftest():
    rng = np.random.default_rng(0)
    # 1. sampler: exact at token centres, equals a brute-force bilinear formula elsewhere, crop-consistent
    C, nh, nw, H, W = 3, 9, 11, 90, 110
    F = rng.random((C, nh, nw)).astype(np.float32)
    ti, tj = np.array([2, 5]), np.array([3, 7])
    yc, xc = (ti + 0.5) * H / nh - 0.5, (tj + 0.5) * W / nw - 0.5
    assert np.allclose(sample(F, yc, xc, H, W, nh, nw), F[:, ti, tj].T, atol=1e-5)
    y, x = rng.uniform(0, H - 1, 50), rng.uniform(0, W - 1, 50)
    full = sample(F, y, x, H, W, nh, nw)

    def brute(yy, xx):
        u = min(max((yy + .5) / H * nh - .5, 0), nh - 1); v = min(max((xx + .5) / W * nw - .5, 0), nw - 1)
        a, b = int(np.floor(u)), int(np.floor(v)); a1, b1 = min(a + 1, nh - 1), min(b + 1, nw - 1)
        p, q = u - a, v - b
        return F[:, a, b] * (1 - p) * (1 - q) + F[:, a, b1] * (1 - p) * q + F[:, a1, b] * p * (1 - q) + F[:, a1, b1] * p * q
    assert np.allclose(full, np.stack([brute(a, b) for a, b in zip(y, x)]), atol=1e-5)
    keep = (y > 30) & (y < 60) & (x > 40) & (x < 70)
    r0, c0 = 2, 3
    crop = F[:, r0:8, c0:9]
    assert np.allclose(sample(crop, y[keep], x[keep], H, W, nh, nw, r0, c0), full[keep], atol=1e-5)
    # 2. PCA recovers a planted low-rank structure; image features finite and shaped
    Z = rng.normal(size=(2000, 4)) @ rng.normal(size=(4, 64)) + 0.01 * rng.normal(size=(2000, 64))
    p = PCA().fit(Z.astype(np.float32))
    assert p.V.shape == (64, K)
    rec = (Z - p.mu) @ p.V[:, :4] @ p.V[:, :4].T + p.mu
    assert np.abs(rec - Z).max() < 0.1
    A, B = Z[:100].astype(np.float32), Z[100:200].astype(np.float32)
    I = img_feats(A, B, p)
    assert I.shape == (100, 2 * K + 2) and np.isfinite(I).all()
    assert np.allclose(img_feats(A, A, p)[:, -2], 1, atol=1e-4) and np.allclose(img_feats(A, A, p)[:, -1], 0, atol=1e-5)
    # 3. a planted image cue is learnable from I but not from S (the model can use the new columns)
    n = 20000
    S = rng.normal(size=(n, 18)).astype(np.float32)
    Iv = rng.normal(size=(n, 2 * K + 2)).astype(np.float32)
    yv = Iv[:, 0] - Iv[:, K] > 0
    accS = ((Model(hidden=64, epochs=EPOCHS).fit(S, yv).prob(S) > .5) == yv).mean()
    accSI = ((Model(hidden=64, epochs=EPOCHS).fit(build(S, Iv, 'SI'), yv).prob(build(S, Iv, 'SI')) > .5) == yv).mean()
    assert accS < 0.6 and accSI > 0.9, (accS, accSI)
    # 4. end to end on synthetic tiles and feature files: never = c, oracle = Opix, window mismatch refused
    import tempfile
    nc, hh, ww_, tau, bg, Cf = 6, 16, 16, 0.1, 5, 8
    tmp = Path(tempfile.mkdtemp())
    (tmp / 'feat').mkdir()
    win, sc_, th, tw = (0, 0, 64, 64, 16, 16), 2, 32, 32
    tiles = []
    for t in range(2):
        Lt, Lc = rng.random((nc, hh, ww_)).astype(np.float32), rng.random((nc, hh, ww_)).astype(np.float32)
        St, Sc = rng.random(nc).astype(np.float32), rng.random(nc).astype(np.float32)
        gt = rng.integers(0, nc + 1, (hh, ww_))
        np.savez(tmp / 'feat' / f't{t}.npz', fa=rng.random((Cf, 9, 9)).astype(np.float16),
                 fc=rng.random((Cf, 6, 6)).astype(np.float16), crop=np.array([1, 7, 1, 7, 9, 9]),
                 win=np.array(win), tile_hw=np.array([th, tw]))
        tiles.append((f't{t}', f'g{t}', Lt, Lc, St, Sc, gt, (win, sc_, th, tw)))
    itr = lambda: iter(tiles)
    old_k = globals()['K']
    globals()['K'] = 4
    pc = fit_pca(itr(), tmp, tau, bg)
    Sx, Ix, yx, gx = collect(itr(), tmp, tau, bg, pc)
    m = Model(hidden=8, epochs=2).fit(build(Sx, Ix, 'SI'), yx)
    conf = apply(itr(), tmp, tau, bg, nc, {'never': ('S', 'p', 'never'), 'oracle': ('S', 'p', 'oracle'),
                                           'm': ('SI', 'p', m)}, {'p': pc}, {'g0': 0, 'g1': 1})
    assert (conf['never'] == conf['c']).all() and (conf['oracle'] == conf['Opix']).all()
    assert conf['m'].sum() == conf['c'].sum()
    bad = [tiles[0][:7] + (((0, 0, 64, 64, 15, 16), sc_, th, tw),)]
    try:
        apply(iter(bad), tmp, tau, bg, nc, {'never': ('S', 'p', 'never')}, {'p': pc}, {'g0': 0})
        raise AssertionError('window mismatch was not refused')
    except SystemExit as e:
        assert 'G-feat' in str(e)
    globals()['K'] = old_k
    print('MAPCTX-PHASE1-SELFTEST PASS')


if __name__ == '__main__':
    main()
