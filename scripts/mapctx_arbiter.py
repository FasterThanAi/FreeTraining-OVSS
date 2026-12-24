"""Map-context phase 0b: learn a per-pixel arbiter between the tile view (a) and the context view (c) on one
dataset and apply it, with zero target labels, to another. Pre-registration: prereg/predict_mapctx_phase0b.md.

The arbiter acts only where the two views disagree; elsewhere the prediction stays c. Features are label-free
(scores, margins, presence, border distance, local agreement); class identity is added only in the -cls variant.
Models are numpy logistic regression (primary) and a one-hidden-layer MLP (secondary).

    python scripts/mapctx_arbiter.py --selftest
    python scripts/mapctx_arbiter.py \\
      --potsdam ~/outputs/potsdam_full/cache ~/outputs/potsdam_ctx_full/cache \\
      --vaihingen ~/outputs/vaihingen_full/cache ~/outputs/vaihingen_ctx_full/cache \\
      --tau 0.1 --out results/mapctx/phase0b
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mapctx_phase0 import decide, confusion, ious, miou, oracle_pix   # noqa: E402

FEATS = ['log_top_a', 'log_top_c', 'margin_a', 'margin_c', 'log_a_at_kc', 'log_c_at_ka',
         'S_tile_ka', 'S_ctx_ka', 'S_tile_kc', 'S_ctx_kc', 'dS_ka', 'dS_kc', 'below_a', 'below_c',
         'border', 'agree_9', 'share_a_ka_9', 'share_c_kc_9']
MAX_ROWS = 1500


# ------------------------------------------------------------------ data
def iter_aligned(tile_dir, ctx_dir, W=1024, order='xy', limit=0, geom=False):
    import context_pad as cp
    stems = sorted(p.stem for p in tile_dir.glob('*.npz'))
    cst = {p.stem for p in ctx_dir.glob('*.npz')}
    stems = [s for s in stems if s in cst]
    if limit:
        keep = sorted({cp.parse(s)[0] for s in stems})[:limit]
        stems = [s for s in stems if cp.parse(s)[0] in keep]
    bx = cp.boxes_for(stems, order)
    dims = {}
    for s, (a, b) in bx.items():
        h, w = dims.get(a, (0, 0))
        dims[a] = (max(h, b[3]), max(w, b[2]))
    for s in stems:
        a, b = bx[s]
        _, _, ww, wh, ox, oy = cp.window(b, dims[a], W)
        zt, zc = np.load(tile_dir / f'{s}.npz'), np.load(ctx_dir / f'{s}.npz')
        Lt, Lc = zt['logits'], zc['logits']
        nc = Lt.shape[0]
        th, tw = b[3] - b[1], b[2] - b[0]
        st, sc = th // Lt.shape[1], wh // Lc.shape[1]
        if sc % st or ox % sc or oy % sc:
            continue
        k = sc // st
        crop = lambda A: A[..., oy // sc: oy // sc + th // sc, ox // sc: ox // sc + tw // sc]
        sub = lambda A: A[..., ::k, ::k]
        gt_t, gt_c = sub(zt['gt']), crop(zc['gt'])
        if gt_t.shape != gt_c.shape or (gt_t != gt_c).any():
            raise SystemExit(f'⛔ {s}: tile and context ground truth disagree')
        row = (s, a, sub(Lt).astype(np.float32), crop(Lc).astype(np.float32),
               zt['spres'].reshape(-1, nc)[0].astype(np.float32),
               zc['spres'].reshape(-1, nc)[0].astype(np.float32), gt_t)
        # geom (phase 1 only): window (wx0, wy0, ww, wh, ox, oy), grid step sc in tile pixels, tile size
        yield row + ((cp.window(b, dims[a], W), sc, th, tw),) if geom else row


def box_mean(x, r=4):
    """Mean over a (2r+1)^2 window, zero-padded and normalised by the in-image count."""
    def bsum(z):
        p = np.pad(z, ((r + 1, r), (r + 1, r)))
        c = p.cumsum(0).cumsum(1)
        n = 2 * r + 1
        return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return bsum(x.astype(np.float64)) / bsum(np.ones_like(x, dtype=np.float64))


def features(Lt, Lc, St, Sc, tau, bg):
    nc, h, w = Lt.shape
    pa, pc = decide(Lt, tau, bg), decide(Lc, tau, bg)
    dis = pa != pc
    ka, kc = Lt.argmax(0), Lc.argmax(0)
    st_, sc_ = np.sort(Lt, 0), np.sort(Lc, 0)
    top_a, top_c = st_[-1], sc_[-1]
    tk = lambda L, k: np.take_along_axis(L, k[None], 0)[0]
    yy, xx = np.mgrid[0:h, 0:w]
    border = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx)) / (min(h, w) / 2)
    fa = np.stack([box_mean(pa == k) for k in range(nc)])
    fc = np.stack([box_mean(pc == k) for k in range(nc)])
    lg = lambda v: np.log(np.clip(v, 0, None) + 1e-4)
    cols = [lg(top_a), lg(top_c), top_a - st_[-2], top_c - sc_[-2], lg(tk(Lt, kc)), lg(tk(Lc, ka)),
            St[ka], Sc[ka], St[kc], Sc[kc], Sc[ka] - St[ka], Sc[kc] - St[kc],
            (top_a < tau).astype(np.float32), (top_c < tau).astype(np.float32), border,
            box_mean(pa == pc), tk(fa, ka), tk(fc, kc)]
    X = np.stack([c[dis] for c in cols], 1).astype(np.float32)
    oh = np.concatenate([np.eye(nc, dtype=np.float32)[ka[dis]], np.eye(nc, dtype=np.float32)[kc[dis]]], 1)
    return dict(pa=pa, pc=pc, dis=dis, X=X, oh=oh)


# ------------------------------------------------------------------ models
class Model:
    """Logistic regression (hidden=0) or one-hidden-layer MLP, Adam, BCE, L2. numpy only."""

    def __init__(self, hidden=0, epochs=4, lr=5e-3, l2=1e-4, batch=2048, seed=0):
        self.h, self.epochs, self.lr, self.l2, self.batch, self.seed = hidden, epochs, lr, l2, batch, seed

    def _fwd(self, X):
        if self.h:
            Z = X @ self.W1 + self.b1
            A = np.maximum(Z, 0)
            return (A @ self.W2 + self.b2)[:, 0], (Z, A)
        return (X @ self.W2 + self.b2)[:, 0], None

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        d = X.shape[1]
        ps = {}
        if self.h:
            ps['W1'] = rng.normal(0, np.sqrt(2 / d), (d, self.h)).astype(np.float32)
            ps['b1'] = np.zeros(self.h, np.float32)
            ps['W2'] = rng.normal(0, np.sqrt(1 / self.h), (self.h, 1)).astype(np.float32)
        else:
            ps['W2'] = np.zeros((d, 1), np.float32)
        ps['b2'] = np.zeros(1, np.float32)
        for k, v in ps.items():
            setattr(self, k, v)
        m = {k: np.zeros_like(v) for k, v in ps.items()}
        v2 = {k: np.zeros_like(v) for k, v in ps.items()}
        t = 0
        n = len(y)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = order[i:i + self.batch]
                xb, yb = X[idx], y[idx].astype(np.float32)
                z, cache = self._fwd(xb)
                p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
                gz = ((p - yb) / len(idx))[:, None]
                g = {}
                if self.h:
                    Z, A = cache
                    g['W2'] = A.T @ gz
                    g['b2'] = gz.sum(0)
                    gA = (gz @ self.W2.T) * (Z > 0)
                    g['W1'] = xb.T @ gA
                    g['b1'] = gA.sum(0)
                else:
                    g['W2'] = xb.T @ gz
                    g['b2'] = gz.sum(0)
                t += 1
                for k in g:
                    if k.startswith('W'):
                        g[k] = g[k] + self.l2 * getattr(self, k)
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    mh, vh = m[k] / (1 - 0.9 ** t), v2[k] / (1 - 0.999 ** t)
                    setattr(self, k, getattr(self, k) - self.lr * mh / (np.sqrt(vh) + 1e-8))
        return self

    def prob(self, X):
        z, _ = self._fwd(((X - self.mu) / self.sd).astype(np.float32))
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ------------------------------------------------------------------ passes
def collect(it, tau, bg, seed=0):
    rng = np.random.default_rng(seed)
    Xs, Os, ys, gs = [], [], [], []
    for s, grp, Lt, Lc, St, Sc, gt in it:
        f = features(Lt, Lc, St, Sc, tau, bg)
        g = gt.astype(np.int64) - 1
        gd = g[f['dis']]
        ya, yc = f['pa'][f['dis']] == gd, f['pc'][f['dis']] == gd
        ok = (ya ^ yc) & (gd >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) > MAX_ROWS:
            idx = rng.choice(idx, MAX_ROWS, replace=False)
        Xs.append(f['X'][idx]); Os.append(f['oh'][idx]); ys.append(ya[idx]); gs += [grp] * len(idx)
    return np.concatenate(Xs), np.concatenate(Os), np.concatenate(ys), np.array(gs)


def apply(it, tau, bg, nc, arbiters, folds):
    """arbiters: name -> (variant, model or dict fold->model or 'never'/'oracle')."""
    conf = {k: np.zeros((nc, nc), np.int64) for k in ['c', 'Opix'] + list(arbiters)}
    for s, grp, Lt, Lc, St, Sc, gt in it:
        f = features(Lt, Lc, St, Sc, tau, bg)
        g = gt.astype(np.int64) - 1
        conf['c'] += confusion(g, f['pc'], nc)
        conf['Opix'] += confusion(g, oracle_pix(f['pa'], f['pc'], g), nc)
        for name, (var, mdl) in arbiters.items():
            pred = f['pc'].copy()
            if mdl == 'never':
                sw = np.zeros(int(f['dis'].sum()), bool)
            elif mdl == 'oracle':
                gd = g[f['dis']]
                sw = (f['pa'][f['dis']] == gd) & (f['pc'][f['dis']] != gd)
            else:
                m = mdl[folds[grp]] if isinstance(mdl, dict) else mdl
                X = f['X'] if var == 'agn' else np.concatenate([f['X'], f['oh']], 1)
                sw = m.prob(X) > 0.5 if len(X) else np.zeros(0, bool)
            pd = pred[f['dis']]
            pd[sw] = f['pa'][f['dis']][sw]
            pred[f['dis']] = pd
            conf[name] += confusion(g, pred, nc)
    return conf


# ------------------------------------------------------------------ main
def score(res, keepbg):
    out = {}
    for ds, conf in res.items():
        keep = [c for c in range(conf['c'].shape[0]) if c != keepbg[ds]]
        out[ds] = {k: dict(full=miou(v), land=miou(v, keep), iou=ious(v).tolist()) for k, v in conf.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--potsdam', nargs=2)
    ap.add_argument('--vaihingen', nargs=2)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--out', default='results/mapctx/phase0b')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    paths = {'Potsdam': [Path(p).expanduser() for p in a.potsdam],
             'Vaihingen': [Path(p).expanduser() for p in a.vaihingen]}
    meta = {ds: json.loads((p[1] / '_meta.json').read_text()) for ds, p in paths.items()}
    classes = {ds: m['classes'] for ds, m in meta.items()}
    bgs = {ds: int(m['bg_idx']) for ds, m in meta.items()}
    if len(classes['Potsdam']) != len(classes['Vaihingen']) or bgs['Potsdam'] != bgs['Vaihingen']:
        raise SystemExit('⛔ the two datasets must share the class count and catch-all index')
    nc = len(classes['Potsdam'])
    it = lambda ds: iter_aligned(*paths[ds], W=a.window, limit=a.limit)
    data = {}
    for ds in paths:
        print(f'collect {ds}')
        data[ds] = collect(it(ds), a.tau, bgs[ds])
        print(f'  {len(data[ds][2]):,} training rows, share "a right" {data[ds][2].mean():.3f}')
    fit = lambda X, y, h: Model(hidden=h).fit(X, y)
    models = {}
    for ds, (X, O, y, g) in data.items():
        ug = sorted(set(g.tolist()))
        fold = {gg: i % 2 for i, gg in enumerate(ug)}
        fv = np.array([fold[x] for x in g])
        for var in ('agn', 'cls'):
            XX = X if var == 'agn' else np.concatenate([X, O], 1)
            for h, tag in ((0, 'lr'), (64, 'mlp')):
                models[(ds, var, tag, 'full')] = fit(XX, y, h)
                models[(ds, var, tag, 'fold')] = {f: fit(XX[fv != f], y[fv != f], h) for f in (0, 1)}
        models[(ds, 'folds')] = fold
    res = {}
    other = {'Potsdam': 'Vaihingen', 'Vaihingen': 'Potsdam'}
    for ds in paths:
        arb = {'Gc_never': ('agn', 'never'), 'Go_oracle': ('agn', 'oracle')}
        for var in ('agn', 'cls'):
            for tag in ('lr', 'mlp'):
                arb[f'X-{var}-{tag}'] = (var, models[(other[ds], var, tag, 'full')])
                arb[f'W-{var}-{tag}'] = (var, models[(ds, var, tag, 'fold')])
        print(f'apply {ds}')
        res[ds] = apply(it(ds), a.tau, bgs[ds], nc, arb, models[(ds, 'folds')])
    sc = score(res, bgs)
    write(sc, classes, a.out)


def write(sc, classes, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    L = ['# Map-context phase 0b — a learned view arbiter across datasets\n',
         '`prereg/predict_mapctx_phase0b.md`. Land-cover mIoU (full mIoU in brackets); X = trained on the other '
         'dataset (zero target labels); W = same dataset, other half of its source images (uses target labels).\n']
    gates = []
    for ds, s in sc.items():
        c = s['c']['land']
        gates.append(f"- {ds}: never-switch = c: **{abs(s['Gc_never']['land'] - c) < 1e-9}**; "
                     f"oracle-switch = Opix: **{abs(s['Go_oracle']['land'] - s['Opix']['land']) < 1e-9}**; c land {c:.2f}")
    L += ['## Gates\n'] + gates + ['']
    arms = ['c', 'X-agn-lr', 'X-cls-lr', 'X-agn-mlp', 'X-cls-mlp', 'W-agn-lr', 'W-cls-lr', 'W-agn-mlp', 'W-cls-mlp', 'Opix']
    L += ['| arm | ' + ' | '.join(sc) + ' |', '|---|' + '---|' * len(sc)]
    for k in arms:
        L.append(f'| {k} | ' + ' | '.join(f"{s[k]['land']:.2f} ({s[k]['full']:.2f}), {s[k]['land'] - s['c']['land']:+.2f}"
                                          for s in sc.values()) + ' |')
    d = {ds: {k: s[k]['land'] - s['c']['land'] for k in arms} for ds, s in sc.items()}
    b1 = all(d[ds]['X-agn-lr'] >= 1.0 for ds in d)
    b2 = d['Potsdam']['W-agn-lr'] >= 0.4 * d['Potsdam']['Opix']
    b3 = all(d[ds]['W-agn-lr'] > 0 and d[ds]['X-agn-lr'] >= 0.5 * d[ds]['W-agn-lr'] for ds in d)
    b4 = all(d[ds]['X-cls-lr'] - d[ds]['X-agn-lr'] <= 0.5 for ds in d)
    mins = {ds: min(np.array(sc[ds]['X-agn-lr']['iou']) - np.array(sc[ds]['c']['iou'])) for ds in sc}
    b5 = all(v >= -2.0 for v in mins.values())
    rows = [('B1', 'X-agn − c ≥ +1.0 both directions', ', '.join(f"{ds} {d[ds]['X-agn-lr']:+.2f}" for ds in d), b1),
            ('B2', 'W-agn ≥ 40% of the Opix room, Potsdam',
             f"{d['Potsdam']['W-agn-lr']:+.2f} of {d['Potsdam']['Opix']:+.2f}", b2),
            ('B3', 'X-agn ≥ 50% of W-agn, both', ', '.join(f"{ds} {d[ds]['X-agn-lr']:+.2f} / {d[ds]['W-agn-lr']:+.2f}" for ds in d), b3),
            ('B4', 'X-cls − X-agn ≤ +0.5, both', ', '.join(f"{ds} {d[ds]['X-cls-lr'] - d[ds]['X-agn-lr']:+.2f}" for ds in d), b4),
            ('B5', 'no class loses > 2.0 IoU under X-agn', ', '.join(f'{ds} {v:+.2f}' for ds, v in mins.items()), b5)]
    L += ['', '## Predictions\n', '| | prediction | measured | |', '|---|---|---|---|']
    L += [f"| {k} | {t} | {m} | {'✅' if ok else '⛔'} |" for k, t, m, ok in rows]
    if b1:
        br = 'B1 ✅ → phase 1 (M1/M2 on SAM 3 features, source-dataset supervision + self-distillation) is pre-registered.'
    elif b2:
        br = 'B1 ⛔ B2 ✅ → learnable but not transferable with these features; phase 1 tests SAM 3 image features against the B1 bar.'
    else:
        br = 'B2 ⛔ → scores do not separate the right view even with labels; phase 1 must bring image features, gated on 40% within-dataset first.'
    if not b4:
        br += ' B4 ⛔ → no open-vocabulary claim for the arbiter.'
    L += ['', f'**Branch:** {br}', '', '## Per-class IoU change, X-agn-lr − c\n']
    for ds, s in sc.items():
        dd = np.array(s['X-agn-lr']['iou']) - np.array(s['c']['iou'])
        L.append(f"- {ds}: " + ', '.join(f'{n} {v:+.2f}' for n, v in zip(classes[ds], dd)))
    out.with_suffix('.md').write_text('\n'.join(L) + '\n')
    out.with_suffix('.json').write_text(json.dumps(dict(scores=sc, deltas=d, predictions=[r[:3] + (bool(r[3]),) for r in rows],
                                                        branch=br), indent=1, default=float))
    print('\n'.join(L))


def selftest():
    rng = np.random.default_rng(1)
    # 1. the model learns a separable rule
    X = rng.normal(size=(20000, 5)).astype(np.float32)
    y = X[:, 0] + 0.5 * X[:, 1] > 0
    for h in (0, 16):
        m = Model(hidden=h, epochs=100).fit(X, y)
        acc = ((m.prob(X) > 0.5) == y).mean()
        assert acc > 0.95, (h, acc)
    # 2. features are finite, shaped, and only on disagreement pixels
    nc, hh, ww, tau, bg = 6, 24, 24, 0.1, 5
    Lt, Lc = rng.random((nc, hh, ww)).astype(np.float32), rng.random((nc, hh, ww)).astype(np.float32)
    St, Sc = rng.random(nc).astype(np.float32), rng.random(nc).astype(np.float32)
    f = features(Lt, Lc, St, Sc, tau, bg)
    assert f['X'].shape == (int(f['dis'].sum()), len(FEATS)) and np.isfinite(f['X']).all()
    assert f['oh'].shape == (int(f['dis'].sum()), 2 * nc)
    # 3. box mean is exact against a brute-force window mean
    z = rng.random((9, 11))
    bm = box_mean(z, 2)
    bf = np.array([[z[max(0, i - 2):i + 3, max(0, j - 2):j + 3].mean() for j in range(11)] for i in range(9)])
    assert np.allclose(bm, bf)
    # 4. gates: never = c, oracle = Opix, on synthetic tiles
    gt = rng.integers(0, nc + 1, (hh, ww))
    it = lambda: iter([('t0', 'g0', Lt, Lc, St, Sc, gt), ('t1', 'g1', Lc, Lt, Sc, St, gt)])
    conf = apply(it(), tau, bg, nc, {'never': ('agn', 'never'), 'oracle': ('agn', 'oracle')}, {'g0': 0, 'g1': 1})
    assert (conf['never'] == conf['c']).all() and (conf['oracle'] == conf['Opix']).all()
    print('MAPCTX-ARBITER-SELFTEST PASS')


if __name__ == '__main__':
    main()
