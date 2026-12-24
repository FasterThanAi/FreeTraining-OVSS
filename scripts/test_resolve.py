"""Gate G1 for prereg/predict_resolvability.md: the interval machinery behaves on data whose
population value is known.

  * no scene effect   -> DEFF ~ 1 (tile and scene units agree).
  * scene effect      -> scene-unit jackknife-t interval covers the population difference at
                         >= 0.88 (nominal 0.95) for S = 7, 14 and 20 scenes; the tile-unit
                         interval covers clearly less (that is the phenomenon under test).

Plus unit checks of the t quantiles and the IoU arithmetic. No cache needed.

    python scripts/test_resolve.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resolve_test as rt  # noqa: E402

NC = 3            # class 0 = catch-all, 1 and 2 real
REAL = [1, 2]


def synth(rng, S, T, sig_scene, sig_method=0.0, px=4000):
    """Per-tile confusions (2 methods, S*T tiles). Each real class c has a per-scene logit
    shift shared by both methods plus a per-scene, per-method interaction."""
    n = S * T
    C = np.zeros((2, n, NC, NC), np.int64)
    sid = np.repeat(np.arange(S), T)
    base = np.array([[0.0, 0.6, 0.2], [0.0, 0.9, 0.3]])       # method 1 better on both classes
    u = rng.normal(0, sig_scene, (S, NC))
    v = rng.normal(0, sig_method, (2, S, NC))
    for t in range(n):
        s = sid[t]
        gtc = rng.multinomial(px, [0.4, 0.35, 0.25])
        for m in range(2):
            for c in range(NC):
                logit = base[m, c] + (u[s, c] + v[m, s, c] if c else 0.0) + (0.8 if c == 0 else 0.0)
                p = 1 / (1 + np.exp(-logit))
                ok = rng.binomial(gtc[c], p)
                C[m, t, c, c] += ok
                wrong = gtc[c] - ok
                others = [k for k in range(NC) if k != c]
                k1 = rng.binomial(wrong, 0.5)
                C[m, t, c, others[0]] += k1
                C[m, t, c, others[1]] += wrong - k1
    return C, sid


def truth(sig_scene, sig_method, rng):
    """Population Δ land-cover mIoU: one very large draw of scenes (ratio of sums converges)."""
    C, sid = synth(rng, 3000, 1, sig_scene, sig_method, px=4000)
    land, _ = rt.iou_batch(C.sum(1), REAL)
    return land[1] - land[0]


def unit_checks():
    assert abs(rt.t_ppf(0.975, 10) - 2.2281) < 1e-3
    assert abs(rt.t_ppf(0.975, 6) - 2.4469) < 1e-3
    assert abs(rt.t_ppf(0.80, 13) - 0.8702) < 1e-3
    assert abs(rt.t_ppf(0.975, 2000) - 1.9612) < 1e-3
    C = np.zeros((3, 3), np.int64)
    C[0, 0], C[1, 1], C[1, 2], C[2, 2], C[2, 0] = 10, 6, 2, 5, 5
    land, full = rt.iou_batch(C, REAL)
    iou1, iou2 = 100 * 6 / (8 + 6 - 6), 100 * 5 / (10 + 7 - 5)
    assert abs(land - (iou1 + iou2) / 2) < 1e-9, land
    print('  unit checks: ok')


def coverage(S, T, sig_scene, sig_method, reps, seed):
    rng = np.random.default_rng(seed)
    tr = truth(sig_scene, sig_method, np.random.default_rng(seed + 999))
    cov_t = cov_s = 0
    deffs = []
    for _ in range(reps):
        C, sid = synth(rng, S, T, sig_scene, sig_method)
        r = rt.analyse(C, sid, ['a', 'b'], REAL, boot=50, seed=0)
        p = r['pairs']['a->b']['l']
        cov_t += p['ci_tile'][0] <= tr <= p['ci_tile'][1]
        cov_s += p['ci_scene'][0] <= tr <= p['ci_scene'][1]
        deffs.append(r['per_method']['a']['l']['deff'])
    return cov_t / reps, cov_s / reps, float(np.median(deffs)), tr


def hist_equivalence():
    """A hist-only cache must give load_method's confusions and gt digests EXACTLY."""
    import json
    import tempfile
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        full, hist = td / 'full', td / 'hist'
        full.mkdir(); hist.mkdir()
        classes = np.array(['road', 'building', 'clutter'])
        for d, meta in ((full, dict(bg_idx=2, stride=1)), (hist, dict(bg_idx=2, stride=2, hist_only=True))):
            (d / '_meta.json').write_text(json.dumps(meta))
        for t in range(5):
            gt = rng.integers(0, 4, (32, 32)).astype(np.uint8)
            L = rng.random((3, 32, 32)).astype(np.float32)
            np.savez(full / f'1_{t}_x.npz', logits=L.astype(np.float16), gt=gt, classes=classes)
            H, dg = rt.tile_hist(L[:, ::2, ::2], gt[::2, ::2])      # what --hist-only writes at stride 2
            np.savez(hist / f'1_{t}_x.npz', hist=H.astype(np.int32), gt_digest=dg, classes=classes)
        base = dict(name='m', tau=0.4, grid_stride=2, split=dict(exclude_re=None))
        a = rt.load_method(dict(base, cache=str(full)))
        b = rt.load_method(dict(base, cache=str(hist)))
        assert a['stems'] == b['stems'] and a['gt'] == b['gt'], 'digests differ'
        assert np.array_equal(a['C'], b['C']), 'confusions differ'
    print('  hist-only cache == full cache: exact')


def main():
    unit_checks()
    hist_equivalence()
    ct, cs, deff, tr = coverage(14, 10, 0.0, 0.0, 60, 1)
    print(f'  no scene effect, S=14: coverage tile {ct:.2f} scene {cs:.2f} | median DEFF {deff:.2f} | true Δ {tr:.2f}')
    assert 0.6 <= deff <= 1.7, 'DEFF should be ~1 without a scene effect'
    for S in (7, 14, 20):
        ct, cs, deff, tr = coverage(S, 10, 0.5, 0.25, 80, 10 + S)
        print(f'  scene effect, S={S:2d}: coverage tile {ct:.2f} scene {cs:.2f} | median DEFF {deff:.1f} | true Δ {tr:.2f}')
        assert cs >= 0.88, f'scene-unit interval under-covers at S={S}'
        assert ct < cs - 0.15, 'the synthetic scene effect is too weak to show the phenomenon'
    print('G1 PASS')


if __name__ == '__main__':
    main()
