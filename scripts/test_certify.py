"""Gate G1 for prereg/predict_certified_maps.md: the instrument behaves on data whose answer is known.

  iid        no tile or scene effect -> pixels really are exchangeable. Every arm
             must hold its nominal rate (PIX <= eps, TILE/SCENE <= delta+eps), +0.05 MC slack.
  clustered  a per-scene shift in the precision curve. SCENE must still hold; PIX is
             expected to break (that is the phenomenon the real test measures).

Plus unit checks of the statistics. Runs in ~1 minute on a laptop, no cache needed.

    python scripts/test_certify.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certify_test as ct  # noqa: E402

ALPHA, DELTA, EPS = 0.10, 0.20, 0.10


def synth(seed, scenes=20, tiles=10, px=20000, sigma_scene=0.0, sigma_tile=0.0, nb=ct.NBINS):
    """PT[t, gt, pred, bin] for 3 classes (0 = catch-all). Class c's correctness at a
    confidence bin follows a logistic curve shifted per scene / per tile."""
    rng = np.random.default_rng(seed)
    n = scenes * tiles
    PT = np.zeros((n, 3, 3, nb), np.int32)
    sid = np.repeat(np.arange(scenes), tiles)
    centre = (np.arange(nb) + 0.5) / nb
    base = {1: (-3.0, 7.0), 2: (-2.0, 5.0)}           # logit(q) = a + b * conf
    s_eff = rng.normal(0, sigma_scene, (scenes, 3))
    for t in range(n):
        t_eff = rng.normal(0, sigma_tile, 3)
        for c in (1, 2):
            a, b = base[c]
            m = rng.binomial(px, 0.4)
            conf = rng.beta(2.0, 2.0, m)
            bins = np.clip((conf * nb).astype(int), 0, nb - 1)
            cnt = np.bincount(bins, minlength=nb)
            q = 1 / (1 + np.exp(-(a + b * centre + s_eff[sid[t], c] + t_eff[c])))
            ok = rng.binomial(cnt, q)
            PT[t, c, c] += ok
            PT[t, 0, c] += cnt - ok
            PT[t, c, 0] += rng.binomial(cnt.sum(), 0.2) // nb      # some missed gt, spread thin
        PT[t, 0, 0] += rng.multinomial(px // 2, np.full(nb, 1 / nb))
    return PT, sid


def unit_checks():
    # Chernoff UCB brackets the truth and shrinks with n
    u_small = ct.kl_ucb(np.array([0.05]), np.array([100.0]), 0.1)[0]
    u_big = ct.kl_ucb(np.array([0.05]), np.array([1e6]), 0.1)[0]
    assert 0.05 < u_big < u_small < 0.2, (u_small, u_big)
    # it is a valid bound: coverage >= 1-eps on simulated binomials
    rng = np.random.default_rng(1)
    p, n = 0.08, 400
    ph = rng.binomial(n, p, 20000) / n
    cover = (ct.kl_ucb(ph, np.full(ph.shape, float(n)), 0.1) >= p).mean()
    assert cover >= 0.90, cover
    # exact binomial cdf
    cdf = ct.binom_cdf_table(11, 0.2)
    assert abs(cdf[0] - 0.8 ** 11) < 1e-12 and abs(cdf[-1] - 1) < 1e-12
    # fixed sequence: stops at the first failure from the top
    r = np.ones((2, 10), bool)
    r[0, 6] = False
    r[1, 9] = False
    assert list(ct.fixed_sequence(r)) == [7, 10]
    assert list(ct.fixed_sequence(np.ones((1, 10), bool))) == [0]
    # reduce_hists: N at edge 0 is every pixel predicted c; edge NBINS keeps nothing
    PT, _ = synth(0, scenes=2, tiles=2)
    N, TP, G, V, real = ct.reduce_hists(PT, 0)
    assert np.all(N[:, :, -1] == 0)
    assert np.all(N[:, 1, 0] == PT[:, :, 1, :].sum((1, 2)))
    assert np.all(TP[:, 2, 0] == PT[:, 2, 2, :].sum(1))
    assert real == [1, 2]
    print('  unit checks: ok')


def scenario(name, **kw):
    PT, sid = synth(7, **kw)
    res = ct.run(PT, sid, 0, ['bg', 'A', 'B'], ALPHA, DELTA, EPS, splits=200, holdout=0.2,
                 seed=0, fit_splits=0, progress=False)
    g = res['aggregate']
    print(f'  {name:9s} PIX V_pool {g["PIX.V_pool"]:.3f} (random {g["PIX_random.V_pool"]:.3f}) | '
          f'TILE V_tile {g["TILE.V_tile"]:.3f} | SCENE V_scene {g["SCENE.V_scene"]:.3f} | '
          f'certified PIX/TILE/SCENE {g["PIX.certified_frac"]:.2f}/{g["TILE.certified_frac"]:.2f}/'
          f'{g["SCENE.certified_frac"]:.2f}')
    return g


def main():
    unit_checks()
    slack = 0.05
    g = scenario('iid')
    assert g['PIX.V_pool'] <= EPS + slack, 'PIX is not valid even on exchangeable pixels'
    assert g['SCENE.V_scene'] <= DELTA + EPS + slack
    assert g['TILE.V_tile'] <= DELTA + EPS + slack
    assert g['SCENE.certified_frac'] > 0.5, 'SCENE certifies nothing even on easy data'
    g = scenario('clustered', sigma_scene=0.8)
    assert g['SCENE.V_scene'] <= DELTA + EPS + slack, 'SCENE broke under the shift it is built for'
    assert g['PIX.V_pool'] >= 0.30, 'the synthetic scene effect is too weak to show the phenomenon'
    print('G1 PASS')


if __name__ == '__main__':
    main()
