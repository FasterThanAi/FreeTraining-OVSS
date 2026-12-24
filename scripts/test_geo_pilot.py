"""Gate for geo_pilot.py: the region test is calibrated on data whose answer is known.

  * no region effect          -> p is not systematically small (false-positive rate <= ~0.10)
  * an injected region effect -> p < 0.05 in most draws (power)
  * class mix alone           -> regions that merely contain harder classes are NOT flagged
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo_pilot as gp  # noqa: E402

NC, REAL = 4, [1, 2, 3]       # class 0 = catch-all


def synth(rng, G=40, T=5, sig_region=0.0, mix=False, px=20000):
    n = G * T
    rid = np.repeat(np.arange(G), T)
    base = np.array([0.0, 1.5, 0.3, -0.5])            # class difficulty (logit of being right)
    u = rng.normal(0, sig_region, G)                    # region effect, shared by its classes
    C = np.zeros((n, NC, NC), np.int64)
    for t in range(n):
        g = rid[t]
        # mix=True: half the regions hold mostly the hardest class, half the easiest
        p = ([0.3, 0.05, 0.05, 0.6] if g % 2 else [0.3, 0.6, 0.05, 0.05]) if mix else [0.3, 0.25, 0.25, 0.2]
        gtc = rng.multinomial(px, p)
        for c in range(NC):
            lg = base[c] + (u[g] if c else 0.0) + rng.normal(0, 0.15)
            ok = rng.binomial(gtc[c], 1 / (1 + np.exp(-lg)))
            C[t, c, c] += ok
            C[t, c, 0 if c else 1] += gtc[c] - ok
    return C, rid


def rate(sig, mix, reps, seed):
    rng = np.random.default_rng(seed)
    ps = [gp.analyse(*synth(rng, sig_region=sig, mix=mix), REAL, min_px=500, draws=300, seed=1)['p']
          for _ in range(reps)]
    return float(np.mean(np.array(ps) < 0.05))


def main():
    fp = rate(0.0, False, 40, 0)
    print(f'  no region effect: P(p < 0.05) = {fp:.2f}')
    assert fp <= 0.12, 'false-positive rate too high'
    fpm = rate(0.0, True, 40, 1)
    print(f'  class mix only:   P(p < 0.05) = {fpm:.2f}')
    assert fpm <= 0.12, 'regions flagged merely for containing harder classes'
    pw = rate(0.4, False, 30, 2)
    print(f'  region effect:    P(p < 0.05) = {pw:.2f}')
    assert pw >= 0.8, 'no power against a real region effect'
    print('G-SYNTH PASS')


if __name__ == '__main__':
    main()
