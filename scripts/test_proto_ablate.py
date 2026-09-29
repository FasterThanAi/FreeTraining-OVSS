"""Checks for proto_ablate.py on the synthetic sets of test_proto_head.py. CPU.

    python scripts/test_proto_ablate.py

1. Gate G1: the 'full' prototype set reproduces proto_head.analyse exactly (folds, subsample,
   alphas, rungs), both with random folds and with --group-re.
2. On informative features every arm gains, including the label-free one; on NULL features
   (tree and grass look identical) none of them does.
3. The pseudo-label prototypes read no label: corrupting every calibration label leaves them,
   and the label-free arm, unchanged.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_proto_head as tph                                         # noqa: E402


def ablate(feat, sep, out, td, ref, extra=()):
    r = subprocess.run([sys.executable, str(HERE / 'proto_ablate.py'), '--feat', str(feat),
                        '--sep', str(sep), '--out', str(out), '--tau', '0.1', '--alpha-fixed', '2',
                        '--subsample', '200', '--ref-json', str(ref),
                        '--json', str(td / 'ab.json'), *extra], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit('proto_ablate failed')
    return json.loads((td / 'ab.json').read_text()), r.stdout


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for extra, tag in (((), 'random folds'), (('--group-re', '^h[0-9]([0-9])'), 'group folds')):
            d = td / tag.replace(' ', '_')
            feat, sep, out = tph.build(d, True)
            tph.analyse(feat, sep, out, d, extra=extra)             # writes d/o.json
            j, so = ablate(feat, sep, out, d, d / 'o.json', extra)
            assert j['g1'] is True, so[-3000:]
            print(f'1. G1: full set reproduces proto_head analyse ({tag})   ok')
        R = j['R']
        gain = lambda k, b: np.mean(np.array(R[k]) - np.array(R[b]))
        assert gain('full|Ap', 'A') > 1.0 and gain('full|Cp', 'C') > 1.0
        assert gain('pseudo|Af', 'A') > 1.0, 'label-free arm should work on informative features'
        assert gain('n5_d0|Ap', 'A') > 0.5
        print(f"2a. informative: alone {gain('full|Ap', 'A'):+.2f}, label-free "
              f"{gain('pseudo|Af', 'A'):+.2f}, 5 tiles {gain('n5_d0|Ap', 'A'):+.2f}       ok")
        d = td / 'null'
        feat, sep, out = tph.build(d, False, seed=1)
        tph.analyse(feat, sep, out, d)
        jn, _ = ablate(feat, sep, out, d, d / 'o.json')
        Rn = jn['R']
        assert jn['g1'] is True
        for k, b in (('full|Ap', 'A'), ('full|Cp', 'C'), ('pseudo|Af', 'A')):
            assert np.mean(np.array(Rn[k]) - np.array(Rn[b])) < 0.5, (k, Rn[k], Rn[b])
        print('2b. null features: no arm gains                              ok')
        # 3. corrupt every calibration label: pseudo arm must not move, full must
        d = td / 'random_folds'
        feat = d / 'feat'
        before = json.loads((d / 'ab.json').read_text())
        for p in (feat / 'pixels').glob('*.npz'):
            z = dict(np.load(p))
            z['gt'] = (z['gt'] % 6) + 1
            np.savez(p, **z)
        after, _ = ablate(feat, d / 'sep', d / 'out', d, d / 'o.json')
        assert after['R']['pseudo|Af'] == before['R']['pseudo|Af']
        assert after['R']['full|Ap'] != before['R']['full|Ap']
        print('3. pseudo prototypes read no label (corrupted labels: identical)  ok')
    print('\nALL PASS')


if __name__ == '__main__':
    main()
