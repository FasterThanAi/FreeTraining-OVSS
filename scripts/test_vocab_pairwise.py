"""Synthetic tests for vocab_pairwise.py. No real cache is read.

    python scripts/test_vocab_pairwise.py
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vocab_pairwise as VP                                     # noqa: E402
from test_vocab_labelfree import scene, fire                    # noqa: E402
import test_vocab_labelfree as T                                # noqa: E402


def cache(d):
    """grass pool: vegetation (collides with tree), grass (exclusive), lawn (weak).
    Published grass = vegetation+lawn, so removals exist. tree pool: tree, wood (weak)."""
    T.RNG = np.random.default_rng(0)
    d.mkdir(parents=True)
    words = ['background', 'vegetation', 'grass', 'lawn', 'tree', 'wood']
    owner = [0, 1, 1, 1, 2, 2]
    for i, gt in enumerate(scene()):
        W = np.stack([fire(gt, [1], 0.1, 0.02), fire(gt, [2, 3], 0.85), fire(gt, [2], 0.85),
                      fire(gt, [2], 0.35), fire(gt, [3], 0.75), fire(gt, [3], 0.2)]
                     ).clip(0, 1).astype(np.float16)
        np.savez(d / f't{i:03d}.npz', words=W, gt=gt)
    pool = {'dataset': 'Synthetic', 'classes': ['background', 'grass', 'tree'], 'bg': 0,
            'tau': 0.3, 'recorded_eval': {'published': 0.0},
            'pool': {'background': ['background'], 'grass': ['vegetation', 'grass', 'lawn'],
                     'tree': ['tree', 'wood']},
            'reference_vocabularies': {'published': {
                'background': ['background'], 'grass': ['vegetation', 'lawn'], 'tree': ['tree']}}}
    pf = d / 'pool.json'
    pf.write_text(json.dumps(pool))
    (d / '_meta.json').write_text(json.dumps(dict(
        pool_file=str(pf), classes=pool['classes'], bg=0, tau=0.3, words=words, owner=owner)))


class A:
    pool = md = None
    px, limit = 1024, 0


def test_decisions():
    # grass pub {1,3}; pool {1,2,3}; tree pub {4}; pool {4,5}
    D = VP.decisions([[0], [1, 2, 3], [4, 5]], [(0,), (1, 3), (4,)])
    got = {(c, v) for c, _, _, v in D}
    want = {(1, (1,)), (1, (2,)), (1, (3,)), (1, (1, 2, 3)),
            (2, (5,)), (2, (4, 5))}
    assert got == want, got
    assert len(D) == len(got), 'duplicates scored twice'
    fam = {(c, v): f for c, f, _, v in D}
    assert fam[(1, (1,))] == 'replace' and fam[(1, (1, 2, 3))] == 'add'
    print(f'  ✅ decisions: {len(D)} unique (replace/add/remove deduplicated, published excluded)')


def test_stats():
    assert VP.sign_test_p(5, 5) == 1 / 32
    assert abs(VP.sign_test_p(0, 4) - 1.0) < 1e-12
    assert math.isnan(VP.sign_test_p(0, 0))
    assert abs(VP.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(VP.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    print('  ✅ sign test and Spearman')


def test_run():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / 'w'
        cache(d)
        a = A(); a.words = str(d)
        res, info = VP.run(a, log=lambda *x: None)
        text = VP.report(res, info, a)
    rows = {(r['cls'], r['new']): r for r in res['rows']}
    g = rows[('grass', 'grass')]
    assert g['dE'] > 0 and g['dmiou'] > 0, g        # dropping the colliding word helps, E sees it
    assert len(res['rows']) == 6
    assert res['real']['n'] == 3 and res['real']['k'] == 2, res['real']
    w = rows[('tree', 'wood')]          # known failure mode, stated in the prereg: a weak
    assert w['dE'] > 0 > w['dmiou'], w   # replacement cedes contested pixels and raises E
    assert 'grass' in res['one_step']['vocab'][1].split('+'), res['one_step']
    assert '| P6 |' in text and '| G0 |' in text
    print(f'  ✅ run: grass→grass ΔE {g["dE"]:+.4f}, ΔmIoU {g["dmiou"]:+.2f}; real-class agreement '
          f'{res["real"]["k"]}/{res["real"]["n"]}; one-step {res["base"]:.1f} → '
          f'{res["one_step"]["miou"]:.1f}; known failure reproduced (tree→wood ΔE {w["dE"]:+.3f}, '
          f'ΔmIoU {w["dmiou"]:+.2f})')


def test_predictions_gate_scope():
    """Only published/lowveg are gated; an ungated reference with a number does not fail G0."""
    res = dict(dataset='Potsdam', base=50.0, one_step=dict(miou=50.0), rows=[],
               gates={'published': dict(miou=57.9, recorded=57.83, ok=True),
                      'coninfer': dict(miou=10.0, recorded=None, ok=None)},
               real=dict(n=3, k=3, rate=100.0, p=0.125))
    P = {p[0]: p for p in VP.predictions(res)}
    assert P['G0'][3] is True
    assert P['P4 ⭐ out of sample'][3] is False and 'UNDERPOWERED' in P['P4 ⭐ out of sample'][2]
    print('  ✅ G0 scope, and an underpowered P4 is a fail, not a pass')


if __name__ == '__main__':
    test_decisions()
    test_stats()
    test_predictions_gate_scope()
    test_run()
    print('\nALL PASS')
