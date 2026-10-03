"""Synthetic tests for click_calibration.py. No real cache is read.

    python scripts/test_click_calibration.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import click_calibration as cc                            # noqa: E402
from tau_cv import per_tile_hists                         # noqa: E402
from tau_oracle import NBINS                              # noqa: E402

CLASSES = ['background', 'building', 'road', 'water', 'forest']
BG_IDX = 0


def make_cache(d, n_tiles=60, side=48, seed=0, names=None):
    """Tiles where each real class is miscalibrated DIFFERENTLY, so per-class
    thresholds genuinely differ from the published one."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    nc = len(CLASSES)
    # per class: correct pixels score high-ish, wrong ones spread; offsets differ
    shift = {1: 0.25, 2: -0.15, 3: 0.35, 4: -0.25}
    for i in range(n_tiles):
        gt = rng.integers(1, nc + 1, size=(side, side))            # mask values 1..nc
        pred = gt - 1
        flip = rng.random(gt.shape) < 0.35
        pred[flip] = rng.integers(0, nc, size=flip.sum())
        correct = pred == gt - 1
        conf = np.where(correct, rng.beta(5, 2, gt.shape), rng.beta(2, 4, gt.shape))
        for c, s in shift.items():
            m = pred == c
            conf[m] = np.clip(conf[m] + s, 0.001, 0.999)
        pred[pred == 0] = 0
        name = names[i] if names else f'tile{i:04d}'
        np.savez(d / f'{name}.npz', gt=gt.astype(np.uint8), pred=pred.astype(np.uint8),
                 conf=conf.astype(np.float16), classes=np.array(CLASSES))
    (d / '_meta.json').write_text(json.dumps({'bg_idx': BG_IDX}))
    return sorted(d.glob('*.npz'))


def test_allocate():
    N = np.array([0, 5, 1000, 3, 1000])
    m = cc.allocate_equal(N, 100)
    assert m.sum() == 100 and np.all(m <= N), m
    assert m[0] == 0 and m[1] == 5 and m[3] == 3, m
    m = cc.allocate_equal(N, 10 ** 6)
    assert np.array_equal(m, N), m                       # capped at what exists
    print('  ✅ allocation: sums to M, never exceeds a stratum, equal otherwise')


def test_sampling_unbiased():
    rng = np.random.default_rng(1)
    edges = cc.strata_edges(NBINS)
    col = np.zeros((3, NBINS), np.int64)
    col[1, 100:120] = 3000          # correct
    col[0, 100:120] = 1000          # wrong -> precision 0.75 in that stratum
    col[2, 150:160] = 4000          # wrong only
    fr = []
    for _ in range(200):
        m, k, N_s = cc.sample_clicks(col, 1, 400, 'strat', rng, edges)
        s = 100 * 20 // NBINS
        fr.append(k[s] / m[s])
    assert abs(np.mean(fr) - 0.75) < 0.01, np.mean(fr)
    m, k, N_s = cc.sample_clicks(col, 1, 400, 'unif', rng, edges)
    assert m.sum() == 400 and np.all(m <= N_s)
    print(f'  ✅ clicks are an unbiased draw (mean precision {np.mean(fr):.3f} vs 0.750); '
          f'uniform mode spends exactly M')


def test_curve_monotone():
    edges = cc.strata_edges(NBINS)
    m = np.array([10] * 20); m[5] = 0
    k = np.array([9, 1, 5, 2, 8, 0, 7, 3, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    N = np.full(20, 100)
    q = cc.curve_from_clicks(m, k, N, edges, NBINS)
    assert np.all(np.diff(q) >= -1e-12) and len(q) == NBINS
    print('  ✅ the click curve is non-decreasing, unclicked strata filled monotonically')


def test_law_matches_sweep():
    """Separability: q and K exact must reproduce the dense sweep."""
    with tempfile.TemporaryDirectory() as t:
        files = make_cache(Path(t) / 'c', n_tiles=40)
        PT = per_tile_hists(files, len(CLASSES), NBINS)
        rng = np.random.default_rng(0)
        folds, gid, sid = cc.make_folds(files, len(files), 5, rng)
        res, real, info = cc.run(PT, BG_IDX, len(CLASSES), 0.5, folds, gid, sid,
                                 0, 2, (50, 300, 100000), (10,), log=lambda *a: None)
    gate = max(info['gate'])
    assert gate <= 0.05, info['gate']
    d = np.mean(res['dense_all'])
    big = np.mean(res['click_strat_100000'])
    assert d > 0.5, f'synthetic should reward per-class tau, got {d:+.2f}'
    assert big >= 0.8 * d, (big, d)
    print(f'  ✅ gate G1: law with exact q, K equals the sweep (max |Δ| {gate:.3f}); '
          f'dense_all {d:+.2f}, clicks at M=1e5 {big:+.2f}, M=300 '
          f'{np.mean(res["click_strat_300"]):+.2f}, M=50 {np.mean(res["click_strat_50"]):+.2f}')


def tau_cv_fold_baselines(cache, extra):
    out = subprocess.run([sys.executable, str(HERE / 'tau_cv.py'), '--cache', str(cache),
                          '--tau', '0.5', '--objective', 'real', '--sizes', '10',
                          '--repeats', '2'] + extra, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return [float(x) for x in re.findall(r'fold \d+: ([\d.]+) ->', out.stdout)], \
        [float(x) for x in re.findall(r'fold \d+: [\d.]+ -> ([\d.]+)', out.stdout)]


def test_folds_match_tau_cv():
    """The partitions must be the recorded ones: compare against tau_cv itself."""
    names = [f'{cat}{j:02d}_area{j % 6}_x' for cat in ('beach', 'harbor', 'forest')
             for j in range(14)]
    with tempfile.TemporaryDirectory() as t:
        cache = Path(t) / 'c'
        files = make_cache(cache, n_tiles=len(names), names=names)
        PT = per_tile_hists(files, len(CLASSES), NBINS)
        for label, extra, g, s in [
                ('plain', [], None, None),
                ('group', ['--group-re', r'(area\d+)(?=_)'], r'(area\d+)(?=_)', None),
                ('stratify', ['--stratify-re', r'^([a-z]+)'], None, r'^([a-z]+)')]:
            want_b, want_f = tau_cv_fold_baselines(cache, extra)
            rng = np.random.default_rng(0)
            folds, gid, sid = cc.make_folds(files, len(files), 5, rng, g, s)
            res, _, info = cc.run(PT, BG_IDX, len(CLASSES), 0.5, folds, gid, sid, 0, 1,
                                  (50,), (10,), log=lambda *a: None)
            got_b = [round(x, 2) for x in info['base']]
            got_f = [round(b + d, 2) for b, d in zip(info['base'], res['dense_all'])]
            assert got_b == want_b, (label, got_b, want_b)
            assert got_f == want_f, (label, got_f, want_f)
            print(f'  ✅ {label:8s} folds identical to tau_cv.py: baselines {got_b}, '
                  f'dense fit {got_f}')


def test_sink():
    """DLRSD shape: no catch-all, discards go to an UNSCORED sink one past the list."""
    with tempfile.TemporaryDirectory() as t:
        files = make_cache(Path(t) / 'c', n_tiles=30)
        nc = len(CLASSES)
        PT = per_tile_hists(files, nc, NBINS)
        folds, gid, sid = cc.make_folds(files, len(files), 5, np.random.default_rng(0))
        res, _, info = cc.run(PT, nc, nc, 0.1, folds, gid, sid, 0, 1, (300,), (10,),
                              log=lambda *a: None)
    assert max(info['gate']) <= 0.05, info['gate']
    assert np.isfinite(res['click_strat_300']).all()
    print(f'  ✅ unscored sink (bg = {nc}): gate {max(info["gate"]):.3f}, '
          f'clicks {np.mean(res["click_strat_300"]):+.2f}')


if __name__ == '__main__':
    test_sink()
    test_allocate()
    test_sampling_unbiased()
    test_curve_monotone()
    test_law_matches_sweep()
    test_folds_match_tau_cv()
    print('\nALL PASS')
