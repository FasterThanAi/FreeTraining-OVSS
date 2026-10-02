"""Synthetic tests for height_prior.py. CPU, ~10 s.  python scripts/test_height_prior.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import height_prior as hp                                              # noqa: E402

CLASSES = ['road', 'building', 'grass', 'tree', 'car', 'clutter']
BG = 5
HEIGHT = {0: 0.0, 1: 8.0, 2: 0.1, 3: 7.0, 4: 1.5, 5: 0.3}
GSD, A = 0.5, 1024


def make_area(rng, H=A):
    gt = np.zeros((H, A), np.int64)                               # road everywhere
    for c, n, size in ((2, 25, 120), (3, 25, 70), (1, 14, 70), (4, 40, 8), (5, 10, 30)):
        for _ in range(n):
            y, x = rng.integers(0, H - size), rng.integers(0, A - size)
            gt[y:y + size, x:x + size] = c
    yy, xx = np.mgrid[0:H, 0:A]
    dsm = 100 + 0.01 * xx + 0.005 * yy + rng.normal(0, 0.05, (H, A))
    for c, h in HEIGHT.items():
        dsm = dsm + (gt == c) * h
    # scores: right class 0.8 except grass/tree, which SAM 3 cannot tell apart
    S = np.full((6, H, A), 0.05, np.float32)
    np.put_along_axis(S, gt[None], 0.8, 0)
    gt_tree, gt_grass = gt == 3, gt == 2
    flip = rng.random((H, A)) < 0.5
    S[2][gt_tree & flip], S[3][gt_tree & flip] = 0.7, 0.4          # tree read as grass
    S[3][gt_grass & flip], S[2][gt_grass & flip] = 0.6, 0.45       # grass read as tree
    return gt, dsm.astype(np.float32), S


def build(tmp, n_areas=3, seed=0):
    rng = np.random.default_rng(seed)
    cache, dsm_dir = tmp / 'cache', tmp / 'dsm'
    cache.mkdir()
    dsm_dir.mkdir()
    truth = {}
    for k in range(n_areas):
        area = f'2_1{k}'
        H = 512 if k == n_areas - 1 else A          # the last source image is half height
        gt, dsm, S = make_area(rng, H)
        Image.fromarray(dsm, mode='F').save(dsm_dir / f'dsm_potsdam_02_1{k}.tif')
        Image.fromarray(np.zeros((8, 8), np.float32), mode='F').save(dsm_dir / f'other_{k}.tif')
        for y in range(0, H, 512):
            for x in (0, 512):
                stem = f'{area}_{x}_{y}_{x + 512}_{y + 512}'
                g = (gt[y:y + 512, x:x + 512] + 1).astype(np.uint8)
                g[:3, :3] = 0                                         # some ignore pixels
                np.savez(cache / f'{stem}.npz', logits=S[:, y:y + 512, x:x + 512].astype(np.float16),
                         gt=g, spres=np.ones((1, 6), np.float32))
                truth[stem] = (g, S[:, y:y + 512, x:x + 512].astype(np.float16).astype(np.float32))
    (cache / '_meta.json').write_text(json.dumps({'classes': CLASSES, 'bg_idx': BG}))
    return cache, dsm_dir, truth


def main():
    P, nb = hp.load_priors(HERE.parent / 'prereg' / 'height_priors.json')
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cache, dsm_dir, truth = build(tmp)
        files = sorted(dsm_dir.glob('dsm_potsdam_*.tif'))

        # 1. name matching, and refusal when ambiguous
        mp = hp.match_dsm(['2_10', '2_11', '2_12'], files)
        assert mp['2_11'].name == 'dsm_potsdam_02_11.tif', mp
        try:
            hp.match_dsm(['2_10'], files + [dsm_dir / 'dsm_potsdam_02_10_normalized_lastools.jpg'])
            raise AssertionError('ambiguous match accepted')
        except SystemExit:
            pass
        print('✓ DSM file matching (and refusal when ambiguous)')

        # 2. ground removal recovers object heights on a sloped terrain
        rng = np.random.default_rng(0)
        gt, dsm, _ = make_area(rng)
        h = hp.height_map(dsm, 'dsm', GSD, 25.0, 1.0, None)
        for c, want in ((1, 8.0), (3, 7.0), (0, 0.0)):
            got = float(np.median(h[gt == c]))
            assert abs(got - want) < 0.6, (c, got, want)
        print('✓ ground surface: building/tree/road heights recovered within 0.6 m on a slope')

        # 3. the run
        R = hp.run(cache, CLASSES, files, 'dsm', GSD, 25.0, 1.0, None, 0.1, BG, P, nb,
                   levers=(np.ones(6), np.full(6, 0.1)), log=lambda *_: None)
        nc = 6
        # arm A must equal an independent recomputation of the published rule
        ref = np.zeros((nc, nc), np.int64)
        for stem, (g, S) in truth.items():
            pred = S.argmax(0)
            pred[S.max(0) < 0.1] = BG
            m = g > 0
            ref += np.bincount(nc * (g[m].astype(int) - 1) + pred[m], minlength=nc * nc).reshape(nc, nc)
        A = sum(R['conf']['A'].values())
        assert (A == ref).all(), 'arm A is not the published rule'
        assert (sum(R['conf']['C'].values()) == ref).all(), 'unit levers must equal arm A'
        print('✓ arm A reproduces the published rule exactly (and unit levers == A)')

        miou = {k: hp.cp.miou(sum(v.values())) for k, v in R['conf'].items()}
        print('  ', {k: round(v, 2) for k, v in miou.items()})
        assert miou['A+O*'] > miou['A'] + 10, 'oracle prior must fix the grass/tree confusion'
        assert miou['A+L'] > miou['A'] + 10, 'frozen language prior must fix it on this world'
        assert miou['A+O'] > miou['A'] + 10, 'cross-fitted oracle must fix it'
        assert miou['A+Lx'] < miou['A+L'] - 5, 'wrong-height control must lose most of the gain'
        print('✓ priors fix the confusion; the WRONG-height control does not')

        # 3b. one source image only (smoke test) and source images of different sizes
        R1 = hp.run(cache, CLASSES, files, 'dsm', GSD, 25.0, 1.0, None, 0.1, BG, P, nb,
                    limit=1, log=lambda *_: None)
        assert R1['donor'] == {'2_10': None}
        m1 = {k: hp.cp.miou(sum(v.values())) for k, v in R1['conf'].items()}
        assert m1['A+Lx'] < m1['A+L'] - 5, m1
        print('✓ --limit 1 works (wrong heights = own map rotated 180°)')

        # 3c. nDSM given in unknown units: the scale is recovered WITHOUT labels
        rng2 = np.random.default_rng(3)
        _, dsm2, _ = make_area(rng2)
        h2 = hp.height_map(dsm2, 'dsm', GSD, 25.0, 1.0, None)
        nd = np.clip(np.round(h2 / 0.2), 0, 255).astype(np.float32)        # 0.2 m per unit
        s = hp.fit_ndsm_scale(dsm2, nd, 50)
        assert abs(s - 0.2) < 0.02, s
        nd_dir = tmp / 'ndsm'
        nd_dir.mkdir()
        for f in files:
            raw = hp.load_raster(f)
            hh = hp.height_map(raw, 'dsm', GSD, 25.0, 1.0, None)
            Image.fromarray(np.clip(np.round(hh / 0.2), 0, 255).astype(np.uint8)).save(
                nd_dir / (f.stem + '_normalized.png'))
        Rn = hp.run(cache, CLASSES, sorted(nd_dir.glob('*.png')), 'ndsm', GSD, 25.0, 'auto', None,
                    0.1, BG, P, nb, log=lambda *_: None, ref_files=files, g1_only=True)
        assert abs(Rn['ndsm_scale'] - 0.2) < 0.02 and Rn['conf'] == {}
        assert hp.gate(Rn, CLASSES, P, BG) == []
        text, _ = hp.report(Rn, CLASSES, BG, P, 0.1)
        assert 'G1' in text and 'The arms' not in text
        print(f"✓ nDSM scale recovered without labels ({Rn['ndsm_scale']:.3f} vs 0.200); "
              '--g1-only evaluates no arm')

        # 3d. an old cache without the _meta.json sidecar
        old = tmp / 'oldcache'
        old.mkdir()
        np.savez(old / '2_10_0_0_512_512.npz', logits=np.zeros((6, 4, 4), np.float16),
                 gt=np.zeros((4, 4), np.uint8), classes=np.array(CLASSES))
        assert hp.cache_meta(old, 5) == (CLASSES, 5)
        for bad in (None, 9):
            try:
                hp.cache_meta(old, bad)
                raise AssertionError(f'accepted bg_idx {bad}')
            except SystemExit:
                pass
        assert hp.cache_meta(cache) == (CLASSES, BG)
        print('✓ a cache without _meta.json: classes from the tiles, --bg-idx required')

        # 3f. an nDSM whose ground is coded as 10, not 0 (Potsdam lastools): zero recovered
        Rz = hp.run(cache, CLASSES, sorted(nd_dir.glob('*.png')), 'ndsm', GSD, 25.0, 0.2, None,
                    0.1, BG, P, nb, log=lambda *_: None, g1_only=True)
        assert all(v <= 1 for v in Rz['zeros'].values()), Rz['zeros']      # ground 0-0.2 m
        z10 = tmp / 'ndsm10'
        z10.mkdir()
        for f in sorted(nd_dir.glob('*.png')):
            a = np.array(Image.open(f)).astype(np.int32)
            Image.fromarray(np.clip(a + 10, 0, 255).astype(np.uint8)).save(z10 / f.name)
        R10 = hp.run(cache, CLASSES, sorted(z10.glob('*.png')), 'ndsm', GSD, 25.0, 0.2, None,
                     0.1, BG, P, nb, log=lambda *_: None, g1_only=True)
        assert all(10 <= v <= 11 for v in R10['zeros'].values()), R10['zeros']
        a = np.full((100, 100), 10.0, np.float32)
        a[:5] = 0                                   # 5% no-data zeros, as in Potsdam 5_13
        a[50:60, 50:60] = 80
        assert hp.ndsm_zero(a) == 10.0
        h = hp.height_map(a, 'ndsm', GSD, 25.0, 0.1, None, 10.0)
        assert np.isnan(h[:5]).all() and np.allclose(h[55, 55], 7.0) and h[20, 20] == 0
        assert hp.gate(R10, CLASSES, P, BG) == []
        Rbad = hp.run(cache, CLASSES, sorted(z10.glob('*.png')), 'ndsm', GSD, 25.0, 0.2, None,
                      0.1, BG, P, nb, log=lambda *_: None, g1_only=True, zero_mode='0')
        assert hp.gate(Rbad, CLASSES, P, BG), 'road at 2 m must fail G1 without the zero fix'
        print('✓ nDSM ground code recovered without labels (0 and 10); without it G1 fails')

        # 3e. a raster one column short of its image (Potsdam 03_13) is padded; 3 short stops
        r, note = hp.fit_shape(np.ones((10, 9), np.float32), (10, 10), 'x')
        assert r.shape == (10, 10) and np.isnan(r[:, 9]).all() and note
        assert hp.to_bins(hp.height_map(r, 'ndsm', GSD, 25.0, 1.0, None), 0.25, 240)[0, 9] == hp.INVALID
        try:
            hp.fit_shape(np.ones((10, 7), np.float32), (10, 10), 'x')
            raise AssertionError('a 3-px mismatch was accepted')
        except SystemExit:
            pass
        assert abs(hp.fit_ndsm_scale(dsm2[:, :-1], nd, 50) - 0.2) < 0.02
        print('✓ a 1-px short raster is padded with no-height; a 3-px mismatch stops the run')

        # 4. gate: physically sane heights pass; mis-scaled ones fail
        assert hp.gate(R, CLASSES, P, BG) == []
        R2 = hp.run(cache, CLASSES, files, 'ndsm', GSD, 25.0, 0.0, None, 0.1, BG, P, nb,
                    log=lambda *_: None)
        assert hp.gate(R2, CLASSES, P, BG), 'gate must fail on flat (mis-scaled) heights'
        print('✓ G1 passes on aligned heights and fails on mis-scaled ones')

        # 5. AUCs and report render
        text, res = hp.report(R, CLASSES, BG, P, 0.1)
        assert '| grass / tree |' in text
        assert hp.auc_from_hist(np.array([0, 0, 5]), np.array([5, 0, 0])) == 1.0
        assert hp.auc_from_hist(np.array([1, 1]), np.array([1, 1])) == 0.5
        print('✓ AUC from histograms, report renders')

        # 6. levers config parsing
        cfg = tmp / 'cfg.py'
        cfg.write_text("model = dict(\n    class_scale=[1.0, 2.0, 0.5, 4.0, 0.2, 1.1],\n"
                       "    prob_thd=[0.1, 0.2, 0.3, 0.1, 0.0, 0.1],\n)\n")
        w, t = hp.parse_levers(cfg, 6)
        assert w[3] == 4.0 and t[2] == 0.3
        print('✓ levers config parsed')

        # 7. unknown class names get a uniform (uninformative) prior
        L, used = hp.lang_logp(['zebra crossing', 'tree,forest'], P, nb)
        assert np.allclose(L[0], L[0][0]) and 'tree' in used[1]
        print('✓ unknown class -> uniform prior; synonyms resolved')
    print('\nALL PASS')


if __name__ == '__main__':
    main()
