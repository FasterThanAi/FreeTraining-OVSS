"""Gate for context_spill.py on synthetic scenes whose answer is known.

Six source images of 2048², 256-px blocks; each image is dominated by one class, so rich and poor
surrounds exist for every class. A fake segmentor decodes the class from the red channel and:

  null      scores depend on each pixel alone                  -> no spillover, KILL fires
  presence  S_pres(c) = clip(2 * frame share of c)             -> spillover, presence-mediated (P5)
  dense     every pixel's score for c gets + frame share of c  -> spillover, NOT presence-mediated
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_spill as cs  # noqa: E402

NC, BG, REAL, W, T = 6, 5, [0, 1, 2, 3, 4], 1024, 512
NAMES = ['road', 'building', 'grass', 'tree', 'car', 'clutter']


def scene(rng, n_areas=6, size=2048, blk=256):
    img, gt = {}, {}
    for a in range(n_areas):
        nb = size // blk
        dom = a % NC
        cls = np.where(rng.random((nb, nb)) < 0.6, dom, rng.integers(0, NC, (nb, nb)))
        g = np.kron(cls, np.ones((blk, blk), int))
        im = np.zeros((size, size, 3), np.uint8)
        im[..., 0] = 40 * g
        im[..., 1] = rng.integers(0, 30, (size, size))
        im[..., 2] = 200
        img[f'area{a}'], gt[f'area{a}'] = im, g
    return img, gt


def fake(mode):
    def infer(fr):
        yy, xx = np.mgrid[0:fr.shape[0], 0:fr.shape[1]]           # frames are 1024², the tile-alone arm 512²
        noise = 0.01 * (((yy * 7919 + xx * 104729) % 1000) / 1000.0)
        m = np.clip(np.rint(fr[..., 0] / 40.0), 0, NC - 1).astype(int)
        frac = np.bincount(m.ravel(), minlength=NC) / m.size
        if mode == 'dense':
            fused = np.stack([np.where(m == c, 0.6, 0.35) + frac[c] for c in range(NC)]) + noise
            pres = np.ones(NC, np.float32)
        else:
            fused = np.stack([np.where(m == c, 0.8, 0.3) for c in range(NC)]) + noise
            pres = (np.clip(2 * frac, 0.05, 1.0) if mode == 'presence' else np.ones(NC)).astype(np.float32)
        if mode == 'lowres' and fr.shape[0] > T:     # a frame larger than the tile loses detail
            fused = np.where(((yy // 8 + xx // 8) % 3 == 0)[None], np.roll(fused, 1, axis=0), fused)
        fused = fused.astype(np.float32)
        pred = cs.decide(fused, pres, np.arange(NC), NC, np.float32(0.1), BG)
        return pred, fused, pres
    return infer


def run(mode, img, gt):
    boxes, hw = {}, {}
    for a in img:
        hw[a] = img[a].shape[:2]
        for y0 in range(0, 2048, T):
            for x0 in range(0, 2048, T):
                boxes[f'{a}_{x0}_{y0}_{x0 + T}_{y0 + T}'] = (a, (x0, y0, x0 + T, y0 + T))
    inner = cs.interior(boxes, hw, W, T, T)
    assert len(inner) == 6 * 4, len(inner)                      # x0, y0 in {512, 1024}
    tiles = cs.sample_tiles(inner, boxes, 4, 0)
    crop = lambda s, arr: arr[boxes[s][0]][boxes[s][1][1]:boxes[s][1][3], boxes[s][1][0]:boxes[s][1][2]]  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        cs.process(tiles, boxes, lambda a: img[a], gt, lambda s: crop(s, img), lambda s: crop(s, gt),
                   fake(mode), REAL, NC, np.float32(0.1), BG, np.arange(NC), W, 512, 10, 0.01, 128, 0, out,
                   lambda *_: None)
        recs = cs.load_records(out / 'tiles')
        import json
        from argparse import Namespace
        (out / 'meta.json').write_text(json.dumps(dict(classes=NAMES, real=REAL, window=W, tau=0.1,
                                                       n_tiles=len(tiles))))
        import contextlib
        import io
        for sc in ('pilot', 'vaihingen'):                # the report path itself, both scorecards
            with contextlib.redirect_stdout(io.StringIO()):
                cs.cmd_report(Namespace(out=str(out), md=str(out / f'{sc}.md'), json=str(out / f'{sc}.json'),
                                        scorecard=sc, title='synthetic'))
        vj = json.loads((out / 'vaihingen.json').read_text())
    assert len(recs) == len(tiles)
    an = cs.analyse(recs, REAL, NAMES)
    P, branch = cs.score(an)
    ok = {k: ok for k, _, _, ok in P}
    ok.update({'v_' + d['k']: d['ok'] for d in vj['predictions']})
    return an, ok, branch


def compare_check(img, gt):
    """thin keeps the unthinned surrounds; the a/c arms and `compare` run; a pixel-local CLIP fake
    shows zero spillover against a presence-mediated SAM 3 fake on identical tiles."""
    import json
    import contextlib
    import io
    from argparse import Namespace
    boxes, hw = {}, {}
    for a in img:
        hw[a] = img[a].shape[:2]
        for y0 in range(0, 2048, T):
            for x0 in range(0, 2048, T):
                boxes[f'{a}_{x0}_{y0}_{x0 + T}_{y0 + T}'] = (a, (x0, y0, x0 + T, y0 + T))
    tiles = cs.sample_tiles(cs.interior(boxes, hw, W, T, T), boxes, 4, 0)
    crop = lambda s, arr: arr[boxes[s][0]][boxes[s][1][1]:boxes[s][1][3], boxes[s][1][0]:boxes[s][1][2]]  # noqa: E731
    go = lambda mode, out, arms, thin: cs.process(  # noqa: E731
        tiles, boxes, lambda a: img[a], gt, lambda s: crop(s, img), lambda s: crop(s, gt), fake(mode), REAL, NC,
        np.float32(0.1), BG, np.arange(NC), W, 512, 10, 0.01, 128, 0, out, lambda *_: None, arms=arms, thin=thin)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        go('presence', d / 's_full', ('spill',), 1)
        go('presence', d / 's_thin', ('spill',), 2)
        full = {r['stem']: r for r in cs.load_records(d / 's_full' / 'tiles')}
        thin = cs.load_records(d / 's_thin' / 'tiles')
        assert len(thin) == len(range(0, len(tiles), 2))
        for r in thin:                                  # same surrounds -> identical confusions
            for a, c in r['conf'].items():
                assert (c == full[r['stem']]['conf'][a]).all(), (r['stem'], a)
        # --only / --save-masks: the named tiles alone, with their recorded surrounds, plus saved predictions
        pick = [tiles[0], tiles[2]]
        cs.process(tiles, boxes, lambda a: img[a], gt, lambda s: crop(s, img), lambda s: crop(s, gt), fake('presence'),
                   REAL, NC, np.float32(0.1), BG, np.arange(NC), W, 512, 10, 0.01, 128, 0, d / 's_only',
                   lambda *_: None, arms=('spill', 'a', 'c'), thin=1, only=pick, save_masks=True)
        got = cs.load_records(d / 's_only' / 'tiles')
        assert sorted(r['stem'] for r in got) == sorted(pick)
        for r in got:
            for a, c in r['conf'].items():
                if a in full[r['stem']]['conf']:
                    assert (c == full[r['stem']]['conf'][a]).all(), (r['stem'], a)
            z = np.load(d / 's_only' / 'masks' / f'{r["stem"]}.npz')
            g = crop(r['stem'], gt)
            for a in ('a', 'c', f'H{REAL[0]}'):
                pr = z[f'pred__{a}']
                assert pr.shape == g.shape
                C = cs.cp.confusion(np.where(g < 0, NC, g), pr.astype(np.int64), NC)
                assert (C == r['conf'][a]).all(), a       # the saved mask IS the scored prediction
            assert z['frame__c'].shape[:2] == (W, W)
        try:
            cs.process(tiles, boxes, lambda a: img[a], gt, lambda s: crop(s, img), lambda s: crop(s, gt),
                       fake('presence'), REAL, NC, np.float32(0.1), BG, np.arange(NC), W, 512, 10, 0.01, 128, 0,
                       d / 's_bad', lambda *_: None, arms=('spill',), thin=2, only=[tiles[1]])
            raise AssertionError('--only on a tile outside the thinned sample must stop')
        except SystemExit:
            pass
        go('presence', d / 's_ac', ('a', 'c'), 2)
        go('null', d / 'clip', ('spill', 'a', 'c'), 2)
        (d / 'clip' / 'meta.json').write_text(json.dumps(dict(classes=NAMES, real=REAL, n_tiles=len(thin))))
        with contextlib.redirect_stdout(io.StringIO()):
            cs.cmd_compare(Namespace(sam3=[str(d / 's_full'), str(d / 's_ac')], clip=str(d / 'clip'),
                                     md=str(d / 'cmp.md'), json=str(d / 'cmp.json')))
        cj = json.loads((d / 'cmp.json').read_text())
    an = cj['analysis']
    ok = {x['k']: x['ok'] for x in cj['predictions']}
    assert ok['G'] and ok['G3'], ok
    for n, c in an['classes'].items():
        assert c['spill_C'][0] == 0 and abs(c['diff'][0] - c['spill_S'][0]) < 1e-9, (n, c)
    print('  --only/--save-masks: named tiles reproduce their records; saved masks are the scored predictions')
    print(f'  thin + compare: surrounds identical; CLIP-null S_k 0 vs SAM 3 '
          f'{ {n: round(c["spill_S"][0], 1) for n, c in an["classes"].items()} }; '
          f'context c−f SAM 3 {an["ctx_S"][0]:+.2f}, null {an["ctx_C"][0]:+.2f}')


def family_check(img, gt):
    """`family`: three extra pipelines on the same tiles; G0 against synthetic recorded caches.
    A presence-mediated pipeline must spill (F3), a pixel-local one must not (F4), a correct cache
    must pass G0 exactly and a corrupted one must fail it."""
    import json
    import contextlib
    import io
    from argparse import Namespace
    boxes, hw = {}, {}
    for a in img:
        hw[a] = img[a].shape[:2]
        for y0 in range(0, 2048, T):
            for x0 in range(0, 2048, T):
                boxes[f'{a}_{x0}_{y0}_{x0 + T}_{y0 + T}'] = (a, (x0, y0, x0 + T, y0 + T))
    tiles = cs.sample_tiles(cs.interior(boxes, hw, W, T, T), boxes, 4, 0)
    crop = lambda s, arr: arr[boxes[s][0]][boxes[s][1][1]:boxes[s][1][3], boxes[s][1][0]:boxes[s][1][2]]  # noqa: E731
    go = lambda mode, out, arms, thin, ab=None: cs.process(  # noqa: E731
        tiles, boxes, lambda a: img[a], gt, lambda s: crop(s, img), lambda s: crop(s, gt), fake(mode), REAL, NC,
        np.float32(0.1), BG, np.arange(NC), W, 512, 10, 0.01, 128, 0, out, lambda *_: None, arms=arms, thin=thin,
        infer_ab=None if ab is None else (lambda s: fake(ab)(bump(crop(s, img)))))

    def bump(tile):                    # 'what the batch-mates change': a stripe decoded as another class
        t2 = tile.copy()
        t2[:, :96, 0] = (t2[:, :96, 0].astype(int) + 40) % 240
        return t2
    n_thin = len(range(0, len(tiles), 2))

    def meta(d, n):
        (d / 'meta.json').write_text(json.dumps(dict(classes=NAMES, real=REAL, bg=BG, tau=0.1, n_tiles=n)))

    def cache(d, mode, corrupt=False, pre=lambda x: x):
        d.mkdir(parents=True)
        for st in tiles:
            pred, fused, pres = fake(mode)(pre(crop(st, img)))
            sc = fused * pres[:, None, None]
            p, c = sc.argmax(0), sc.max(0)
            if corrupt:
                p = (p + 1) % NC
            np.savez_compressed(d / f'{st}.npz', conf=c.astype(np.float16), pred=p.astype(np.uint8),
                                gt=(crop(st, gt) + 1).astype(np.uint8))
        (d / '_meta.json').write_text(json.dumps(dict(bg_idx=BG, stride=1)))

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        go('presence', d / 's_full', ('spill',), 1)
        go('presence', d / 's_ac', ('a', 'c'), 2)
        meta(d / 's_full', len(tiles))
        for n, mode in (('segov', 'null'), ('proc', 'presence')):
            go(mode, d / n, ('spill', 'a', 'c'), 2)
            meta(d / n, n_thin)
        # ConInfer as measured (A1): alone it is pixel-local, inside its recorded batch it is the same
        # model on a perturbed tile, and its cache was made in batches. G0 must be read on 'ab', not on 'a'.
        go('null', d / 'cin', ('spill', 'a', 'c', 'ab'), 2, ab='null')
        meta(d / 'cin', n_thin)
        cache(d / 'ref_s3', 'presence')
        cache(d / 'ref_cin', 'null', pre=bump)
        cache(d / 'ref_proc', 'presence')
        cache(d / 'ref_bad', 'presence', corrupt=True)
        res = {}
        for lab, proc_ref in (('good', 'ref_proc'), ('bad', 'ref_bad')):
            with contextlib.redirect_stdout(io.StringIO()):
                cs.cmd_family(Namespace(
                    sam3=[str(d / 's_full'), str(d / 's_ac')],
                    pipe=[f'SegEarth-OV={d / "segov"}', f'ConInfer={d / "cin"}', f'ProC-SAM3={d / "proc"}'],
                    ref=[f'SAM 3={d / "ref_s3"}', f'ConInfer={d / "ref_cin"}', f'ProC-SAM3={d / proc_ref}'],
                    new_re='coninfer|proc', md=str(d / f'{lab}.md'), json=str(d / f'{lab}.json')))
            res[lab] = json.loads((d / f'{lab}.json').read_text())
            res[f'{lab}_md'] = (d / f'{lab}.md').read_text()
        with contextlib.redirect_stdout(io.StringIO()):     # the Vaihingen scorecard on the same runs
            cs.cmd_family(Namespace(
                sam3=[str(d / 's_full'), str(d / 's_ac')],
                pipe=[f'SegEarth-OV={d / "segov"}', f'ConInfer={d / "cin"}', f'ProC-SAM3={d / "proc"}'],
                ref=[f'SAM 3={d / "ref_s3"}', f'ConInfer={d / "ref_cin"}', f'ProC-SAM3={d / "ref_proc"}'],
                new_re='coninfer|proc', scorecard='vaihingen', dataset='Vaihingen',
                md=str(d / 'vf.md'), json=str(d / 'vf.json')))
        res['vf'] = json.loads((d / 'vf.json').read_text())
        res['vf_md'] = (d / 'vf.md').read_text()
    ok = {x['k']: x['ok'] for x in res['good']['predictions']}
    pipes = res['good']['analysis']['pipes']
    for t in ('SAM 3', 'ConInfer', 'ProC-SAM3'):
        assert pipes[t]['g0'] is not None and abs(pipes[t]['g0']['delta']) < 1e-9, (t, pipes[t]['g0'])
    assert pipes['SegEarth-OV']['g0'] is None
    cin = pipes['ConInfer']
    assert cin['g0']['arm'] == 'ab' and 'batch_effect' in cin, cin['g0']
    assert abs(cin['miou']['a'] - cin['g0']['ref']) > 1e-3, cin['miou']   # G0 on 'a' would have failed
    assert 'Batch dependence' in (d_md := res['good_md'])
    assert ok['G'] and ok['G3'] and ok['G0'], ok
    pos = lambda c: c[0] >= 0.25 and c[2] > 0  # noqa: E731
    sp = pipes['ProC-SAM3']['spill']
    assert ok['F3'] == (pos(sp['grass']) and pos(sp['building'])), (ok, sp)   # F3 follows its own rule
    assert all(c[0] > 0 for c in sp.values())                  # presence-mediated: every class spills
    assert all(c[0] == 0 for c in pipes['ConInfer']['spill'].values()) and not ok['F4']  # pixel-local: none
    assert abs(pipes['ConInfer']['ctx_ca'][0]) < 1e-9          # pixel-local: no context effect at all
    vf = {x['k']: x['ok'] for x in res['vf']['predictions']}
    assert set(vf) == {'G', 'G3', 'G0', 'VF1', 'VF2', 'VF3', 'VF4', 'VF5', 'VF6'}, vf
    assert vf['VF3'] == ok['F3'] and not vf['VF4']             # same rule as F3; pixel-local ConInfer: no contrast
    assert 'Vaihingen tiles' in res['vf_md'] and 'Potsdam tiles' not in res['vf_md'] and '**F1**' not in res['vf_md']
    bad = {x['k']: x['ok'] for x in res['bad']['predictions']}
    assert not bad['G0'] and not bad['F3'], bad                # a wrong model is caught and not read
    print(f'  family: G0 exact on matching caches, caught a corrupted one '
          f'(Δ {res["bad"]["analysis"]["pipes"]["ProC-SAM3"]["g0"]["delta"]:+.1f}); '
          f'F3 presence spills, F4 pixel-local does not; batch-made cache read on arm ab '
          f'(a {cin["miou"]["a"]:.2f}, ab {cin["miou"]["ab"]:.2f}, cache {cin["g0"]["ref"]:.2f})')


def rescale_check(img, gt):
    """`rescale`: a run with arms a,f,c against a recorded spill,a,c run. Identical models: arm a identical (G-a),
    every contrast 0. A recorded run whose large frames were degraded: R2 sees the recovery, R1 does not fire."""
    import json
    import contextlib
    import io
    from argparse import Namespace
    boxes, hw = {}, {}
    for a in img:
        hw[a] = img[a].shape[:2]
        for y0 in range(0, 2048, T):
            for x0 in range(0, 2048, T):
                boxes[f'{a}_{x0}_{y0}_{x0 + T}_{y0 + T}'] = (a, (x0, y0, x0 + T, y0 + T))
    tiles = cs.sample_tiles(cs.interior(boxes, hw, W, T, T), boxes, 4, 0)
    crop = lambda s, arr: arr[boxes[s][0]][boxes[s][1][1]:boxes[s][1][3], boxes[s][1][0]:boxes[s][1][2]]  # noqa: E731
    go = lambda mode, out, arms: cs.process(  # noqa: E731
        tiles, boxes, lambda a: img[a], gt, lambda s: crop(s, img), lambda s: crop(s, gt), fake(mode), REAL, NC,
        np.float32(0.1), BG, np.arange(NC), W, 512, 10, 0.01, 128, 0, out, lambda *_: None, arms=arms, thin=2)
    res = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        n = len(range(0, len(tiles), 2))
        for nm, mode, arms in (('new', 'null', ('a', 'f', 'c')), ('old', 'null', ('spill', 'a', 'c')),
                               ('old_lr', 'lowres', ('spill', 'a', 'c'))):
            go(mode, d / nm, arms)
            (d / nm / 'meta.json').write_text(json.dumps(dict(classes=NAMES, real=REAL, n_tiles=n, resize_factor=0.875)))
            assert all(set(r['conf']) >= {'a', 'f', 'c'} for r in cs.load_records(d / nm / 'tiles')), nm
        import shutil
        shutil.copytree(d / 'new', d / 'other')               # one tile's arm a altered: a different model
        f0 = sorted((d / 'other' / 'tiles').glob('*.npz'))[0]
        z = dict(np.load(f0))
        z['conf__a'] = z['conf__a'].copy()
        z['conf__a'][0, 0] += 1
        np.savez(f0, **z)
        with contextlib.redirect_stdout(io.StringIO()):
            cs.cmd_rescale(Namespace(new=str(d / 'new'), old=str(d / 'old'), dataset='vaihingen', check_a=True,
                                     md='', json=None))          # the early stop passes on identical models
            try:
                cs.cmd_rescale(Namespace(new=str(d / 'other'), old=str(d / 'old'), dataset='vaihingen',
                                         check_a=True, md='', json=None))
                raise AssertionError('early G-a check missed a different model')
            except SystemExit:
                pass
        for lab, old, ds, sc in (('same', 'old', 'vaihingen', 'segearth-ov'), ('lr', 'old_lr', 'vaihingen', 'segearth-ov'),
                                 ('pots', 'old', 'potsdam', 'segearth-ov'), ('cin_v', 'old_lr', 'vaihingen', 'coninfer'),
                                 ('cin_p', 'old', 'potsdam', 'coninfer')):
            with contextlib.redirect_stdout(io.StringIO()):
                cs.cmd_rescale(Namespace(new=str(d / 'new'), old=str(d / old), dataset=ds, scorecard=sc,
                                         md=str(d / f'{lab}.md'), json=str(d / f'{lab}.json')))
            res[lab] = json.loads((d / f'{lab}.json').read_text())
            res[lab]['md'] = (d / f'{lab}.md').read_text()
    assert res['cin_v']['md'].startswith('# ConInfer') and 'predict_coninfer_rescale' in res['cin_v']['md']
    assert res['same']['md'].startswith('# SegEarth-OV')
    ok = {lab: {x['k']: x['ok'] for x in r['predictions']} for lab, r in res.items()}
    same = res['same']['analysis']
    assert same['a_mismatch'] == 0 and ok['same']['G-a'] and ok['same']['G'], ok['same']
    assert all(abs(same[k][0]) < 1e-9 for k in ('c_rs_448', 'f_rs_448', 'c_rs_a', 'f_rs_a')), same
    assert not ok['same']['R1'] and not ok['same']['R2'] and ok['same']['R3']
    lr = res['lr']['analysis']
    assert lr['a_mismatch'] == 0 and lr['c_rs_448'][0] > 0 and ok['lr']['R2'] and not ok['lr']['R1'], (lr, ok['lr'])
    assert 'R1 ⛔ R3 ✅' in res['lr']['branch'], res['lr']['branch']
    assert set(ok['pots']) == {'G', 'G-a', 'G-t', 'R4', 'R5'} and not ok['pots']['R4']
    assert set(ok['cin_v']) == {'G', 'G-a', 'G-t', 'Q1', 'Q3', 'Q4'} and ok['cin_v']['Q3'] and not ok['cin_v']['Q1']
    assert set(ok['cin_p']) == {'G', 'G-a', 'G-t', 'Q2'} and not ok['cin_p']['Q2']
    print(f'  rescale: arm a identical (G-a), identical models give 0 everywhere; a run degraded on large '
          f'frames is caught by R2 (c_rs − c_448 {lr["c_rs_448"][0]:+.2f}) without R1 firing')


def dino_check():
    """prereg/predict_coninfer_rescale.md A1: ConInfer's DINO transform gets the same factor; bit-identical on a tile."""
    import torch
    from types import SimpleNamespace
    from torchvision import transforms as T
    from PIL import Image as PImage
    mk = lambda: T.Compose([T.ToTensor(), T.Resize((448, 448), antialias=True),  # noqa: E731
                            T.Normalize(mean=(0.43, 0.411, 0.296), std=(0.213, 0.156, 0.143))])
    old_step = dict(type='Resize', scale=(448, 448), keep_ratio=False)
    m = SimpleNamespace(dino_transform=mk())
    ref = mk()
    rng = np.random.default_rng(3)
    tile = PImage.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))
    win = PImage.fromarray(rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8))
    cs.rescale_dino(m, None, 0.875, old_step)
    assert torch.equal(m.dino_transform(tile), ref(tile)), 'tile must be bit-identical to the published DINO input'
    assert tuple(m.dino_transform(win).shape) == (3, 896, 896)
    assert tuple(ref(win).shape) == (3, 448, 448)
    cs.rescale_dino(m, None, 0.875, old_step)              # idempotent
    for bad in (dict(type='Resize', scale=(512, 512), keep_ratio=False),
                dict(type='Resize', scale=(448, 448), keep_ratio=True)):
        try:
            cs.rescale_dino(SimpleNamespace(dino_transform=mk()), None, 0.875, bad)
            raise AssertionError(f'should refuse a DINO resize that differs from {bad}')
        except SystemExit:
            pass
    cs.rescale_dino(SimpleNamespace(), None, 0.875, old_step)  # no DINO branch: no-op
    print('  rescale_dino(): tile bit-identical, 1024 window -> 896 (56x56 patches, as CLIP); refuses a mismatch')


def layout_check():
    """A layout recovered by edge matching (LoveDA): placement, eligibility, lazy canvas, the c-arm
    centre check, and the `context` scorer with both windows and gate G0, on a synthetic layout with holes."""
    import contextlib
    import hashlib
    import io
    import json
    from argparse import Namespace
    t = 64
    rng = np.random.default_rng(7)
    truth, tiles, gtt, mp, holes = {}, {}, {}, {}, {(0, 2, 1), (1, 0, 0), (1, 4, 3)}
    sid = 1000
    for comp, (nx, ny, ox0, oy0) in enumerate(((6, 5, -2, 3), (5, 4, 7, -1))):
        cls = np.where(rng.random((ny * 2, nx * 2)) < 0.6, comp, rng.integers(0, NC, (ny * 2, nx * 2)))
        g = np.kron(cls, np.ones((t // 2, t // 2), int))
        im = np.zeros(g.shape + (3,), np.uint8)
        im[..., 0], im[..., 1], im[..., 2] = 40 * g, rng.integers(0, 30, g.shape), 200
        for j in range(ny):
            for i in range(nx):
                if (comp, i, j) in holes:
                    continue
                s = str(sid)
                sid += int(rng.integers(1, 4))
                tiles[s], gtt[s] = im[j * t:(j + 1) * t, i * t:(i + 1) * t].copy(), g[j * t:(j + 1) * t, i * t:(i + 1) * t]
                truth[s] = (comp, i, j)
                mp[f'{s}.png'] = dict(component=comp, gx=i + ox0, gy=j + oy0, split='target')
    mp['9999.png'] = dict(component=0, gx=50, gy=50, split='pool')          # another split: never placed
    mp['8888.png'] = dict(component=0, gx=60, gy=60, split='target')        # not in this dataset: never placed
    stems = sorted(tiles)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        lp = d / 'map.json'
        lp.write_text(json.dumps(mp))
        boxes, unplaced, sha = cs.load_layout(lp, stems + ['7777'], t, t)
        assert unplaced == ['7777'] and sha == hashlib.sha256(lp.read_bytes()).hexdigest()
        for s, (a, b) in boxes.items():
            c, i, j = truth[s]
            assert a == f'c{c}' and b == (i * t, j * t, (i + 1) * t, (j + 1) * t), (s, a, b, truth[s])
        have = set(truth.values())
        want = sorted(s for s, (c, i, j) in truth.items()
                      if all((c, i + dx, j + dy) in have for dx in (-1, 0, 1) for dy in (-1, 0, 1)))
        el2, el15 = cs.interior_layout(boxes, 2 * t, t, t), cs.interior_layout(boxes, 3 * t // 2, t, t)
        assert el2 == want and el15 == want and len(want) >= 6, (len(el2), len(el15), len(want))
        assert set(cs.interior_layout(boxes, t, t, t)) == set(stems)              # the tile alone always fits
        bad = dict(mp)
        bad['1000.png'] = dict(bad[next(k for k in mp if k != '1000.png' and mp[k]['split'] == 'target')])
        (d / 'bad.json').write_text(json.dumps(bad))
        try:
            cs.load_layout(d / 'bad.json', stems, t, t)
            raise AssertionError('two tiles in one cell must refuse')
        except SystemExit:
            pass
        areas = {}
        for s, (a, b) in boxes.items():
            areas.setdefault(a, []).append((s, b))
        canv = {a: cs.LayoutCanvas(sorted(tl), lambda s: tiles[s], t, t, keep=4) for a, tl in areas.items()}
        for s in want:                         # every eligible window equals the true image's window
            a, b = boxes[s]
            c, i, j = truth[s]
            x0, y0 = b[0] - t // 2, b[1] - t // 2
            win = canv[a][y0:y0 + 2 * t, x0:x0 + 2 * t]
            full = np.concatenate([np.concatenate([tiles[next(k for k, v in truth.items() if v == (c, i + dx, j + dy))]
                                                   for dx in (-1, 0, 1)], 1) for dy in (-1, 0, 1)], 0)
            assert np.array_equal(win, full[t // 2:t // 2 + 2 * t, t // 2:t // 2 + 2 * t])
        try:
            canv['c0'][0:3 * t, 0:4 * t]       # crosses the hole at cell (2, 1)
            raise AssertionError('a window over a hole must refuse')
        except SystemExit:
            pass
        m0 = np.mean([tiles[s].reshape(-1, 3).mean(0) for s, _ in areas['c0']], 0)
        assert np.allclose(canv['c0'].pixel_mean(), m0)

        nc_tau = np.float32(0.1)
        infer = fake('dense')

        def go(W, arms, out, img_canvas):
            cs.process(want, boxes, img_canvas, {}, lambda s: tiles[s], lambda s: gtt[s], infer, REAL, NC, nc_tau,
                       BG, np.arange(NC), W, 512, 10, 0.01, 16, 0, out, lambda *_: None, arms=arms)
            (out / 'meta.json').write_text(json.dumps(dict(classes=NAMES, real=REAL, bg=BG, tau=0.1, window=W,
                                                           eligible_window=2 * t, layout_sha256=sha, n_tiles=len(want))))
        r1, r2, ref = d / 'r1', d / 'r2', d / 'ref'
        go(2 * t, ['a', 'f', 'c'], r1, canv.__getitem__)
        go(3 * t // 2, ['f', 'c'], r2, canv.__getitem__)
        ref.mkdir()
        for s in want:                         # a recorded cache of the tile-alone arm (gt 0 = ignore, c+1)
            _, fz, pr = infer(tiles[s])
            sc = fz * pr[:, None, None]
            np.savez(ref / f'{s}.npz', pred=sc.argmax(0).astype(np.uint8), conf=sc.max(0).astype(np.float32),
                     gt=(gtt[s] + 1).astype(np.uint8))
        with contextlib.redirect_stdout(io.StringIO()):
            gates, P, branch, an = cs.cmd_context(Namespace(
                run=str(r1), run2=str(r2), layout=str(lp), block=2, ref=str(ref), domain_split=int(want[len(want) // 2]),
                title='synthetic', md=str(d / 'ctx.md'), json=str(d / 'ctx.json')))
        assert all(gates.values()), gates
        assert set(an['arms']) == {'a', 'f', 'c', 'f2', 'c2'} and len(an['domain']) == 2
        assert all(np.isfinite(an['d'][k][0]) for k in an['d'])
        json.loads((d / 'ctx.json').read_text())
        # the c-arm guard: a canvas whose window centre is not the tile refuses
        a0 = boxes[want[0]][0]

        def corrupt(a):
            class C:
                def __getitem__(self, key):
                    w = canv[a][key]
                    if a == a0:
                        w[t // 2 + 3, t // 2 + 3] ^= 1
                    return w

                def pixel_mean(self):
                    return canv[a].pixel_mean()
            return C()
        try:
            go(2 * t, ['c'], d / 'r3', corrupt)
            raise AssertionError('a window whose centre is not the tile must refuse')
        except SystemExit:
            pass
    print(f'  layout: {len(stems)} tiles placed exactly, {len(want)} eligible (= full 3x3 neighbourhood) at both '
          f'windows, lazy windows exact, holes refuse, centre check fires; context scorer gates {sorted(gates)} pass')


def main():
    # decide() against a brute-force loop, with two queries collapsed into one class
    rng = np.random.default_rng(0)
    fused = rng.random((4, 5, 6)).astype(np.float32)
    pres = rng.random(4).astype(np.float32)
    q = np.array([0, 1, 1, 2])
    tau = np.array([0.2, 0.3, 0.25], np.float32)
    got = cs.decide(fused, pres, q, 3, tau, 2)
    for i in range(5):
        for j in range(6):
            s = [max(fused[n, i, j] * pres[n] for n in range(4) if q[n] == c) for c in range(3)]
            c = int(np.argmax(s))
            assert got[i, j] == (2 if s[c] < tau[c] else c)
    print('  decide(): matches the brute-force rule')

    # pick_surrounds: unchanged where a <= low window exists; poorest-`top` fallback where none does
    sh = lambda *v: np.array(v, float)  # noqa: E731
    cands = [('A', 0, 0, sh(0.9, 0.1)), ('B', 0, 0, sh(0.5, 0.5)), ('B', 1, 0, sh(0.005, 0.995)),
             ('C', 0, 0, sh(0.3, 0.7)), ('C', 1, 0, sh(0.2, 0.8))]
    p = cs.pick_surrounds(cands, 'A', [0], np.random.default_rng(0), top=2, low=0.01)
    assert p['L0'][3][0] == 0.005 and p['_fallback'] == []
    p = cs.pick_surrounds([c for c in cands if c[3][0] > 0.01], 'A', [0], np.random.default_rng(0), top=2, low=0.01)
    assert p['_fallback'] == [0] and p['L0'][3][0] in (0.2, 0.3), p
    print('  pick_surrounds(): exact below the bar, poorest-top fallback above it')
    # --resize-factor auto: mmcv's keep-ratio rule; SegEarth-OV's (448, 448) on a 512 tile is 0.875
    assert cs.rescale_factor(dict(type='Resize', scale=(448, 448), keep_ratio=True), 512, 512) == 0.875
    assert abs(cs.rescale_factor(dict(type='Resize', scale=(2048, 512), keep_ratio=True), 512, 1024) - 1.0) < 1e-12
    assert cs.rescale_factor(dict(type='Resize', scale=(448, 448), keep_ratio=False), 512, 512) == 0.875  # ConInfer
    try:
        cs.rescale_factor(dict(type='Resize', scale=(448, 448), keep_ratio=False), 512, 1024)
        raise AssertionError('an aspect-changing exact resize has no single factor')
    except SystemExit:
        pass
    print('  rescale_factor(): 448/512 = 0.875 on a 512 tile (keep_ratio either way); refuses an aspect change')
    dino_check()

    img, gt = scene(np.random.default_rng(1))
    for mode, want in (('null', dict(K=False, P1=False, v_V1=False)),
                       ('presence', dict(G=True, P1=True, P5=True, K=True, v_V2=False, v_V3=True, v_V5=True)),
                       ('dense', dict(G=True, P1=True, P5=False, K=True, v_V2=False, v_V3=False))):
        an, ok, branch = run(mode, img, gt)
        sp = {n: round(c['spill'][0], 2) for n, c in an['classes'].items()}
        sh = {n: round(c['pres_share'], 2) for n, c in an['classes'].items() if np.isfinite(c['pres_share'])}
        print(f'  {mode:8s} gate {an["gate_frac"]:.1e}  S_k {sp}  presence share {sh}')
        for k, v in want.items():
            assert ok[k] == v, f'{mode}: {k} expected {v}, got {ok[k]} ({branch})'
    compare_check(img, gt)
    family_check(img, gt)
    rescale_check(img, gt)
    layout_check()
    print('G-SYNTH PASS')


if __name__ == '__main__':
    main()
