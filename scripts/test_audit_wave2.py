"""Synthetic checks for scripts/audit_wave2.py (CPU, seconds).

1. A CPR cache whose every family equals the baseline's rung-A decision: G0-C agreement is 1, every
   CPR - A difference is exactly 0, and CPR-cal - CPR-pub is 0.
2. A CPR cache whose families are the ground truth: CPR - C is positive and survives.
3. Transduction with identical banks: trans - disj is exactly 0.
4. A tile whose CPR ground truth differs from the baseline's is refused (G3-C).
Prints AUDIT-WAVE2-SELFTEST PASS.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'eqcal'))
from eqcal import core                                   # noqa: E402
from eqcal.tiles import save_meta, save_tile             # noqa: E402

CLASSES = ['background', 'building', 'road', 'water']
NC, BG, TAU, H = 4, 0, 0.5, 24


def make(root, n_scenes=12, per=25, seed=0):
    rng = np.random.default_rng(seed)
    base = root / 'base'
    save_meta(base, CLASSES, TAU, catch_all='background', method='SegEarth-OV3', dataset='toy')
    tiles = {}
    for s in range(n_scenes):
        for t in range(per):
            name = f'{s}_{t:03d}_x'
            gt = rng.integers(0, NC, (H, H))
            gt[rng.random((H, H)) < 0.05] = 255
            sc = rng.random((NC, H, H)) * 0.6
            hit = rng.random((H, H)) < 0.6
            for c in range(NC):
                sc[c][(gt == c) & hit] += 0.4
            sc = np.clip(sc, 0, 1)
            save_tile(base, name, sc, gt)
            tiles[name] = (sc, gt)
    return base, tiles


def cpr_cache(d, tiles, kind, published='evidence_max_b'):
    d.mkdir(parents=True, exist_ok=True)
    fams = ['official', 'evidence_max_a', 'evidence_max_b']
    edges = core.edges_of(np.full(NC, TAU))
    for name, (sc, gt) in tiles.items():
        S = sc.astype(np.float16).astype(np.float32)
        p1 = S.argmax(0)
        dA = core.decide(p1.ravel(), np.take_along_axis(S, p1[None], 0)[0].ravel(), edges, BG).reshape(H, H)
        g1 = np.where(gt == 255, 0, gt + 1).astype(np.uint8)
        if kind == 'A':
            maps = np.stack([dA] * 3)
        else:
            perfect = np.where(gt == 255, 0, gt)
            maps = np.stack([dA, dA, perfect])
        np.savez_compressed(d / f'{name}.npz', maps=maps.astype(np.uint8), gt=g1)
    (d / '_meta.json').write_text(json.dumps(dict(classes=CLASSES, bg_idx=BG, families=fams, published=published,
                                                  grid=1, g1_mismatch_px=0, cpr_commit='x', upstream_commit='y',
                                                  bank='b', bank_sha256='s', sec_per_tile=0.0, metrics={})))
    return d


def score(root, cpr, extra=()):
    out = root / f'{cpr.name}.json'
    cmd = [sys.executable, str(ROOT / 'scripts' / 'audit_wave2.py'), 'cpr', '--dataset', 'toy',
           '--base', str(root / 'base'), '--tau', str(TAU), '--calib', '60', '--split-scene-re', r'^(\d+)_',
           '--stats-scene-re', r'^(\d+)_', '--grid-stride', '1', '--cpr', str(cpr), '--json', str(out),
           '--quiet', '--subsample', '1500', *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r, (json.loads(out.read_text()) if r.returncode == 0 else None)


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _, tiles = make(root)
        r, o = score(root, cpr_cache(root / 'cprA', tiles, 'A'))
        assert r.returncode == 0, r.stderr[-2000:]
        assert abs(o['gates']['G0C_agree'] - 1) < 1e-12 and o['gates']['G0C'], o['gates']
        for k in ('pub_A', 'cal_A', 'cal_pub'):
            assert abs(o['pairs'][k]['d']) < 1e-9, (k, o['pairs'][k])
        print('  1. CPR = rung A: differences exactly 0, G0-C agreement 1 ✓')

        r, o = score(root, cpr_cache(root / 'cprP', tiles, 'P'))
        assert r.returncode == 0, r.stderr[-2000:]
        assert o['pairs']['pub_C']['survives'] and o['pairs']['pub_C']['d'] > 5, o['pairs']['pub_C']
        assert all(d['chosen'] == 'evidence_max_b' for d in o['draws'])
        print(f"  2. perfect CPR: pub - C {o['pairs']['pub_C']['d']:+.2f}, survives; calibration picks it ✓")

        h = root / 'halves.json'
        names = sorted(tiles)
        h.write_text(json.dumps(dict(H1=[n for n in names if int(n.split('_')[0]) % 2 == 0],
                                     H2=[n for n in names if int(n.split('_')[0]) % 2 == 1])))
        r, o = score(root, root / 'cprP', ['--cpr-h1', str(root / 'cprP'), '--cpr-h2', str(root / 'cprP'),
                                          '--halves', str(h)])
        assert r.returncode == 0, r.stderr[-2000:]
        assert abs(o['transduction']['d']) < 1e-9
        print('  3. identical banks: trans - disj exactly 0 ✓')

        bad = cpr_cache(root / 'cprBad', tiles, 'A')
        n0 = names[5]
        z = np.load(bad / f'{n0}.npz')
        g = z['gt'].copy()
        g[0, 0] = (g[0, 0] % NC) + 1
        np.savez_compressed(bad / f'{n0}.npz', maps=z['maps'], gt=g)
        r, _ = score(root, bad)
        assert r.returncode != 0 and 'G3-C FAILED' in (r.stdout + r.stderr)
        print('  4. differing ground truth refused ✓')

        env = dict(__import__('os').environ, PYTHONPATH=str(ROOT / 'tools' / 'eqcal'))
        for nm in ('x', 'y'):
            r = subprocess.run([sys.executable, '-m', 'eqcal', 'report', '--tiles', str(root / 'base'),
                                '--out', str(root / 'runs' / nm), '--name', nm, '--calib', '60', '--subsample', '1500',
                                '--scene-re', r'^(\d+)_'], capture_output=True, text=True, env=env)
            assert r.returncode == 0, r.stderr[-1500:]
        pj = root / 'res' / 'rsclip_toy_pair.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'audit_wave2.py'), 'pair',
                            '--a', str(root / 'runs' / 'x'), '--b', str(root / 'runs' / 'y'),
                            '--stats-scene-re', r'^(\d+)_', '--json', str(pj)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        q = json.loads(pj.read_text())
        assert abs(q['A']) < 1e-9 and abs(q['C']) < 1e-9 and q['scenes'] == 12, q
        (root / 'res' / 'loveda_cpr.json').write_text((root / 'cprP.json').read_text())
        (root / 'res' / 'rsclip_loveda_pair.json').write_text(pj.read_text())
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'audit_wave2.py'), 'scorecard',
                            '--dir', str(root / 'res'), '--md', str(root / 'res' / 'S.md')],
                           capture_output=True, text=True)
        assert r.returncode == 0 and 'only 2 pairs scored' in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        print('  5. pair of a run with itself is exactly 0; scorecard flags a partial set ✓')

        test_equal(root, tiles)
        test_oem(root)
    print('AUDIT-WAVE2-SELFTEST PASS')


def test_equal(root, tiles):
    """6. Arm E: CPR = rung A -> CPR - P_A exactly 0, FS - CPR = FS - P_A, the price is the first budget whose
    interval is above 0; a tile whose labelled pixels differ fails G-E. Uses the real bootstrap (revision_cpu)."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import audit_wave2 as aw
    import revision_cpu as rc
    cache = cpr_cache(root / 'cprE', tiles, 'A', published='evidence_max_a')
    names = sorted(tiles)
    ren = {n: f"area{int(n.split('_')[0]) + 1}_{n.split('_')[1]}" for n in names}   # Vaihingen's scene rule
    cdir = root / 'cprE_v'
    cdir.mkdir()
    for n in names:
        (cdir / f'{ren[n]}.npz').write_bytes((cache / f'{n}.npz').read_bytes())
    (cdir / '_meta.json').write_text((cache / '_meta.json').read_text())
    cpr = aw.CprCache(cdir)
    edges = core.edges_of(np.full(NC, TAU))
    units = []
    for d in range(3):
        ev = names[d::2][:120]
        PA, FS5, FS25 = (np.zeros((len(ev), NC, NC), np.int64) for _ in range(3))
        rng = np.random.default_rng(d)
        for i, n in enumerate(ev):
            sc, gt = tiles[n]
            S = sc.astype(np.float16).astype(np.float32)
            p1 = S.argmax(0)
            dA = core.decide(p1.ravel(), np.take_along_axis(S, p1[None], 0)[0].ravel(), edges, BG).reshape(H, H)
            m = gt != 255
            np.add.at(PA[i], (gt[m], dA[m]), 1)
            better = np.where(rng.random((H, H)) < 0.5, gt, dA)           # half the pixels fixed
            np.add.at(FS25[i], (gt[m], better[m]), 1)
            FS5[i] = PA[i]                                                 # no better than A
        units.append(dict(ev=[ren[n] for n in ev], real=[c for c in range(NC) if c != BG], bg=BG, draw=d,
                          A={'P_A': PA, 'FS_5': FS5, 'FS_25': FS25}))
    o = aw.equal_core('vaihingen', units, cpr, 1, rc.boot_terms, rc.M_LAND, rc.M_FULL, [5, 10, 25])
    assert o['gate_ok'], o['gate']
    assert abs(o['pairs']['CPR-P_A']['est']) < 1e-9 and abs(o['pairs']['FS5-CPR']['est']) < 1e-9
    assert o['pairs']['FS25-CPR']['lo'] > 0 and o['price'] == 25 and o['budgets'] == [5, 25], (o['price'], o['budgets'])
    fs25 = o['pairs']['FS25-CPR']['est']
    units[1]['A']['P_A'][3, 1, 1] += 1                                     # one pixel more than CPR saw
    o = aw.equal_core('vaihingen', units, cpr, 1, rc.boot_terms, rc.M_LAND, rc.M_FULL, [5, 25])
    assert not o['gate_ok'] and o['gate'][1]['tiles_differ'] == 1 and 'pairs' not in o
    print(f"  6. arm E: CPR = A gives CPR − P_A 0 and FS(5) − CPR 0; FS(25) − CPR {fs25:+.2f}, price 25; "
          f"a changed tile fails G-E ✓")


def test_oem(root):
    """7. OpenEarthMap: rung A rebuilt from a top-2 cache; CPR = A gives 0 everywhere and G0-C agreement 1; a perfect
    CPR is above A; a wrong expected record stops (A-REPRO)."""
    rng = np.random.default_rng(5)
    old = root / 'oem_old'
    old.mkdir()
    cls = np.array(['background', 'bareland', 'grass', 'road'])
    cA, cP = root / 'oemA', root / 'oemP'
    for d in (cA, cP):
        d.mkdir()
    for r in range(8):
        for t in range(30):
            n = f'region{r}_{t}'
            gt = rng.integers(1, 5, (H, H)).astype(np.uint8)
            gt[rng.random((H, H)) < 0.05] = 0
            pred = np.where(rng.random((H, H)) < 0.7, gt.astype(np.int64) - 1, rng.integers(0, 4, (H, H)))
            conf = rng.random((H, H)).astype(np.float32)
            np.savez_compressed(old / f'{n}.npz', conf=conf, pred=pred.astype(np.uint8), gt=gt, classes=cls)
            A = np.where(conf < 0.1, 0, pred)
            perfect = np.where(gt == 0, 0, gt.astype(np.int64) - 1)
            np.savez_compressed(cA / f'{n}.npz', maps=np.stack([A] * 3).astype(np.uint8), gt=gt)
            np.savez_compressed(cP / f'{n}.npz', maps=np.stack([A, A, perfect]).astype(np.uint8), gt=gt)
    for d in (cA, cP):
        (d / '_meta.json').write_text(json.dumps(dict(classes=list(cls), bg_idx=0, families=['official', 'evidence_max_a',
                                      'evidence_max_b'], published='evidence_max_b', grid=1, g1_mismatch_px=0)))
    run = lambda c, *x: subprocess.run([sys.executable, str(ROOT / 'scripts' / 'audit_wave2.py'), 'oem', '--old-cache',  # noqa: E731
                                        str(old), '--cpr', str(c), '--grid-stride', '1', '--calib', '60',
                                        '--json', str(root / f'{c.name}.json'), *x], capture_output=True, text=True)
    r = run(cA)
    assert r.returncode == 0, r.stderr[-2000:]
    o = json.loads((root / 'oemA.json').read_text())
    assert abs(o['gates']['G0C_agree'] - 1) < 1e-12 and o['gates']['G0C'] and o['all_tiles_pub_A']['scenes'] == 8
    assert all(abs(o['pairs'][k]['d']) < 1e-9 for k in ('pub_A', 'cal_A', 'cal_pub'))
    r = run(cP, '--expect-full', '%.4f' % o['gates']['A_repro_full_res'])
    assert r.returncode == 0, r.stderr[-2000:]
    p = json.loads((root / 'oemP.json').read_text())
    assert p['all_tiles_pub_A']['d'] > 5 and all(d['chosen'] == 'evidence_max_b' for d in p['draws'])
    r = run(cP, '--expect-full', '%.4f' % (o['gates']['A_repro_full_res'] + 1))
    assert r.returncode != 0 and 'A-REPRO FAILED' in r.stdout + r.stderr
    print(f"  7. OEM rung A: CPR = A gives 0 (8 regions); perfect CPR {p['all_tiles_pub_A']['d']:+.2f}; wrong record refused ✓")


if __name__ == '__main__':
    main()
