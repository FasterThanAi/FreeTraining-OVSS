"""Synthetic end-to-end test of fair_eval.py + fair_compare.py. CPU, ~1 min.

    python scripts/test_fair_eval.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ['background', 'building', 'road', 'water']
NC, H, W, T = 4, 24, 24, 60
OK = []


def check(cond, msg):
    print(('  ✅ ' if cond else '  ⛔ ') + msg)
    OK.append(bool(cond))


def make_cache(d, strength, seed, gts, corrupt=None):
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for t in range(T):
        gt = gts[t].copy()
        if corrupt is not None and t == corrupt:
            gt[5, 5] = 1 + (gt[5, 5] % NC)
        onehot = np.eye(NC)[gt - 1].transpose(2, 0, 1)
        raw = strength * onehot + rng.normal(0, 1, (NC, H, W))
        raw[3] *= 0.6                      # `water` under-scored: something for the levers to fix
        e = np.exp(raw * 2)
        p = (e / e.sum(0)).astype(np.float16)
        gt_out = gt.copy()
        gt_out[:2, :2] = 0                 # a few no-data pixels
        np.savez_compressed(d / f'{t // 6}_{t:03d}.npz', logits=p, gt=gt_out.astype(np.uint8),
                            classes=np.array(CLASSES))
    (d / '_meta.json').write_text(json.dumps(dict(bg_idx=0)))


def run(args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=HERE.parent)
    return r.returncode, r.stdout + r.stderr


def brute_A(cache, stems, tau):
    C = np.zeros((NC, NC), np.int64)
    for s in stems:
        z = np.load(Path(cache) / f'{s}.npz')
        L, gt = z['logits'].astype(np.float32), z['gt'].astype(int)
        m = gt > 0
        p = L.argmax(0)
        conf = np.take_along_axis(L, p[None], 0)[0]
        b = np.clip((conf * 200).astype(int), 0, 199)
        d = np.where((p != 0) & (b >= int(np.rint(tau * 200))), p, 0)
        np.add.at(C, (gt[m] - 1, d[m]), 1)
    iou = [100 * C[k, k] / (C[k].sum() + C[:, k].sum() - C[k, k]) for k in range(NC)]
    return np.array(iou)


def main():
    rng = np.random.default_rng(0)
    gts = [rng.integers(1, NC + 1, (H, W)) for _ in range(T)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, st, sd in (('weak', 1.0, 1), ('mid', 1.6, 2), ('strong', 2.2, 3)):
            make_cache(tmp / name, st, sd, gts)
        make_cache(tmp / 'bad', 1.6, 2, gts, corrupt=5)
        base = ['scripts/fair_eval.py', '--dataset', 'synth', '--tau', '0.5', '--calib', '20',
                '--split-seeds', '0', '1', '--group-re', r'^(\d+)_', '--subsample', '300', '--w-rounds', '1']
        for name in ('weak', 'mid', 'strong', 'bad'):
            rc, out = run(base + ['--cache', str(tmp / name), '--name', name, '--json', str(tmp / f'{name}.json')])
            check(rc == 0, f'fair_eval runs on `{name}`' + ('' if rc == 0 else '\n' + out[-1500:]))
        R = {n: json.loads((tmp / f'{n}.json').read_text()) for n in ('weak', 'mid', 'strong')}
        s0 = R['mid']['seeds'][0]
        check(s0['n_cal'] == 20, f'calibration draw has 20 tiles ({s0["n_cal"]})')
        # group-disjointness: rebuild the draw and check no evaluation tile shares a calibration group
        stems = sorted(p.stem for p in (tmp / 'mid').glob('*.npz'))
        grp = lambda s: re.match(r'^(\d+)_', s).group(1)                  # noqa: E731
        sys.path.insert(0, str(HERE))
        import fair_eval as fe

        class A_:
            stratify_re = None
            group_re = r'^(\d+)_'
            group_block = 0
            calib = 20
        fs = {s: None for s in stems}
        cal, ev, _ = fe.draw_split(fs, fs, True, A_, 0)
        check(not ({grp(s) for s in cal} & {grp(s) for s in ev}), 'evaluation tiles share no group with calibration')
        check(fe.digest(cal) == s0['cal_digest'] and fe.digest(ev) == s0['ev_digest'],
              'the draw is reproducible from the seed alone')
        ia = brute_A(tmp / 'mid', ev, 0.5)
        check(np.allclose(ia, s0['A'], atol=1e-9), f'rung A equals a brute-force per-pixel count '
              f'(max |Δ| {np.abs(ia - np.array(s0["A"])).max():.2e})')
        check(R['strong']['seeds'][0]['A_land'] > R['weak']['seeds'][0]['A_land'],
              'a stronger signal scores higher at A')
        q = s0['recovery']['C']
        check(q['disc_A'] - q['recovered'] + q['newly'] == q['disc'], 'recovery identity holds')
        check(s0['C_land'] >= s0['A_land'] - 1.0, f'calibration does not wreck the score '
              f'(A {s0["A_land"]:.2f}, C {s0["C_land"]:.2f})')
        rc, out = run(['scripts/fair_compare.py', '--json', str(tmp / 'weak.json'), str(tmp / 'mid.json'),
                       str(tmp / 'strong.json'), '--ref', 'weak', '--extra', 'supervised=50',
                       '--family', 'F=weak,mid,strong,absent', '--spread-exclude', 'weak',
                       '--md', str(tmp / 'cmp.md')])
        check(rc == 0 and 'FAMILY | synth | F' in out, 'family Kendall and spread reported (absent member skipped)')
        check(rc == 0 and 'Kendall' in out and 'COMPARE |' in out, 'fair_compare pairs three methods'
              + ('' if rc == 0 else '\n' + out[-1500:]))
        # a stride-2 copy of `mid` scored on grid 2 must pair EXACTLY with full-res `mid` on grid 2
        d2 = tmp / 'mid_s2'
        d2.mkdir()
        for f in (tmp / 'mid').glob('*.npz'):
            z = dict(np.load(f))
            z['logits'], z['gt'] = z['logits'][:, ::2, ::2], z['gt'][::2, ::2]
            np.savez_compressed(d2 / f.name, **z)
        (d2 / '_meta.json').write_text(json.dumps(dict(bg_idx=0, stride=2)))
        for nm, cd in (('g_full', tmp / 'mid'), ('g_s2', d2)):
            rc, out = run(base + ['--cache', str(cd), '--name', nm, '--grid-stride', '2',
                                  '--json', str(tmp / f'{nm}.json')])
            check(rc == 0, f'grid-stride 2 on `{nm}`' + ('' if rc == 0 else '\n' + out[-800:]))
        g1, g2 = (json.loads((tmp / f'{n}.json').read_text())['seeds'][0] for n in ('g_full', 'g_s2'))
        check(g1['gt_digest'] == g2['gt_digest'] and np.allclose(g1['A'], g2['A']),
              'a stride-2 cache and a full cache land on identical pixels and identical rung A')
        rc, out = run(base + ['--cache', str(d2), '--name', 'x', '--grid-stride', '3', '--json', str(tmp / 'x.json')])
        check(rc != 0 and 'not a multiple' in out, 'a grid that is not a multiple of the cache stride is refused')
        rc, out = run(['scripts/fair_compare.py', '--json', str(tmp / 'mid.json'), str(tmp / 'bad.json')])
        check(rc != 0 and 'gt_digest' in out, 'fair_compare REFUSES when one tile\'s ground truth differs')
    print(f'\n{sum(OK)}/{len(OK)} checks passed')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
