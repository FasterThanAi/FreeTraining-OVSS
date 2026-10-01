"""CPU checks for scripts/presence_swap.py with synthetic caches of known answer.

    python scripts/test_presence_swap.py

Two worlds, same tiles and windows (built with context_pad.window, stride 1 tile cache and
stride 2 context cache, exactly as on the workstation):
  presence world: the context run differs from the tile run ONLY in S_pres
                  -> P1 must equal c, P2 must equal a; presence Shapley = total, dense = 0
  dense world:    the context run differs ONLY in the dense maps
                  -> P2 must equal c, P1 must equal a; dense Shapley = total
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_pad as cp                                              # noqa: E402
import presence_swap as ps                                            # noqa: E402

NC, BG, TAU = 4, 3, 0.1


def build(d, world, rng):
    td, cd = d / 'tile', d / 'ctx'
    td.mkdir(), cd.mkdir()
    H = W = 2048
    # NOT stationary: the left half holds only classes 0-1, the right half only 2-3, so a run
    # that keeps only one tile's counts cannot reproduce the all-tile mIoU
    gt_area = np.where(np.arange(W)[None, :] < W // 2,
                       rng.integers(1, 3, (H, W)), rng.integers(3, NC + 1, (H, W))).astype(np.uint8)
    good = np.zeros((NC, H, W), np.float32)
    for c in range(NC):
        good[c] = np.where(gt_area == c + 1, 0.9, 0.2)                # correct, confident
    bad = good.copy()
    bad[1] = np.where(gt_area == 2, 0.15, 0.2)                        # class 1 loses its pixels
    stems = []
    for y in range(0, H, 512):
        for x in range(0, W, 512):
            s = f'A_{x}_{y}_{x + 512}_{y + 512}'
            stems.append(s)
            b = (x, y, x + 512, y + 512)
            wx0, wy0, ww, wh, ox, oy = cp.window(b, (H, W), 1024)
            if world == 'presence':
                Ft, Fc = good, good
                St = np.array([0.9, 0.05, 0.9, 0.9], np.float32)      # gate kills class 1 on tile
                Sc = np.array([0.9, 0.95, 0.9, 0.9], np.float32)
            else:
                Ft, Fc = bad, good
                St = Sc = np.full(NC, 0.9, np.float32)
            tl = (Ft * St.reshape(-1, 1, 1))[:, y:y + 512, x:x + 512]
            wl = (Fc * Sc.reshape(-1, 1, 1))[:, wy0:wy0 + wh, wx0:wx0 + ww][:, ::2, ::2]
            wg = np.zeros((wh, ww), np.uint8)
            wg[oy:oy + 512, ox:ox + 512] = gt_area[y:y + 512, x:x + 512]
            np.savez(td / f'{s}.npz', logits=tl.astype(np.float16), spres=St[None],
                     gt=gt_area[y:y + 512, x:x + 512])
            np.savez(cd / f'{s}.npz', logits=wl.astype(np.float16), spres=Sc[None], gt=wg[::2, ::2])
    meta = json.dumps({'bg_idx': BG, 'classes': ['w', 'x', 'y', 'z']})
    (td / '_meta.json').write_text(meta), (cd / '_meta.json').write_text(meta)
    return td, cd


def main():
    rng = np.random.default_rng(0)
    for world in ('presence', 'dense'):
        with tempfile.TemporaryDirectory() as t:
            td, cd = build(Path(t), world, rng)
            conf, stats, pres = ps.run(td, cd, TAU, BG, log=lambda s: None)
            assert stats['gt_mismatch_px'] == 0 and stats['recon_mismatch_px'] == 0, stats
            assert stats['tiles'] == 16 and stats['odd_offset'] == 0, stats
            assert all(int(v.sum()) == 16 * 512 * 512 // 4 for v in conf.values()), \
                'every arm must score every sampled pixel of all 16 tiles'
            assert all((v.sum(1) > 0).sum() == NC for v in conf.values()), 'all classes present'
            _, res = ps.report(conf, stats, pres, ['w', 'x', 'y', 'z'], BG, TAU)
            m, sh = res['miou'], res['shapley']
            assert sh['total'] > 5, sh
            if world == 'presence':
                assert np.isclose(m['P1'][0], m['c'][0]) and np.isclose(m['P2'][0], m['a'][0])
                assert np.isclose(sh['presence'], sh['total']) and abs(sh['dense']) < 1e-9
            else:
                assert np.isclose(m['P2'][0], m['c'][0]) and np.isclose(m['P1'][0], m['a'][0])
                assert np.isclose(sh['dense'], sh['total']) and abs(sh['presence']) < 1e-9
            print(f"{world} world: gates 0/0, total {sh['total']:+.2f}, presence "
                  f"{sh['presence']:+.2f}, dense {sh['dense']:+.2f}  ok")
    print('\nALL PASS')


if __name__ == '__main__':
    main()
