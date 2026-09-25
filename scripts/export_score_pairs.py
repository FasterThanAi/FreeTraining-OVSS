"""Sample REAL per-pixel score vectors for two competing classes, for the explainer.

READ-ONLY on the cache. Writes one small `<out>.npz`.

The explainer's lever-2 figure plots real pixels in the plane of two competing
classes' scores (e.g. UAVid `tree` vs `vegetation`) and draws the argmax boundary
at w = 1 and at the fitted ratio. That needs every class's score per pixel, which
only a --cache-full cache holds; the histogram export does not.

Only EVALUATION tiles are sampled: for a transfer dataset that is the whole
destination cache; for a deploy dataset pass --skip-json <export>.json and the
calibration tiles recorded there are skipped.

    python scripts/export_score_pairs.py --cache ~/outputs/uavid_val_full/cache \\
        --a tree --b vegetation --out results/explainer/pairs_uavid
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels                                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--a', required=True, help='class name, as in the cache')
    ap.add_argument('--b', required=True)
    ap.add_argument('--n', type=int, default=3000, help='pixels per true class')
    ap.add_argument('--per-tile', type=int, default=60)
    ap.add_argument('--skip-json', default=None,
                    help='an export .json whose cal_stems are skipped (deploy datasets)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    LB = labels.from_cache(a.cache)
    names = LB.names
    for n in (a.a, a.b):
        if n not in names:
            raise SystemExit(f'{n!r} not in {names}')
    ia, ib = names.index(a.a), names.index(a.b)
    files = sorted(Path(a.cache).expanduser().glob('*.npz'))
    if a.skip_json:
        cal = set(json.loads(Path(a.skip_json).read_text()).get('cal_stems', []))
        files = [f for f in files if f.stem not in cal]
        print(f'  skipping {len(cal)} calibration tiles -> {len(files)} evaluation tiles')
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(files))
    S, G = [], []
    got = {ia: 0, ib: 0}
    for k, i in enumerate(order):
        z = np.load(files[i])
        if 'logits' not in z.files:
            raise SystemExit('needs a --cache-full cache (no `logits` key)')
        gt = z['gt'].astype(np.int32) - 1
        L = None
        for c in (ia, ib):
            if got[c] >= a.n:
                continue
            idx = np.flatnonzero(gt.ravel() == c)
            if idx.size == 0:
                continue
            if L is None:
                L = z['logits'].astype(np.float32).reshape(len(names), -1)
            take = rng.choice(idx, min(a.per_tile, idx.size, a.n - got[c]), replace=False)
            S.append(L[:, take].T)
            G.append(np.full(take.size, c))
            got[c] += take.size
        if got[ia] >= a.n and got[ib] >= a.n:
            break
    S, G = np.concatenate(S), np.concatenate(G)
    print(f'  {a.a}: {got[ia]} px   {a.b}: {got[ib]} px   from {k + 1} tiles')
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), S=S.astype(np.float16), gt=G,
                        classes=np.array(names), a=ia, b=ib, bg=LB.bg - 1)
    print(f'  wrote {out.with_suffix(".npz")}')


if __name__ == '__main__':
    main()
