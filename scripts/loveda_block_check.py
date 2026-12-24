"""Are LoveDA's id blocks spatial units? (prereg/predict_loveda_blocks.md). CPU, seconds.

    python scripts/loveda_block_check.py --map results/context_check/loveda_map.json \
        --fair results/fair/loveda_SegEarth-OV3.json --out results/loveda_blocks/check
"""
import argparse
import collections
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fair_eval import digest, draw_split  # noqa: E402

BLOCK = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--fair', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--perm', type=int, default=1000)
    a = ap.parse_args()
    M = json.loads(Path(a.map).read_text())
    F = json.loads(Path(a.fair).read_text())
    T = {k[:-4]: v for k, v in M.items() if v['split'] == 'target'}
    stems = [str(i) for i in range(2522, 4191)]                 # LoveDA val ids
    placed = [s for s in stems if s in T]
    pos = {(T[s]['component'], T[s]['gx'], T[s]['gy']): s for s in placed}
    pairs = []
    for (c, x, y), s in pos.items():
        for dx, dy in ((1, 0), (0, 1)):
            t = pos.get((c, x + dx, y + dy))
            if t:
                pairs.append((s, t))
    blk = {s: int(s) // BLOCK for s in stems}
    within = np.mean([blk[s] == blk[t] for s, t in pairs])
    rng = np.random.default_rng(0)
    lab = np.array([blk[s] for s in placed])
    idx = {s: i for i, s in enumerate(placed)}
    P = np.array([(idx[s], idx[t]) for s, t in pairs])
    null = []
    for _ in range(a.perm):
        p = rng.permutation(lab)
        null.append(np.mean(p[P[:, 0]] == p[P[:, 1]]))
    null = np.array(null)
    comp_share = []
    blocks = collections.defaultdict(list)
    for s in placed:
        blocks[blk[s]].append(T[s]['component'])
    for b, cs in sorted(blocks.items()):
        comp_share.append(collections.Counter(cs).most_common(1)[0][1] / len(cs))
    nb = {s: set() for s in placed}
    for s, t in pairs:
        nb[s].add(t)
        nb[t].add(s)
    args = SimpleNamespace(stratify_re=None, group_re=None, group_block=BLOCK, calib=F['calib'])

    def border(cal, ev):
        C = set(cal)
        evp = [e for e in ev if e in nb]
        return np.mean([bool(nb[e] & C) for e in evp])
    draws = []
    rr = np.random.default_rng(1)
    rand = []
    for _ in range(a.perm):
        cal = set(rr.choice(stems, F['calib'], replace=False).tolist())
        rand.append(border(cal, [s for s in stems if s not in cal]))
    rand = np.array(rand)
    for rec in F['seeds']:
        cal, ev, how = draw_split(stems, stems, True, args, rec['seed'])
        ok = digest(cal) == rec['cal_digest'] and digest(ev) == rec['ev_digest']
        cc = collections.Counter(T[s]['component'] for s in cal if s in T)
        ec = collections.Counter(T[s]['component'] for s in ev if s in T)
        draws.append(dict(seed=rec['seed'], digests_match=ok, border=float(border(cal, ev)),
                          cal_components=dict(cc), shared=sorted(set(cc) & set(ec)),
                          ev_tiles_in_shared=int(sum(ec[c] for c in set(cc) & set(ec))), n_ev=len(ev)))
    verdict = dict(
        B1=bool(within >= 0.70 and within > null.max()),
        B2=bool(np.median(comp_share) >= 0.80),
        B3=all(d['border'] <= 0.10 for d in draws),
        B4=all(d['border'] <= 0.5 * rand.mean() for d in draws),
        B5=all(d['shared'] for d in draws))
    G = all(d['digests_match'] for d in draws)
    L = ['# LoveDA id blocks as spatial units — scored (prereg/predict_loveda_blocks.md)', '',
         f'Placed val tiles {len(placed)} of {len(stems)}; adjacent pairs {len(pairs)}; components holding val tiles '
         f'{len(set(T[s]["component"] for s in placed))}.', '',
         f'Gate: the three draws reproduce their recorded digests: {"✅" if G else "⛔"}', '',
         '| | prediction | measured | |', '|---|---|---|---|',
         f'| ⭐ B1 | adjacent pairs inside one block ≥ 0.70, above the null max | **{within:.3f}** (null mean '
         f'{null.mean():.3f}, max {null.max():.3f}) | {"✅" if verdict["B1"] else "⛔"} |',
         f'| B2 | median share of a block in its largest component ≥ 0.80 | **{np.median(comp_share):.3f}** '
         f'(min {min(comp_share):.3f}) | {"✅" if verdict["B2"] else "⛔"} |',
         f'| ⭐ B3 | border share of evaluation tiles ≤ 0.10, all draws | '
         + ', '.join(f'**{d["border"]:.3f}**' for d in draws) + f' | {"✅" if verdict["B3"] else "⛔"} |',
         f'| B4 | ≤ ½ of a random 200-tile split (mean {rand.mean():.3f}) | '
         + ', '.join(f'{d["border"] / rand.mean():.2f}×' for d in draws) + f' | {"✅" if verdict["B4"] else "⛔"} |',
         f'| B5 | calibration and evaluation share a component, all draws | '
         + '; '.join(f'seed {d["seed"]}: {d["shared"]} ({d["ev_tiles_in_shared"]} of {d["n_ev"]} eval tiles)'
                     for d in draws) + f' | {"✅" if verdict["B5"] else "⛔"} |', '',
         'Per-block share in its largest component: '
         + ', '.join(f'{b}: {s:.2f}' for b, s in zip(sorted(blocks), comp_share)), '']
    if not G:
        L.insert(2, '⛔ **The draws do not reproduce; do not read the predictions.**\n')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.md').write_text('\n'.join(L))
    out.with_suffix('.json').write_text(json.dumps(dict(
        placed=len(placed), pairs=len(pairs), within=within, null_mean=null.mean(), null_max=null.max(),
        block_comp_share=comp_share, random_border_mean=rand.mean(), draws=draws, gate=G, verdict=verdict),
        indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
