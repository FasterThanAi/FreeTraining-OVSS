"""Choosing the vocabulary WITHOUT labels, from segmentation's one-class-per-pixel constraint.

WHY THIS CAN WORK WHERE TWELVE LABEL-FREE RULES FAILED. Those rules tried to recover a
per-class *threshold* from a per-class scalar. This asks a different question: which
WORDS. SAM 3 grounds every class prompt in its own forward pass and the classes meet only
at the final argmax (joint_grounding.py tried to make them compete inside the model and
failed). In a CLIP softmax a prompt that also describes a neighbouring class is punished
automatically; in SAM 3 it is not, so prompt COLLISIONS are invisible to the model. But a
segmentation must give each pixel exactly one class, so collisions are measurable from
outside with no labels:

    exclusivity  E(V) = mean over pixels of  s_(1)(x) - s_(2)(x)

the margin of the winning class over the runner-up, all classes, all pixels (no-data
pixels included -- nothing here reads a label). It falls when two prompts claim the same
pixels (UAVid `vegetation` on trees, DLRSD `field` on courts, `shrubs` on trees) and when a
prompt claims too little (Potsdam `low vegetation`, DLRSD `trailer`). No parameter.

MODES (all CPU, existing caches, labels used ONLY to score the choice afterwards):
  --words CACHE        LoveDA 36-word pool (cache_word_scores.py). Greedy per-class search
                       over word subsets maximising E, from the canonical one-word
                       vocabulary `k1` (no human tuning) and from the published one.
  --pair A B           two caches of one dataset that differ in some class prompts
                       (DLRSD published vs v2; UAVid `vegetation` vs `low vegetation`). Every
                       combination of the differing classes is scored.
  --scales CACHE       side arm: label-free class scales fitted so the scores at each pixel
                       sum to one (least squares, w >= 0), argmax(w s), threshold the raw s.

Pre-registration: prereg/predict_vocab_labelfree.md. The statistic, the search and the
pixel sample are fixed there and may not change after a real cache is read.

    python scripts/vocab_labelfree.py --words ~/outputs/loveda_words/cache --md ~/outputs/vlf/loveda.md
    python scripts/test_vocab_labelfree.py
"""
import argparse
import itertools
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PX_PER_TILE = 8192          # pre-registered pixel sample per tile
SEED = 0
MAX_PASSES = 3


# ----------------------------------------------------------------- statistics
def top2(S):
    """S (n_px, n_cls) -> (top1, top2) per pixel."""
    if S.shape[1] == 1:
        return S[:, 0], np.zeros(len(S), S.dtype)
    p = np.partition(S, S.shape[1] - 2, axis=1)
    return p[:, -1], p[:, -2]


def exclusivity(S):
    a, b = top2(S)
    return float(np.mean(a - b))


def coverage(S):
    return float(np.mean(S.max(1)))


STATS = {'exclusivity': exclusivity, 'coverage': coverage}


def miou_at(S, gt, tau, bg, nc):
    """Published decision rule on sampled pixels. gt holds RAW mask values
    (0 = no-data, v -> class v-1). Returns (full mIoU, catch-all-excluded mIoU)."""
    v = gt > 0
    g = gt[v].astype(np.int64) - 1
    Sv = S[v]
    pred = Sv.argmax(1)
    pred[Sv.max(1) < tau] = bg
    ncol = max(nc, bg + 1)
    C = np.bincount(g * ncol + pred, minlength=nc * ncol).reshape(nc, ncol)
    tp = np.diag(C[:, :nc]).astype(float)
    union = C.sum(1) + C[:, :nc].sum(0) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(union > 0, tp / union, np.nan)
    real = [c for c in range(nc) if c != bg]
    return 100 * float(np.nanmean(iou)), 100 * float(np.nanmean(iou[real])), iou


# ----------------------------------------------------------------- sampling
def tile_index(stem, size, k):
    rng = np.random.default_rng([SEED, zlib.crc32(stem.encode())])
    return rng.choice(size, size=min(k, size), replace=False)


def load_words(cache, px=PX_PER_TILE, limit=0):
    cache = Path(cache).expanduser()
    meta = json.loads((cache / '_meta.json').read_text())
    files = sorted(p for p in cache.glob('*.npz') if not p.name.endswith('.tmp.npz'))
    if limit:
        files = files[:limit]
    X, G = [], []
    for f in files:
        z = np.load(f)
        W = z['words']
        idx = tile_index(f.stem, W.shape[1] * W.shape[2], px)
        X.append(W.reshape(W.shape[0], -1)[:, idx].T.astype(np.float16))
        G.append(z['gt'].reshape(-1)[idx])
    return meta, np.concatenate(X), np.concatenate(G), len(files)


def load_full(cache, px=PX_PER_TILE, limit=0, stems=None, exclude_re=None):
    import re
    import labels
    cache = Path(cache).expanduser()
    LB = labels.from_cache(cache)
    files = sorted(cache.glob('*.npz'))
    if exclude_re:
        files = [f for f in files if not re.search(exclude_re, f.stem)]
    if stems is not None:
        files = [f for f in files if f.stem in stems]
    if limit:
        files = files[:limit]
    X, G = [], []
    for f in files:
        z = np.load(f)
        if 'logits' not in z.files:
            raise SystemExit(f'{f} has no `logits` (not a --cache-full cache)')
        L = z['logits']
        idx = tile_index(f.stem, L.shape[1] * L.shape[2], px)
        X.append(L.reshape(L.shape[0], -1)[:, idx].T.astype(np.float16))
        G.append(z['gt'].reshape(-1)[idx])
    names = [str(x) for x in np.load(files[0], allow_pickle=True)['classes']]
    return LB, names, np.concatenate(X), np.concatenate(G), [f.stem for f in files]


# ----------------------------------------------------------------- search
def compose(X, vocab):
    return np.stack([X[:, list(v)].max(1) for v in vocab], 1).astype(np.float32)


def subsets(ix):
    ix = sorted(ix)
    return [s for k in range(1, len(ix) + 1) for s in itertools.combinations(ix, k)]


def greedy(X, owner_sets, start, score_fn, log=None):
    """Per-class coordinate ascent over word subsets; keep strict improvements only.
    The catch-all is searched too: its words decide which class wins."""
    vocab = [tuple(v) for v in start]
    cols = [X[:, list(v)].max(1).astype(np.float32) for v in vocab]
    S = np.stack(cols, 1)
    best = score_fn(S)
    for _ in range(MAX_PASSES):
        moved = False
        for c, pool in enumerate(owner_sets):
            for sub in subsets(pool):
                if sub == vocab[c]:
                    continue
                S[:, c] = X[:, list(sub)].max(1)
                sc = score_fn(S)
                if sc > best + 1e-9:
                    best, vocab[c], moved = sc, sub, True
                S[:, c] = X[:, list(vocab[c])].max(1)
        if log:
            log(f'    pass: {best:.5f}')
        if not moved:
            break
    return vocab, best


# ----------------------------------------------------------------- modes
def run_words(args, log=print):
    meta, X, G, ntiles = load_words(args.words, args.px, args.limit)
    classes, bg, tau, words = meta['classes'], int(meta['bg']), float(meta['tau']), meta['words']
    owner = meta.get('owner')
    nc = len(classes)
    owner_sets = [[i for i, o in enumerate(owner) if o == c] for c in range(nc)]
    pool_file = Path(args.pool or meta.get('pool_file', ''))
    if not pool_file.is_file():
        pool_file = Path(__file__).resolve().parent.parent / 'configs/vocab_pool_loveda.json'
    P = json.loads(pool_file.read_text())
    wpos = {w: i for i, w in enumerate(words)}
    refs = {n: [tuple(sorted(wpos[w] for w in v[cls])) for cls in classes]
            for n, v in P['reference_vocabularies'].items()}
    log(f'{ntiles} tiles, {len(G)} sampled pixels, {len(words)} words, tau {tau}')

    def ev(v):
        return miou_at(compose(X, v), G, tau, bg, nc)

    res = {'ref': {}, 'arms': {}}
    for n, v in refs.items():
        f, r, _ = ev(v)
        res['ref'][n] = dict(vocab=v, miou=f, real=r, E=exclusivity(compose(X, v)))
        log(f'  ref {n:10s} mIoU {f:.2f}  excl {r:.2f}  E {res["ref"][n]["E"]:.5f}')
    fixed = [r for r in P.get('recorded_eval', {}).items()]
    for start in ('k1', 'published'):
        for stat in ('exclusivity', 'coverage'):
            v, sc = greedy(X, owner_sets, refs[start], lambda S, s=stat: STATS[s](S), log)
            f, r, _ = ev(v)
            res['arms'][f'{stat}_from_{start}'] = dict(vocab=v, miou=f, real=r, score=sc)
            log(f'  {stat:11s} from {start:9s} -> mIoU {f:.2f} excl {r:.2f}')
        # label ceiling: the same search maximising mIoU at the published tau (PEEKS)
        v, sc = greedy(X, owner_sets, refs[start], lambda S: miou_at(S, G, tau, bg, nc)[0], log)
        f, r, _ = ev(v)
        res['arms'][f'ORACLE_from_{start}'] = dict(vocab=v, miou=f, real=r)
        log(f'  ORACLE      from {start:9s} -> mIoU {f:.2f} (peeks at labels)')
    return res, dict(classes=classes, words=words, recorded=dict(fixed), tiles=ntiles,
                     px=len(G))


def run_pair(args, log=print):
    LA, nA, XA, GA, stA = load_full(args.pair[0], args.px, args.limit, None, args.exclude_re)
    LB_, nB, XB, GB, stB = load_full(args.pair[1], args.px, args.limit, set(stA), args.exclude_re)
    if stA != stB:
        keep = set(stA) & set(stB)
        raise SystemExit(f'tile lists differ ({len(stA)} vs {len(stB)}, {len(keep)} shared); '
                         f'pass caches over the same tiles')
    if len(nA) != len(nB):
        raise SystemExit('the two caches have different class counts')
    if not np.array_equal(GA, GB):
        raise SystemExit('ground truth differs between the caches: not the same tiles/pixels')
    nc, bg, tau = len(nA), LA.bg - 1, args.tau
    D = [c for c in range(nc) if nA[c] != nB[c]]
    same = [c for c in range(nc) if c not in D]
    diff_same = float(np.abs(XA[:, same].astype(np.float32)
                             - XB[:, same].astype(np.float32)).max()) if same else 0.0
    log(f'{len(stA)} tiles, {len(GA)} px, tau {tau}; differing classes: '
        + ', '.join(f'{nA[c]}->{nB[c]}' for c in D)
        + f'; max |Δ| on untouched channels {diff_same:.4f}')
    combos = []
    for mask in itertools.product([0, 1], repeat=len(D)):
        S = XA.astype(np.float32).copy()
        for c, m in zip(D, mask):
            if m:
                S[:, c] = XB[:, c]
        f, r, _ = miou_at(S, GA, tau, bg, nc)
        combos.append(dict(mask=mask, E=exclusivity(S), C=coverage(S), miou=f, real=r))
    base = combos[0]
    marg = []
    for k, c in enumerate(D):
        m = tuple(1 if j == k else 0 for j in range(len(D)))
        alt = next(x for x in combos if x['mask'] == m)
        marg.append(dict(cls=f'{nA[c]}->{nB[c]}', dE=alt['E'] - base['E'],
                         dC=alt['C'] - base['C'], dmiou=alt['miou'] - base['miou']))
    pick_E = max(combos, key=lambda x: x['E'])
    pick_C = max(combos, key=lambda x: x['C'])
    best = max(combos, key=lambda x: x['miou'])
    return dict(combos=combos, marg=marg, pick_E=pick_E, pick_C=pick_C, best=best,
                untouched=diff_same, D=[(nA[c], nB[c]) for c in D]), \
        dict(tiles=len(stA), px=len(GA))


def nnls(A, b):
    try:
        from scipy.optimize import nnls as _n
        return _n(A, b)[0]
    except Exception:                                   # noqa: BLE001
        w = np.linalg.lstsq(A, b, rcond=None)[0]
        for _ in range(200):                            # projected fallback
            w = np.clip(w, 0, None)
            g = A.T @ (A @ w - b)
            w = w - g / (np.linalg.norm(A, 2) ** 2)
        return np.clip(w, 0, None)


def run_scales(args, log=print):
    LB, names, X, G, st = load_full(args.scales, args.px, args.limit, None, args.exclude_re)
    nc, bg, tau = len(names), LB.bg - 1, args.tau
    S = X.astype(np.float32)
    # sum-to-one over ALL pixels (no labels): normal equations on the sample
    w = nnls(S.T @ S, S.T @ np.ones(len(S)))
    w = w / np.exp(np.mean(np.log(np.maximum(w, 1e-6))))
    f0, r0, i0 = miou_at(S, G, tau, bg, nc)
    v = G > 0
    g = G[v].astype(np.int64) - 1
    Sv = S[v]
    pred = (Sv * w).argmax(1)
    pred[Sv[np.arange(len(Sv)), pred] < tau] = bg
    ncol = max(nc, bg + 1)
    C = np.bincount(g * ncol + pred, minlength=nc * ncol).reshape(nc, ncol)
    tp = np.diag(C[:, :nc]).astype(float)
    un = C.sum(1) + C[:, :nc].sum(0) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(un > 0, tp / un, np.nan)
    real = [c for c in range(nc) if c != bg]
    f1, r1 = 100 * float(np.nanmean(iou)), 100 * float(np.nanmean(iou[real]))
    log(f'{len(st)} tiles: published {f0:.2f} -> sum-to-one scales {f1:.2f}  '
        f'(excl {r0:.2f} -> {r1:.2f})')
    return dict(w=dict(zip(names, map(float, w))), base=f0, scaled=f1, base_real=r0,
                scaled_real=r1, d=f1 - f0, d_real=r1 - r0,
                per_class=dict(zip(names, map(float, 100 * (iou - i0))))), \
        dict(tiles=len(st), px=len(G))


# ----------------------------------------------------------------- report
def report(mode, res, info, args):
    L = [f'# Label-free vocabulary — `{mode}`\n',
         f'- input: `{args.words or args.pair or args.scales}` | tiles {info["tiles"]} | '
         f'sampled pixels {info["px"]} ({args.px}/tile, seed {SEED})\n']
    if mode == 'words':
        ref, arms = res['ref'], res['arms']
        k1, pub = ref['k1']['miou'], ref['published']['miou']
        L += ['| vocabulary | mIoU | excl. catch-all | words |', '|---|---|---|---|']
        for n, d in list(ref.items()) + list(arms.items()):
            wl = '; '.join('+'.join(info['words'][i] for i in v) for v in d['vocab'])
            L.append(f'| `{n}` | **{d["miou"]:.2f}** | {d["real"]:.2f} | {wl} |')
        e = arms['exclusivity_from_k1']['miou']
        c = arms['coverage_from_k1']['miou']
        bar = k1 + 0.5 * (pub - k1)
        L += ['\n## Predictions (prereg/predict_vocab_labelfree.md)\n',
              '| | test | value | |', '|---|---|---|---|',
              f'| G0 | published reproduces the recorded 47.38 within 0.3 | {pub:.2f} | '
              + ('✅' if abs(pub - 47.38) <= 0.3 else '⛔ STOP') + ' |',
              f'| **V1** ⭐ | exclusivity from k1 ≥ k1 + 50% of (published − k1) = {bar:.2f} | '
              f'{e:.2f} | ' + ('✅' if e >= bar else '⛔') + ' |',
              f'| V3 | exclusivity from k1 beats coverage from k1 | {e:.2f} vs {c:.2f} | '
              + ('✅' if e > c else '⛔') + ' |',
              f'| V4 | exclusivity from published loses < 0.5 vs published | '
              f'{arms["exclusivity_from_published"]["miou"] - pub:+.2f} | '
              + ('✅' if arms['exclusivity_from_published']['miou'] - pub > -0.5 else '⛔')
              + ' |']
    elif mode == 'pair':
        L += [f'Untouched channels max |Δ| = {res["untouched"]:.4f} (must be ~0: same model, '
              'same tiles)\n',
              '| combination | E (exclusivity) | coverage | mIoU | excl. |', '|---|---|---|---|---|']
        for x in res['combos']:
            nm = ', '.join(b if m else a for (a, b), m in zip(res['D'], x['mask']))
            L.append(f'| {nm} | {x["E"]:.5f} | {x["C"]:.5f} | **{x["miou"]:.2f}** | {x["real"]:.2f} |')
        L += ['\n**Per-class decisions** (one class swapped, the rest as in the first cache):\n',
              '| swap | ΔE | Δcoverage | Δ mIoU | scorable (|Δ| ≥ 0.2) | E agrees |',
              '|---|---|---|---|---|---|']
        for m in res['marg']:
            sc = abs(m['dmiou']) >= 0.2
            ag = (m['dE'] > 0) == (m['dmiou'] > 0)
            L.append(f'| {m["cls"]} | {m["dE"]:+.5f} | {m["dC"]:+.5f} | {m["dmiou"]:+.2f} | '
                     f'{"yes" if sc else "no"} | ' + (('✅' if ag else '⛔') if sc else '—') + ' |')
        L.append(f'\nCriterion picks **{res["pick_E"]["miou"]:.2f}**; label-best combination '
                 f'{res["best"]["miou"]:.2f}; first cache {res["combos"][0]["miou"]:.2f}; '
                 f'coverage picks {res["pick_C"]["miou"]:.2f}.')
    else:
        L += [f'Published {res["base"]:.2f} → sum-to-one scales **{res["scaled"]:.2f}** '
              f'(**{res["d"]:+.2f}**; excl. catch-all {res["d_real"]:+.2f})\n',
              '| class | w | Δ IoU |', '|---|---|---|']
        for k, wv in res['w'].items():
            L.append(f'| {k} | {wv:.3f} | {res["per_class"][k]:+.2f} |')
        L.append(f'\n**S1** (≥ +0.5): ' + ('✅' if res['d'] >= 0.5 else '⛔'))
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--words')
    g.add_argument('--pair', nargs=2)
    g.add_argument('--scales')
    ap.add_argument('--tau', type=float, default=None, help='published tau (pair/scales)')
    ap.add_argument('--pool', default=None)
    ap.add_argument('--px', type=int, default=PX_PER_TILE)
    ap.add_argument('--exclude-re', default=None)
    ap.add_argument('--limit', type=int, default=0, help='smoke test only')
    ap.add_argument('--md', default=None)
    args = ap.parse_args()
    if (args.pair or args.scales) and args.tau is None:
        raise SystemExit('--tau (the published threshold) is required')
    mode = 'words' if args.words else 'pair' if args.pair else 'scales'
    res, info = {'words': run_words, 'pair': run_pair, 'scales': run_scales}[mode](args)
    text = report(mode, res, info, args)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f'\nwritten: {p}')


if __name__ == '__main__':
    main()
