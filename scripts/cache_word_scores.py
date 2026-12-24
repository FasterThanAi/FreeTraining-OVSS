"""One GPU pass: cache a score map for EVERY candidate word, so any vocabulary is arithmetic.

    conda activate segov3
    cd ~/SegEarth-OV-3
    cp ~/FreeTraining-OVSS/reference/segearthov3_segmentor.py .
    nohup python ~/FreeTraining-OVSS/scripts/cache_word_scores.py \
        --pool ~/FreeTraining-OVSS/configs/vocab_pool_loveda.json \
        --out ~/outputs/loveda_words/cache \
        > ~/logs/loveda_words.log 2>&1 &

Pre-registration: prereg/predict_vocabulary_calibration.md (07508de).

How it works
------------
Every candidate word becomes its own class: one word per line, no commas. So
the model has num_queries == num_cls == #words and `predict()` skips the
synonym collapse. `result.seg_logits` is then, for every word, the per-query
score the segmentor computes, max(P_sem, P_inst_agg) * S_pres.

A class prompted with a word SET scores the max over those channels. That is
exactly the `.max(1)` over the one-hot query map in `predict()`, and each
query is an independent forward pass, so any vocabulary drawn from the pool
is reproduced with no further GPU time.

What is written
---------------
<out>/<stem>.npz   words (n_words, H/s, W/s) float16, gt (H/s, W/s) uint8
<out>/_meta.json   pool, word order, stride, bg_idx, tau
<out>/_gates.json  FULL-RESOLUTION mIoU at the published tau for every
                   reference vocabulary in the pool file (published / k1 / k3),
                   computed here, before any stride.

The gates are the proof that composition by max is exact. Each must match its
recorded eval.py number (47.38 / 40.90 / 45.13) within 0.10-0.15. If one does
not, nothing built on this cache may be quoted.

Resumable: a tile whose .npz already exists is skipped. Each file is written
to a temporary name and renamed, so a crash cannot leave a half-written tile.
Gate counts are kept per tile in the .npz, so a resumed run still reports them
over every tile.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def word_list(pool, classes, bank=()):
    """Flat word order: classes in dataset order, words in pool order, then the optional concept bank
    (owner -1: a channel that belongs to no class; prereg/predict_concept_bank.md)."""
    words, owner = [], []
    for c, name in enumerate(classes):
        for w in pool[name]:
            if ',' in w:
                raise SystemExit(f'pool word {w!r} contains a comma; one word per line')
            words.append(w)
            owner.append(c)
    for w in bank:
        if ',' in w:
            raise SystemExit(f'bank word {w!r} contains a comma; one word per line')
        words.append(w)
        owner.append(-1)
    if len(set(words)) != len(words):
        raise SystemExit('duplicate word in the pool')
    return words, owner


def vocab_index(vocab, classes, words):
    """{class: [word, ...]} -> list of word-index lists, in class order."""
    pos = {w: i for i, w in enumerate(words)}
    out = []
    for name in classes:
        ws = vocab[name]
        missing = [w for w in ws if w not in pos]
        if missing:
            raise SystemExit(f'vocabulary word(s) {missing} for {name!r} not in the pool')
        out.append([pos[w] for w in ws])
    return out


def compose(L, idx):
    """numpy (n_words, ...) -> (n_classes, ...): max over each class's words,
    the segmentor's synonym collapse."""
    return np.stack([L[ix].max(0) for ix in idx])


def encode_gt(mask, enc, nc):
    """Stored label = class index + 1, 0 = no-data (what confusion_tile and the recorded caches use).
    enc 'one': the mask already is that (reduce_zero_label=True datasets, e.g. LoveDA; the default).
    enc 'zero': mask 0..nc-1 are classes and 255 is ignore (UAVid: reduce_zero_label=False on the dataset class,
    found 29 Nov when the first UAVid smoke run scored 1.01 mIoU with every class shifted by one)."""
    if enc == 'one':
        return mask
    g = np.asarray(mask).astype(np.int64)
    bad = g >= nc
    if np.any(bad & (g != 255)):
        raise SystemExit(f'⛔ mask values {sorted(set(np.unique(g[bad]).tolist()) - {255})} are neither a class nor 255')
    return np.where(bad, 0, g + 1).astype(np.uint8)


def confusion_tile(S, gt, tau, bg, nc):
    """numpy. S (nc, H, W) class scores; gt mask values (0 = no-data, class = v-1).
    The segmentor's rule: argmax, then bg where the winning score < tau."""
    pred = S.argmax(0)
    conf = np.take_along_axis(S, pred[None], 0)[0]
    pred = np.where(conf < tau, bg, pred)
    m = gt > 0
    g = gt[m].astype(np.int64) - 1
    return np.bincount(g * nc + pred[m], minlength=nc * nc).reshape(nc, nc)


def miou_of(C):
    tp = np.diag(C).astype(float)
    den = C.sum(0) + C.sum(1) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(den > 0, 100 * tp / den, np.nan)
    return float(np.nanmean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/cfg_loveda.py')
    ap.add_argument('--pool', required=True)
    ap.add_argument('--img-dir', default='data/LoveDA/img_dir/val')
    ap.add_argument('--ann-dir', default='data/LoveDA/ann_dir/val')
    ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=4,
                    help='cache stride only; the gates are computed at full resolution')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first n tiles')
    ap.add_argument('--tiles', default='', help='optional file of tile stems (one per line): cache only these')
    ap.add_argument('--self-test', action='store_true', help='CPU check of the word order and composition')
    ap.add_argument('--gt-encoding', choices=('one', 'zero'), default='one',
                    help="'one': mask 0 = no-data (default, LoveDA-style); 'zero': mask 0 is a class, 255 ignore (UAVid)")
    ap.add_argument('--max-side', type=int, default=0,
                    help='segmentor max_side (0 = the config default); the recorded UAVid cache used 1008')
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    P = json.loads(Path(args.pool).expanduser().read_text())
    classes, bg, tau = P['classes'], int(P['bg']), float(P['tau'])
    nc = len(classes)
    words, owner = word_list(P['pool'], classes, P.get('bank', ()))
    refs = {n: vocab_index(v, classes, words)
            for n, v in P.get('reference_vocabularies', {}).items()}
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    wfile = out / '_words.txt'
    wfile.write_text('\n'.join(words) + '\n')
    print(f'{len(words)} words over {nc} classes -> {wfile}')

    names = sorted(p.stem for p in Path(args.img_dir).glob('*.png'))
    if not names:
        raise SystemExit(f'no .png under {args.img_dir}')
    if args.tiles:
        want = [t.strip() for t in Path(args.tiles).expanduser().read_text().split() if t.strip()]
        miss = sorted(set(want) - set(names))
        if miss:
            raise SystemExit(f'⛔ {len(miss)} listed tiles have no image under {args.img_dir}, e.g. {miss[0]}')
        names = sorted(set(want))
        print(f'{len(names)} tiles from {args.tiles}')
    if args.limit:
        names = names[:args.limit]
        print(f'⚠️ --limit {args.limit}: a SMOKE TEST (first files in sorted order), '
              f'not a representative subset')

    sys.path.insert(0, os.getcwd())
    try:
        import segearthov3_segmentor  # noqa: F401
        import custom_datasets        # noqa: F401
        import custom_transforms      # noqa: F401
    except ImportError as e:
        raise SystemExit(f'run from inside ~/SegEarth-OV-3 ({e})')
    import torch
    from mmengine.config import Config
    from mmseg.apis import init_model, inference_model

    cfg = Config.fromfile(args.config)
    root = getattr(cfg, 'data_root', None)
    if root and str(root) not in str(args.img_dir):
        raise SystemExit(f'⛔ config data_root {root!r} does not match --img-dir {args.img_dir!r}')
    if not cfg.test_dataloader['dataset'].get('reduce_zero_label', True):
        raise SystemExit('this script assumes reduce_zero_label=True (mask 0 = no-data)')
    cfg.model.classname_path = str(wfile)
    if args.max_side:
        cfg.model.max_side = args.max_side
    model = init_model(cfg, device='cuda')
    if args.max_side and int(getattr(model, 'max_side', 0) or 0) != args.max_side:
        raise SystemExit(f'⛔ not the instrumented segmentor, or max_side != {args.max_side}')
    if model.num_queries != len(words) or model.num_cls != len(words):
        raise SystemExit(f'model built {model.num_queries} queries / {model.num_cls} classes '
                         f'from {len(words)} words -- the word file was not one word per line')
    if getattr(model, 'class_scale', None) is not None:
        raise SystemExit('config sets class_scale; the cache must be the raw per-word scores')

    (out / '_meta.json').write_text(json.dumps(dict(
        pool_file=str(args.pool), classes=classes, bg=bg, tau=tau, words=words,
        owner=owner, stride=args.stride, config=args.config, img_dir=args.img_dir, max_side=args.max_side, gt_encoding=args.gt_encoding,
        prereg=P.get('prereg')), indent=1))

    t0, done = time.time(), 0
    for i, name in enumerate(names, 1):
        f = out / f'{name}.npz'
        if f.exists():
            continue
        gt = encode_gt(np.array(Image.open(f'{args.ann_dir}/{name}.png')), args.gt_encoding, nc)
        res = inference_model(model, f'{args.img_dir}/{name}.png')
        L = res.seg_logits.data.float()                         # (n_words, H, W) on GPU
        if L.shape[0] != len(words) or tuple(L.shape[1:]) != gt.shape:
            raise SystemExit(f'{name}: seg_logits {tuple(L.shape)} vs gt {gt.shape}')
        gates = {}
        for n, idx in refs.items():                              # FULL resolution
            S = torch.stack([L[ix].max(0).values for ix in idx]).cpu().numpy()
            gates[n] = confusion_tile(S, gt, tau, bg, nc)
        s = args.stride
        Ln = L[:, ::s, ::s].cpu().numpy().astype(np.float16)
        tmp = out / f'{name}.tmp.npz'
        np.savez_compressed(tmp, words=Ln, gt=gt[::s, ::s].astype(np.uint8),
                            **{f'gate_{n}': c for n, c in gates.items()})
        tmp.rename(f)
        done += 1
        if done % 50 == 0 or i == len(names):
            el = time.time() - t0
            print(f'  {i}/{len(names)}  {el / done:.2f} s/tile  '
                  f'eta {el / done * (len(names) - i) / 60:.0f} min', flush=True)

    # ---- gates, over every tile (including ones cached by an earlier run)
    tot = {n: np.zeros((nc, nc), np.int64) for n in refs}
    for name in names:
        z = np.load(out / f'{name}.npz')
        for n in refs:
            tot[n] += z[f'gate_{n}']
    rec = P.get('recorded_eval', {})
    res = {}
    print('\nGATES -- full resolution, published tau, every tile:')
    for n, C in tot.items():
        m = miou_of(C)
        res[n] = m
        r = rec.get(n)
        tag = '' if r is None else f'  recorded eval.py {r:.2f}  (Δ {m - r:+.2f})'
        print(f'  {n:<10} {m:.2f}{tag}')
    (out / '_gates.json').write_text(json.dumps(dict(
        miou=res, recorded=rec, tiles=len(names), limited=bool(args.limit)), indent=1))
    if args.limit:
        print('  (a --limit run: these are NOT comparable with the recorded numbers)')


def self_test():
    pool = {'a': ['a1', 'a2'], 'b': ['b1']}
    m = np.array([[0, 1, 2, 255]], np.uint8)
    assert encode_gt(m, 'one', 3) is m
    assert encode_gt(m, 'zero', 3).tolist() == [[1, 2, 3, 0]]
    w, o = word_list(pool, ['a', 'b'], ['x', 'y'])
    assert w == ['a1', 'a2', 'b1', 'x', 'y'] and o == [0, 0, 1, -1, -1], (w, o)
    for bad in (dict(pool=pool, classes=['a', 'b'], bank=['a1']), dict(pool=pool, classes=['a', 'b'], bank=['p,q'])):
        try:
            word_list(**bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f'word_list accepted {bad}')
    idx = vocab_index({'a': ['a1', 'a2'], 'b': ['b1']}, ['a', 'b'], w)
    L = np.random.default_rng(0).random((5, 3, 4)).astype(np.float32)
    S = compose(L, idx)
    assert np.array_equal(S[0], np.maximum(L[0], L[1])) and np.array_equal(S[1], L[2])
    print('self-test passed: word order with a bank, duplicate/comma refusal, max composition')


if __name__ == '__main__':
    main()
