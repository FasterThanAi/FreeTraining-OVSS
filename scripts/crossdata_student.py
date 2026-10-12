"""Cross-dataset student: train ONE SegFormer on four other datasets, test on LoveDA with ZERO
LoveDA labels. Pre-registered in prereg/predict_crossdata_student.md.

WHY. The 200-tile students beat calibrated SAM 3 (STUDENT_RESULTS), but they spend 200 LoveDA
labels, so the pipeline is no longer training-free on LoveDA. Here the student never sees a LoveDA
label: it learns from DLRSD, UAVid, Potsdam and Vaihingen, whose classes are mapped onto LoveDA's
(configs/crossdata_loveda.json). SAM 3 stays frozen. Nothing on LoveDA is fitted with labels except
the arm marked ORACLE, which is a ceiling and says so.

ARMS on the LoveDA evaluation tiles (all of them by default):
  A    SAM 3 at the published τ (SegEarth-OV3 as released)          zero LoveDA labels
  SS   the cross-dataset student alone (argmax)                       zero LoveDA labels
  FZ   SAM 3 fused with the student at the PRE-REGISTERED α           zero LoveDA labels
         pred = argmax_c [log s_c + α·log p_student(c)], keep if s_pred ≥ τ (raw score, published τ)
  FO   the same with α chosen ON LOVEDA LABELS from the grid           ⛔ ORACLE, a ceiling only

A LoveDA class with no training pixel in any source is never predicted by the student alone, and in
the fusion its student term is set to the pixel's best student log-probability, so the student
neither votes for nor against it: SAM 3 decides it alone.

SCALE. `--scale native` trains on each source at its own cache grid. `--scale gsd` first resizes
every source tile so one pixel covers LoveDA's ground size (0.3 m): Potsdam's 5 cm tiles shrink 6x.
Tiles smaller than the crop are packed side by side into it (a mosaic), so no crop is mostly padding.

    python scripts/crossdata_student.py --map configs/crossdata_loveda.json \
        --source potsdam=~/outputs/potsdam_full/cache --img potsdam=DIR ... \
        --target-cache ~/outputs/loveda_full_all/cache --target-img-dirs DIR --tau 0.5 \
        --scale gsd --arch segformer-b2 --out ~/outputs/crossdata/gsd --json out.json --md out.md
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from crossdata import IGNORE, Source, find_images, image_width, load_map, parse_kv   # noqa: E402
from student_distill import MEAN, STD, build_model, predict_logp, scores              # noqa: E402
from proto_head import hist_split                                                      # noqa: E402
from tau_oracle import confusion_at, NBINS                                             # noqa: E402

ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


# ------------------------------------------------------------------ training data
class TileStore:
    """Image (uint8) and mapped label (uint8) of a source tile on the TRAINING grid, kept in memory."""

    def __init__(self, src, imgs, factor):
        self.src, self.imgs, self.factor, self.mem = src, imgs, factor, {}

    def get(self, stem):
        v = self.mem.get(stem)
        if v is None:
            from PIL import Image
            lab = self.src.mapped(stem)
            H, W = lab.shape
            f = self.factor[stem]
            h, w = max(1, int(round(H * f))), max(1, int(round(W * f)))
            if (h, w) != (H, W):
                lab = np.asarray(Image.fromarray(lab).resize((w, h), Image.NEAREST))
            im = Image.open(self.imgs[stem]).convert('RGB')
            if im.size != (w, h):
                im = im.resize((w, h), Image.BILINEAR)        # antialiased when shrinking
            v = self.mem[stem] = (np.asarray(im), lab)
        return v


def make_crop(store, stems, rng, crop):
    """One crop x crop training sample: a random window of a large tile, or several small tiles
    packed row by row (a mosaic). Unfilled area: image at the mean colour, label IGNORE."""
    img = np.zeros((crop, crop, 3), np.float32)
    lab = np.full((crop, crop), IGNORE, np.uint8)
    im, lb = store.get(stems[rng.integers(len(stems))])
    H, W = lb.shape
    if H >= crop and W >= crop:
        r0, c0 = rng.integers(0, H - crop + 1), rng.integers(0, W - crop + 1)
        img[:] = (im[r0:r0 + crop, c0:c0 + crop].astype(np.float32) / 255.0 - MEAN) / STD
        lab[:] = lb[r0:r0 + crop, c0:c0 + crop]
        return img, lab
    y, n = 0, 0
    while y < crop and n < 64:
        x, row_h = 0, 0
        while x < crop and n < 64:
            if n:
                im, lb = store.get(stems[rng.integers(len(stems))])
            n += 1
            H, W = lb.shape
            h, w = min(H, crop - y), min(W, crop - x)
            r0, c0 = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
            img[y:y + h, x:x + w] = (im[r0:r0 + h, c0:c0 + w].astype(np.float32) / 255.0 - MEAN) / STD
            lab[y:y + h, x:x + w] = lb[r0:r0 + h, c0:c0 + w]
            x += w; row_h = max(row_h, h)
        y += row_h
    return img, lab


def train(stores, pools, weights, nc, a, seed, torch, log):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(nc, a.arch, torch, pretrained=not a.no_pretrained, weights=a.student_weights).to(dev)
    if a.arch.startswith('segformer-'):
        from segformer_lite import param_groups
        opt = torch.optim.AdamW(param_groups(model, a.lr), lr=a.lr)
        wu = min(150, a.iters // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: min(1.0, (i + 1) / max(1, wu)) * (1 - i / a.iters) ** 0.9)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (1 - i / a.iters) ** 0.9)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    names = list(pools)
    p = np.asarray([weights[k] for k in names], np.float64); p /= p.sum()
    drawn = {k: 0 for k in names}
    model.train()
    t0 = time.time()
    loss = None
    for it in range(a.iters):
        opt.zero_grad()
        for _ in range(a.accum):
            xs, ys = [], []
            for _b in range(a.batch):
                k = names[rng.choice(len(names), p=p)]
                drawn[k] += 1
                x, y = make_crop(stores[k], pools[k], rng, a.crop)
                r = int(rng.integers(0, 4))
                x, y = np.rot90(x, r), np.rot90(y, r)
                if rng.random() < 0.5:
                    x, y = x[:, ::-1], y[:, ::-1]
                xs.append(np.ascontiguousarray(x.transpose(2, 0, 1))); ys.append(np.ascontiguousarray(y))
            x = torch.from_numpy(np.stack(xs)).to(dev)
            y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(dev)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                out = model(x)
            loss = lossf(out.float(), y)
            if not torch.isfinite(loss):
                raise SystemExit(f'loss is {loss.item()} at iteration {it + 1}; fatal')
            (loss / a.accum).backward()
        opt.step(); sched.step()
        if (it + 1) % max(1, a.iters // 20) == 0:
            mem = f', peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' if dev == 'cuda' else ''
            el = time.time() - t0
            log(f'    iter {it + 1}/{a.iters} loss {loss.item():.4f} ({el:.0f}s, about '
                f'{el / (it + 1) * (a.iters - it - 1) / 60:.0f} min left{mem})')
    log(f'    crops drawn per dataset: {drawn}')
    model.eval()
    return model


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--source', action='append', required=True, help='NAME=CACHE_DIR (repeatable)')
    ap.add_argument('--img', action='append', required=True, help='NAME=IMAGE_DIR (repeatable)')
    ap.add_argument('--target-cache', required=True)
    ap.add_argument('--target-img-dirs', nargs='+', required=True)
    ap.add_argument('--tau', type=float, required=True, help="the target's PUBLISHED threshold (LoveDA 0.5)")
    ap.add_argument('--gate-a', type=float, default=None,
                    help='recorded full mIoU of arm A on these tiles (LoveDA, all 1669: 47.37); fatal if '
                         'the cache gives something else (±0.05)')
    ap.add_argument('--eval-list', default=None, help='file of target tile names (default: every tile)')
    ap.add_argument('--max-eval', type=int, default=0, help='debug: first N evaluation tiles only')
    ap.add_argument('--scale', choices=['native', 'gsd'], default='gsd')
    ap.add_argument('--balance', choices=['dataset', 'tile'], default='dataset',
                    help='dataset: every source drawn equally often; tile: in proportion to its tiles')
    ap.add_argument('--alpha', type=float, default=1.0, help='the PRE-REGISTERED fusion weight of FZ')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--arch', default='segformer-b2',
                    choices=['resnet18', 'tiny'] + [f'segformer-b{i}' for i in range(6)])
    ap.add_argument('--student-weights', default=None)
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--iters', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--md'); ap.add_argument('--json')
    a = ap.parse_args()
    if a.alpha not in ALPHAS:
        raise SystemExit(f'--alpha {a.alpha} is not on the grid {ALPHAS}; fatal')
    if a.lr is None:
        a.lr = 6e-5 if a.arch.startswith('segformer-') else 3e-4
    import torch

    out = Path(a.out).expanduser(); (out / 'models').mkdir(parents=True, exist_ok=True)
    logf = open(out / 'log.txt', 'a')

    def log(s=''):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    cmap = load_map(a.map)
    tgt = cmap['target_classes']
    nc = len(tgt)
    bg = tgt.index('background')
    real = [c for c in range(nc) if c != bg]

    # ---- the stamp: checkpoints must never outlive their inputs
    stamp = dict(sources={k: sorted(str(Path(c).expanduser().resolve()) for c in v)
                          for k, v in parse_kv(a.source, '--source').items()},
                 map=hashlib.sha1(Path(a.map).expanduser().read_bytes()).hexdigest(),
                 scale=a.scale, balance=a.balance, arch=a.arch, iters=a.iters, batch=a.batch,
                 accum=a.accum, crop=a.crop, lr=a.lr, pretrained=not a.no_pretrained)
    sf = out / 'inputs.json'
    if sf.exists() and json.loads(sf.read_text()) != stamp:
        raise SystemExit(f'{out} was produced from different inputs; delete it or use another --out '
                         f'(fatal: its checkpoints would be reused)\n  old {sf.read_text()}\n  new {json.dumps(stamp)}')
    sf.write_text(json.dumps(stamp))

    # ---- sources
    srcs = {k: Source(k, v, cmap) for k, v in parse_kv(a.source, '--source').items()}
    imgdirs = parse_kv(a.img, '--img')
    if set(imgdirs) != set(srcs):
        raise SystemExit(f'--img names {sorted(imgdirs)} != --source names {sorted(srcs)}; fatal')
    stores, pools, train_px = {}, {}, np.zeros(nc, np.int64)
    for k, src in srcs.items():
        stems = sorted(src.files)
        imgs = find_images(stems, imgdirs[k])
        factor = {}
        if a.scale == 'gsd':
            if src.gsd is None:
                raise SystemExit(f'{k}: no gsd_m in the map file; needed for --scale gsd; fatal')
        keep, px = [], np.zeros(nc, np.int64)
        for s in stems:
            lab = src.mapped(s)
            c = np.bincount(lab[lab != IGNORE], minlength=nc)[:nc]
            if c.sum() == 0:
                continue                                   # nothing to learn on this tile
            keep.append(s); px += c
            factor[s] = (src.gsd * image_width(imgs[s]) / lab.shape[1] / cmap['target_gsd_m']
                         if a.scale == 'gsd' else 1.0)
        if not keep:
            raise SystemExit(f'{k}: no tile has a mapped pixel; fatal')
        f = np.array([factor[s] for s in keep])
        pools[k] = keep
        stores[k] = TileStore(src, imgs, factor)
        train_px += px
        log(f'{k}: {len(keep)} training tiles (of {len(stems)}; {src.excluded} excluded by name), '
            f'scale factor {f.min():.3f}-{f.max():.3f} | classes: '
            + ', '.join(f'{tgt[c]} {100 * px[c] / px.sum():.1f}%' for c in range(nc) if px[c]))
    present = train_px > 0
    absent = [tgt[c] for c in range(nc) if not present[c]]
    log(f'training pixels by LoveDA class: '
        + ', '.join(f'{tgt[c]} {100 * train_px[c] / train_px.sum():.2f}%' for c in range(nc)))
    if absent:
        log(f'⛔ absent from every source, left to SAM 3: {absent}')
    weights = {k: (1.0 if a.balance == 'dataset' else len(pools[k])) for k in pools}

    # ---- target tiles, and arm A first (cheap, and its gate must pass before any GPU time)
    tc = Path(a.target_cache).expanduser()
    tsrc = Source('target', [tc], cmap)
    if tsrc.names != tgt:
        raise SystemExit(f'target cache classes {tsrc.names} != map target_classes {tgt}; fatal')
    ev = sorted(tsrc.files)
    if a.eval_list:
        want = [ln.strip() for ln in Path(a.eval_list).expanduser().read_text().split() if ln.strip()]
        miss = [s for s in want if s not in tsrc.files]
        if miss:
            raise SystemExit(f'{len(miss)} --eval-list tiles are not in the target cache; fatal')
        ev = sorted(want)
    if a.max_eval:
        ev = ev[:a.max_eval]
    timgs = find_images(ev, a.target_img_dirs)
    ones = np.ones(nc)
    tau = np.full(nc, a.tau)

    def load_t(s):
        z = np.load(tsrc.files[s])
        if 'logits' not in z.files:
            raise SystemExit(f'{s}: target cache has no `logits` (needs --cache-full); fatal')
        gt = z['gt'].astype(np.int64)
        m = gt > 0
        return z, gt, m

    HA = np.zeros((nc, nc, NBINS), np.int64)
    for i, s in enumerate(ev):
        z, gt, m = load_t(s)
        if m.any():
            S = z['logits'].astype(np.float32).reshape(nc, -1)[:, m.ravel()].T
            HA += hist_split(S, None, gt[m].astype(np.int32), ones, 0, nc, NBINS)
        if (i + 1) % 500 == 0 or i + 1 == len(ev):
            log(f'  arm A {i + 1}/{len(ev)}')
    A = scores(confusion_at(HA, tau, bg, NBINS), bg)
    log(f'A (SAM 3, published τ {a.tau}) on {len(ev)} target tiles: full {A[0]:.2f} | land cover {A[1]:.2f}')
    if a.gate_a is not None:
        if abs(A[0] - a.gate_a) > 0.05:
            raise SystemExit(f'⛔ GATE: arm A gives {A[0]:.2f}, recorded {a.gate_a}; the target cache or '
                             f'tile list is not the recorded one. Fatal, before any training.')
        log(f'✅ gate: A reproduces {a.gate_a} ({A[0]:.2f})')

    # ---- per seed: train (or reload), then evaluate every arm exactly over every labelled pixel
    res = []
    for seed in a.seeds:
        ck = out / 'models' / f'{a.scale}_s{seed}.pt'
        m_ = build_model(nc, a.arch, torch, pretrained=False)
        if ck.exists():
            m_.load_state_dict(torch.load(ck, map_location='cpu'))
            m_.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
            model = m_
            log(f'seed {seed}: loaded {ck.name}')
        else:
            log(f'seed {seed}: training {a.arch} on {sum(len(v) for v in pools.values())} tiles from '
                f'{len(pools)} datasets, {a.iters} iterations, batch {a.batch}x{a.accum}, crop {a.crop}, '
                f'scale {a.scale}')
            model = train(stores, pools, weights, nc, a, seed, torch, log)
            torch.save(model.state_dict(), ck)
        Hs = {al: np.zeros((nc, nc, NBINS), np.int64) for al in ALPHAS if al}
        CSS = np.zeros((nc, nc), np.int64)
        for i, s in enumerate(ev):
            z, gt, m = load_t(s)
            if not m.any():
                continue
            S = z['logits'].astype(np.float32).reshape(nc, -1)[:, m.ravel()].T
            G = gt[m].astype(np.int32)
            ls = predict_logp(model, timgs[s], torch, gt.shape).reshape(nc, -1)[:, m.ravel()].T
            ls = ls.astype(np.float32)
            if absent:
                ab = ~present
                best = ls[:, present].max(1, keepdims=True)
                lss = ls.copy(); lss[:, ab] = -np.inf
                ls[:, ab] = best                           # neutral in the fusion
            else:
                lss = ls
            CSS += np.bincount((G - 1) * nc + lss.argmax(1), minlength=nc * nc).reshape(nc, nc)
            for al in Hs:
                Hs[al] += hist_split(S, ls, G, ones, al, nc, NBINS)
            if (i + 1) % 250 == 0 or i + 1 == len(ev):
                log(f'  seed {seed} eval {i + 1}/{len(ev)}')
        r = {'seed': seed}
        r['A'] = dict(full=A[0], real=A[1], pc=[float(x) for x in A[2]])
        fu, rl, v = scores(CSS, bg)
        r['SS'] = dict(full=fu, real=rl, pc=[float(x) for x in v])
        grid = {0.0: r['A']}
        for al, H in Hs.items():
            fu, rl, v = scores(confusion_at(H, tau, bg, NBINS), bg)
            grid[al] = dict(full=fu, real=rl, pc=[float(x) for x in v])
        r['FZ'] = dict(grid[a.alpha], alpha=a.alpha)
        bo = max(ALPHAS, key=lambda al: (grid[al]['real'], -al))
        r['FO'] = dict(grid[bo], alpha=bo)
        r['grid'] = {str(k): v for k, v in grid.items()}
        res.append(r)
        log(f'seed {seed}: land cover A {r["A"]["real"]:.2f} | SS {r["SS"]["real"]:.2f} | '
            f'FZ (α {a.alpha}) {r["FZ"]["real"]:.2f} | FO (oracle α {bo}) {r["FO"]["real"]:.2f}')

    # ---- report
    arms = ['A', 'SS', 'FZ', 'FO']
    mean = {k: dict(full=float(np.mean([r[k]['full'] for r in res])),
                    real=float(np.mean([r[k]['real'] for r in res])),
                    pc=np.mean([r[k]['pc'] for r in res], 0).tolist()) for k in arms}
    nsrc = {c: sum(bool((srcs[k].lut[1:len(srcs[k].names) + 1] == tgt.index(c)).any()) for k in srcs)
            for c in tgt}
    L = ['# Cross-dataset student on LoveDA — zero LoveDA labels', '',
         f'Sources: {", ".join(f"{k} ({len(pools[k])} tiles)" for k in pools)}; scale `{a.scale}`, '
         f'balance `{a.balance}`, {a.arch}, {a.iters} iterations, seeds {a.seeds}. '
         f'Target: {len(ev)} LoveDA tiles at the published τ {a.tau}.', '',
         '| arm | LoveDA labels used | full mIoU | land cover | Δ land cover vs A |', '|---|---|---|---|---|']
    lab = {'A': 'none', 'SS': 'none', 'FZ': f'none (α = {a.alpha}, fixed in advance)',
           'FO': '⛔ yes — α picked on LoveDA (a ceiling)'}
    desc = {'A': 'A — SAM 3 as published', 'SS': 'SS — student alone', 'FZ': 'FZ — SAM 3 + student',
            'FO': 'FO — SAM 3 + student, oracle α'}
    for k in arms:
        seeds_ = ', '.join(f"{r[k]['real']:.2f}" for r in res)
        L.append(f"| {desc[k]} | {lab[k]} | {mean[k]['full']:.2f} | {mean[k]['real']:.2f} (seeds {seeds_}) | "
                 f"{mean[k]['real'] - mean['A']['real']:+.2f} |")
    L += ['', 'Per class IoU (mean over seeds):', '',
          '| class | in how many sources | ' + ' | '.join(arms) + ' |', '|---|---|' + '---|' * len(arms)]
    for c in range(nc):
        L.append(f"| {tgt[c]} | {nsrc[tgt[c]]} | " + ' | '.join(f"{mean[k]['pc'][c]:.2f}" for k in arms) + ' |')
    L += ['', f"Oracle α per seed: {[r['FO']['alpha'] for r in res]}.",
          'Reference, NOT comparable tiles: with 200 LoveDA labels the in-domain SegFormer student scored '
          '60.84 alone and 61.68 fused (land cover, 6-run means, STUDENT_RESULTS).']
    if absent:
        L.append(f'⛔ Absent from every source and left to SAM 3: {", ".join(absent)}.')
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().write_text(txt)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(dict(
            classes=tgt, scale=a.scale, alpha=a.alpha, n_eval=len(ev), sources={k: len(v) for k, v in pools.items()},
            train_px=train_px.tolist(), absent=absent, n_sources=nsrc, seeds=res, mean=mean), indent=1))
    log(f"SUMMARY | scale {a.scale} | A {mean['A']['real']:.2f} | SS {mean['SS']['real'] - mean['A']['real']:+.2f} "
        f"| FZ {mean['FZ']['real'] - mean['A']['real']:+.2f} | FO {mean['FO']['real'] - mean['A']['real']:+.2f} "
        f"(land cover, Δ vs A; SS absolute {mean['SS']['real']:.2f}) | full A {mean['A']['full']:.2f} "
        f"SS {mean['SS']['full']:.2f} FZ {mean['FZ']['full']:.2f}")


if __name__ == '__main__':
    main()
