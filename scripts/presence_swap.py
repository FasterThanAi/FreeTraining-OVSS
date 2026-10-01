"""Where does context act inside SAM 3? Swap the presence gate and the dense evidence between
the tile-only run and the context run. CPU only, from two existing --cache-full caches.

Pre-registration: prereg/predict_presence_swap.md

SegEarth-OV3 scores class c at a pixel as  P_final_c = P_fused_c(pixel) * S_pres_c(image):
dense per-pixel evidence times ONE image-level presence score. Both caches store P_final
(`logits`) and S_pres (`spres`), so with one prompt per class the dense part is exactly
P_fused_c = logits_c / S_pres_c. Four arms, all scored on the same pixels:

    a   dense(tile)    x presence(tile)      the published pipeline
    P1  dense(tile)    x presence(context)   only the GATE sees the neighbourhood
    P2  dense(context) x presence(tile)      only the DENSE evidence sees it
    c   dense(context) x presence(context)   context padding

then the pipeline's own decision: argmax, and below tau -> bg_idx.

Alignment: the context cache stores the 1024 window at stride 2 (512 x 512); the tile sits at
offset (ox, oy) inside it, recomputed with context_pad.window(). The tile cache is the 512 tile
at stride 1, so it is sampled [::2, ::2] to land on the same pixels. Requires even offsets
(checked), and the ground truth from both caches must agree on every sampled pixel (gate).

    python scripts/presence_swap.py --tile-cache ~/outputs/potsdam_full/cache \\
        --ctx-cache ~/outputs/potsdam_ctx_full/cache --tau 0.1 \\
        --md results/context/presence_swap_potsdam.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import context_pad as cp                                              # noqa: E402

ARMS = (('a', 'tile', 'tile'), ('P1', 'tile', 'ctx'), ('P2', 'ctx', 'tile'), ('c', 'ctx', 'ctx'))


def dense(logits, spres):
    """P_fused = P_final / S_pres per class. A class with S_pres == 0 has P_final == 0
    everywhere and its dense map is unrecoverable: returned as NaN so it is counted."""
    s = spres.astype(np.float64).reshape(-1, 1, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(s > 0, logits.astype(np.float64) / s, np.nan)


def decide(F, S, tau, bg):
    """The segmentor's rule on recombined scores: argmax, then below tau -> bg."""
    P = np.nan_to_num(F, nan=0.0) * S.reshape(-1, 1, 1)
    pred = P.argmax(0)
    pred[P.max(0) < tau] = bg
    return pred


def confusion(gt0, pred, nc):
    """gt0: raw cached gt, 0 = ignore, class k at k+1."""
    m = gt0 > 0
    g = gt0[m].astype(np.int64) - 1
    return np.bincount(nc * g + pred[m], minlength=nc * nc).reshape(nc, nc)


def run(tile_dir, ctx_dir, tau, bg, W=1024, order='xy', log=print, limit=0):
    stems = sorted(p.stem for p in tile_dir.glob('*.npz'))
    cstems = {p.stem for p in ctx_dir.glob('*.npz')}
    stems = [s for s in stems if s in cstems]
    if not stems:
        raise SystemExit('⛔ no tiles common to both caches')
    if limit:
        keep = sorted({cp.parse(s)[0] for s in stems})[:limit]
        stems = [s for s in stems if cp.parse(s)[0] in keep]
    bx = cp.boxes_for(stems, order)
    dims = {}
    for s, (a, b) in bx.items():
        h, w = dims.get(a, (0, 0))
        dims[a] = (max(h, b[3]), max(w, b[2]))
    nc = None
    conf = {}
    stats = dict(tiles=0, gt_mismatch_px=0, recon_mismatch_px=0, px=0, nan_dense=0,
                 odd_offset=0, scored_px=0)
    pres = {'tile': [], 'ctx': [], 'present': []}
    for i, s in enumerate(stems, 1):
        a, b = bx[s]
        _, _, ww, wh, ox, oy = cp.window(b, dims[a], W)
        zt, zc = np.load(tile_dir / f'{s}.npz'), np.load(ctx_dir / f'{s}.npz')
        Lt, Lc = zt['logits'], zc['logits']
        if nc is None:                       # create the tables ONCE (a reset per tile was a bug)
            nc = Lt.shape[0]
            conf = {k: np.zeros((nc, nc), np.int64) for k, _, _ in ARMS}
        th, tw = b[3] - b[1], b[2] - b[0]
        st = th // Lt.shape[1]                                   # tile cache stride
        sc = wh // Lc.shape[1]                                   # context cache stride
        if sc % st or (ox % sc) or (oy % sc):
            stats['odd_offset'] += 1
            continue
        k = sc // st
        crop = lambda A: A[..., oy // sc: oy // sc + th // sc, ox // sc: ox // sc + tw // sc]
        sub = lambda A: A[..., ::k, ::k]
        Lt_, Lc_ = sub(Lt), crop(Lc)
        gt_t, gt_c = sub(zt['gt']), crop(zc['gt'])
        if gt_t.shape != gt_c.shape:
            raise SystemExit(f'⛔ {s}: shapes {gt_t.shape} vs {gt_c.shape}')
        stats['gt_mismatch_px'] += int((gt_t != gt_c).sum())
        St, Sc = zt['spres'].reshape(-1, nc)[0], zc['spres'].reshape(-1, nc)[0]
        F = {'tile': dense(Lt_, St), 'ctx': dense(Lc_, Sc)}
        S = {'tile': St, 'ctx': Sc}
        stats['nan_dense'] += int(np.isnan(F['tile']).any(axis=(1, 2)).sum()
                                  + np.isnan(F['ctx']).any(axis=(1, 2)).sum())
        # gate: recombining each run's OWN parts must reproduce its own argmax
        own = Lt_.astype(np.float32).argmax(0)
        rec = (np.nan_to_num(F['tile']) * St.reshape(-1, 1, 1)).argmax(0)
        stats['recon_mismatch_px'] += int((own != rec).sum())
        stats['px'] += own.size
        stats['scored_px'] += int((gt_t > 0).sum())
        for name, fd, fp in ARMS:
            conf[name] += confusion(gt_t, decide(F[fd], S[fp], tau, bg), nc)
        present = np.zeros(nc, bool)
        g = gt_t[gt_t > 0].astype(np.int64) - 1
        present[np.unique(g)] = True
        pres['tile'].append(St)
        pres['ctx'].append(Sc)
        pres['present'].append(present)
        stats['tiles'] += 1
        if i % 200 == 0 or i == len(stems):
            log(f'  {i}/{len(stems)}')
    pres = {k: np.array(v) for k, v in pres.items()}
    for k, v in conf.items():                # every labelled pixel of every tile, in every arm
        if int(v.sum()) != stats['scored_px']:
            raise SystemExit(f'⛔ arm {k} scored {int(v.sum())} px, expected {stats["scored_px"]}')
    return conf, stats, pres


def report(conf, stats, pres, classes, bg, tau):
    nc = len(classes)
    keep = [c for c in range(nc) if c != bg]
    m = {k: (cp.miou(v), cp.miou(v, keep)) for k, v in conf.items()}
    iou = {k: cp.ious(v) for k, v in conf.items()}
    L = []
    log = L.append
    log('# Where does context act inside SAM 3? Presence vs dense evidence\n')
    log(f"{stats['tiles']} tiles, τ {tau}, catch-all `{classes[bg]}`; scored on the stride-2 grid "
        f"of each tile ({stats['px']:,} px).\n")
    log('## Gates\n')
    log(f"- ground truth, tile cache vs context cache: **{stats['gt_mismatch_px']}** disagreeing px")
    log(f"- recombining the tile run's own parts: **{stats['recon_mismatch_px']}** argmax changes "
        f"of {stats['px']:,} ({100 * stats['recon_mismatch_px'] / max(stats['px'], 1):.3f}%)")
    log(f"- every arm scores all **{stats['scored_px']:,}** labelled px (asserted)")
    log(f"- tiles skipped for an odd offset: {stats['odd_offset']}; class maps with S_pres = 0: "
        f"{stats['nan_dense']}\n")
    log('## The four arms\n')
    log('| arm | dense from | presence from | mIoU | catch-all-excluded |')
    log('|---|---|---|---|---|')
    for k, fd, fp in ARMS:
        log(f'| {k} | {fd} | {fp} | {m[k][0]:.2f} | {m[k][1]:.2f} |')
    tot = m['c'][0] - m['a'][0]
    pres1, pres2 = m['P1'][0] - m['a'][0], m['c'][0] - m['P2'][0]
    den1, den2 = m['P2'][0] - m['a'][0], m['c'][0] - m['P1'][0]
    sh_p, sh_d = (pres1 + pres2) / 2, (den1 + den2) / 2
    log('\n## Decomposition of c − a\n')
    log(f'| | added first | added second | **Shapley** | share |')
    log('|---|---|---|---|---|')
    share = lambda x: f'{100 * x / tot:.0f}%' if abs(tot) > 0.25 else '—'
    log(f'| presence | {pres1:+.2f} (P1 − a) | {pres2:+.2f} (c − P2) | **{sh_p:+.2f}** | {share(sh_p)} |')
    log(f'| dense evidence | {den1:+.2f} (P2 − a) | {den2:+.2f} (c − P1) | **{sh_d:+.2f}** | {share(sh_d)} |')
    log(f'| interaction | | | {tot - pres1 - den1:+.2f} | |')
    log(f'| **total c − a** | | | **{tot:+.2f}** | |')
    log('\n## Per class IoU\n')
    log('| class | a | P1 | P2 | c | presence (Shapley) | dense (Shapley) |')
    log('|---|---|---|---|---|---|---|')
    for c in range(nc):
        p = ((iou['P1'][c] - iou['a'][c]) + (iou['c'][c] - iou['P2'][c])) / 2
        d = ((iou['P2'][c] - iou['a'][c]) + (iou['c'][c] - iou['P1'][c])) / 2
        log(f"| {classes[c]} | {iou['a'][c]:.2f} | {iou['P1'][c]:.2f} | {iou['P2'][c]:.2f} | "
            f"{iou['c'][c]:.2f} | {p:+.2f} | {d:+.2f} |")
    log('\n## Presence itself: tile vs context window\n')
    log('Mean S_pres over tiles, split by whether the class is in the tile\'s ground truth.\n')
    log('| class | present: tile | present: context | absent: tile | absent: context |')
    log('|---|---|---|---|---|')
    out = {}
    for c in range(nc):
        pr = pres['present'][:, c]
        f = lambda k, msk: float(np.nanmean(pres[k][msk, c])) if msk.any() else float('nan')
        row = (f('tile', pr), f('ctx', pr), f('tile', ~pr), f('ctx', ~pr))
        out[classes[c]] = row
        log(f'| {classes[c]} | ' + ' | '.join(f'{v:.3f}' for v in row) + ' |')
    return '\n'.join(L), dict(miou=m, iou={k: v.tolist() for k, v in iou.items()},
                              shapley=dict(presence=sh_p, dense=sh_d, total=tot,
                                           presence_first=pres1, presence_second=pres2,
                                           dense_first=den1, dense_second=den2),
                              presence=out, stats=stats, classes=classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tile-cache', required=True)
    ap.add_argument('--ctx-cache', required=True)
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--order', default='xy', help='tile-name box order (context_pad measured xy)')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first n source images')
    ap.add_argument('--md', default=None)
    args = ap.parse_args()
    td, cd = Path(args.tile_cache).expanduser(), Path(args.ctx_cache).expanduser()
    meta = json.loads((td / '_meta.json').read_text()) if (td / '_meta.json').exists() else {}
    cmeta = json.loads((cd / '_meta.json').read_text())
    classes, bg = cmeta['classes'], int(cmeta['bg_idx'])
    if meta and (meta.get('classes') != classes or int(meta.get('bg_idx', bg)) != bg):
        raise SystemExit(f'⛔ the two caches disagree on classes or bg_idx: {meta} vs {cmeta}')
    conf, stats, pres = run(td, cd, args.tau, bg, args.window, args.order, limit=args.limit)
    if stats['gt_mismatch_px']:
        print(f"⛔ GATE: ground truth disagrees on {stats['gt_mismatch_px']} px -- misaligned crop")
    text, res = report(conf, stats, pres, classes, bg, args.tau)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text + '\n')
        Path(args.md).with_suffix('.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
