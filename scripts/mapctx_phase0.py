"""Map-context phase 0: is there room for a label-free arbiter between the tile view and the context view?

Pre-registration: prereg/predict_mapctx_phase0.md. CPU only, from two existing --cache-full caches of the
same tiles: the tile run (512 tile alone) and the context run (the tile inside its real 1024 window).
No labels are used by any arm except the two oracles, which are upper bounds and are labelled as such.

Arms, all scored on the same pixels with the pipeline's own rule (argmax, below tau -> bg_idx):

    a      tile view                                     (published protocol)
    c      context view                                  (context padding)
    G      geometric mean of the two views' scores       (primary label-free fusion, pre-registered)
    M      element-wise max of the two views             (secondary)
    S      per pixel, the view whose top score is higher (secondary)
    Opix   oracle: per pixel, a view that is right if one is (upper bound for any per-pixel arbiter)
    Otile  oracle: per tile, the view with the higher pixel accuracy (upper bound for a per-tile switch)

Label-free signal: disagreement d = (argmax a != argmax c). Reported: share of pixels with d, the error
rate of c on d and on not-d, and the share of c's errors that fall inside d.

    python scripts/mapctx_phase0.py --tile-cache ~/outputs/potsdam_full/cache \\
        --ctx-cache ~/outputs/potsdam_ctx_full/cache --tau 0.1 --md results/mapctx/phase0_potsdam.md
    python scripts/mapctx_phase0.py --selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARMS = ('a', 'c', 'G', 'M', 'S', 'Opix', 'Otile')


def decide(P, tau, bg):
    pred = P.argmax(0)
    pred[P.max(0) < tau] = bg
    return pred


def fuse(Lt, Lc, tau, bg):
    """The label-free arms on one tile. Lt, Lc: (nc, h, w) final scores on the same pixels."""
    Lt = Lt.astype(np.float32)
    Lc = Lc.astype(np.float32)
    pa, pc = decide(Lt, tau, bg), decide(Lc, tau, bg)
    G = np.sqrt(np.clip(Lt, 0, None) * np.clip(Lc, 0, None))
    out = dict(a=pa, c=pc, G=decide(G, tau, bg), M=decide(np.maximum(Lt, Lc), tau, bg))
    out['S'] = np.where(Lt.max(0) > Lc.max(0), pa, pc)
    return out


def oracle_pix(pa, pc, g):
    """g: true class index (-1 = ignore). Take c unless only a is right."""
    return np.where((pa == g) & (pc != g), pa, pc)


def confusion(g, pred, nc):
    m = g >= 0
    return np.bincount(nc * g[m] + pred[m], minlength=nc * nc).reshape(nc, nc)


def ious(conf):
    tp = np.diag(conf).astype(np.float64)
    u = conf.sum(0) + conf.sum(1) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(u > 0, 100 * tp / u, np.nan)


def miou(conf, keep=None):
    v = ious(conf)
    if keep is not None:
        v = v[keep]
    return float(np.nanmean(v))


def tile_arms(Lt, Lc, gt0, tau, bg, nc):
    """gt0: raw cached gt, 0 = ignore, class k stored as k+1. Returns confusions and signal counts."""
    g = gt0.astype(np.int64) - 1
    P = fuse(Lt, Lc, tau, bg)
    P['Opix'] = oracle_pix(P['a'], P['c'], g)
    m = g >= 0
    acc = {k: float((P[k][m] == g[m]).mean()) if m.any() else 0.0 for k in ('a', 'c')}
    P['Otile'] = P['a'] if acc['a'] > acc['c'] else P['c']
    conf = {k: confusion(g, P[k], nc) for k in ARMS}
    d = (P['a'] != P['c'])[m]
    ec = (P['c'][m] != g[m])
    sig = dict(px=int(m.sum()), dis=int(d.sum()), err_c_dis=int((ec & d).sum()),
               err_c_agr=int((ec & ~d).sum()), err_c=int(ec.sum()))
    return conf, sig


def run(tile_dir, ctx_dir, tau, bg, W=1024, order='xy', limit=0, log=print):
    import context_pad as cp
    stems = sorted(p.stem for p in tile_dir.glob('*.npz'))
    cst = {p.stem for p in ctx_dir.glob('*.npz')}
    stems = [s for s in stems if s in cst]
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
    tot, sig, nc = None, None, None
    stats = dict(tiles=0, gt_mismatch_px=0, odd_offset=0)
    for i, s in enumerate(stems, 1):
        a, b = bx[s]
        _, _, ww, wh, ox, oy = cp.window(b, dims[a], W)
        zt, zc = np.load(tile_dir / f'{s}.npz'), np.load(ctx_dir / f'{s}.npz')
        Lt, Lc = zt['logits'], zc['logits']
        if nc is None:
            nc = Lt.shape[0]
            tot = {k: np.zeros((nc, nc), np.int64) for k in ARMS}
            sig = dict(px=0, dis=0, err_c_dis=0, err_c_agr=0, err_c=0)
        th, tw = b[3] - b[1], b[2] - b[0]
        st, sc = th // Lt.shape[1], wh // Lc.shape[1]
        if sc % st or ox % sc or oy % sc:
            stats['odd_offset'] += 1
            continue
        k = sc // st
        crop = lambda A: A[..., oy // sc: oy // sc + th // sc, ox // sc: ox // sc + tw // sc]
        sub = lambda A: A[..., ::k, ::k]
        Lt_, Lc_, gt_t, gt_c = sub(Lt), crop(Lc), sub(zt['gt']), crop(zc['gt'])
        if gt_t.shape != gt_c.shape:
            raise SystemExit(f'⛔ {s}: shapes {gt_t.shape} vs {gt_c.shape}')
        stats['gt_mismatch_px'] += int((gt_t != gt_c).sum())
        conf, sg = tile_arms(Lt_, Lc_, gt_t, tau, bg, nc)
        for kk in ARMS:
            tot[kk] += conf[kk]
        for kk in sig:
            sig[kk] += sg[kk]
        stats['tiles'] += 1
        if i % 300 == 0 or i == len(stems):
            log(f'  {i}/{len(stems)}')
    return tot, sig, stats


def report(tot, sig, stats, classes, bg, tau, name):
    nc = len(classes)
    keep = [c for c in range(nc) if c != bg]
    m = {k: (miou(v), miou(v, keep)) for k, v in tot.items()}
    iou = {k: ious(v) for k, v in tot.items()}
    L = [f'# Map-context phase 0 — {name}\n',
         f"{stats['tiles']} tiles, τ {tau}, catch-all `{classes[bg]}`. Gates: ground truth tile vs context cache "
         f"disagrees on **{stats['gt_mismatch_px']}** px; tiles skipped for odd offset: {stats['odd_offset']}.\n",
         '| arm | uses labels | mIoU | land cover | vs c (land) |', '|---|---|---|---|---|']
    lab = dict(a='no', c='no', G='no', M='no', S='no', Opix='**yes (oracle)**', Otile='**yes (oracle)**')
    for k in ARMS:
        L.append(f'| {k} | {lab[k]} | {m[k][0]:.2f} | {m[k][1]:.2f} | {m[k][1] - m["c"][1]:+.2f} |')
    r_dis = sig['err_c_dis'] / max(sig['dis'], 1)
    r_agr = sig['err_c_agr'] / max(sig['px'] - sig['dis'], 1)
    L += ['', '## Label-free disagreement signal\n',
          f"- pixels where the two views disagree: **{100 * sig['dis'] / max(sig['px'], 1):.2f}%**",
          f"- error rate of c where they disagree: **{100 * r_dis:.2f}%**; where they agree: **{100 * r_agr:.2f}%**"
          f" (ratio **{r_dis / max(r_agr, 1e-9):.2f}×**)",
          f"- share of c's errors inside the disagreement: **{100 * sig['err_c_dis'] / max(sig['err_c'], 1):.2f}%**",
          '', '## Per class IoU\n', '| class | ' + ' | '.join(ARMS) + ' |', '|---|' + '---|' * len(ARMS)]
    for c in range(nc):
        L.append(f'| {classes[c]} | ' + ' | '.join(f'{iou[k][c]:.2f}' for k in ARMS) + ' |')
    res = dict(miou={k: v[0] for k, v in m.items()}, land={k: v[1] for k, v in m.items()},
               iou={k: v.tolist() for k, v in iou.items()}, signal=sig, stats=stats, classes=classes,
               ratio_dis_agr=r_dis / max(r_agr, 1e-9), dis_share=sig['dis'] / max(sig['px'], 1),
               err_in_dis=sig['err_c_dis'] / max(sig['err_c'], 1))
    return '\n'.join(L) + '\n', res


def selftest():
    rng = np.random.default_rng(0)
    nc, h, w, tau, bg = 4, 16, 16, 0.1, 3
    Lt = rng.random((nc, h, w)).astype(np.float32)
    gt0 = rng.integers(0, nc + 1, (h, w))
    # identical views: every label-free arm equals a, oracles equal a
    conf, sig = tile_arms(Lt, Lt.copy(), gt0, tau, bg, nc)
    for k in ARMS:
        assert (conf[k] == conf['a']).all(), k
    assert sig['dis'] == 0
    # independent views: pixel oracle is at least as accurate as either view, pixel by pixel
    Lc = rng.random((nc, h, w)).astype(np.float32)
    conf, sig = tile_arms(Lt, Lc, gt0, tau, bg, nc)
    acc = lambda C: np.trace(C) / C.sum()
    assert acc(conf['Opix']) >= max(acc(conf['a']), acc(conf['c'])) - 1e-12
    assert acc(conf['Otile']) == max(acc(conf['a']), acc(conf['c']))
    assert sig['err_c'] == sig['err_c_dis'] + sig['err_c_agr']
    assert all(int(C.sum()) == int((gt0 > 0).sum()) for C in conf.values())
    # geometric mean of a view with itself scaled by 4 keeps the argmax of that view
    P = fuse(Lt, 4 * Lt, 0.0, bg)
    assert (P['G'] == P['a']).all()
    print('MAPCTX-PHASE0-SELFTEST PASS')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tile-cache')
    ap.add_argument('--ctx-cache')
    ap.add_argument('--tau', type=float)
    ap.add_argument('--window', type=int, default=1024)
    ap.add_argument('--order', default='xy')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--name', default='')
    ap.add_argument('--md', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    td, cd = Path(a.tile_cache).expanduser(), Path(a.ctx_cache).expanduser()
    cmeta = json.loads((cd / '_meta.json').read_text())
    classes, bg = cmeta['classes'], int(cmeta['bg_idx'])
    if (td / '_meta.json').exists():
        tm = json.loads((td / '_meta.json').read_text())
        if int(tm.get('bg_idx', bg)) != bg or len(tm.get('classes', classes)) != len(classes):
            raise SystemExit(f'⛔ caches disagree on classes or bg_idx: {tm} vs {cmeta}')
    tot, sig, stats = run(td, cd, a.tau, bg, a.window, a.order, a.limit)
    if stats['gt_mismatch_px']:
        print(f"⛔ GATE: ground truth disagrees on {stats['gt_mismatch_px']} px -- misaligned crop")
    text, res = report(tot, sig, stats, classes, bg, a.tau, a.name or td.parent.name)
    print(text)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(text)
        Path(a.md).with_suffix('.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
