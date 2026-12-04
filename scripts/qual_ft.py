#!/usr/bin/env python
"""Example maps with the fine-tuned model for the equal-label paper (docs/DECISIONS.md row 23; descriptive).

Rule fixed before any fine-tuned map was drawn (4 Dec 2026): per dataset, draw 0, 25 labelled tiles, the evaluation
tile at the median of the per-tile change in pixel accuracy fine-tuned (FT) minus zero-label (P_A), and the tile at
its 10th percentile. Main text: the median tile of each dataset; supplement: both. Columns: image, no labels, fine-
tuned, ground truth. (Frozen-fused maps were dropped before the run: the stored ones come from Part K's retrained
networks and do not reproduce the recorded FS.) No tile is picked by eye.

    python scripts/qual_ft.py selftest
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/qual_ft.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --out ~/fable_outputs/qual_ft                                  # GPU, ~5 min per dataset
    python scripts/qual_ft.py fig --maps ~/fable_outputs/qual_ft --main paper_equal/fig_qual_main.png \\
        --supp paper_equal/fig_qual_ft.png --json results/qual_ft/qual_tiles.json --img loveda=DIR ...
Gates: G-W (the reloaded fine-tune reproduces the recorded FT within 0.30, as the pixel study), G-px (each FT map,
restricted to labelled pixels, gives the histogram route's confusion exactly), G-pub (each zero-label map, from the
cache, reproduces the recorded P_A per tile exactly).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
GW_TOL = 0.30


def decide_map(L, tau, bg, nb):
    """The segmentor's rule on every pixel (as sam3ft_pixels.decide_px on the labelled ones)."""
    L16 = np.asarray(L).astype(np.float16).astype(np.float32)
    pred = L16.argmax(0)
    conf = np.take_along_axis(L16, pred[None], 0)[0]
    b = np.clip((conf * nb).astype(np.int32), 0, nb - 1)
    edges = np.clip(np.rint(np.asarray(tau, float) * nb).astype(int), 0, nb)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, len(edges) - 1)])
    return np.where(keep, pred, bg).astype(np.uint8)


def conf_map(dec, gt, nc, ncp):
    """Confusion of a decision map against gt (0 = unlabelled, i+1 = class i): rows true class, columns decision."""
    m = gt > 0
    return np.bincount((gt[m].astype(np.int64) - 1) * ncp + dec[m].astype(np.int64),
                       minlength=nc * ncp).reshape(nc, ncp)


def acc(dec, g):
    lab = g >= 0
    return float((dec[lab] == g[lab]).mean()) if lab.any() else None


def pick(ch):
    ts = sorted((t for t in ch if ch[t] is not None), key=lambda t: (ch[t], t))
    v = np.array([ch[t] for t in ts])
    return ts[int(np.argmin(np.abs(v - np.median(v))))], ts[int(np.argmin(np.abs(v - np.percentile(v, 10))))]


# ============================================================================ GPU
def cmd_run(a):
    import torch
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as ft
    import sam3ft_ens as en
    import sam3ft_pixels as px
    from fair_eval import load_tile
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    f = out / ('QF_%s.npz' % a.dataset)
    if f.exists() and not a.limit:
        print('QUAL %s done before' % a.dataset)
        return
    G = sb.GPU(a.dataset, a.config)
    S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=0)
    G.check_cls(S)
    nc, bg, real = S['nc'], S['bg'], S['real']
    ncp = max(nc, bg + 1)
    img_ev = Path(a.img_ev).expanduser()
    ft.gate_init(G, S, img_ev, print, 'G-init')
    rec = ft_rec = Path(a.ft_dir).expanduser()
    zf = np.load(rec / ('F_%s_d0_n25.npz' % a.dataset))
    mf = json.loads(str(zf['meta']))
    if list(zf['ev']) != list(S['ev300']):
        raise SystemExit('⛔ G-sub: recorded FT tiles differ from the selection')
    tau_F = np.asarray(mf['tau'], float)
    _, trained = ft.param_groups(G.sam, 0)
    snap = ft.snapshot(trained)
    W = torch.load(ft_rec / ('W_%s_d0_n25.pt' % a.dataset), map_location='cpu')
    en.load_weights(trained, W)
    del W
    ev = S['ev300'][:a.limit] if a.limit else S['ev300']
    C = np.load(ft.PCD / ('C_%s_d0_n25.npz' % a.dataset))
    if list(C['ev']) != list(S['ev300']):
        raise SystemExit('⛔ G-sub: Stage C tiles differ from the selection')
    tau_pub = np.full(nc, S['tau'])
    maps, pubs, gts, confs = [], [], [], []
    for i, s in enumerate(ev):
        L, _ = G.exact(sb.img_of(s, img_ev), S['grid'], None)
        Lp, gt = load_tile(S['files_ev'][s], S['k'])
        dp = decide_map(Lp, tau_pub, bg, pc.NB)
        if not np.array_equal(conf_map(dp, gt, nc, ncp), C['P_A'][i]):
            raise SystemExit('⛔ G-pub: %s %s: the zero-label map does not reproduce P_A' % (a.dataset, s))
        if L.shape[1:] != gt.shape:
            raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
        dec = decide_map(L, tau_F, bg, pc.NB)
        c = conf_map(dec, gt, nc, ncp)
        d_px, _ = px.decide_px(L, gt, tau_F, bg)
        if not (np.array_equal(c, sb.conf_of(pc.hist_of(L, gt), tau_F, bg)) and np.array_equal(dec[gt > 0], d_px)):
            raise SystemExit('⛔ G-px: %s %s: the map differs from the histogram route' % (a.dataset, s))
        maps.append(dec)
        pubs.append(dp)
        gts.append(np.asarray(gt, np.uint8))
        confs.append(c)
    if not ft.restore(trained, snap):
        raise SystemExit('⛔ G-restore: weights did not come back')
    ft.gate_init(G, S, img_ev, print, 'G-restore')
    now = sb.land_of(np.sum(confs, 0), real)
    was = sb.land_of(zf['FT_B'][:len(ev)].sum(0), real)
    print('  %s G-W: reloaded %.2f vs recorded %.2f (limit %.2f)' % (a.dataset, now, was, GW_TOL))
    if abs(now - was) > GW_TOL and not a.limit:
        raise SystemExit('⛔ G-W: the reloaded fine-tune does not reproduce the record')
    if a.limit:
        print('  smoke ok')
        return
    np.savez_compressed(f, ev=np.array(ev), **{'m%d' % i: np.stack([pubs[i], m, gts[i]]) for i, m in enumerate(maps)},
                        meta=json.dumps(dict(land=now, land_rec=was, tau=tau_F.tolist())))
    print('QUAL %s DONE' % a.dataset)


# ============================================================================ CPU: gates on the stored maps, figure
def load_all(maps_dir):
    import prompt_ceiling as pc
    out = {}
    for ds in DATASETS:
        fq = Path(maps_dir).expanduser() / ('QF_%s.npz' % ds)
        if not fq.is_file():
            continue
        S = pc.selection(ds, draw=0)
        q = np.load(fq)
        ev = [str(t) for t in q['ev']]
        if ev != list(S['ev300']):
            raise SystemExit('⛔ %s tile order differs from ev300' % ds)
        out[ds] = (S, {t: q['m%d' % i] for i, t in enumerate(ev)})     # (zero-label, fine-tuned, gt 0 = unlabelled)
    return out


def cmd_fig(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from PIL import Image
    import prompt_stageb as sb
    from make_qual_fig import palette, colour
    imgdir = dict(x.split('=', 1) for x in a.img)
    D = load_all(a.maps)
    rec, rows = {}, []
    for ds, (S, per) in D.items():
        sh = {t: np.stack([m[0].astype(np.int64), m[1].astype(np.int64), m[2].astype(np.int64) - 1])
              for t, m in per.items()}                                    # gt -> -1 = unlabelled
        ch = {t: (None if acc(m[1], m[2]) is None else acc(m[1], m[2]) - acc(m[0], m[2])) for t, m in sh.items()}
        med, p10 = pick(ch)
        rec[ds] = dict(median=med, p10=p10, change_median=ch[med], change_p10=ch[p10],
                       n=sum(v is not None for v in ch.values()), classes=S['rec']['classes'], bg=S['bg'])
        rows.append((ds, med, 'median', sh[med], S))
        rows.append((ds, p10, '10th pct.', sh[p10], S))
    titles = ['image', 'no labels', 'fine-tuned (25 tiles)', 'ground truth', '']

    def draw(sel, out, h):
        fig, ax = plt.subplots(len(sel), 5, figsize=(8.6, h * len(sel)),
                               gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.62]))
        ax = np.atleast_2d(ax)
        for i, (ds, t, kind, m, S) in enumerate(sel):
            pal = palette(max(S['nc'], S['bg'] + 1), S['bg'])
            try:
                im = np.asarray(Image.open(sb.img_of(t, imgdir[ds])).convert('RGB'))
                im = np.asarray(Image.fromarray(im).resize((m.shape[2], m.shape[1])))
            except (KeyError, SystemExit):
                im = np.zeros(m.shape[1:] + (3,))
            panels = [im / 255.0 if im.max() > 1 else im] + [colour(m[j], pal) for j in range(3)]
            for j, pn in enumerate(panels):
                ax[i, j].imshow(pn)
                ax[i, j].set_xticks([])
                ax[i, j].set_yticks([])
            ax[i, 0].set_ylabel('%s\n%s' % (NAME[ds], kind) if len(sel) > 5 else NAME[ds], fontsize=8)
            ax[i, 4].axis('off')
            names = list(S['rec']['classes']) + (['undecided'] if S['bg'] >= len(S['rec']['classes']) else [])
            if kind == 'median':
                hs = [Patch(color=pal[c], label=nm) for c, nm in enumerate(names)] + [Patch(color='k', label='no label')]
                ax[i, 4].legend(handles=hs, loc='upper left', fontsize=6, frameon=False, borderaxespad=0,
                                ncol=2 if len(hs) > 9 else 1, handlelength=1, columnspacing=0.6)
        for j, tt in enumerate(titles):
            ax[0, j].set_title(tt, fontsize=9)
        plt.tight_layout()
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150)
        plt.close(fig)
    draw([r for r in rows if r[2] == 'median'], a.main, 1.75)
    draw(rows, a.supp, 1.75)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(rec, indent=1))
    for ds, r in rec.items():
        print('%s: median tile %s (%+.3f), 10th percentile %s (%+.3f), of %d' % (
            ds, r['median'], r['change_median'], r['p10'], r['change_p10'], r['n']))
    print('FIG DONE')


# ============================================================================ self-test
def selftest(_a):
    import prompt_ceiling as pc
    import sam3ft_pixels as px
    import prompt_stageb as sb
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    rng = np.random.default_rng(0)
    for bg, nc in ((0, 4), (4, 4), (3, 4)):
        L = rng.uniform(0, 1, (nc, 9, 11)).astype(np.float32)
        gt = rng.integers(0, nc + 1, (9, 11))
        tau = rng.uniform(0.1, 0.6, nc)
        ncp = max(nc, bg + 1)
        dec = decide_map(L, tau, bg, pc.NB)
        d_px, _ = px.decide_px(L, gt, tau, bg)
        c = conf_map(dec, gt, nc, ncp)
        check(np.array_equal(dec[gt > 0], d_px) and np.array_equal(c, sb.conf_of(pc.hist_of(L, gt), tau, bg)),
              'map decision = per-pixel rule = histogram route (bg %d of %d classes%s)' % (bg, nc, ', sink' if bg >= nc else ''))
    ch = {'a': 0.1, 'b': -0.2, 'c': 0.0, 'd': 0.05, 'e': None, 'f': -0.1}
    check(pick(ch) == ('c', 'b'), 'tile rule: median and 10th percentile, unlabelled tiles left out (%s)' % (pick(ch),))
    g = np.array([[0, 1], [-1, 2]])
    check(acc(np.array([[0, 1], [5, 0]]), g) == 2 / 3, 'pixel accuracy over labelled pixels')
    print('QUAL-FT-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--ft-dir', default='~/fable_outputs/sam3ft')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=None)
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('fig')
    p.add_argument('--maps', required=True)
    p.add_argument('--main', required=True)
    p.add_argument('--supp', required=True)
    p.add_argument('--json', required=True)
    p.add_argument('--img', nargs='*', default=[])
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    if a.cmd == 'run':
        import prompt_ceiling as pc
        a.fair_dir = a.fair_dir or str(pc.FAIR)
        cmd_run(a)
        return
    cmd_fig(a)


if __name__ == '__main__':
    main()
