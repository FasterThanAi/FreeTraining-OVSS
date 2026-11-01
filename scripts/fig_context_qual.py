"""Qualitative figure for the crop section: the real neighbourhood helping, and a misleading surround misleading
two pipelines in opposite directions (Potsdam). Answers the external reviews' request for examples.

Tiles are chosen by fixed rules from the RECORDED runs, not by eye. Each row shows the tile whose effect is
CLOSEST TO THAT EFFECT'S MEAN over the eligible tiles (a representative tile, not the best one):

  row 1  SAM 3, real window vs tile alone (records of spill_potsdam_ac, arms a / c)
         eligible: >= 3 real classes in the tile; effect: tile real-class mIoU (classes present) c - a
  row 2  SAM 3, grass-rich vs grass-poor surround (spill_potsdam, arms H<g> / L<g>)
         eligible: no grass in the tile's labels; effect: share of the tile predicted grass, H - L
  row 3  ConInfer, tree-rich vs tree-poor surround (spill_potsdam_coninfer, arms H<t> / L<t>)
         eligible: >= 10% tree in the tile; effect: tree recall, H - L

  python scripts/fig_context_qual.py select --sam3 ~/outputs/spill_potsdam --sam3-ac ~/outputs/spill_potsdam_ac \
      --coninfer ~/outputs/spill_potsdam_coninfer --json results/fig_context/selection.json
  (re-run the chosen tiles with context_spill.py run --only ... --save-masks; scripts/run_fig_context.sh)
  python scripts/fig_context_qual.py check --new DIR --old DIR [--old DIR]   # re-run records == recorded ones
  python scripts/fig_context_qual.py render --selection results/fig_context/selection.json \
      --sam3-masks DIR --coninfer-masks DIR --out docs/fig_context_qual
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_spill as cs  # noqa: E402

NAMES = ['impervious surface', 'building', 'low vegetation', 'tree', 'car', 'clutter']
# ISPRS's own colour code for Potsdam labels; ignore = black
PAL = np.array([[255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0],
                [0, 0, 0]], np.uint8)


def tile_miou(C, real):
    ious = []
    for j in real:
        if C[j].sum() == 0:
            continue
        u = C[j].sum() + C[:, j].sum() - C[j, j]
        ious.append(100.0 * C[j, j] / u)
    return float(np.mean(ious)) if ious else float('nan')


def pred_share(C, j):
    return 100.0 * C[:, j].sum() / max(C.sum(), 1)


def closest_to_mean(rows):
    """rows: [(stem, effect)] -> (stem, effect, mean, n). Ties broken by stem name."""
    rows = [r for r in rows if np.isfinite(r[1])]
    if not rows:
        raise SystemExit('⛔ no eligible tile')
    m = float(np.mean([e for _, e in rows]))
    s, e = min(rows, key=lambda r: (abs(r[1] - m), r[0]))
    return dict(stem=s, effect=e, mean=m, n=len(rows))


def cmd_select(a):
    real, g, t = a.real, a.grass, a.tree
    ac = cs.load_records(Path(a.sam3_ac).expanduser() / 'tiles')
    r1 = []
    for r in ac:
        C = r['conf']['a']
        if sum(C[j].sum() > 0 for j in real) >= 3:
            r1.append((r['stem'], tile_miou(r['conf']['c'], real) - tile_miou(C, real)))
    sp = cs.load_records(Path(a.sam3).expanduser() / 'tiles')
    r2 = [(r['stem'], pred_share(r['conf'][f'H{g}'], g) - pred_share(r['conf'][f'L{g}'], g))
          for r in sp if r['conf'][f'H{g}'][g].sum() == 0 and f'L{g}' in r['conf']]
    cn = cs.load_records(Path(a.coninfer).expanduser() / 'tiles')
    r3 = []
    for r in cn:
        C = r['conf'][f'L{t}']
        if C[t].sum() >= 0.10 * C.sum():
            r3.append((r['stem'], cs.recall(r['conf'][f'H{t}'], t) - cs.recall(C, t)))
    sel = dict(rule=__doc__.split('\n\n')[1], real=real, grass=g, tree=t,
               context=closest_to_mean(r1), sam3_spill=closest_to_mean(r2), coninfer_erase=closest_to_mean(r3))
    out = Path(a.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sel, indent=1))
    for k in ('context', 'sam3_spill', 'coninfer_erase'):
        d = sel[k]
        print(f"SELECT | {k} | {d['stem']} | effect {d['effect']:+.2f} | mean {d['mean']:+.2f} over {d['n']} tiles")


def cmd_check(a):
    new = {r['stem']: r for r in cs.load_records(Path(a.new).expanduser() / 'tiles')}
    old = {}
    for d in a.old:
        for r in cs.load_records(Path(d).expanduser() / 'tiles'):
            old.setdefault(r['stem'], {}).update(r['conf'])
    bad, n = [], 0
    for s, r in new.items():
        for arm, C in r['conf'].items():
            if arm in old.get(s, {}):
                n += 1
                if not np.array_equal(C, old[s][arm]):
                    bad.append((s, arm))
    print(f'CHECK | {len(new)} tiles, {n} arms compared with the recorded runs, {len(bad)} differ')
    if bad or n == 0:
        raise SystemExit(f'⛔ the re-run does not reproduce the recorded records: {bad[:5]}')


def colour(m):
    return PAL[np.clip(m, 0, len(PAL) - 1)]


def cmd_render(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    sel = json.loads(Path(a.selection).read_text())
    g, t, real = sel['grass'], sel['tree'], sel['real']
    rows = [('context', a.sam3_masks, 'c', 'a', 'c', 'SAM 3: tile alone', 'SAM 3: real neighbourhood',
             'real window'),
            ('sam3_spill', a.sam3_masks, f'H{g}', f'L{g}', f'H{g}', 'SAM 3: grass-poor surround',
             'SAM 3: grass-rich surround', 'grass-rich surround'),
            ('coninfer_erase', a.coninfer_masks, f'H{t}', f'L{t}', f'H{t}', 'ConInfer: tree-poor surround',
             'ConInfer: tree-rich surround', 'tree-rich surround')]
    fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
    stats = []
    for i, (key, mdir, fr, pa, pb, ta, tb, tf) in enumerate(rows):
        stem = sel[key]['stem']
        z = np.load(Path(mdir).expanduser() / 'masks' / f'{stem}.npz')
        gt, ox, oy = z['gt'], int(z['ox']), int(z['oy'])
        th, tw = gt.shape
        frame = z[f'frame__{fr}']
        ax[i, 0].imshow(frame[..., :3] if frame.ndim == 3 else frame)
        ax[i, 0].add_patch(Rectangle((ox, oy), tw, th, fill=False, ec='red', lw=1.2))
        ax[i, 0].set_title(f'input ({tf})', fontsize=7)
        ax[i, 1].imshow(colour(gt))
        ax[i, 1].set_title('ground truth', fontsize=7)
        for j, (arm, ttl) in enumerate(((pa, ta), (pb, tb))):
            p = z[f'pred__{arm}'].astype(np.int64)
            ax[i, 2 + j].imshow(colour(np.where(gt >= len(NAMES), len(NAMES), p)))
            C = cs.cp.confusion(gt.astype(np.int64), p, len(NAMES))
            if key == 'context':
                v = f'mIoU {tile_miou(C, real):.1f}'
            elif key == 'sam3_spill':
                v = f'grass {pred_share(C, g):.1f}% of tile'
            else:
                v = f'tree recall {cs.recall(C, t):.1f}'
            ax[i, 2 + j].set_title(f'{ttl}\n{v}', fontsize=7)
            stats.append(dict(row=key, stem=stem, arm=arm, value=v))
    for x in ax.ravel():
        x.set_xticks([])
        x.set_yticks([])
    fig.legend(handles=[Patch(fc=PAL[k] / 255, ec='k', lw=0.3, label=NAMES[k]) for k in range(len(NAMES))],
               loc='lower center', ncol=6, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.3)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f'{out}.pdf', dpi=200)
    fig.savefig(f'{out}.png', dpi=200)
    Path(f'{out}.json').write_text(json.dumps(dict(selection=sel, panels=stats), indent=1))
    for s in stats:
        print(f"PANEL | {s['row']} | {s['stem']} | {s['arm']} | {s['value']}")
    print(f'wrote {out}.pdf / .png / .json')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('select')
    s.add_argument('--sam3', required=True)
    s.add_argument('--sam3-ac', required=True)
    s.add_argument('--coninfer', required=True)
    s.add_argument('--real', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    s.add_argument('--grass', type=int, default=2)
    s.add_argument('--tree', type=int, default=3)
    s.add_argument('--json', required=True)
    c = sp.add_parser('check')
    c.add_argument('--new', required=True)
    c.add_argument('--old', action='append', required=True)
    r = sp.add_parser('render')
    r.add_argument('--selection', required=True)
    r.add_argument('--sam3-masks', required=True)
    r.add_argument('--coninfer-masks', required=True)
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    {'select': cmd_select, 'check': cmd_check, 'render': cmd_render}[a.cmd](a)


if __name__ == '__main__':
    main()
