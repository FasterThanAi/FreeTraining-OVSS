"""eqcal: report a training-free segmenter under equal calibration, and compare methods.

  python -m eqcal report  --tiles DIR [--cal-tiles DIR] --out runs/sclip_loveda \
                          [--scene-re '^(\\d+)_' | --scene-block 100] [--calib 200] [--seeds 0 1 2]
  python -m eqcal compare runs/a.json runs/b.json ... --out runs/compare [--ref NAME]
  python -m eqcal selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog='eqcal', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('report', help='one method on one dataset')
    r.add_argument('--tiles', required=True, help='tile directory (native format or a SegEarth-style cache)')
    r.add_argument('--cal-tiles', default=None, help='separate calibration tiles (e.g. the train split)')
    r.add_argument('--out', required=True, help='output stem: writes STEM.json, STEM.npz and STEM.md')
    r.add_argument('--name', default=None, help='method name (default: from the tile metadata)')
    r.add_argument('--dataset', default=None)
    r.add_argument('--tau', type=float, default=None, help='published threshold (default: from metadata)')
    r.add_argument('--calib', type=int, default=200, help='labelled calibration tiles per draw')
    r.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    g = r.add_mutually_exclusive_group()
    g.add_argument('--scene-re', default=None, help='regex whose group 1 is the scene id in a tile name')
    g.add_argument('--scene-block', type=int, default=0, help='scene = digits of the name // N')
    g.add_argument('--stratify-re', default=None, help='stratified draws by group 1 (scene id = tile)')
    r.add_argument('--exclude-re', default=None, help='drop tiles whose name matches (e.g. augmented copies)')
    r.add_argument('--grid-stride', type=int, default=1, help='score the pixel grid arr[::K, ::K]')
    r.add_argument('--subsample', type=int, default=40000, help='px per calibration tile for the scale search')
    r.add_argument('--objective', choices=['real', 'all'], default='real')
    r.add_argument('--w-min', type=float, default=0.40)
    r.add_argument('--w-max', type=float, default=2.50)
    r.add_argument('--w-steps', type=int, default=11)
    r.add_argument('--vocab', default=None, help='the prompt file, hashed into the report')
    r.add_argument('--gsd', default=None, help='ground sampling distance, e.g. "0.3 m"')
    r.add_argument('--batch', default=None, help='batch size/order, for transductive methods')
    r.add_argument('--protocol', default=None, help='crop/context protocol, e.g. "tile alone, 1024 px"')
    r.add_argument('--tau-budget', default=None, help='labelled tiles the published tau was tuned on')
    c = sp.add_parser('compare', help='several reports on identical tiles and draws')
    c.add_argument('runs', nargs='+', help='STEM.json files written by `eqcal report`')
    c.add_argument('--out', required=True, help='output stem: STEM.json and STEM.md')
    c.add_argument('--ref', default=None, help='compare every method against this one')
    sp.add_parser('selftest', help='synthetic checks, seconds')
    a = ap.parse_args(argv)

    if a.cmd == 'selftest':
        from .selftest import main as st
        return st()
    if a.cmd == 'report':
        from .tiles import TileSet
        from .protocol import run
        from .report import card
        ev = TileSet(a.tiles, a.exclude_re)
        cal = TileSet(a.cal_tiles, a.exclude_re) if a.cal_tiles else None
        if a.name:
            ev.method = a.name
        if a.dataset:
            ev.dataset = a.dataset
        print(f'eqcal report: {ev.method or "?"} on {ev.dataset or "?"}: {len(ev.names)} tiles, {ev.nc} classes, '
              f'catch-all {"sink" if ev.bg == ev.nc else ev.classes[ev.bg]}, format {ev.fmt}')
        res, arr = run(ev, cal, tau=a.tau, calib=a.calib, seeds=a.seeds, scene_re=a.scene_re,
                       scene_block=a.scene_block, stratify_re=a.stratify_re, subsample=a.subsample,
                       kind=a.objective, w_min=a.w_min, w_max=a.w_max, w_steps=a.w_steps,
                       grid_stride=a.grid_stride)
        out = Path(a.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix('.json').write_text(json.dumps(res, indent=1))
        np.savez_compressed(out.with_suffix('.npz'), **arr)
        md = card(res, a.vocab, a.gsd, a.batch, a.protocol, a.tau_budget)
        out.with_suffix('.md').write_text(md)
        m = {k: np.mean([s[k] for s in res['seeds']]) for k in ('A_land', 'B_land', 'C_land')}
        print(f"EQCAL | {res['dataset']} | {res['name']} | land cover A {m['A_land']:.2f} B {m['B_land']:.2f} "
              f"C {m['C_land']:.2f} | DEFF {res['stats']['deff'] or float('nan'):.2f} | {out.with_suffix('.md')}")
        return 0
    if a.cmd == 'compare':
        from .compare import compare, card
        cmp = compare(a.runs, a.ref)
        out = Path(a.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix('.json').write_text(json.dumps(cmp, indent=1))
        out.with_suffix('.md').write_text(card(cmp))
        print(card(cmp))
        return 0


if __name__ == '__main__':
    sys.exit(main())
