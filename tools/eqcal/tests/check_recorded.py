"""Re-run eqcal on a cache the paper already scored with scripts/fair_eval.py, and check that it
gives the recorded numbers. Every option is read from the recorded JSON, so nothing is retyped.

    python tools/eqcal/tests/check_recorded.py --fair-json results/fair/loveda_SegEarth-OV3.json
    # optional: --cache DIR if the cache has moved since it was recorded

Prints EQCAL-RECORDED PASS when draws, ground truth, rungs A/B/C, fitted thresholds and scales and
the recovery counts all match.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eqcal.tiles import TileSet        # noqa: E402
from eqcal.protocol import run         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fair-json', required=True)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--subsample', type=int, default=40000,
                    help='px per calibration tile for the scale search; not stored in the recorded JSON '
                         '(every recorded run used the default 40000)')
    a = ap.parse_args()
    f = json.loads(Path(a.fair_json).read_text())
    sp = f['split']
    if sp.get('exclude_re'):
        print(f"  exclude_re {sp['exclude_re']!r}")
    ev = TileSet(a.cache or f['cache'], sp.get('exclude_re'))
    cal = TileSet(f['cal_cache'], sp.get('exclude_re')) if f.get('cal_cache') else None
    lo, hi, steps = f['w_range']
    e, _ = run(ev, cal, tau=f['tau'], calib=f['calib'], seeds=[s['seed'] for s in f['seeds']],
               scene_re=sp.get('group_re'), scene_block=sp.get('group_block') or 0,
               stratify_re=sp.get('stratify_re'), kind=f['objective'], w_min=lo, w_max=hi, w_steps=steps,
               grid_stride=f.get('grid_stride', 1), subsample=a.subsample)
    ok = abs(f['full_A_all_tiles'] - e['full_A_all_tiles']) < 1e-6
    print(f"  full mIoU, rung A, all tiles: recorded {f['full_A_all_tiles']:.4f}  eqcal {e['full_A_all_tiles']:.4f}")
    for sf, se in zip(f['seeds'], e['seeds']):
        same_draw = all(sf[k] == se[k] for k in ('cal_digest', 'ev_digest', 'gt_digest'))
        num = {k: np.allclose(np.nan_to_num(np.asarray(sf[k], float), nan=-1),
                              np.nan_to_num(np.asarray(se[k], float), nan=-1), atol=1e-6)
               for k in ('A', 'B', 'C', 'tau_b', 'tau_c', 'w')}
        rec = sf['recovery'] == se['recovery']
        good = same_draw and all(num.values()) and rec
        ok &= good
        print(f"  draw {sf['seed']}: draws/gt {'same' if same_draw else 'DIFFER'}; "
              + ' '.join(f'{k} {"=" if v else "≠"}' for k, v in num.items())
              + f"; recovery {'=' if rec else '≠'}; land cover C recorded {sf['C_land']:.2f} eqcal {se['C_land']:.2f}")
    print('EQCAL-RECORDED', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
