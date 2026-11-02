"""The price cells every paper table and figure reads, in one place.

prereg/predict_calibration_draws.md, branch N1 ✅: the price intervals are the NESTED ones (ten calibration draws and
the evaluation scenes resampled together), from results/calib_draws/<ds>.json (arm N; ConInfer at batch 50 on
LoveDA and Potsdam). A step that arm N could not price (LoveDA SegEarth-OV -> ConInfer at batch 50: its cache was
not on the workstation for that run) keeps its recorded three-draw cell from results/b50_trainsplit/lev_<ds>_b50.json
with the conditional interval, flagged nested=False.

Without results/calib_draws the loader falls back to the recorded three-draw files (label_value + price_robust +
b50_trainsplit), all flagged nested=False, so older checkouts still build.

    from price_cells import load
    P = load(ROOT)              # {ds: {'cells': [...], 'ns', 'fire', 'px_per_cal_tile', 'draws', 'nested'}}
Each cell carries lev, lev_ci, lev_boot, gap, gap_ci, lev_per_draw, bracket, and '_curve' / '_target' (the older
method's mean curve and the newer method's published-setting score from the file the cell came from).
"""
import copy
import json
from pathlib import Path

ORDER = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')


def _rd(p):
    return json.loads(p.read_text()) if p.is_file() else None


def _attach(c, src):
    c = copy.deepcopy(c)
    if src and 'methods' in src and c['older'] in src['methods'] and c['newer'] in src['methods']:
        c['_curve'] = src['methods'][c['older']]['curve']
        c['_target'] = src['methods'][c['newer']]['A']
    return c


def recorded(root, ds):
    """The three-draw record with ConInfer at batch 50 substituted (Table II before the ten-draw run)."""
    root = Path(root)
    lv, rob = _rd(root / 'results/label_value' / f'{ds}.json'), _rd(root / 'results/price_robust' / f'{ds}.json')
    if lv is None:
        return None
    b50 = _rd(root / 'results/b50_trainsplit' / f'lev_{ds}_b50.json')
    rc = {(c['older'], c['newer']): c for c in (rob or {}).get('cells', [])}
    bc = {(c['older'], c['newer']): c for c in (b50 or {}).get('cells', []) if c['newer'] == 'ConInfer'}
    cells = []
    for c in lv['cells']:
        k = (c['older'], c['newer'])
        if k in bc:
            x = dict(_attach(bc[k], b50), nested=False)
        else:
            x = _attach(c, lv)
            x.update({kk: v for kk, v in rc.get(k, {}).items() if kk in ('lev_ci', 'lev_boot', 'gap_ci', 'bracket')})
            x['nested'] = False
        cells.append(x)
    return dict(cells=cells, ns=lv['ns'], fire=(rob or {}).get('fire', {}),
                px_per_cal_tile=(rob or {}).get('px_per_cal_tile', {}), draws=3, nested=False)


def load(root):
    root = Path(root)
    out = {}
    for ds in ORDER:
        rec = recorded(root, ds)
        N = _rd(root / 'results/calib_draws' / f'{ds}.json')
        if N is None:
            if rec:
                out[ds] = rec
            continue
        nc = {(c['older'], c['newer']): c for c in N['cells']}
        cells = []
        for c in (rec or {'cells': N['cells']})['cells']:
            k = (c['older'], c['newer'])
            if k in nc:
                x = _attach(nc[k], N)
                x['lev_ci_cond'], x['gap_ci_cond'] = x['lev_ci'], x['gap_ci']
                x['lev_ci'], x['gap_ci'], x['lev_boot'] = x['lev_ci_nested'], x['gap_ci_nested'], x['lev_boot_nested']
                x['nested'] = True
            else:
                x = dict(c, nested=False)      # arm N could not price it: the recorded three-draw cell
            cells.append(x)
        out[ds] = dict(cells=cells, ns=N['ns'], fire=N.get('fire', {}), px_per_cal_tile=N.get('px_per_cal_tile', {}),
                       draws=len(N['draws']), nested=True, absent=N.get('absent', []))
    return out
