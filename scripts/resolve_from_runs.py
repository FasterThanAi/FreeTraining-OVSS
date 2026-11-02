"""Resolvability of one step from stored eqcal runs (per-tile rung-A confusions), no score cache needed.

prereg/predict_calibration_draws.md arm R / S4: LoveDA's batch-8 ConInfer cache was gone, so resolve_test.py could not
re-score SegEarth-OV -> ConInfer over spatial blocks. results/audit_wave2/runs/<ds>_<method>.npz keeps CA, the
per-tile confusion at the published setting on the fair-eval grid, which is all the rung-A jackknife needs.

Gate: with the id-block scene rule the result must equal the recorded results/resolve_phase2/<ds>.json cell.

    python scripts/resolve_from_runs.py --dataset loveda --older SegEarth-OV --newer ConInfer-b8 \
        --scene-map results/loveda_blocks/scene_map_block4.json --gate-block 100 \
        --ref results/resolve_phase2/loveda.json --ref-newer ConInfer \
        --json results/calib_draws/resolve_loveda_block4_coninfer_b8.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resolve_test import analyse, scene_ids   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cell(C, sid, names, real):
    r = analyse(C, sid, names, real, boot=200)
    p = r['pairs'][f'{names[0]}->{names[1]}']['l']
    return dict(scenes=r['scenes'], land=r['land'],
                deff={m: r['per_method'][m]['l']['deff'] for m in names}, **p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--older', required=True)
    ap.add_argument('--newer', required=True)
    ap.add_argument('--runs', default=str(ROOT / 'results/audit_wave2/runs'))
    ap.add_argument('--scene-map', required=True)
    ap.add_argument('--gate-block', type=int, required=True, help='the recorded id-block size (gate)')
    ap.add_argument('--ref', required=True, help='recorded resolve_test result for the gate')
    ap.add_argument('--ref-newer', default=None, help='name of the newer method in --ref (default --newer)')
    ap.add_argument('--json', required=True)
    a = ap.parse_args()
    R = Path(a.runs)
    za, zb = np.load(R / f'{a.dataset}_{a.older}.npz'), np.load(R / f'{a.dataset}_{a.newer}.npz')
    if not (za['tiles'] == zb['tiles']).all():
        raise SystemExit('⛔ the two runs are not on identical tiles')
    meta = json.loads((R / f'{a.dataset}_{a.older}.json').read_text())
    real = meta.get('real') or [i for i in range(za['CA'].shape[1]) if i != meta.get('bg', 0)]
    stems = [str(t) for t in za['tiles']]
    C = np.stack([za['CA'], zb['CA']])
    names = [a.older, a.newer]
    gate = cell(C, scene_ids(stems, None, a.gate_block, False)[0], names, real)
    ref = json.loads(Path(a.ref).read_text())
    rn = a.ref_newer or a.newer
    rc = next(c for c in ref['cells'] if c['older'] == a.older and c['newer'] == rn)
    ok = (abs(gate['delta'] - rc['delta']) < 0.005 and all(abs(x - y) < 0.005 for x, y in zip(gate['ci_scene'], rc['ci_scene']))
          and gate['resolved_tile'] == rc['resolved_tile'] and gate['resolved_scene'] == rc['resolved_scene'])
    print(f"gate (id blocks of {a.gate_block}): delta {gate['delta']:+.2f} scene {gate['ci_scene'][0]:+.2f}..{gate['ci_scene'][1]:+.2f}"
          f" vs recorded {rc['delta']:+.2f} {rc['ci_scene'][0]:+.2f}..{rc['ci_scene'][1]:+.2f}  {'✅' if ok else '⛔'}")
    if not ok:
        raise SystemExit('⛔ gate failed: the stored runs do not reproduce the recorded cell')
    sp = cell(C, scene_ids(stems, None, 0, False, a.scene_map)[0], names, real)
    print(f"spatial ({sp['scenes']} scenes): delta {sp['delta']:+.2f} tile {sp['ci_tile'][0]:+.2f}..{sp['ci_tile'][1]:+.2f} "
          f"scene {sp['ci_scene'][0]:+.2f}..{sp['ci_scene'][1]:+.2f} resolved tile/scene {sp['resolved_tile']}/{sp['resolved_scene']}")
    out = dict(dataset=a.dataset, older=a.older, newer=a.newer, source='eqcal runs (per-tile rung-A confusions)',
               gate=dict(rule=f'id blocks of {a.gate_block}', ok=ok, measured=gate, recorded=rc),
               spatial=dict(scene_map=a.scene_map, **sp))
    Path(a.json).write_text(json.dumps(out, indent=1))
    print(f'wrote {a.json}')


if __name__ == '__main__':
    main()
