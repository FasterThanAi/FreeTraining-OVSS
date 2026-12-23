"""CPU. benchmark/arms_clip/: per-tile confusions of the CLIP arms, in the format of benchmark/arms/ (read by bench_score.py score --arms).
    python scripts/bench_export_clip.py [--check]     # --check: exported files reproduce the scorecard's land-cover means"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clip_card as cc       # noqa: E402
import prompt_stageb as sb   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'benchmark/arms_clip'
SRC = Path('~/fable_outputs/clip_base').expanduser()
if '--check' not in sys.argv:
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in cc.DATASETS:
        for d in cc.DRAWS:
            for n, suf in ((5, '_n5'), (25, ''), (200, '_n200')):
                z = np.load(SRC / ('D%s_%s_d%d.npz' % ('200' if n == 200 else '', ds, d)))
                a = {'P_A': z['P_A'], 'P_C': z['P_C_%d' % n], 'L_B': z['LW_%d' % n], 'FT': z['FT_%d' % n], 'LR': z['LR_%d' % n]}
                if n == 25:
                    a.update({k: z[k] for k in ('FS', 'FTS', 'LRS')})
                np.savez_compressed(OUT / ('arms_%s_d%d%s.npz' % (ds, d, suf)), ev=z['ev'], **a)
J = json.loads((ROOT / 'results/clip_base/clip_base.json').read_text())
SP = {'P_C': 'P_C_%d', 'L_B': 'LW_%d', 'FT': 'FT_%d', 'LR': 'LR_%d'}
bad = n_ = 0
for ds in cc.DATASETS:
    real = json.loads(str(np.load(SRC / ('D_%s_d0.npz' % ds))['meta']))['real']
    for n, suf in ((5, '_n5'), (25, ''), (200, '_n200')):
        Z = [np.load(OUT / ('arms_%s_d%d%s.npz' % (ds, d, suf))) for d in cc.DRAWS]
        for d in cc.DRAWS:                                     # the same tiles as the SAM 3 arms
            bad += list(Z[d]['ev']) != list(np.load(ROOT / 'benchmark/arms' / ('arms_%s_d%d%s.npz' % (ds, d, suf)))['ev'])
        for k in Z[0].files:
            if k != 'ev':
                v = np.mean([sb.land_of(z[k].sum(0), real) for z in Z])
                bad += abs(v - J['land'][SP[k] % n if k in SP else k][ds]) > 1e-9
                n_ += 1
print('BENCH-CLIP %s (%d arm means equal the scorecard, same tiles as the SAM 3 arms)' % ('PASS' if not bad else 'FAIL', n_))
sys.exit(bool(bad))
