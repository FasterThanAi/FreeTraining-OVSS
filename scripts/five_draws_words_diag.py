#!/usr/bin/env python
"""Cause of the G-rep stop on learned words (results/five_draws/GREP_WORDS_CAUSE.md).
  probe    GPU, from ~/SegEarth-OV-3: the weights recorded in November, scored today through the same path
  report   CPU: the spread of same-seed reruns, by the original code (commit 656b4da) and by the wrapper"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'benchmark')]
import evaluate as E             # noqa: E402

O = Path('~/fable_outputs/five_draws').expanduser()
REC, F = Path('~/outputs/promptb').expanduser(), 'L_potsdam_d0_n5.npz'


def probe(img_ev):
    import torch
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile
    G, S, z = sb.GPU('potsdam', 'configs/cfg_potsdam.py'), pc.selection('potsdam', draw=0), np.load(REC / F)
    G.check_cls(S)
    R = pc.make_residual(len(G.words))
    R.load_state_dict(torch.load(REC / 'R_potsdam_d0_n5.pt', map_location='cpu', weights_only=True))
    R, tau, B = R.to(G.dev), np.array(json.loads(str(z['meta']))['tau']), []
    for s in S['ev300']:
        L, _ = G.exact(sb.img_of(s, Path(img_ev)), S['grid'], R)
        B.append(sb.conf_of(pc.hist_of(L, load_tile(S['files_ev'][s], S['k'])[1]), tau, S['bg']))
    (O / 'diag/probe').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(O / 'diag/probe' / F, ev=np.array(S['ev300']), L_B=np.stack(B), meta=str(z['meta']))
    print('PROBE DONE')


def report():
    land = E.split('potsdam')['land_cover']
    ref = None
    for name, p in [('record (Nov)', REC / F), ('recorded weights, scored today', O / 'diag/probe' / F), ('wrapper, the gate run', O / 'rep/LW' / F)] \
            + [('original code, rerun %d' % i, O / ('diag/orig%d' % i) / F) for i in (1, 2, 3)] + [('wrapper, rerun %d' % i, O / ('diag/wrap%d' % i) / F) for i in (1, 2, 3)]:
        if not p.exists():
            print('| %s | missing |' % name)
            continue
        z = np.load(p)
        x = E.miou(z['L_B'], land)
        ref = x if ref is None else ref
        m = json.loads(str(z['meta']))
        print('| %s | %.2f | %+.2f | %s | %s |' % (name, x, x - ref, ' '.join('%.4f' % v for v in m['info']['loss']), ' '.join('%.1f' % v for v in E.iou(z['L_B'].sum(0).astype(float))[land])))


if __name__ == '__main__':
    probe(sys.argv[2]) if sys.argv[1] == 'probe' else report()
