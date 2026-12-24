"""Markdown report card for one method, from the result of protocol.run."""
import hashlib
from pathlib import Path

import numpy as np


def _ms(vals):
    v = np.asarray(vals, float)
    return f'{v.mean():.2f} ± {v.std(ddof=1):.2f}' if len(v) > 1 else f'{v.mean():.2f}'


def card(res, vocab=None, gsd=None, batch=None, protocol=None, tau_budget=None):
    S, cls, bg, real = res['seeds'], res['classes'], res['bg'], res['real']
    st = res['stats']
    L = []
    title = f"{res['name'] or 'method'} on {res['dataset'] or 'dataset'}"
    L.append(f'# Equal-calibration report: {title}\n')
    L.append(f"{res['n_ev_tiles']} evaluation tiles, {st['n_scenes']} "
             f"{'scenes' if st['grouped'] else 'tiles as units (no scene grouping given)'}; "
             f"published threshold τ = {res['tau']}; {len(S)} calibration draws of {res['calib']} labelled "
             f"tiles ({S[0]['how']}). Land cover = mean IoU over the real classes"
             + (f" (catch-all `{cls[bg]}` excluded)" if not res['sink'] else ' (no catch-all: discards are unscored)')
             + '.\n')
    L.append('## 1. The published number and the same budget spent per class\n')
    L.append('| rung | decision | land cover | full mIoU |')
    L.append('|---|---|---|---|')
    for r, what in (('A', 'published: argmax, one global τ'), ('B', '+ one τ per class (lever 1)'),
                    ('C', '+ one scale per class before the argmax (lever 2)')):
        L.append(f"| {r} | {what} | {_ms([s[r + '_land'] for s in S])} | {_ms([s[r + '_full'] for s in S])} |")
    gb = [s['B_land'] - s['A_land'] for s in S]
    gc = [s['C_land'] - s['B_land'] for s in S]
    L.append('\nScored on each draw\'s evaluation tiles; mean ± sd over draws.\n')
    L.append(f'Lever 1 (B − A): **{_ms(gb)}**; lever 2 (C − B): **{_ms(gc)}**; '
             f'total **{_ms([s["C_land"] - s["A_land"] for s in S])}** land cover, mean ± sd over draws. '
             'Both levers use only the calibration tiles, the same kind of labels the published τ was '
             'tuned on. No weights are trained.\n')
    if not res['sink']:
        share = res['gt_share'][bg]
        L.append('## 2. The catch-all\n')
        L.append(f"`{cls[bg]}` is {100 * share:.1f}% of labelled pixels and 1/{len(cls)} = "
                 f"{100 / len(cls):.1f}% of full mIoU. At rung A its IoU is {res['A_all'][bg]:.2f}; full "
                 f"mIoU {res['full_A_all_tiles']:.2f} against land cover {res['land_A_all_tiles']:.2f} "
                 f"({res['full_A_all_tiles'] - res['land_A_all_tiles']:+.2f}). Report both.\n")
    L.append('## 3. What the levers do to the discarded pixels\n')
    L.append('| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |')
    L.append('|---|---|---|---|---|---|')
    for r in 'BC':
        q = {k: sum(s['recovery'][r][k] for s in S) for k in S[0]['recovery'][r]}
        pc = lambda x: f'{100 * x / max(q["real"], 1):.2f}%'                       # noqa: E731
        cor = f'{100 * q["recovered_correct"] / q["recovered"]:.1f}%' if q['recovered'] else '—'
        L.append(f"| {r} | {pc(q['disc_A'])} | {pc(q['disc'])} | {pc(q['recovered'])} | {cor} | {pc(q['newly'])} |")
    L.append('')
    L.append('## 4. The statistical unit\n')
    ci = st['ci_scene']
    L.append(f"Rung A land cover over all evaluation tiles: {st['A_land_all']:.2f}; jackknife SE with tiles as "
             f"the unit {st['se_tile']:.2f}, with scenes as the unit {st['se_scene']:.2f}"
             + (f", design effect **{st['deff']:.2f}**" if st['deff'] else '')
             + (f"; 95% scene-unit interval [{ci[0]:.2f}, {ci[1]:.2f}] ({st['n_scenes']} scenes)" if ci else '')
             + '.')
    if not st['grouped']:
        L.append('⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as '
                 'independent and the design effect is 1 by construction. Tiles cut from the same scene are '
                 'not independent; give the scene id if the tile names carry one.')
    L.append('')
    L.append('## 5. Fitted parameters (median over draws)\n')
    L.append('| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |')
    L.append('|---|---|---|---|---|---|---|')
    tb = np.median([s['tau_b'] for s in S], 0)
    ww = np.median([s['w'] for s in S], 0)
    I = {r: np.nanmean([s[r] for s in S], 0) for r in 'ABC'}
    edge = {c for s in S for k in ('max', 'min') for c in s['w_edge'][k]}
    for c in range(len(cls)):
        if c == bg:
            L.append(f"| `{cls[c]}` (catch-all) | — | — | {ww[c]:.2f} | {I['A'][c]:.2f} | {I['B'][c]:.2f} | {I['C'][c]:.2f} |")
            continue
        flag = ' ⚠️ on the grid edge' if cls[c] in edge else ''
        L.append(f"| `{cls[c]}` | {res['tau']} | {tb[c]:.3f} | {ww[c]:.2f}{flag} | {I['A'][c]:.2f} | "
                 f"{I['B'][c]:.2f} | {I['C'][c]:.2f} |")
    L.append('\nA class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted '
             'thresholds are calibrations of this method\'s score distributions on this data: they do not '
             'transfer to another pipeline, sensor or region.\n')
    L.append('## 6. What a paper should state beside this number\n')
    vtxt = 'not given (pass `--vocab FILE`)'
    if vocab:
        b = Path(vocab).read_bytes()
        vtxt = f'`{Path(vocab).name}`, {len(b.decode().splitlines())} lines, sha1 {hashlib.sha1(b).hexdigest()[:12]}'
    L.append('| choice | value |')
    L.append('|---|---|')
    L.append(f"| labelled tiles used to set the published τ | {tau_budget or 'state it'}; this report spends {res['calib']} per draw |")
    L.append(f'| vocabulary (prompt list) | {vtxt} |')
    L.append(f"| crop / context protocol | {protocol or 'state it (tile alone, or a window around it, and at what scale)'} |")
    L.append(f"| batch (for methods fitting statistics over their input) | {batch or 'state it'} |")
    L.append(f"| statistical unit | {'scenes: ' + str(st['n_scenes']) if st['grouped'] else 'tiles (no scene id given)'}"
             + (f", DEFF {st['deff']:.2f}" if st['deff'] else '') + ' |')
    L.append(f"| ground sampling distance | {gsd or 'state it'} |")
    L.append('')
    bad = [s['seed'] for s in S if s['C_land'] < s['B_land']]
    if bad:
        L.append(f'⚠️ Lever 2 lowered land cover on draw(s) {bad}: report rung B as well as C.')
    return '\n'.join(L) + '\n'
