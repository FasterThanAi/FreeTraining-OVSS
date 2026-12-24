"""Score prereg/predict_gid.md: gates G0 (and the prep gates read from the manifests), H1-H4, and the branch.

  python scripts/gid_score.py --pair results/gid/pair_SegEarthOV3_vs_SegEarthOV.json \
      --sam3 results/gid/runs/gid_SegEarth-OV3.json --clip results/gid/runs/gid_SegEarth-OV.json \
      --sam3-miou 41.2 --clip-miou 45.0 --clip-cache ~/outputs/gid/segearthov_test/cache \
      --manifest ~/data/gid_prepared/test/manifest.json --out results/gid/SCORECARD
"""
import argparse
import json
from pathlib import Path

import numpy as np

PUB = dict(sam3=42.2, clip=46.3)        # SegEarth-OV3 Table 2 (their vocabulary, unreleased): descriptive only


def firing(cache, tau=None, stride=8):
    """Share of labelled pixels the published threshold sends to the catch-all (pred != bg, top score < tau)."""
    d = Path(cache).expanduser()
    meta = json.loads((d / '_meta.json').read_text()) if (d / '_meta.json').is_file() else {}
    bg = int(meta.get('bg_idx', 0))
    t = float(tau if tau is not None else meta.get('prob_thd', 0.1))
    fired = lab = 0
    for f in sorted(d.glob('*.npz'))[::stride]:
        z = np.load(f)
        L, g = z['logits'].astype(np.float32), z['gt']
        p, c = L.argmax(0), L.max(0)
        m = g > 0                                   # cache convention: 0 = ignore, class i at i + 1
        fired += int(((p != bg) & (c < t) & m).sum())
        lab += int(m.sum())
    return 100.0 * fired / max(lab, 1), t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', required=True, help='audit_wave2.py pair JSON, a = SegEarth-OV3, b = SegEarth-OV')
    ap.add_argument('--sam3', required=True, help='eqcal report JSON of SegEarth-OV3')
    ap.add_argument('--clip', required=True, help='eqcal report JSON of SegEarth-OV')
    ap.add_argument('--sam3-miou', type=float, required=True, help="the caching run's own full mIoU (G0)")
    ap.add_argument('--clip-miou', type=float, required=True)
    ap.add_argument('--clip-cache', required=True, help='SegEarth-OV evaluation cache (H4)')
    ap.add_argument('--manifest', action='append', default=[])
    ap.add_argument('--out', required=True, help='writes OUT.md and OUT.json')
    a = ap.parse_args()
    P = json.loads(Path(a.pair).read_text())
    S = json.loads(Path(a.sam3).read_text())
    C = json.loads(Path(a.clip).read_text())
    if P['a'] != S['name'] or P['b'] != C['name']:
        raise SystemExit(f"⛔ the pair is {P['a']} - {P['b']}, not {S['name']} - {C['name']}")
    g0 = {k: (r['full_A_all_tiles'], m, abs(r['full_A_all_tiles'] - m) <= 0.05)
          for k, r, m in (('SegEarth-OV3', S, a.sam3_miou), ('SegEarth-OV', C, a.clip_miou))}
    h1v = C['full_A_all_tiles'] - S['full_A_all_tiles']
    h2v, (lo, hi) = P['C'], P['C_ci']
    h4v, t = firing(a.clip_cache)
    sh = dict(H1=h1v > 0, H2=bool(h2v > 0 and lo > 0), H3=P['a_lever1'] > P['b_lever1'], H4=h4v < 1.0)
    if not sh['H1']:
        br = ('H1 ⛔ → the published reversal does not appear with the dataset\'s own class names; their unreleased '
              'vocabulary is a candidate cause (untestable). H2 reported as measured.')
    elif sh['H2']:
        br = ('H1 ✅ H2 ✅ → the reversal is real at the published setting and disappears under equal calibration: '
              'a threshold effect, as the simulation predicted.')
    elif h2v > 0:
        br = 'H1 ✅, H2 point estimate > 0 but the 30-image interval spans 0 → reversal absorbed, lead not resolved.'
    else:
        br = ('H1 ✅ H2 ⛔ → the reversal survives equal calibration on real 4 m imagery; with the simulation, the '
              'cause is sensor, region or labels, not resolution alone.')
    if not sh['H4']:
        br += ' H4 ⛔ → the CLIP threshold fires; rung A for SegEarth-OV is thresholded.'
    L = ['# GID — scorecard (prereg/predict_gid.md)', '']
    for m in a.manifest:
        M = json.loads(Path(m).expanduser().read_text())
        L.append(f"- prep {M['split']}: {len(M['images'])} images, {M['tiles']} tiles, shares "
                 + ', '.join(f'{c} {100 * s:.2f}%' for c, s in zip(M['classes'], M['share'])))
    L += ['', '| gate | eqcal rung A, all tiles | caching run | |', '|---|---|---|---|']
    L += [f'| G0 {k} | {v[0]:.2f} | {v[1]:.2f} | {"✅" if v[2] else "⛔"} |' for k, v in g0.items()]
    L += ['', '| | prediction | measured | |', '|---|---|---|---|',
          f"| H1 | SegEarth-OV − SegEarth-OV3, full mIoU at A > 0 | **{h1v:+.2f}** (SegEarth-OV "
          f"{C['full_A_all_tiles']:.2f}, SegEarth-OV3 {S['full_A_all_tiles']:.2f}; published {PUB['clip']} / "
          f"{PUB['sam3']}, other vocabulary) | {'✅' if sh['H1'] else '⛔'} |",
          f"| ⭐ H2 | SegEarth-OV3 − SegEarth-OV, land at C > 0, interval > 0 | **{h2v:+.2f}** [{lo:+.2f}, {hi:+.2f}], "
          f"{P['scenes']} images; draws {', '.join(f'{x:+.2f}' for x in P['C_draws'])} | {'✅' if sh['H2'] else '⛔'} |",
          f"| H3 | lever 1 (land B − A): SAM 3 > CLIP | SAM 3 **{P['a_lever1']:+.2f}**, CLIP **{P['b_lever1']:+.2f}** "
          f"| {'✅' if sh['H3'] else '⛔'} |",
          f"| H4 | CLIP τ = {t:g} discards < 1% of labelled px | **{h4v:.2f}%** | {'✅' if sh['H4'] else '⛔'} |",
          '', f"Land cover at A: SegEarth-OV3 − SegEarth-OV **{P['A']:+.2f}** [{P['A_ci'][0]:+.2f}, {P['A_ci'][1]:+.2f}]; "
          f"rung C land: SegEarth-OV3 {P['a_C']:.2f}, SegEarth-OV {P['b_C']:.2f}.",
          '', f'**Branch: {br}**', '']
    if not all(v[2] for v in g0.values()):
        L.insert(2, '⛔ **G0 FAILED: a report does not reproduce its caching run; do not read the predictions.**\n')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.md').write_text('\n'.join(L))
    out.with_suffix('.json').write_text(json.dumps(dict(G0=g0, H1=h1v, H2=[h2v, lo, hi], H3=[P['a_lever1'], P['b_lever1']],
                                                        H4=h4v, verdict=sh, branch=br), indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
