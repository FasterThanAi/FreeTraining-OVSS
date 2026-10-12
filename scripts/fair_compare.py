"""Pair the fair_eval.py results of several methods on ONE dataset and report the ranking.

Refuses unless every method was scored on identical calibration draws, identical evaluation
tiles and identical ground truth (digests written by fair_eval.py). Reports, land cover first:

  * each method at A (its published setting), B and C (equal ~200-tile calibration);
  * the method ranking at A and at C, and Kendall's tau between them (per draw, then mean);
  * each method against a reference method, paired per draw, at A and at C;
  * the recovery accounting (discarded, recovered, of which correct, newly discarded).

    python scripts/fair_compare.py --json results/fair/loveda_*.json --ref SegEarth-OV \
        --extra "SegFormer-B2 alone, 200 labels (unpaired)=60.84" --md results/fair/loveda.md
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np


def kendall(x, y):
    n, s, t = len(x), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if a and b:
                s += a * b
                t += 1
    return s / t if t else float('nan')


def ranks(v):
    order = np.argsort(-np.asarray(v))
    r = np.empty(len(v), int)
    r[order] = np.arange(1, len(v) + 1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', nargs='+', required=True)
    ap.add_argument('--ref', default=None, help='method every other is compared against, paired')
    ap.add_argument('--extra', action='append', default=[], help='"label=value": an unpaired reference row')
    ap.add_argument('--metric', choices=['land', 'full'], default='land')
    ap.add_argument('--family', action='append', default=[],
                    help='"label=m1,m2,...": also report Kendall tau (A vs C) and the best-worst spread '
                         'at A and at C within this subset (methods absent from the files are skipped)')
    ap.add_argument('--spread-exclude', default='',
                    help='comma list left out of the spread only (e.g. vanilla, a floor, not a method)')
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    files = sorted({p for g in a.json for p in glob.glob(str(Path(g).expanduser()))})
    R = [json.loads(Path(f).read_text()) for f in files]
    if len(R) < 2:
        raise SystemExit(f'{len(R)} result file(s); need at least 2')
    names = [r['name'] for r in R]
    if len(set(names)) != len(names):
        raise SystemExit(f'duplicate method names: {names}')
    ds = {r['dataset'] for r in R}
    if len(ds) != 1:
        raise SystemExit(f'results from different datasets: {ds}')
    ds = ds.pop()
    seeds = [s['seed'] for s in R[0]['seeds']]
    for r in R:
        if [s['seed'] for s in r['seeds']] != seeds:
            raise SystemExit(f'{r["name"]}: split seeds {[s["seed"] for s in r["seeds"]]} != {seeds}')
        if r.get('grid_stride', 1) != R[0].get('grid_stride', 1):
            raise SystemExit(f'{r["name"]}: evaluation grid stride differs; fatal')
        if len(r['classes']) != len(R[0]['classes']) or r['bg'] != R[0]['bg']:
            raise SystemExit(f'{r["name"]}: class count or catch-all index differs')
        for s, s0 in zip(r['seeds'], R[0]['seeds']):
            for k in ('cal_digest', 'ev_digest', 'gt_digest'):
                if s[k] != s0[k]:
                    raise SystemExit(f'{r["name"]} seed {s["seed"]}: {k} differs from {R[0]["name"]} '
                                     f'-- not the same tiles or not the same ground truth; fatal')
    m = a.metric
    L = [f'# Realistic evaluation — {ds}\n',
         f'{len(R)} methods, {len(seeds)} calibration draws (seeds {seeds}) of '
         f'{R[0]["seeds"][0]["n_cal"]} labelled tiles; {R[0]["seeds"][0]["how"]}; evaluation on '
         f'{R[0]["seeds"][0]["n_ev"]} held-out tiles (draw 0). Draws, evaluation tiles and ground truth '
         f'verified identical across methods. Metric: **{"land cover (catch-all excluded)" if m == "land" else "full"} mIoU**, '
         f'mean over draws.\n',
         '| method | τ | A published | B + per-class τ | C + both levers | C − A | rank at A | rank at C | gate |',
         '|---|---|---|---|---|---|---|---|---|']
    val = {r['name']: {x: np.array([s[f'{x}_{m}'] for s in r['seeds']]) for x in 'ABC'} for r in R}
    rkA = ranks([val[n]['A'].mean() for n in names])
    rkC = ranks([val[n]['C'].mean() for n in names])
    for i in np.argsort(rkC):
        r, n = R[i], names[i]
        v = val[n]
        g = '—' if r.get('gate_ok') is None else ('✅' if r['gate_ok'] else '⛔')
        L.append(f'| {n} | {r["tau"]} | {v["A"].mean():.2f} | {v["B"].mean():.2f} | **{v["C"].mean():.2f}** | '
                 f'{(v["C"] - v["A"]).mean():+.2f} | {rkA[i]} | {rkC[i]} | {g} |')
    for e in a.extra:
        lab, x = e.rsplit('=', 1)
        L.append(f'| *{lab}* | | | | *{float(x):.2f}* | | | | |')
    kt = [kendall([val[n]['A'][k] for n in names], [val[n]['C'][k] for n in names]) for k in range(len(seeds))]
    L += ['', f'**Kendall τ between the ranking at A and at C: {np.mean(kt):+.2f}** '
              f'(per draw {", ".join(f"{x:+.2f}" for x in kt)}). +1 = same order, 0 = unrelated, −1 = reversed.']
    fam_lines = []
    for fam in a.family:
        lab, mem = fam.split('=', 1)
        mem = [x for x in mem.split(',') if x in names]
        if len(mem) < 3:
            L += ['', f'Family {lab}: only {len(mem)} member(s) present; not reported.']
            continue
        ktf = [kendall([val[n]['A'][k] for n in mem], [val[n]['C'][k] for n in mem]) for k in range(len(seeds))]
        sp_m = [x for x in mem if x not in a.spread_exclude.split(',')]
        spA = np.mean([max(val[n]['A'][k] for n in sp_m) - min(val[n]['A'][k] for n in sp_m) for k in range(len(seeds))])
        spC = np.mean([max(val[n]['C'][k] for n in sp_m) - min(val[n]['C'][k] for n in sp_m) for k in range(len(seeds))])
        oa = sorted(mem, key=lambda n: -val[n]['A'].mean())
        oc = sorted(mem, key=lambda n: -val[n]['C'].mean())
        L += ['', f'## Family {lab} ({len(mem)} methods)\n',
              f'- order at A: {" > ".join(oa)}',
              f'- order at C: {" > ".join(oc)}',
              f'- **Kendall τ (A vs C): {np.mean(ktf):+.2f}** (per draw {", ".join(f"{x:+.2f}" for x in ktf)})',
              f'- **spread best − worst** (excluding {a.spread_exclude or "none"}): A **{spA:.2f}** → C **{spC:.2f}** '
              f'(ratio {spC / spA if spA else float("nan"):.2f})']
        fam_lines.append(f'FAMILY | {ds} | {lab} | kendall {np.mean(ktf):+.2f} | spread A {spA:.2f} C {spC:.2f} '
                         f'| ratio {spC / spA if spA else float("nan"):.2f}')
    if a.ref:
        if a.ref not in names:
            raise SystemExit(f'--ref {a.ref} not among {names}')
        L += ['', f'## Against {a.ref}, paired per draw\n',
              '| method | Δ at A | Δ at C | draws ahead at C | lead kept? |', '|---|---|---|---|---|']
        b = val[a.ref]
        for n in names:
            if n == a.ref:
                continue
            dA, dC = val[n]['A'] - b['A'], val[n]['C'] - b['C']
            kept = ('—' if dA.mean() <= 0 else
                    ('kept' if dC.mean() >= 0.5 * dA.mean() and dC.mean() > 0 else
                     ('reversed' if dC.mean() < 0 else 'shrunk')))
            L.append(f'| {n} | {dA.mean():+.2f} | {dC.mean():+.2f} | {(dC > 0).sum()}/{len(dC)} | {kept} |')
    L += ['', '## Real-class pixels discarded and recovered, against A (sum over draws)\n',
          '| method | rung | discarded by A | discarded after | recovered | of which correct | newly discarded |',
          '|---|---|---|---|---|---|---|']
    for i in np.argsort(rkC):
        for rung in 'BC':
            q = {k: sum(s['recovery'][rung][k] for s in R[i]['seeds']) for k in R[i]['seeds'][0]['recovery'][rung]}
            p = lambda x: 100 * x / max(q['real'], 1)                       # noqa: E731
            corr = 100 * q['recovered_correct'] / max(q['recovered'], 1)
            L.append(f'| {names[i]} | {rung} | {p(q["disc_A"]):.2f}% | {p(q["disc"]):.2f}% | '
                     f'{p(q["recovered"]):.2f}% | {corr:.1f}% | {p(q["newly"]):.2f}% |')
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(txt)
    for x in fam_lines:
        print(x)
    print(f'COMPARE | {ds} | Kendall tau A->C {np.mean(kt):+.2f} | best at A {names[int(np.argmin(rkA))]} | '
          f'best at C {names[int(np.argmin(rkC))]}')


if __name__ == '__main__':
    main()
