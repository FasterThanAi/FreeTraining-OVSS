"""Score prereg/predict_coninfer_batch_permutation.md from results/batchperm/<ds>_ConInfer-b<bs>-<order>.json.

    python scripts/batchperm_score.py --dir results/batchperm --md results/batchperm/SCORECARD.md
    python scripts/batchperm_score.py --selftest
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC8 = {'loveda': 36.99, 'potsdam': 47.32}      # recorded sorted batch-8 full mIoU (CONINFER_RESULTS.md, AUDIT_CONINFER)


def mean(v):
    return sum(v) / len(v)


def summarise(recs, base):
    """recs: {(bs, order): fair_eval record}; base: SegEarth-OV fair_eval record (same draws)."""
    A = {k: r['full_A_all_tiles'] for k, r in recs.items()}
    perm = {b: [A[(b, f'perm{k}')] for k in (1, 2, 3) if (b, f'perm{k}') in A] for b in (8, 50)}
    out = dict(full=A)
    if perm[8] and perm[50]:
        out['S'] = mean(perm[50]) - mean(perm[8])
        out['R8'] = max(perm[8]) - min(perm[8])
        out['R50'] = max(perm[50]) - min(perm[50])
    if (50, 'sorted') in A and perm[50]:
        out['O'] = A[(50, 'sorted')] - mean(perm[50])
    if base:
        gap = {}
        for k, r in recs.items():
            if [s['ev_digest'] for s in r['seeds']] != [s['ev_digest'] for s in base['seeds']]:
                raise SystemExit(f'⛔ {k}: evaluation draws differ from the SegEarth-OV record')
            gap[k] = mean([x['C_land'] - y['C_land'] for x, y in zip(r['seeds'], base['seeds'])])
        out['gapC'] = gap
        out['gapA'] = {k: mean([x['A_land'] - y['A_land'] for x, y in zip(r['seeds'], base['seeds'])])
                       for k, r in recs.items()}
    # amendment A2: every random order found at batch 50 (k = 1..23), on top of the k = 1..3 statistics above
    ks = sorted(int(o[4:]) for b, o in A if b == 50 and o.startswith('perm'))
    if len(ks) > 3:
        v = [A[(50, f'perm{k}')] for k in ks]
        m = mean(v)
        sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
        out['A2'] = dict(n=len(v), mean=m, sd=sd, min=min(v), max=max(v))
        if (50, 'sorted') in A:
            out['A2']['sorted_above'] = sum(A[(50, 'sorted')] > x for x in v)
            out['A2']['O_all'] = A[(50, 'sorted')] - m
        if 'gapC' in out:
            g = [out['gapC'][(50, f'perm{k}')] for k in ks]
            out['A2'].update(gap_min=min(g), gap_max=max(g), gap_neg=sum(x < 0 for x in g), gap_pos=sum(x > 0 for x in g))
            ga = [out['gapA'][(50, f'perm{k}')] for k in ks]
            out['A2'].update(gapA_min=min(ga), gapA_max=max(ga))
    return out


def score_a2(S):
    """prereg amendment A2 (written before any order k >= 4 ran). Rows are (key, text, measured, ok)."""
    rows = []
    a2 = {d: s['A2'] for d, s in S.items() if 'A2' in s}
    if len(a2) < 2:
        return rows
    L, P = a2.get('loveda', {}), a2.get('potsdam', {})
    nan = float('nan')
    rows.append(('O6', 'LoveDA: sorted batch 50 above every random order',
                 f"{L.get('sorted_above')} of {L.get('n')}", L.get('sorted_above') == L.get('n')))
    rows.append(('O7', 'Potsdam: sorted above at least 95% of random orders',
                 f"{P.get('sorted_above')} of {P.get('n')}", bool(P.get('n')) and P.get('sorted_above', 0) >= 0.95 * P['n']))
    rows.append(('O8', 'sd of full mIoU over random orders < 0.5, both',
                 ', '.join(f"{d} {x['sd']:.2f}" for d, x in a2.items()), all(x['sd'] < 0.5 for x in a2.values())))
    rows.append(('O9', 'LoveDA: C_land gap over SegEarth-OV < 0 in every random order',
                 f"{L.get('gap_neg')} of {L.get('n')} (range {L.get('gap_min', nan):+.2f} to {L.get('gap_max', nan):+.2f})",
                 L.get('gap_neg') == L.get('n')))
    rows.append(('O10', 'Potsdam: C_land gap > 0 in every random order',
                 f"{P.get('gap_pos')} of {P.get('n')} (range {P.get('gap_min', nan):+.2f} to {P.get('gap_max', nan):+.2f})",
                 P.get('gap_pos') == P.get('n')))
    return rows


def score(S):
    rows = []
    def p(k, text, ok, measured):
        rows.append((k, text, measured, ok))
    ok1 = all('S' in s and s['S'] > 0 and s['S'] > 2 * max(s['R8'], s['R50']) for s in S.values())
    p('Q1', 'S > 0 and S > 2·max(R8, R50), both', ok1,
      '; '.join(f"{d} S {s.get('S', float('nan')):+.2f}, R8 {s.get('R8', float('nan')):.2f}, R50 {s.get('R50', float('nan')):.2f}"
                for d, s in S.items()))
    ok2 = all('R50' in s and s['R50'] < 1.0 for s in S.values())
    p('Q2', 'R50 < 1.0, both', ok2, ', '.join(f"{d} {s.get('R50', float('nan')):.2f}" for d, s in S.items()))
    g = S.get('potsdam', {}).get('gapC', {})
    gp = [g[(50, f'perm{k}')] for k in (1, 2, 3) if (50, f'perm{k}') in g]
    p('Q3', 'Potsdam C_land gap over SegEarth-OV > 0 for all three batch-50 orders', bool(gp) and all(v > 0 for v in gp),
      ', '.join(f'{v:+.2f}' for v in gp))
    o_l = S.get('loveda', {}).get('O')
    p('Q4', '|O| < 0.5 on LoveDA', o_l is not None and abs(o_l) < 0.5, f'{o_l:+.2f}' if o_l is not None else 'n/a')
    o_p = S.get('potsdam', {}).get('O')
    p('Q5', 'O > +0.5 on Potsdam', o_p is not None and o_p > 0.5, f'{o_p:+.2f}' if o_p is not None else 'n/a')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT / 'results/batchperm'))
    ap.add_argument('--md', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        mk = lambda v, c: dict(full_A_all_tiles=v, seeds=[dict(ev_digest=i, C_land=c, A_land=c - 2) for i in range(3)])  # noqa: E731
        recs = {(50, 'sorted'): mk(40.0, 61), (8, 'perm1'): mk(37.0, 59), (8, 'perm2'): mk(37.2, 59),
                (8, 'perm3'): mk(36.9, 59), (50, 'perm1'): mk(39.6, 60.5), (50, 'perm2'): mk(39.8, 60.5),
                (50, 'perm3'): mk(39.7, 60.5)}
        s = summarise(recs, mk(0, 59))
        assert abs(s['S'] - (39.7 - 37.0333333)) < 1e-6 and abs(s['R50'] - 0.2) < 1e-9 and abs(s['O'] - 0.3) < 1e-9
        assert abs(s['gapC'][(50, 'perm1')] - 1.5) < 1e-9
        for k in range(4, 24):
            recs[(50, f'perm{k}')] = mk(39.5 + 0.01 * k, 58.0)
        s = summarise(recs, mk(0, 59))
        assert s['A2']['n'] == 23 and s['A2']['sorted_above'] == 23 and s['A2']['gap_neg'] == 20
        assert abs(s['O'] - 0.3) < 1e-9      # the pre-registered k = 1..3 statistics are unchanged by more orders
        print('BATCHPERM-SELFTEST PASS')
        return
    D = Path(a.dir)
    S, L = {}, ['# ConInfer batch-order permutations — scorecard', '',
                '`prereg/predict_coninfer_batch_permutation.md`, generated by `scripts/batchperm_score.py`.', '']
    for ds in ('loveda', 'potsdam'):
        recs = {}
        for f in sorted(D.glob(f'{ds}_ConInfer-b*-*.json')):
            _, bs, order = f.stem.split('_', 1)[1].split('-', 2)
            recs[(int(bs[1:]), order)] = json.loads(f.read_text())
        if not recs:
            continue
        bf = ROOT / 'results/fair' / f'{ds}_SegEarth-OV.json'
        base = json.loads(bf.read_text()) if bf.is_file() else None
        S[ds] = summarise(recs, base)
        L += [f'## {ds}', '', '| batch | order | full mIoU (all tiles) | land A | land C | C gap over SegEarth-OV |', '|---|---|---|---|---|---|',
              f'| 8 | sorted (recorded) | {REC8[ds]:.2f} | | | |']
        for (bs, order), r in sorted(recs.items()):
            L.append(f"| {bs} | {order} | {r['full_A_all_tiles']:.2f} | {mean([x['A_land'] for x in r['seeds']]):.2f} | "
                     f"{mean([x['C_land'] for x in r['seeds']]):.2f} | {S[ds].get('gapC', {}).get((bs, order), float('nan')):+.2f} |")
        L.append('')
    rows = score(S)
    L += ['## Predictions', '', '| | prediction | measured | |', '|---|---|---|---|']
    L += [f'| {k} | {t} | {m} | {"✅" if ok else "⛔"} |' for k, t, m, ok in rows]
    q = {k: ok for k, _, _, ok in rows}
    br = ('Q1 ✅ → batch size matters beyond composition' if q['Q1'] else
          ('Q1 ⛔, Q2 ✅ → size not separable from composition; keep "batch-context sensitivity"' if q['Q2'] else
           'Q2 ⛔ → batch composition itself moves the score; report as a protocol finding'))
    L += ['', f'**Branch: {br}.**']
    a2 = score_a2(S)
    if a2:
        L += ['', '## Amendment A2: all random orders at batch 50', '',
              '| dataset | orders | mean | sd | min | max | sorted | sorted above | O (sorted − mean) |', '|---|---|---|---|---|---|---|---|---|']
        for d, s in S.items():
            x = s.get('A2')
            if x:
                L.append(f"| {d} | {x['n']} | {x['mean']:.2f} | {x['sd']:.2f} | {x['min']:.2f} | {x['max']:.2f} | "
                         f"{s['full'].get((50, 'sorted'), float('nan')):.2f} | {x.get('sorted_above')} of {x['n']} | {x.get('O_all', float('nan')):+.2f} |")
        L += ['', '| | prediction | measured | |', '|---|---|---|---|']
        L += [f'| {k} | {t} | {m} | {"✅" if ok else "⛔"} |' for k, t, m, ok in a2]
        rows = rows + a2
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
        key = lambda kk: f'{kk[0]}-{kk[1]}' if isinstance(kk, tuple) else kk   # noqa: E731
        js = {ds: {k: (v if not isinstance(v, dict) else {key(kk): vv for kk, vv in v.items()}) for k, v in s.items()}
              for ds, s in S.items()}
        (Path(a.md).parent / 'summary.json').write_text(json.dumps(dict(summary=js, predictions=[
            dict(k=k, text=t, measured=m, ok=ok) for k, t, m, ok in rows], branch=br), indent=1))


if __name__ == '__main__':
    main()
