"""Scorer for prereg/predict_coninfer_b50_loveda_trainsplit.md (C1-C3, T1-T3). CPU, reads JSON only.

  python scripts/b50_trainsplit_score.py --b50-log-dir ~/logs/b50 --md results/b50_trainsplit/SCORECARD.md

Part A reads results/fair_b50/{loveda,potsdam}_ConInfer-b50.json against the batch-8 records in results/fair/,
and the eval.py mIoU each cache run printed (<log dir>/{ds}_cache.log). Part B reads
results/loveda_trainsplit/loveda.json against the in-split record results/label_value/loveda.json.
"""
import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mean(xs):
    return sum(xs) / len(xs)


def never(v):
    return v is None or (isinstance(v, float) and (math.isinf(v) or v >= 1e8))


def fmt(v):
    return '> 200' if never(v) else ('< 1' if 0 < v < 1 else f'{v:.0f}')


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def part_a(L, logdir):
    L += ['## Part A — ConInfer at its published batch size (50)', '']
    rows, res = [], {}
    for ds in ('loveda', 'potsdam'):
        f = ROOT / f'results/fair_b50/{ds}_ConInfer-b50.json'
        b8 = json.loads((ROOT / f'results/fair/{ds}_ConInfer.json').read_text())
        so = json.loads((ROOT / f'results/fair/{ds}_SegEarth-OV.json').read_text())
        if not f.is_file():
            L.append(f'- {ds}: no batch-50 record (`{f.relative_to(ROOT)}`)')
            continue
        b = json.loads(f.read_text())
        same = all(x['cal_digest'] == y['cal_digest'] and x['ev_digest'] == y['ev_digest']
                   for x, y in zip(b['seeds'], b8['seeds'])) and len(b['seeds']) == len(b8['seeds'])
        log = Path(logdir).expanduser() / f'{ds}_cache.log'
        ev = None
        if log.is_file():
            m = re.findall(r'mIoU: ([0-9.]+)', log.read_text(errors='replace'))
            ev = float(m[-1]) if m else None
        chunk = log.is_file() and 'coninfer_chunk:' in log.read_text(errors='replace')
        gap = mean([s['C_land'] for s in b['seeds']]) - mean([s['C_land'] for s in so['seeds']])
        gap8 = mean([s['C_land'] for s in b8['seeds']]) - mean([s['C_land'] for s in so['seeds']])
        res[ds] = dict(A1=same, A0=bool(b.get('gate_ok')), ev=ev, fullA=b['full_A_all_tiles'],
                       fullA8=b8['full_A_all_tiles'], gap=gap, gap8=gap8, chunk=chunk,
                       land=[mean([s[k] for s in b['seeds']]) for k in ('A_land', 'B_land', 'C_land')],
                       land8=[mean([s[k] for s in b8['seeds']]) for k in ('A_land', 'B_land', 'C_land')])
        r = res[ds]
        rows.append(f'| {ds} | {r["fullA8"]:.2f} | {r["fullA"]:.2f} | {r["fullA"] - r["fullA8"]:+.2f} | '
                    f'{r["land8"][0]:.2f} / {r["land8"][2]:.2f} | {r["land"][0]:.2f} / {r["land"][2]:.2f} | '
                    f'{gap8:+.2f} | {gap:+.2f} | {"✅" if same else "⛔"} | {"chunk 8" if chunk else "none"} |')
    L += ['| dataset | full A, batch 8 | full A, batch 50 | Δ | land A / C, b8 | land A / C, b50 | '
          'C gap to SegEarth-OV, b8 | C gap, b50 | A1 same draws | OOM fallback |',
          '|---|---|---|---|---|---|---|---|---|---|'] + rows + ['']
    sc = {}
    if 'loveda' in res:
        ev = res['loveda']['ev']
        sc['C1'] = (ev is not None and ev >= 38.16, f'LoveDA eval.py mIoU at batch 50 {ev} (bar ≥ 38.16; published 39.33)')
    if len(res) == 2:
        sc['C2'] = (all(r['gap'] <= 0.3 for r in res.values()),
                    ', '.join(f'{d} {r["gap"]:+.2f}' for d, r in res.items()) + ' (bar ≤ +0.3 on both)')
        sc['C3'] = (any(abs(r['fullA'] - r['fullA8']) >= 0.5 for r in res.values()),
                    ', '.join(f'{d} {r["fullA"] - r["fullA8"]:+.2f}' for d, r in res.items()) + ' (bar: a change of at least 0.5 on one)')
    gates = all(r['A1'] and r['A0'] for r in res.values()) and len(res) == 2
    return sc, gates, res


def part_b(L):
    L += ['## Part B — LoveDA priced with calibration from the train split', '']
    f = ROOT / 'results/loveda_trainsplit/loveda.json'
    ins = json.loads((ROOT / 'results/label_value/loveda.json').read_text())
    if not f.is_file():
        L.append(f'- no record `{f.relative_to(ROOT)}`')
        return {}, False
    tr = json.loads(f.read_text())
    key = lambda c: (c['kind'], c['older'], c['newer'])
    tmap = {key(c): c for c in tr['cells']}
    L += ['| kind | older → newer | step at A (in-split draws) | step at A (val, all tiles) | LEV in-split | '
          'LEV train | per draw (train) |', '|---|---|---|---|---|---|---|']
    pos_in, pos_tr_lev, ctrl = [], [], None
    for c in ins['cells']:
        t = tmap.get(key(c))
        tl = t['lev'] if t else None
        L.append(f'| {c["kind"]} | {c["older"]} → {c["newer"]} | {c["step_A"]:+.2f} | '
                 f'{(format(t["step_A"], "+.2f") if t else "absent")} | '
                 f'{fmt(c["lev"])} | {fmt(tl) if t else "absent"} | '
                 f'{", ".join(fmt(v) for v in t.get("lev_per_draw", [])) if t else ""} |')
        if c['kind'] == 'step' and c['step_A'] > 0:
            pos_in.append((c, t))
        if c['kind'] == 'control':
            ctrl = t
    L += ['', f'- T0 (evaluation caches reproduce their records at the published τ): '
              f'{json.dumps(tr.get("T0", {}))}', f'- absent: {tr.get("absent", [])}', '']
    reach_in = [c['lev'] for c, _ in pos_in if not never(c['lev'])]
    reach_tr = [t['lev'] for _, t in pos_in if t and t['step_A'] > 0 and not never(t['lev'])]
    m_in, m_tr = med(reach_in), med(reach_tr)
    n_ok = sum(1 for _, t in pos_in if t and (t['step_A'] <= 0 or not never(t['lev'])))
    sc = {
        'T1': (m_tr is not None and m_in is not None and m_tr > m_in,
               f'median reachable price, train calibration {m_tr if m_tr is None else round(m_tr, 1)} vs in-split {m_in if m_in is None else round(m_in, 1)} (bar: higher)'),
        'T2': (n_ok >= 3, f'{n_ok} of {len(pos_in)} in-split positive steps still ≤ 200 train tiles '
                          f'(a step no longer positive counts as reached) (bar ≥ 3)'),
        'T3': (ctrl is not None and never(ctrl['lev']), f'control SegEarth-OV → SegEarth-OV3: '
                                                        f'{fmt(ctrl["lev"]) if ctrl else "absent"} (bar > 200)'),
    }
    return sc, bool(tr.get('T0'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b50-log-dir', default='~/logs/b50')
    ap.add_argument('--md', default=str(ROOT / 'results/b50_trainsplit/SCORECARD.md'))
    a = ap.parse_args()
    L = ['# ConInfer batch 50 and LoveDA train-split prices — scorecard '
         '(prereg/predict_coninfer_b50_loveda_trainsplit.md)', '']
    sa, ga, _ = part_a(L, a.b50_log_dir)
    sb, gb = part_b(L)
    L += ['## Scorecard', '', '| | measured | |', '|---|---|---|']
    for k, (ok, txt) in {**sa, **sb}.items():
        L.append(f'| {k} | {txt} | {"✅" if ok else "⛔"} |')
    L += ['', f'Gates: Part A (A0 rule check / A1 same draws) {"✅" if ga else "⛔ or missing"}; '
              f'Part B (T0) {"✅" if gb else "⛔ or missing"}.', '']
    br = []
    if 'C1' in sa:
        br.append('C1 ✅ → the reproduction gap is the batch; ConInfer rows report batch 50 beside batch 8.' if sa['C1'][0]
                  else 'C1 ⛔ → the reproduction gap stays unexplained and is stated so.')
    if 'C2' in sa and not sa['C2'][0]:
        br.append('C2 ⛔ → the challenger claim is restated for ConInfer at its published batch.')
    if sb:
        t1, t2 = sb['T1'][0], sb['T2'][0]
        br.append('T1 ✅ T2 ✅ → prices are dearer with out-of-split labels but small steps stay cheap; both columns '
                  'reported.' if t1 and t2 else
                  'T2 ⛔ → the "handful of tiles" headline is restated as an in-distribution-calibration result.'
                  if not t2 else 'T1 ⛔ → in-split calibration is not optimistic on LoveDA; reported.')
    L += ['**Pre-registered branches:** ' + ' '.join(br), '']
    out = Path(a.md).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
