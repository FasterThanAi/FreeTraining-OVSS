#!/usr/bin/env python
"""Scorecards of task 4 (15 Dec 2026):
  rule    prereg/predict_lora_mix_rule.md (K1-K3): deployable per-class mixing rule K on the saved LoRA adapters
  budgets prereg/predict_lora_budgets.md (C1-C3): LoRA at 5 and 200 tiles against FT and FTS

    python scripts/task4.py selftest
    python scripts/task4.py card --mix ~/fable_outputs/lora_mix --bud ~/fable_outputs/lora_budgets \\
        --md results/task4/SCORECARD.md --json results/task4/task4.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_stageb as sb      # noqa: E402
import sam3_finetune as ft      # noqa: E402
import sam3ft_scope as zs       # noqa: E402

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
REC_FT = Path('~/fable_outputs/sam3ft').expanduser()


def real_of(ds):
    return json.loads((ft.REPO / 'benchmark' / 'splits' / ('%s.json' % ds)).read_text())['land_cover']


def load_mxk(d, unit, ds):
    out = []
    for k in ft.DRAWS:
        f = Path(d) / ('MXK_%s_%s_d%d.npz' % (unit, ds, k))
        if not f.is_file():
            return None
        z = dict(np.load(f))
        z['meta'] = json.loads(str(z['meta']))
        out.append(z)
    return out


def card_rule(d, datasets=DATASETS):
    res = {}
    for ds in datasets:
        u = load_mxk(d, 'U25', ds)
        l25 = load_mxk(d, 'L25', ds)
        if u is None or l25 is None:
            continue
        m0 = u[0]['meta']
        H = lambda z, k: zs.metrics(z[k].sum(0), z['meta']['U'], z['meta']['seen'], z['meta']['real'])['H']  # noqa: E731
        bars = ['LR', 'SLR', 'DLR', 'G']
        mean = {k: float(np.mean([H(z, k) for z in u])) for k in bars + ['K', 'PCS']}
        bar = max(bars, key=lambda k: mean[k])
        kb = zs.diff_m(ds, u, 'K', bar, 'H')
        land = lambda z, k: sb.land_of(z[k].sum(0), z['meta']['real'])  # noqa: E731
        k_lr = float(np.mean([land(z, 'K') - land(z, 'LR') for z in l25]))
        gain_ceiling = mean['PCS'] - mean[bar]
        res[ds] = dict(mean=mean, bar=bar, K_bar=kb, K_LR_land=k_lr, share=(mean['K'] - mean[bar]) / gain_ceiling
                       if gain_ceiling > 0 else None, lam_K=[z['meta'].get('lam_K') for z in u], U=m0['U'])
    full = len(res) == len(datasets)
    P = [('K1', '⭐', 'never-labelled unit: K − best bar on H > 0 with interval > 0 on ≥ 3 of 5',
          sum(v['K_bar'][1] > 0 for v in res.values()) >= 3 if full else None),
         ('K2', '', 'all labelled: K − LR on land-cover ≥ −0.3 on ≥ 4 of 5',
          sum(v['K_LR_land'] >= -0.3 for v in res.values()) >= 4 if full else None),
         ('K3', '', 'K recovers ≥ half of the ceiling\'s gain over the best bar on ≥ 3 of 5',
          sum((v['share'] or 0) >= 0.5 for v in res.values()) >= 3 if full else None)]
    return res, P


def card_budgets(d, datasets=DATASETS, rec=REC_FT, real=real_of):
    res = {}
    for ds in datasets:
        rl = real(ds)
        row = {}
        for b in ('5', '200'):
            dr = []
            for k in ft.DRAWS:
                files = dict(LR=(Path(d) / ('F_%s_d%d_L%s.npz' % (ds, k, b)), 'FT_B'),
                             FT=(Path(rec) / ('F_%s_d%d_n%s.npz' % (ds, k, b)), 'FT_B'))
                if b == '200':
                    files['FTS'] = (Path(rec) / ('FTS_%s_d%d_n200.npz' % (ds, k)), 'FTS')
                if not all(f.is_file() for f, _ in files.values()):
                    dr = None
                    break
                z = {a: np.load(f) for a, (f, _) in files.items()}
                ev = [str(x) for x in z['LR']['ev']]
                if any([str(x) for x in z[a]['ev']] != ev for a in z):
                    raise SystemExit('⛔ %s n%s draw %d: evaluation tiles differ' % (ds, b, k))
                dr.append(dict(pub=dict(ev=ev), **{a: z[a][key] for a, (_, key) in files.items()}))
            if dr is None:
                continue
            A = lambda k: (lambda u: u[k])  # noqa: E731
            r = dict(land={a: float(np.mean([sb.land_of(u[a].sum(0), rl) for u in dr])) for a in dr[0] if a != 'pub'},
                     LR_FT=sb.diff_ci(ds, dr, A('LR'), A('FT'), rl))
            if b == '200':
                r['FTS_LR'] = sb.diff_ci(ds, dr, A('FTS'), A('LR'), rl)
            row[b] = r
        if row:
            res[ds] = row
    ok200 = [v['200'] for v in res.values() if '200' in v]
    ok5 = [v['5'] for v in res.values() if '5' in v]
    n = len(datasets)
    P = [('C1', '⭐', 'at 200 tiles LR − FT > 0 with interval > 0 on ≥ 3 of 5',
          sum(r['LR_FT'][1] > 0 for r in ok200) >= 3 if len(ok200) == n else None),
         ('C2', '', 'at 200 tiles FTS − LR > 0 with interval > 0 on ≥ 3 of 5',
          sum(r['FTS_LR'][1] > 0 for r in ok200) >= 3 if len(ok200) == n else None),
         ('C3', '', 'at 5 tiles LR − FT ≥ −0.5 on ≥ 3 of 5',
          sum(r['LR_FT'][0] >= -0.5 for r in ok5) >= 3 if len(ok5) == n else None)]
    return res, P


def cmd_card(a):
    rr, Pr = card_rule(Path(a.mix).expanduser())
    rb, Pb = card_budgets(Path(a.bud).expanduser())
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    L = ['# Task 4: deployable mixing rule and LoRA at 5 / 200 tiles — scorecard', '',
         'Generated by `scripts/task4.py card` from `prereg/predict_lora_mix_rule.md` and `prereg/predict_lora_budgets.md`. '
         'Mean of three draws, 95% scene intervals (draw-paired).', '', '| | | prediction | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k, s_, p, mk(o)) for k, s_, p, o in Pr + Pb]
    L += ['', '## Rule K (never-labelled unit: H; all labelled: land-cover)', '',
          '| dataset | LR | SLR | DLR | G | K | PC* (ceiling) | K − best bar (H) | share of ceiling gain | K − LR (all labelled) |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for ds, v in rr.items():
        m = v['mean']
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s (%s) | %s | %+.2f |' % (
            ds, m['LR'], m['SLR'], m['DLR'], m['G'], m['K'], m['PCS'], f(v['K_bar']), v['bar'],
            '%.2f' % v['share'] if v['share'] is not None else '—', v['K_LR_land']))
    L += ['', '## LoRA at 5 and 200 tiles (land-cover)', '',
          '| dataset | n | FT | LR | FTS | LR − FT | FTS − LR |', '|---|---|---|---|---|---|---|']
    for ds, row in rb.items():
        for b, r in row.items():
            la = r['land']
            L.append('| %s | %s | %.2f | %.2f | %s | %s | %s |' % (ds, b, la['FT'], la['LR'], '%.2f' % la['FTS'] if 'FTS' in la
                                                                   else '—', f(r['LR_FT']), f(r['FTS_LR']) if 'FTS_LR' in r else '—'))
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text(txt)
    Path(a.json).write_text(json.dumps(dict(rule=rr, budgets=rb, predictions=[dict(id=k, star=s_, prediction=p, ok=o)
                                                                              for k, s_, p, o in Pr + Pb]), indent=1,
                                       default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def selftest(_a):
    import tempfile
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    rng = np.random.default_rng(4)
    ev = np.array(['%d_%d' % (i % 4, i) for i in range(12)])
    names = ['selftestt4_%d' % i for i in range(5)]
    for n in names:
        sb.SCENE[n] = dict(scene_re=r'^(\d+)_')

    def conf(bias, nc=3):
        C = rng.integers(50, 100, (12, nc, nc)).astype(np.int64)
        for c in range(nc):
            C[:, c, c] += 200 + bias
        return C
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / 'mix').mkdir()
        (t / 'bud').mkdir()
        (t / 'rec').mkdir()
        for n in names:
            for k in ft.DRAWS:
                meta = json.dumps(dict(U=[1], seen=[0, 2], real=[0, 1, 2], lam_K=[1.0, 0.0, 1.0]))
                np.savez(t / 'mix' / ('MXK_U25_%s_d%d.npz' % (n, k)), ev=ev, meta=meta, LR=conf(0), SLR=conf(5), DLR=conf(20),
                         G=conf(10), K=conf(200), PCS=conf(250), P=conf(0))
                np.savez(t / 'mix' / ('MXK_L25_%s_d%d.npz' % (n, k)), ev=ev, meta=meta, LR=conf(100), K=conf(100))
                for b in ('5', '200'):
                    np.savez(t / 'bud' / ('F_%s_d%d_L%s.npz' % (n, k, b)), ev=ev, FT_B=conf(300 if b == '200' else 0))
                    np.savez(t / 'rec' / ('F_%s_d%d_n%s.npz' % (n, k, b)), ev=ev, FT_B=conf(50))
                np.savez(t / 'rec' / ('FTS_%s_d%d_n200.npz' % (n, k)), ev=ev, FTS=conf(100))
        rr, Pr = card_rule(t / 'mix', names)
        check([o for *_, o in Pr][0] is True and Pr[2][3] is True, 'rule: K far above the bars passes K1 and K3 (%s)'
              % [o for *_, o in Pr])
        rb, Pb = card_budgets(t / 'bud', names, t / 'rec', lambda ds: [0, 1, 2])
        check([o for *_, o in Pb] == [True, False, False] or [o for *_, o in Pb][:2] == [True, False],
              'budgets: LR above FT at 200 (C1 ✅), FTS below LR (C2 ⛔) (%s)' % [o for *_, o in Pb])
        rb2, Pb2 = card_budgets(t / 'bud', names + ['absent'], t / 'rec', lambda ds: [0, 1, 2])
        check(all(o is None for *_, o in Pb2), 'a dataset missing: verdicts pending')
    for n in names:
        sb.SCENE.pop(n)
    print('TASK4-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('card')
    p.add_argument('--mix', required=True)
    p.add_argument('--bud', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_card(a)


if __name__ == '__main__':
    main()
