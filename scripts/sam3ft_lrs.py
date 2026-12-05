#!/usr/bin/env python
"""Scorecard of LRS, LoRA fused with the small network at 25 tiles (prereg/predict_sam3ft_lrs.md, R1-R3 and the
recommendation rule). Units are written by `sam3ft_lora.py run-fuse` (LRS_*, in the LoRA folder); bars are the recorded
LR (LoRA folder), FTES, FTS, FTE, FT (fine-tune folder) and Stage C arms on the same EV300 tiles.

    python scripts/sam3ft_lrs.py selftest
    python scripts/sam3ft_lrs.py card --dir ~/fable_outputs/sam3ft_lora --ft-dir ~/fable_outputs/sam3ft \\
        --md results/sam3ft/SCORECARD_lrs.md --json results/sam3ft/sam3ft_lrs.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_stageb as sb    # noqa: E402
import sam3_finetune as ft    # noqa: E402

N = 25
ARMS = ['P_A', 'P_C', 'SS', 'FS', 'FT', 'FTE', 'LR', 'FTS', 'FTES', 'LRS']
COST = ['LR', 'FT', 'FTE', 'LRS', 'FTS', 'FTES']    # recommendation candidates, cheapest first (tie-break)


def load(d_out, ds, ft_dir):
    d_out, ft_dir = Path(d_out).expanduser(), Path(ft_dir).expanduser()
    draws = []
    for k in ft.DRAWS:
        fs = dict(LRS=d_out / ('LRS_%s_d%d_n%d.npz' % (ds, k, N)), LR=d_out / ('F_%s_d%d_L25.npz' % (ds, k)),
                  FTES=ft_dir / ('FTES_%s_d%d_n%d.npz' % (ds, k, N)), FTS=ft_dir / ('FTS_%s_d%d_n%d.npz' % (ds, k, N)),
                  FT=ft_dir / ('F_%s_d%d_n25.npz' % (ds, k)), FTE=ft_dir / ('F_%s_d%d_E25.npz' % (ds, k)),
                  C=ft.PCD / ('C_%s_d%d_n%d.npz' % (ds, k, N)))
        if not all(f.is_file() for f in fs.values()):
            return None
        z = {n: dict(np.load(f)) for n, f in fs.items()}
        evs = [list(z[n]['ev']) for n in z]
        if any(e != evs[0] for e in evs):
            raise SystemExit('⛔ %s draw %d: evaluation tiles differ between LRS, LR, FTES, FTS, FT, FTE and Stage C' % (ds, k))
        meta = json.loads(str(z['LRS']['meta']))
        draws.append(dict(pub=dict(ev=z['C']['ev']), meta=meta, LRS=z['LRS']['FTS'], LRSh=z['LRS']['FTh'],
                          LR=z['LR']['FT_B'], FTES=z['FTES']['FTS'], FTS=z['FTS']['FTS'], FT=z['FT']['FT_B'], FTE=z['FTE']['FT_B'], FS=z['C']['FS'],
                          SS=z['C']['SS'], P_C=z['C']['P_C'], P_A=z['C']['P_A']))
    return draws


def recommend(means):
    """means: {ds: {arm: land mean}} -> (arm, wins per arm). Most datasets best among COST; tie -> cheaper."""
    wins = {a: 0 for a in COST}
    for m in means.values():
        best = max(m[a] for a in COST)
        wins[next(a for a in COST if m[a] == best)] += 1
    top = max(wins.values())
    return next(a for a in COST if wins[a] == top), wins


def card(d_out, ft_dir):
    res = {}
    for ds in ft.DATASETS:
        dr = load(d_out, ds, ft_dir)
        if dr is None:
            continue
        real = dr[0]['meta']['real']
        allc = list(range(dr[0]['meta']['nc']))
        A = lambda k: (lambda u: u[k])  # noqa: E731
        D = lambda a_, b_, cls=real: sb.diff_ci(ds, dr, A(a_), A(b_), cls)  # noqa: E731
        land = {k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in dr])) for k in ARMS + ['LRSh']}
        full = {k: float(np.mean([sb.land_of(u[k].sum(0), allc) for u in dr])) for k in ARMS}
        res[ds] = dict(LRS_LR=D('LRS', 'LR'), LRS_FTES=D('LRS', 'FTES'), LRS_FS=D('LRS', 'FS'),
                       LR_LRSh=D('LR', 'LRSh'), full_LRS_LR=D('LRS', 'LR', allc), land=land, full=full,
                       alphas=[u['meta']['alpha']['FTS'] for u in dr], rep=[u['meta']['rep'] for u in dr],
                       peak_mb=[max(u['meta']['ft'][p]['peak_mb'] for p in ('a', 'b')) for u in dr],
                       s_per_step=[float(np.mean([u['meta']['ft'][p]['s_per_step'] for p in ('a', 'b')])) for u in dr])
    ds_ = [d for d in ft.DATASETS if d in res]
    pend = len(ds_) < len(ft.DATASETS)
    fmt = lambda k: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(res[d][k])) for d in ds_) or 'missing'  # noqa: E731
    best = {d: max(ARMS, key=lambda a: res[d]['land'][a]) for d in ds_}
    rec, wins = recommend({d: res[d]['land'] for d in ds_}) if ds_ else (None, {})
    P = [('R1', '⭐', 'the network adds to LoRA: LRS − LR > 0 with interval > 0 on ≥ 3 of 5',
          fmt('LRS_LR'), sum(res[d]['LRS_LR'][1] > 0 for d in ds_) >= 3),
         ('R2', '', 'LoRA is the better fine-tune inside the fused arm: LRS − FTES > 0 with interval > 0 on ≥ 3 of 5',
          fmt('LRS_FTES'), sum(res[d]['LRS_FTES'][1] > 0 for d in ds_) >= 3),
         ('R3', '', 'LRS has the highest mean among %s on ≥ 3 of 5' % ', '.join(ARMS),
          ', '.join('%s %s' % (d, best[d]) for d in ds_) or 'missing', sum(best[d] == 'LRS' for d in ds_) >= 3)]
    P = [(k, st, p, m, None if pend else o) for k, st, p, m, o in P]
    return res, P, (None if pend else rec), wins


def cmd_card(a):
    res, P, rec, wins = card(a.dir, a.ft_dir)
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % tuple(x)) if x else '—'  # noqa: E731
    L = ['# LoRA fused with the network at 25 tiles (LRS): scorecard', '',
         'Generated by `scripts/sam3ft_lrs.py card` from `prereg/predict_sam3ft_lrs.md`. n = 25, land-cover mIoU, mean '
         'of three draws, 95%% scene-bootstrap intervals (draw-paired, %d resamples). LRS = halves trained with LoRA, '
         'fused with the cross-fitted networks; LRSh = the same halves without the network (α = 0 option); LR, FTES, '
         'FTS, FTE, FT, FS, SS, P_C, P_A = the records on the same tiles.' % sb.B_BOOT, '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, ft.mark(o)) for k, st, p, m, o in P]
    L += ['', 'Recommendation rule (fixed in advance): %s (datasets where each candidate is best: %s).' % (
        rec or 'pending', ', '.join('%s %d' % kv for kv in wins.items()))]
    L += ['', '| dataset | ' + ' | '.join(ARMS) + ' | LRSh | LRS − LR | LRS − FTES | LRS − FS | full: LRS − LR | '
          'α | G-rep′ | peak MB | s/step |', '|---' * (len(ARMS) + 10) + '|']
    for ds, r in res.items():
        la = r['land']
        L.append('| %s | %s | %.2f | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            ds, ' | '.join('%.2f' % la[k] for k in ARMS), la['LRSh'], f(r['LRS_LR']), f(r['LRS_FTES']),
            f(r['LRS_FS']), f(r['full_LRS_LR']), ' / '.join(str(x) for x in r['alphas']),
            '; '.join('%.2f / %.2f' % tuple(x) for x in r['rep']), '%.0f' % max(r['peak_mb']),
            '%.2f' % np.mean(r['s_per_step'])))
    L += ['', 'Full mIoU (all classes): ' + '; '.join('%s %s' % (ds, ', '.join('%s %.2f' % (k, r['full'][k])
                                                                               for k in COST)) for ds, r in res.items())]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, recommendation=rec, wins=wins, predictions=[
            dict(id=k, star=s_, prediction=p, measured=m, ok=o) for k, s_, p, m, o in P]), indent=1,
            default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def selftest(_a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    # recommendation rule
    m = {'a': dict(LR=1, FT=1, FTE=2, LRS=0, FTS=3, FTES=4), 'b': dict(LR=4, FT=1, FTE=2, LRS=4, FTS=4, FTES=0),
         'c': dict(LR=0, FT=5, FTE=2, LRS=3, FTS=3, FTES=4)}
    r, w = recommend(m)
    check(w == dict(LR=1, FT=1, FTE=0, LRS=0, FTS=0, FTES=1) and r == 'LR', 'recommendation: ties within a dataset and '
          'across datasets go to the cheaper arm (%s %s)' % (r, w))
    r, w = recommend({'a': dict(LR=1, FT=1, FTE=2, LRS=5, FTS=3, FTES=4), 'b': dict(LR=1, FT=1, FTE=2, LRS=5, FTS=3, FTES=4)})
    check(r == 'LRS' and w['LRS'] == 2, 'recommendation: LRS best on 2 of 2')
    # card on fake units
    import tempfile
    rng = np.random.default_rng(3)

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 3)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    ev = np.array(['%d_%d_x' % (i % 4, i) for i in range(12)])
    names = ['selftestlrs%d' % i for i in range(4)]
    for n_ in names:
        sb.SCENE[n_] = dict(scene_re=r'^(\d+)_')
    old_ds, old_pcd = ft.DATASETS, ft.PCD
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as tf:
        tdp, tfp = Path(td), Path(tf)
        ft.DATASETS, ft.PCD = names + ['absentds'], tfp
        for n_ in names:
            for k in ft.DRAWS:
                inf = dict(peak_mb=13000.0, s_per_step=3.0)
                meta = json.dumps(dict(real=[0, 1, 2], nc=3, alpha=dict(FTS=1.0), rep=[50.0, 50.2],
                                       ft=dict(a=inf, b=inf)))
                np.savez(tdp / ('LRS_%s_d%d_n25.npz' % (n_, k)), ev=ev, meta=meta, FTS=conf(400), FTh=conf(70))
                np.savez(tdp / ('F_%s_d%d_L25.npz' % (n_, k)), ev=ev, FT_B=conf(200), meta='{}')
                np.savez(tfp / ('FTES_%s_d%d_n25.npz' % (n_, k)), ev=ev, meta=meta, FTS=conf(300), FTh=conf(60))
                np.savez(tfp / ('FTS_%s_d%d_n25.npz' % (n_, k)), ev=ev, meta=meta, FTS=conf(150), FTh=conf(40))
                np.savez(tfp / ('F_%s_d%d_n25.npz' % (n_, k)), ev=ev, FT_B=conf(50), meta='{}')
                np.savez(tfp / ('F_%s_d%d_E25.npz' % (n_, k)), ev=ev, FT_B=conf(100), meta='{}')
                np.savez(tfp / ('C_%s_d%d_n25.npz' % (n_, k)), ev=ev, FS=conf(100), SS=conf(80), P_C=conf(10),
                         P_A=conf(0), meta='{}')
        res, P, rec, _ = card(tdp, tfp)
        r = res[names[0]]
        check(r['LRS_LR'][1] > 0 and r['LRS_FTES'][1] > 0 and r['LR_LRSh'][0] > 0,
              'pairing: LRS − LR %+.2f, LRS − FTES %+.2f (LRS and LR from the LoRA folder, FTES from the fine-tune folder)'
              % (r['LRS_LR'][0], r['LRS_FTES'][0]))
        la = r['land']
        check(la['LRS'] > la['FTES'] > la['LR'] > la['FTS'] > la['FTE'] > la['FT'], 'arms read from the right files')
        check(all(o is None for *_, o in P) and rec is None, 'a dataset missing: verdicts and recommendation pending')
        ft.DATASETS = names
        _, P1, rec1, _ = card(tdp, tfp)
        check([o for *_, o in P1] == [True, True, True] and rec1 == 'LRS',
              'four datasets present: R1 R2 R3 pass, rule picks LRS (%s, %s)' % ([o for *_, o in P1], rec1))
        ft.DATASETS = names[:2]
        _, P2, _, _ = card(tdp, tfp)
        check([o for *_, o in P2] == [False, False, False], 'two datasets: R1-R3 fail (each needs 3)')
        a_ = argparse.Namespace(dir=str(tdp), ft_dir=str(tfp), md=str(tdp / 'c.md'), json=str(tdp / 'c.json'))
        ft.DATASETS = names
        cmd_card(a_)
        check(json.loads((tdp / 'c.json').read_text())['recommendation'] == 'LRS' and (tdp / 'c.md').stat().st_size > 0,
              'the card writes its Markdown and JSON (NumPy values serialised)')
        np.savez(tdp / ('F_%s_d1_L25.npz' % names[0]), ev=ev[::-1], FT_B=conf(200), meta='{}')
        try:
            card(tdp, tfp)
            check(False, 'evaluation-tile mismatch stops')
        except SystemExit:
            check(True, 'evaluation-tile mismatch stops')
    ft.DATASETS, ft.PCD = old_ds, old_pcd
    for n_ in names:
        sb.SCENE.pop(n_)
    print('SAM3FT-LRS-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--ft-dir', default='~/fable_outputs/sam3ft')
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_card(a)


if __name__ == '__main__':
    main()
