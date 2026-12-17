#!/usr/bin/env python
"""Scorecard: never-labelled classes across class partitions and executions (prereg/predict_held_partitions.md, Q1-Q4).

Files: Y_FT_<ds>_d0.npz (sam3ft_anchor25 arm FT; for LoRA through sam3ft_lora run-u25) with P, X, SX, DX on one model.
Partition 1 / offset 0 = the records; the others in ~/fable_outputs/held/<adapt>_p<p>_o<offset>/.

    python scripts/held_card.py selftest
    python scripts/held_card.py card --md results/held/SCORECARD.md --json results/held/held.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_stageb as sb      # noqa: E402
import sam3ft_scope as zs       # noqa: E402

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
PARTS, OFFSETS, ADAPT = (0, 1, 2), (0, 1000, 2000), ('FT', 'LR')
OUT = Path('~/fable_outputs').expanduser()
REC = {'FT': OUT / 'sam3ft_anchor25', 'LR': OUT / 'sam3ft_lora'}
HELD = OUT / 'held'


def path_of(adapt, p, off, ds, rec=REC, held=HELD):
    if p == 1 and off == 0:
        return Path(rec[adapt]) / ('Y_FT_%s_d0.npz' % ds)
    return Path(held) / ('%s_p%d_o%d' % (adapt.lower(), p, off)) / ('Y_FT_%s_d0.npz' % ds)


def load(ds, p, rec=REC, held=HELD):
    """{(adapt, offset): dict(P, X, DX, meta)} or None if any is missing; checks tiles and classes agree."""
    out, ev, U = {}, None, None
    for adapt in ADAPT:
        for off in OFFSETS:
            f = path_of(adapt, p, off, ds, rec, held)
            if not f.is_file():
                return None
            z = np.load(f)
            meta = json.loads(str(z['meta']))
            e = [str(x) for x in z['ev']]
            ev = ev or e
            if e != ev:
                raise SystemExit('⛔ G-ev: %s partition %d %s offset %d' % (ds, p, adapt, off))
            u = meta.get('U')
            U = U if U is not None else u
            if u != U:
                raise SystemExit('⛔ G-part: %s partition %d: never-labelled classes differ between runs' % (ds, p))
            out[(adapt, off)] = dict(P=np.asarray(z['P']), X=np.asarray(z['X']), DX=np.asarray(z['DX']), meta=meta)
    return out, ev


def analyse(ds, units, ev, B=None, seed=11):
    m0 = units[(ADAPT[0], OFFSETS[0])]['meta']
    U, seen, real = m0['U'], m0['seen'], m0['real']
    W = sb.boot_weights(sb.scene_keys(ds, ev), sb.DRAWS[0]) if B is None else sb.boot_weights(sb.scene_keys(ds, ev), sb.DRAWS[0], B)
    nb = W.shape[0]
    pick = np.vstack([np.arange(len(OFFSETS))[None], np.random.default_rng(seed).integers(0, len(OFFSETS), (nb - 1, len(OFFSETS)))])

    def vec(adapt, off, arm, key):
        C = units[(adapt, off)][arm].astype(float)
        return zs.mvec(np.einsum('bt,tij->bij', W, C), U, seen, real)[key]

    def diff(a1, arm1, a2, arm2, key):
        m = np.stack([vec(a1, o, arm1, key) - vec(a2, o, arm2, key) for o in OFFSETS], 1)
        v = np.take_along_axis(m, pick, 1).mean(1)
        return [float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))]

    r = dict(U=[int(c) for c in U],
             FT_P_U=diff('FT', 'X', 'FT', 'P', 'U'), LR_FT_U=diff('LR', 'X', 'FT', 'X', 'U'),
             DFT_P_U=diff('FT', 'DX', 'FT', 'P', 'U'), DFT_FT_H=diff('FT', 'DX', 'FT', 'X', 'H'),
             LR_P_U=diff('LR', 'X', 'LR', 'P', 'U'), DLR_P_U=diff('LR', 'DX', 'LR', 'P', 'U'),
             DLR_LR_H=diff('LR', 'DX', 'LR', 'X', 'H'))
    mean = {}
    for adapt in ADAPT:
        for arm in ('P', 'X', 'DX'):
            vals = [zs.metrics(units[(adapt, o)][arm].sum(0), U, seen, real) for o in OFFSETS]
            mean['%s_%s' % (adapt, arm)] = {k: float(np.mean([v[k] for v in vals])) for k in ('U', 'Lab', 'H')}
            mean['%s_%s' % (adapt, arm)]['U_sd'] = float(np.std([v['U'] for v in vals], ddof=1))
    r['mean'] = mean
    # per never-labelled class: IoU of X and DX minus P, mean over executions (FT and LR)
    def iou(C):
        C = C.sum(0).astype(float)
        nc = C.shape[0]
        tp = np.diag(C[:, :nc])
        den = C[:nc, :nc].sum(0) + C[:nc].sum(1) - tp
        return np.where(den > 0, tp / np.maximum(den, 1), np.nan) * 100
    r['per_class'] = {}
    for adapt in ADAPT:
        for c in U:
            dx = [iou(units[(adapt, o)]['X'])[c] - iou(units[(adapt, o)]['P'])[c] for o in OFFSETS]
            dd = [iou(units[(adapt, o)]['DX'])[c] - iou(units[(adapt, o)]['P'])[c] for o in OFFSETS]
            r['per_class']['%s|%d' % (adapt, c)] = dict(X_P=float(np.nanmean(dx)), DX_P=float(np.nanmean(dd)),
                                                       X_P_range=[float(np.nanmin(dx)), float(np.nanmax(dx))])
    return r


def card(datasets=DATASETS, rec=REC, held=HELD, B=None):
    res = {}
    for ds in datasets:
        for p in PARTS:
            got = load(ds, p, rec, held)
            if got is None:
                continue
            res.setdefault(ds, {})[p] = analyse(ds, got[0], got[1], B)
    full = all(ds in res and all(p in res[ds] for p in PARTS) for ds in datasets)
    def per_part(f):
        return [sum(f(res[ds][p]) for ds in datasets) for p in PARTS] if full else None
    q1, q2, q3, q4 = (per_part(lambda r: r['FT_P_U'][2] < 0), per_part(lambda r: r['LR_FT_U'][0] < 0),
                      per_part(lambda r: r['DFT_P_U'][0] >= -1.0), per_part(lambda r: r['DFT_FT_H'][1] > 0))
    P = [('Q1', '⭐', 'FT − P on U < 0 with interval < 0 on ≥ 3 of 5 datasets in each of the 3 partitions',
          None if q1 is None else all(x >= 3 for x in q1), q1),
         ('Q2', '', 'LR − FT on U < 0 on ≥ 3 of 5 datasets in ≥ 2 of 3 partitions',
          None if q2 is None else sum(x >= 3 for x in q2) >= 2, q2),
         ('Q3', '', 'DX − P on U ≥ −1.0 for FT on ≥ 4 of 5 datasets in each partition',
          None if q3 is None else all(x >= 4 for x in q3), q3),
         ('Q4', '', 'DFT − FT on H > 0 with interval > 0 on ≥ 4 of 5 in each partition',
          None if q4 is None else all(x >= 4 for x in q4), q4)]
    return res, P


def cmd_card(a):
    res, P = card()
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    L = ['# Never-labelled classes across partitions and executions — scorecard', '',
         'Generated by `scripts/held_card.py card` from `prereg/predict_held_partitions.md`. Draw 0, 25 tiles, three '
         'executions per partition and adaptation; intervals over evaluation scenes and executions.', '',
         '| | | prediction | datasets per partition (0, 1, 2) | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, s_, p, c, mk(o)) for k, s_, p, o, c in P]
    L += ['', '| dataset | partition | never labelled | FT − P (U) | LR − FT (U) | DFT − P (U) | DFT − FT (H) | DLR − P (U) | '
          'U of FT over executions (mean ± sd) |', '|---|---|---|---|---|---|---|---|---|']
    for ds, rp in res.items():
        for p, r in sorted(rp.items()):
            m = r['mean']['FT_X']
            L.append('| %s | %d | %s | %s | %s | %s | %s | %s | %.2f ± %.2f |' % (ds, p, r['U'], f(r['FT_P_U']), f(r['LR_FT_U']),
                     f(r['DFT_P_U']), f(r['DFT_FT_H']), f(r['DLR_P_U']), m['U'], m['U_sd']))
    L += ['', '## Per never-labelled class: adapted − published IoU, mean over executions [min, max]', '',
          '| dataset | partition | class | FT − P | DFT − P | LR − P | DLR − P |', '|---|---|---|---|---|---|---|']
    for ds, rp in res.items():
        for p, r in sorted(rp.items()):
            for c in r['U']:
                ft_, lr_ = r['per_class']['FT|%d' % c], r['per_class']['LR|%d' % c]
                L.append('| %s | %d | %d | %+.2f [%+.2f, %+.2f] | %+.2f | %+.2f [%+.2f, %+.2f] | %+.2f |' % (
                    ds, p, c, ft_['X_P'], *ft_['X_P_range'], ft_['DX_P'], lr_['X_P'], *lr_['X_P_range'], lr_['DX_P']))
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text(txt)
    Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s_, prediction=p, ok=o, counts=c)
                                                                  for k, s_, p, o, c in P]), indent=1))


def selftest(_a):
    import tempfile
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    rng = np.random.default_rng(2)
    ev = np.array(['%d_%d' % (i % 4, i) for i in range(12)])
    names = ['selftestheld%d' % i for i in range(5)]
    for n in names:
        sb.SCENE[n] = dict(scene_re=r'^(\d+)_')

    def conf(bias_u, bias_l):
        X = rng.integers(40, 60, (12, 4, 4)).astype(np.int64)
        for c in range(4):
            X[:, c, c] += 200 + (bias_u if c in (1,) else bias_l)
        return X
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        rec = {'FT': t / 'recft', 'LR': t / 'reclr'}
        for p_ in rec.values():
            p_.mkdir()
        for n in names:
            for p in PARTS:
                meta = json.dumps(dict(U=[1], seen=[2, 3], real=[1, 2, 3]))
                for adapt in ADAPT:
                    for off in OFFSETS:
                        f = path_of(adapt, p, off, n, rec, t / 'held')
                        f.parent.mkdir(parents=True, exist_ok=True)
                        lose = -150 if adapt == 'FT' else -180
                        np.savez(f, ev=ev, meta=meta, P=conf(0, 0), X=conf(lose, 150), DX=conf(0, 150))
        res, P = card(names, rec, t / 'held', B=200)
        check([o for _, _, _, o, _ in P] == [True, True, True, True], 'the synthetic failure, repair and LoRA ordering are found (%s)'
              % [o for _, _, _, o, _ in P])
        check(all(len(res[n]) == 3 for n in names), 'three partitions scored per dataset')
        path_of('LR', 2, 2000, names[0], rec, t / 'held').unlink()
        res2, P2 = card(names, rec, t / 'held', B=50)
        check(all(o is None for _, _, _, o, _ in P2), 'a missing execution: verdicts pending')
    check(path_of('FT', 1, 0, 'loveda') == REC['FT'] / 'Y_FT_loveda_d0.npz', 'partition 1 offset 0 reads the record')
    for n in names:
        sb.SCENE.pop(n)
    print('HELD-CARD-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('card')
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_card(a)


if __name__ == '__main__':
    main()
