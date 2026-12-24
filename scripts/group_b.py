#!/usr/bin/env python
"""Scorecards of the two review-response runs (group B, 12 Dec 2026):
  place  prereg/predict_lora_place.md (P1, P2): LoRA on the fine-tune's layers only (LRA) vs LoRA (LR) and FT
  seed   prereg/predict_seed2.md (S1, S2): a second training seed for LR, FTS, FTES at draw 0

    python scripts/group_b.py selftest
    python scripts/group_b.py card --place ~/fable_outputs/lora_place --seed ~/fable_outputs/seed2 \\
        --md results/group_b/SCORECARD.md --json results/group_b/group_b.json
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

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
REC_FT = Path('~/fable_outputs/sam3ft').expanduser()
REC_LR = Path('~/fable_outputs/sam3ft_lora').expanduser()
SEED_ARMS = {'LR': ('F_%s_d%d_L25.npz', 'FT_B', REC_LR), 'FTS': ('FTS_%s_d%d_n25.npz', 'FTS', REC_FT),
             'FTES': ('FTES_%s_d%d_n25.npz', 'FTS', REC_FT)}


def real_of(ds):
    return json.loads((ft.REPO / 'benchmark' / 'splits' / ('%s.json' % ds)).read_text())['land_cover']


def load_draw(files):
    """files: {arm: (path, key)} -> one draw dict, or None if a file is missing; evaluation tiles must agree."""
    out, ev = {}, None
    for arm, (f, key) in files.items():
        if not Path(f).is_file():
            return None
        z = np.load(f)
        e = [str(x) for x in z['ev']]
        if ev is None:
            ev = e
        elif e != ev:
            raise SystemExit('⛔ %s: evaluation tiles differ from the other arms' % f)
        out[arm] = z[key]
    out['pub'] = dict(ev=ev)
    return out


def card_place(d_place, rec_ft=REC_FT, rec_lr=REC_LR, datasets=DATASETS, real=real_of):
    res = {}
    for ds in datasets:
        dr = [load_draw({'LRA': (Path(d_place) / ('F_%s_d%d_L25.npz' % (ds, k)), 'FT_B'),
                         'LR': (Path(rec_lr) / ('F_%s_d%d_L25.npz' % (ds, k)), 'FT_B'),
                         'FT': (Path(rec_ft) / ('F_%s_d%d_n25.npz' % (ds, k)), 'FT_B')}) for k in ft.DRAWS]
        if any(x is None for x in dr):
            continue
        rl = real(ds)
        A = lambda k: (lambda u: u[k])  # noqa: E731
        land = {k: float(np.mean([sb.land_of(u[k].sum(0), rl) for u in dr])) for k in ('LRA', 'LR', 'FT')}
        res[ds] = dict(land=land, LR_LRA=sb.diff_ci(ds, dr, A('LR'), A('LRA'), rl),
                       LRA_FT=sb.diff_ci(ds, dr, A('LRA'), A('FT'), rl))
    ok = None
    P = []
    if len(res) == len(datasets):
        P.append(('P1', '⭐', 'placement carries LoRA\'s lead: LR − LRA > 0 with interval > 0 on ≥ 3 of 5',
                  sum(v['LR_LRA'][1] > 0 for v in res.values()) >= 3))
        P.append(('P2', '', 'low rank on the same layers changes little: interval of LRA − FT contains 0 on ≥ 3 of 5',
                  sum(v['LRA_FT'][1] <= 0 <= v['LRA_FT'][2] for v in res.values()) >= 3))
    else:
        P = [('P1', '⭐', 'placement carries LoRA\'s lead (pending)', ok), ('P2', '', 'low rank on the same layers (pending)', ok)]
    return res, P


def card_seed(d_seed, recs=None, datasets=DATASETS, real=real_of):
    res = {}
    for ds in datasets:
        files2 = {a: (Path(d_seed) / (pat % (ds, 0)), key) for a, (pat, key, _) in SEED_ARMS.items()}
        files1 = {a: (Path((recs or {}).get(a, rd)) / (pat % (ds, 0)), key) for a, (pat, key, rd) in SEED_ARMS.items()}
        d2, d1 = load_draw(files2), load_draw(files1)
        if d2 is None or d1 is None:
            continue
        if d1['pub']['ev'] != d2['pub']['ev']:
            raise SystemExit('⛔ %s: seed-2 evaluation tiles differ from the record' % ds)
        rl = real(ds)
        both = dict(pub=d1['pub'], **{a + '1': d1[a] for a in SEED_ARMS}, **{a + '2': d2[a] for a in SEED_ARMS})
        A = lambda k: (lambda u: u[k])  # noqa: E731
        l1 = {a: float(sb.land_of(d1[a].sum(0), rl)) for a in SEED_ARMS}
        l2 = {a: float(sb.land_of(d2[a].sum(0), rl)) for a in SEED_ARMS}
        res[ds] = dict(seed1=l1, seed2=l2, win1=max(l1, key=l1.get), win2=max(l2, key=l2.get),
                       diff={a: sb.diff_ci(ds, [both], A(a + '2'), A(a + '1'), rl) for a in SEED_ARMS})
    if len(res) == len(datasets):
        P = [('S1', '⭐', 'the draw-0 winner among LR, FTS, FTES is the same under both seeds on ≥ 4 of 5',
              sum(v['win1'] == v['win2'] for v in res.values()) >= 4),
             ('S2', '', 'descriptive: seed 2 − seed 1 per arm (land-cover, scene interval)', None)]
    else:
        P = [('S1', '⭐', 'winner stable to the seed (pending)', None), ('S2', '', 'descriptive', None)]
    return res, P


def cmd_card(a):
    rp, Pp = card_place(Path(a.place).expanduser())
    rs, Ps = card_seed(Path(a.seed).expanduser())
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    L = ['# Review-response runs (group B): scorecard', '',
         'Generated by `scripts/group_b.py card` from `prereg/predict_lora_place.md` and `prereg/predict_seed2.md`. '
         'Land-cover mIoU; intervals: 95% scene bootstrap (draw-paired; seed run: draw 0 only).', '',
         '| | | prediction | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k, s_, p, mk(o)) for k, s_, p, o in Pp + Ps]
    L += ['', '## Matched-layer control (25 tiles, three draws)', '',
          '| dataset | FT | LRA (LoRA, FT\'s layers) | LR (LoRA, all blocks) | LR − LRA | LRA − FT |', '|---|---|---|---|---|---|']
    for ds, v in rp.items():
        la = v['land']
        L.append('| %s | %.2f | %.2f | %.2f | %s | %s |' % (ds, la['FT'], la['LRA'], la['LR'], f(v['LR_LRA']), f(v['LRA_FT'])))
    L += ['', '## Second training seed (25 tiles, draw 0)', '',
          '| dataset | LR seed 1 / 2 | FTS seed 1 / 2 | FTES seed 1 / 2 | winner seed 1 / 2 | LR 2 − 1 | FTS 2 − 1 | FTES 2 − 1 |',
          '|---|---|---|---|---|---|---|---|']
    for ds, v in rs.items():
        L.append('| %s | %.2f / %.2f | %.2f / %.2f | %.2f / %.2f | %s / %s | %s | %s | %s |' % (
            ds, v['seed1']['LR'], v['seed2']['LR'], v['seed1']['FTS'], v['seed2']['FTS'], v['seed1']['FTES'],
            v['seed2']['FTES'], v['win1'], v['win2'], f(v['diff']['LR']), f(v['diff']['FTS']), f(v['diff']['FTES'])))
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text(txt)
    Path(a.json).write_text(json.dumps(dict(place=rp, seed=rs, predictions=[dict(id=k, star=s_, prediction=p, ok=o)
                                                                            for k, s_, p, o in Pp + Ps]), indent=1,
                                       default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def selftest(_a):
    import tempfile
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    rng = np.random.default_rng(2)
    ev = np.array(['%d_%d' % (i % 4, i) for i in range(12)])
    names = ['selftestgb%d' % i for i in range(5)]
    for n in names:
        sb.SCENE[n] = dict(scene_re=r'^(\d+)_')

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 3)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    real = lambda ds: [0, 1, 2]  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for sub in ('place', 'ft', 'lr', 'seed'):
            (t / sub).mkdir()
        for n in names:
            for k in ft.DRAWS:
                np.savez(t / 'place' / ('F_%s_d%d_L25.npz' % (n, k)), ev=ev, FT_B=conf(60))
                np.savez(t / 'lr' / ('F_%s_d%d_L25.npz' % (n, k)), ev=ev, FT_B=conf(300))
                np.savez(t / 'ft' / ('F_%s_d%d_n25.npz' % (n, k)), ev=ev, FT_B=conf(55))
                np.savez(t / 'ft' / ('FTS_%s_d%d_n25.npz' % (n, k)), ev=ev, FTS=conf(100))
                np.savez(t / 'ft' / ('FTES_%s_d%d_n25.npz' % (n, k)), ev=ev, FTS=conf(80))
            np.savez(t / 'seed' / ('F_%s_d0_L25.npz' % n), ev=ev, FT_B=conf(290))
            np.savez(t / 'seed' / ('FTS_%s_d0_n25.npz' % n), ev=ev, FTS=conf(100))
            np.savez(t / 'seed' / ('FTES_%s_d0_n25.npz' % n), ev=ev, FTS=conf(80))
        rp, Pp = card_place(t / 'place', t / 'ft', t / 'lr', names, real)
        check([o for *_, o in Pp] == [True, True], 'place: LR far above LRA (P1 ✅), LRA level with FT (P2 ✅) (%s)'
              % [o for *_, o in Pp])
        rs, Ps = card_seed(t / 'seed', {'LR': t / 'lr', 'FTS': t / 'ft', 'FTES': t / 'ft'}, names, real)
        check(Ps[0][3] is True and all(v['win1'] == v['win2'] == 'LR' for v in rs.values()),
              'seed: winner LR under both seeds (S1 ✅)')
        rp2, Pp2 = card_place(t / 'place', t / 'ft', t / 'lr', names + ['absentds'], real)
        check(all(o is None for *_, o in Pp2), 'a dataset missing: verdicts pending')
        np.savez(t / 'seed' / ('FTS_%s_d0_n25.npz' % names[0]), ev=ev[::-1], FTS=conf(100))
        try:
            card_seed(t / 'seed', {'LR': t / 'lr', 'FTS': t / 'ft', 'FTES': t / 'ft'}, names, real)
            check(False, 'tile mismatch stops')
        except SystemExit:
            check(True, 'tile mismatch stops')
    for n in names:
        sb.SCENE.pop(n)
    print('GROUP-B-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('card')
    p.add_argument('--place', required=True)
    p.add_argument('--seed', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_card(a)


if __name__ == '__main__':
    main()
