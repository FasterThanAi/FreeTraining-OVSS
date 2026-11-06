"""Post-hoc logit adjustment (Menon et al., ICLR 2021) against the per-class scale, on the
recorded equal-calibration draws. CPU. Pre-registration: prereg/predict_audit_finish.md (part A).

Review v6, point R5: a per-class score adjustment must be compared against prior-based
logit adjustment. Every arm below changes only the argmax and then refits the per-class
threshold on the same calibration tiles, so the arms differ in the argmax rule alone:

  A    published:          argmax s_c,                       one global tau
  B    lever 1:            argmax s_c,                       tau_c fitted
  C    lever 2:            argmax w_c s_c, w searched (N),    tau_c refitted     (the recorded rung C)
  LA1  Menon, fixed:       argmax s_c / pi_c,                 tau_c refitted     (0 free parameters)
  LAt  Menon, fitted:      argmax s_c / pi_c^t, t on a grid,  tau_c refitted     (1 free parameter)
  LAp  label-free prior:   as LAt with pi from the published argmax on the calibration tiles
                           (descriptive; the threshold still uses labels)

pi_c is the class's share of the labelled calibration pixels (add-one smoothed). Because
argmax_c w_c s_c = argmax_c (log s_c + log w_c), lever 2 IS an additive per-class bias in
log-score space; logit adjustment fixes those offsets to -t log pi_c. So LA is a
one-parameter path through lever 2's family, and C - LAt measures what the free offsets add
beyond the class prior.

Every setting (caches, tau, split rule, grid stride, w range, objective, draws) is read from a
recorded fair_eval JSON (--ref), and the run REFUSES unless A, B and C reproduce that record on
every draw (gate G1). It also records CPU seconds for the lever-1 and lever-2 fits (the cost
table, part B).

    python scripts/logit_adjust.py --ref results/fair/potsdam_SegEarth-OV3.json \
        --json results/logit_adjust/potsdam_SegEarth-OV3.json
    python scripts/logit_adjust.py --selftest
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, NBINS         # noqa: E402
from tau_cv import fit as fit_tau, obj_miou                       # noqa: E402
from argmax_reorder import hist_at, fit_scale                     # noqa: E402
from fair_eval import stems_of, draw_split, digest, cache_stride, load_tile   # noqa: E402

T_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]     # fixed in the pre-registration
GATE = 0.02                                       # |recomputed - recorded| land/full mIoU, every draw


def prior_w(counts, t):
    """w_c = pi_c^-t, geometric mean 1 (only ratios matter to an argmax)."""
    pi = (np.asarray(counts, float) + 1.0) / (np.sum(counts) + len(counts))
    w = pi ** (-t)
    return w / float(np.exp(np.mean(np.log(w))))


def fit_t(S, G, counts, bg, nc, objective, tau_rounds):
    """Choose t on the calibration subsample, refitting tau under every candidate (as fit_scale does)."""
    best = None
    for t in T_GRID:
        w = prior_w(counts, t)
        H = hist_at(S, G, w, nc, NBINS)
        taus = fit_tau(H, bg, NBINS, rounds=tau_rounds, objective=objective)
        sc = obj_miou(confusion_at(H, taus, bg, NBINS), bg, objective)
        if best is None or sc > best[0] + 1e-9:      # ties keep the smaller t
            best = (sc, t, w, taus)
    return best[1], best[2], best[3]


def run(a):
    ref = json.loads(Path(a.ref).expanduser().read_text())
    sp_ = ref['split']
    cache = a.cache or ref['cache']
    cal_cache = a.cal_cache if a.cal_cache else ref.get('cal_cache')
    opt = SimpleNamespace(stratify_re=sp_.get('stratify_re'), group_re=sp_.get('group_re'),
                          group_block=sp_.get('group_block') or 0, group_map=None, calib=ref['calib'])
    exclude_re = sp_.get('exclude_re')
    tau, objective, grid_stride = ref['tau'], ref['objective'], ref['grid_stride']
    w_min, w_max, w_steps = ref['w_range']

    LB = labels.from_cache(cache)
    nc, bg = LB.n, LB.bg - 1
    real = [i for i in range(nc) if i != bg]
    if LB.names != ref['classes'] or bg != ref['bg']:
        raise SystemExit('classes or catch-all differ from the reference record; fatal')
    ev_files = stems_of(cache, exclude_re)
    same = cal_cache is None or Path(cal_cache).expanduser() == Path(cache).expanduser()
    cal_files = ev_files if same else stems_of(cal_cache, exclude_re)
    print(f'{ref["name"]} on {ref["dataset"]}: {nc} classes, catch-all/sink {bg}, τ {tau}, '
          f'{len(ev_files)} eval tiles' + ('' if same else f', {len(cal_files)} calibration tiles'))

    splits = []
    for r in ref['seeds']:
        cal, ev, how = draw_split(cal_files, ev_files, same, opt, r['seed'])
        if digest(cal) != r['cal_digest'] or digest(ev) != r['ev_digest']:
            raise SystemExit(f'seed {r["seed"]}: the draw differs from the reference record; fatal')
        splits.append(dict(seed=r['seed'], cal=cal, ev=ev, ref=r))
    print(f'  draws reproduce the record ({len(splits)} of {len(ref["seeds"])})')

    def path(s):
        return ev_files[s] if s in ev_files else cal_files[s]
    kf = {}
    for d in [cache] + ([] if same else [cal_cache]):
        kf[str(Path(d).expanduser())] = grid_stride // cache_stride(d)

    def kof(s):
        return kf[str(Path(cache).expanduser())] if s in ev_files else kf[str(Path(cal_cache).expanduser())]

    # ---- pass 1: identical to fair_eval.py (same tiles, same order, same RNG) so rung C reproduces
    need_sub = sorted({s for sp in splits for s in sp['cal']})
    all_tiles = sorted(set(ev_files) | set(need_sub))
    idx = {s: i for i, s in enumerate(all_tiles)}
    PT = np.zeros((len(all_tiles), nc, nc, NBINS), np.int64)
    sub, rng = {}, np.random.default_rng(12345)
    for i, s in enumerate(all_tiles):
        L, gt = load_tile(path(s), kof(s))
        m = gt > 0
        if not m.any():
            continue
        flat, g = L[:, m].T, gt[m]
        PT[i] = hist_at(flat, g, np.ones(nc), nc, NBINS)
        if s in need_sub:
            n = len(g)
            sel = rng.choice(n, a.subsample, replace=n < a.subsample)
            sub[s] = (flat[sel], g[sel])
        if (i + 1) % 250 == 0 or i + 1 == len(all_tiles):
            print(f'  pass 1: {i + 1}/{len(all_tiles)}', flush=True)

    grid = np.exp(np.linspace(np.log(w_min), np.log(w_max), w_steps))
    for sp in splits:
        Hcal = PT[[idx[s] for s in sp['cal']]].sum(0)
        S = np.concatenate([sub[s][0] for s in sp['cal'] if s in sub])
        G = np.concatenate([sub[s][1] for s in sp['cal'] if s in sub])
        t0 = time.process_time()
        sp['tau_b'] = fit_tau(Hcal, bg, NBINS, rounds=a.tau_rounds, objective=objective)
        sp['cpu_B'] = time.process_time() - t0
        t0 = time.process_time()
        w, _ = fit_scale(S, G, bg, nc, NBINS, grid, objective, a.w_rounds, a.tau_rounds, verbose=False)
        sp['tau_c'] = fit_tau(hist_at(S, G, w, nc, NBINS), bg, NBINS, rounds=a.tau_rounds, objective=objective)
        sp['cpu_C'] = time.process_time() - t0
        sp['w'] = {'C': w}
        sp['taus'] = {'C': sp['tau_c']}
        counts_gt = Hcal.sum(axis=(1, 2))[:nc]                # labelled calibration pixels per class
        counts_pr = Hcal.sum(axis=(0, 2))[:nc]                # published argmax, no labels used
        w1 = prior_w(counts_gt, 1.0)
        sp['w']['LA1'] = w1
        sp['taus']['LA1'] = fit_tau(hist_at(S, G, w1, nc, NBINS), bg, NBINS, rounds=a.tau_rounds,
                                    objective=objective)
        t0 = time.process_time()
        sp['t'] = {}
        sp['t']['LAt'], sp['w']['LAt'], sp['taus']['LAt'] = fit_t(S, G, counts_gt, bg, nc, objective, a.tau_rounds)
        sp['cpu_LAt'] = time.process_time() - t0
        sp['t']['LAp'], sp['w']['LAp'], sp['taus']['LAp'] = fit_t(S, G, counts_pr, bg, nc, objective, a.tau_rounds)
        sp['pi'] = (counts_gt / max(counts_gt.sum(), 1)).tolist()
        print(f'  seed {sp["seed"]}: t(LAt) {sp["t"]["LAt"]}, t(LAp) {sp["t"]["LAp"]}; '
              f'CPU fit B {sp["cpu_B"]:.1f} s, C {sp["cpu_C"]:.1f} s', flush=True)

    # ---- pass 2: every arm scored exactly on every evaluation pixel
    arms = ['C', 'LA1', 'LAt', 'LAp']
    for sp in splits:
        sp['H'] = {k: np.zeros((nc, nc, NBINS), np.int64) for k in arms}
        sp['ev_set'] = set(sp['ev'])
    ev_union = sorted({s for sp in splits for s in sp['ev']})
    for i, s in enumerate(ev_union):
        L, gt = load_tile(path(s), kof(s))
        m = gt > 0
        if not m.any():
            continue
        flat = L[:, m].T
        for sp in splits:
            if s in sp['ev_set']:
                for k in arms:
                    sp['H'][k] += hist_at(flat, gt[m], sp['w'][k], nc, NBINS)
        if (i + 1) % 250 == 0 or i + 1 == len(ev_union):
            print(f'  pass 2: {i + 1}/{len(ev_union)}', flush=True)

    out, gate_ok = [], True
    for sp in splits:
        Hev = PT[[idx[s] for s in sp['ev']]].sum(0)
        I = {'A': per_class_iou(confusion_at(Hev, np.full(nc, tau), bg, NBINS)),
             'B': per_class_iou(confusion_at(Hev, sp['tau_b'], bg, NBINS))}
        for k in arms:
            I[k] = per_class_iou(confusion_at(sp['H'][k], sp['taus'][k], bg, NBINS))
        row = dict(seed=sp['seed'], t=sp['t'], pi=sp['pi'],
                   w={k: np.asarray(v).tolist() for k, v in sp['w'].items()},
                   cpu_s=dict(B=sp['cpu_B'], C=sp['cpu_C'], LAt=sp['cpu_LAt']),
                   iou={k: v.tolist() for k, v in I.items()})
        for k, v in I.items():
            row[f'{k}_land'] = float(np.nanmean(v[real]))
            row[f'{k}_full'] = float(np.nanmean(v))
        dev = max(abs(row[f'{k}_{m_}'] - sp['ref'][f'{k}_{m_}']) for k in 'ABC' for m_ in ('land', 'full'))
        row['gate_dev'] = dev
        gate_ok &= dev <= GATE
        out.append(row)
        print(f'  seed {sp["seed"]}: land A {row["A_land"]:.2f} B {row["B_land"]:.2f} C {row["C_land"]:.2f} '
              f'| LA1 {row["LA1_land"]:.2f} LAt {row["LAt_land"]:.2f} LAp {row["LAp_land"]:.2f} '
              f'| max deviation from the record {dev:.3f}')
    mean = {f'{k}_{m_}': float(np.mean([r[f'{k}_{m_}'] for r in out]))
            for k in ['A', 'B'] + arms for m_ in ('land', 'full')}
    res = dict(name=ref['name'], dataset=ref['dataset'], ref=str(a.ref), classes=LB.names, bg=bg, real=real,
               t_grid=T_GRID, gate=GATE, gate_ok=bool(gate_ok), subsample=a.subsample, seeds=out, mean=mean)
    Path(a.json).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).expanduser().write_text(json.dumps(res, indent=1))
    print(f'LA | {ref["dataset"]} | {ref["name"]} | land B {mean["B_land"]:.2f} C {mean["C_land"]:.2f} '
          f'LA1 {mean["LA1_land"]:.2f} LAt {mean["LAt_land"]:.2f} LAp {mean["LAp_land"]:.2f} | '
          f'G1 {"ok" if gate_ok else "FAIL"}')
    if not gate_ok:
        raise SystemExit(f'⛔ G1: A/B/C do not reproduce {a.ref} within {GATE}; the record and this run '
                         f'disagree, so no LA number from it is used')
    return res


# --------------------------------------------------------------------------- self-test
def selftest():
    sys.path.insert(0, str(HERE))
    import test_fair_eval as tf
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    # prior_w: t = 0 is the identity; t = 1 gives w proportional to 1/pi
    w0 = prior_w([10, 20, 70], 0.0)
    check(np.allclose(w0, 1.0), 'prior_w at t=0 is all ones')
    w1 = prior_w([9, 19, 69], 1.0)
    check(np.allclose(w1[0] / w1[1], 20 / 10) and np.allclose(w1[1] / w1[2], 70 / 20), 'prior_w at t=1 is 1/pi')
    rng = np.random.default_rng(0)
    gts = [rng.integers(1, tf.NC + 1, (tf.H, tf.W)) for _ in range(tf.T)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tf.make_cache(tmp / 'mid', 1.6, 2, gts)
        ref = tmp / 'ref.json'
        base = [sys.executable, str(HERE / 'fair_eval.py'), '--dataset', 'synth', '--tau', '0.5', '--calib', '20',
                '--split-seeds', '0', '1', '--group-re', r'^(\d+)_', '--subsample', '300', '--w-rounds', '1',
                '--cache', str(tmp / 'mid'), '--name', 'mid', '--json', str(ref)]
        r = subprocess.run(base, capture_output=True, text=True)
        check(r.returncode == 0, 'fair_eval writes the reference record' + ('' if not r.returncode else r.stdout[-800:] + r.stderr[-800:]))
        a = SimpleNamespace(ref=str(ref), cache=None, cal_cache=None, subsample=300, w_rounds=1, tau_rounds=3,
                            json=str(tmp / 'la.json'))
        try:
            res = run(a)
            check(res['gate_ok'], 'G1: A, B, C reproduce the reference record on every draw')
            s0 = res['seeds'][0]
            check(all(t in T_GRID for t in s0['t'].values()), 'fitted t lies on the pre-registered grid')
            # LAt at t=0 is B's argmax; its land mIoU on calibration can never be below B's, but on
            # evaluation it can; only check the arms exist and are finite
            check(all(np.isfinite(res['mean'][f'{k}_land']) for k in ('LA1', 'LAt', 'LAp')), 'every arm is scored')
        except SystemExit as e:
            check(False, f'run() stopped: {e}')
        # a corrupted record must stop the run
        rec = json.loads(ref.read_text())
        rec['seeds'][0]['C_land'] += 1.0
        ref.write_text(json.dumps(rec))
        try:
            run(a)
            check(False, 'a falsified record is refused')
        except SystemExit:
            check(True, 'a falsified record is refused')
    print('LOGIT-ADJUST-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', help='recorded fair_eval JSON (results/fair/<dataset>_<method>.json)')
    ap.add_argument('--cache', default=None, help='override the cache path in the record')
    ap.add_argument('--cal-cache', default=None, help='override the calibration cache path in the record')
    ap.add_argument('--subsample', type=int, default=40000, help='as the recorded run (fair_eval default)')
    ap.add_argument('--w-rounds', type=int, default=3)
    ap.add_argument('--tau-rounds', type=int, default=3)
    ap.add_argument('--json')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if not (a.ref and a.json):
        ap.error('--ref and --json are required')
    run(a)


if __name__ == '__main__':
    main()
