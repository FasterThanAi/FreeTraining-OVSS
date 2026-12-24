#!/usr/bin/env python
"""Classes never labelled, at 25 labelled tiles (prereg/predict_revision_gpu2.md, part V). Reuses part U's pieces
(scripts/fusion_ext.py) unchanged; adds a near-synonym unit and one gated rule.

Units: 'third' = part U's unseen unit (every third real class from the second); 'syn' = one class per dataset, the
class that absorbs most of another real class's pixels under the zero-label model on the labelled pools (plan).

  python scripts/unseen25.py selftest
  python scripts/unseen25.py plan --json results/unseen25/plan.json             # CPU, before any training
  python scripts/unseen25.py students --unit third --dataset ds --img-cal DIR --out O --student-weights W
  python scripts/unseen25.py score --unit third --dataset ds --img-ev DIR --img-cal DIR --out O
  python scripts/unseen25.py card --dir O --md results/unseen25/SCORECARD.md --json results/unseen25/unseen25.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_ceiling as pc    # noqa: E402
import prompt_stageb as sb     # noqa: E402
import prompt_stagec as sc     # noqa: E402

REPO = HERE.parent
PB = Path('~/outputs/promptb').expanduser()
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
DRAWS = [0, 1, 2]
N = 25
OFF = {'third': 2000, 'syn': 3000}           # network seed offsets (part U used 1000)
PLAN = REPO / 'results' / 'unseen25' / 'plan.json'


def unseen_of(unit, ds, real):
    if unit == 'third':
        return sb.unseen_classes(real)
    return [json.loads(PLAN.read_text())[ds]['held']]


# ============================================================================ plan (CPU)
def syn_pick(C, real):
    """C (nc, ncp) zero-label confusion. Ordered pair (a, b), a != b real, with the largest share of a's pixels given
    to b; b is held out (it is the class that absorbs a's pixels), a stays labelled."""
    best = None
    for a in real:
        tot = C[a].sum()
        if tot <= 0:
            continue
        for b in real:
            if b != a:
                s = C[a, b] / tot
                if best is None or s > best[0]:
                    best = (float(s), int(a), int(b))
    return best


def cmd_plan(a):
    from fair_eval import load_tile, cache_stride
    out = {}
    for ds in DATASETS:
        C = 0
        pools = set()
        for d in DRAWS:
            S = pc.selection(ds, draw=d)
            pools |= set(S['cal'])
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        for s in sorted(pools):
            H = pc.hist_of(*load_tile(S['files_cal'][s], kc))
            C = C + sb.conf_of(H, np.full(S['nc'], S['tau']), S['bg'])
        share, ka, kb = syn_pick(C, S['real'])
        cls = S['rec']['classes']
        out[ds] = dict(held=kb, partner=ka, held_name=cls[kb], partner_name=cls[ka], share=share, pool_tiles=len(pools))
        print('%s: hold out %s (absorbs %.1f%% of %s under the zero-label model, %d labelled-pool tiles)' % (
            ds, cls[kb], 100 * share, cls[ka], len(pools)), flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1))


# ============================================================================ students (GPU)
def cmd_students(a):
    import torch
    import fusion_ext as fe
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('students_%s_%s.txt' % (a.unit, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    for d in [int(x) for x in a.draws.split(',')]:
        if (out / ('V_%s_%s_d%d.npz' % (a.unit, a.dataset, d))).exists() and not a.limit_iters:
            continue
        S = pc.selection(a.dataset, draw=d)
        U = unseen_of(a.unit, a.dataset, S['real'])
        cn = sb.cal_subset(S, N)
        ha, hb = sc.halves(cn, d, N)
        for part, tiles in (('a', ha), ('b', hb)):
            ck = out / ('stu_%s_%s_d%d_%s.pt' % (a.unit, a.dataset, d, part))
            if ck.exists() and not a.limit_iters:
                continue
            items = [(sb.img_of(s, a.img_cal), fe.label_fn(S['files_cal'][s], U)) for s in tiles]
            args = sc.student_args(a.student_weights, iters=a.limit_iters or None)
            seed = sc.student_seed(d, N, part) + OFF[a.unit]
            log('  %s %s draw %d network %s: %d tiles, unlabelled %s, seed %d' % (
                a.unit, a.dataset, d, part, len(tiles), [S['rec']['classes'][c] for c in U], seed))
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            model, bs = sc.train_one(items, S['nc'], seed, args, log)
            info = dict(seconds=time.time() - t0, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, batch=bs,
                        tiles=tiles, unseen=U, seed=seed)
            log('    %.0f s, peak %.0f MB' % (info['seconds'], info['peak_mb']))
            if a.limit_iters:
                return
            torch.save(model.state_dict(), ck)
            (out / (ck.stem + '.json')).write_text(json.dumps(info))
            del model
            torch.cuda.empty_cache()
    log('STUDENTS %s %s DONE' % (a.unit, a.dataset))


# ============================================================================ score
def gated(S16, lpk, ref, opt, U, bg):
    """Second rule: an unlabelled class keeps a pixel under the neutral fused rule only where the reference rule (no
    network) gives it that class too; elsewhere the pixel takes the fused decision over the labelled classes."""
    import fusion_ext as fe
    al, w, t, _ = opt
    dk = fe.decide_fused(S16, lpk, w, t, al, bg)
    dr = fe.decide_fused(S16, None, ref[1], ref[2], 0.0, bg)
    Sr = np.array(S16, copy=True)
    Sr[:, U] = 0.0
    ds_ = fe.decide_fused(Sr, lpk, w, t, al, bg)
    return np.where(np.isin(dk, U) & (dr != dk), ds_, dk)


def cmd_score(a):
    import torch
    import fusion_ext as fe
    from fair_eval import load_tile
    from student_distill import predict_logp
    out = Path(a.out).expanduser()
    logf = open(out / ('score_%s_%s.txt' % (a.unit, a.dataset)), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('V_%s_%s_d%d.npz' % (a.unit, a.dataset, d))
        if f.exists() and not a.limit:
            log('  %s %s draw %d: done before' % (a.unit, a.dataset, d))
            continue
        S = pc.selection(a.dataset, draw=d)
        nc, bg, real = S['nc'], S['bg'], S['real']
        U = unseen_of(a.unit, a.dataset, real)
        pub = np.load(PB / ('pub_%s_d%d.npz' % (a.dataset, d)))
        ev = list(S['ev300'])
        if [str(e) for e in pub['ev']] != ev:
            raise SystemExit('⛔ G-sub: evaluation tiles differ from Stage B')
        cn = sb.cal_subset(S, N)
        ha, hb = sc.halves(cn, d, N)
        stu = {p: sc.load_student(out / ('stu_%s_%s_d%d_%s.pt' % (a.unit, a.dataset, d, p)), nc, torch) for p in ('a', 'b')}
        P3, _, Lp, Gs = fe.cal_pixels(S, None, cn, ha, stu, a.img_cal, d, N, torch, a.limit)
        opts, best = fe.fit_unseen(P3, Lp, Gs, U, bg, nc, S['tau'])
        log('  %s %s draw %d fit: alpha %s, objective %s' % (a.unit, a.dataset, d, opts[best][0],
                                                          ' '.join('%.2f' % x[3] for x in opts)))
        acc, pix_ok, sec = {}, True, []
        ncp = sc.ncp_of(nc, bg)
        for s in (ev[:a.limit] if a.limit else ev):
            A, gt = load_tile(S['files_ev'][s], S['k'])
            m = gt > 0
            g1 = gt[m].astype(np.int64)
            full = np.load(S['files_ev'][s])['gt'].shape
            t1 = time.time()
            lps = [predict_logp(stu[p], sb.img_of(s, a.img_ev), torch, full)[:, ::S['k'], ::S['k']] for p in ('a', 'b')]
            sec.append(time.time() - t1)
            if any(x.shape[1:] != gt.shape for x in lps):
                raise SystemExit('⛔ G-gt: %s' % s)
            lpx = np.log(np.maximum((np.exp(lps[0][:, m].T) + np.exp(lps[1][:, m].T)) / 2, 1e-12)).astype(np.float32)
            A16 = A.astype(np.float16).astype(np.float32)[:, m].T
            keep = fe.neutral(lpx, U)
            o = dict(P_A=sb.conf_of(pc.hist_of(A, gt), np.full(nc, S['tau']), bg),
                     R_U=sc.fused_conf(A16, None, g1, opts[0], bg, nc),
                     U_keep=sc.fused_conf(A16, keep, g1, opts[best], bg, nc),
                     U_naive=sc.fused_conf(A16, lpx, g1, opts[best], bg, nc),
                     U_gate=sc.conf_labels(g1, gated(A16, keep, opts[0], opts[best], U, bg), nc, ncp))
            pix_ok &= bool(np.array_equal(fe.conf_px(A16, keep, g1, opts[best], bg, nc), o['U_keep']))
            for k_, v in o.items():
                acc.setdefault(k_, []).append(v)
        arr = {k_: np.stack(v) for k_, v in acc.items()}
        nev = len(arr['P_A'])
        if not np.array_equal(arr['P_A'], pub['P_A'][:nev]):
            raise SystemExit('⛔ G-A: published SAM 3 does not reproduce Stage B')
        if not pix_ok:
            raise SystemExit('⛔ G-pix: the per-pixel fused decision differs from the histogram path')
        seen = [c for c in real if c not in U]
        row = lambda k_, cl: float(np.nanmean(sb.iou_batch(arr[k_].sum(0)[None].astype(float))[0][cl]))   # noqa: E731
        log('  %s %s draw %d unlabelled / labelled IoU: ref %.2f / %.2f  keep %.2f / %.2f  naive %.2f / %.2f  gate %.2f / %.2f' % (
            a.unit, a.dataset, d, *[row(k_, cl) for k_ in ('R_U', 'U_keep', 'U_naive', 'U_gate') for cl in (U, seen)]))
        if a.limit:
            log('  smoke (%d tiles) ok' % nev)
            return
        info = dict(unit=a.unit, n=N, real=real, bg=bg, nc=nc, classes=S['rec']['classes'], unseen=U,
                    alpha=opts[best][0], s_per_tile=float(np.mean(sec)), halves=[ha, hb],
                    students={p: json.loads((out / ('stu_%s_%s_d%d_%s.json' % (a.unit, a.dataset, d, p))).read_text())
                              for p in ('a', 'b')})
        np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(info), **arr)
        for p in ('a', 'b'):
            ck = out / ('stu_%s_%s_d%d_%s.pt' % (a.unit, a.dataset, d, p))
            if ck.exists():
                ck.unlink()
        del stu
        torch.cuda.empty_cache()
    log('SCORE %s %s DONE' % (a.unit, a.dataset))


# ============================================================================ card
def cmd_card(a):
    import revision_cpu as rc
    d = Path(a.dir).expanduser()
    plan = json.loads(PLAN.read_text())
    R, P = {}, []
    fmt = lambda r: '%+.2f [%+.2f, %+.2f]' % (r['est'], r['lo'], r['hi'])                # noqa: E731
    for unit in ('third', 'syn'):
        R[unit] = {}
        for ds in DATASETS:
            fs = [d / ('V_%s_%s_d%d.npz' % (unit, ds, k)) for k in DRAWS]
            if not all(f.is_file() for f in fs):
                continue
            U_, meta = [], None
            for k, f in zip(DRAWS, fs):
                z = np.load(f)
                meta = json.loads(str(z['meta']))
                U_.append(dict(ev=[str(e) for e in z['ev']], real=meta['real'], draw=k,
                               A={x: z[x] for x in ('P_A', 'R_U', 'U_keep', 'U_naive', 'U_gate')}))
            Uc = meta['unseen']
            seen = [c for c in meta['real'] if c not in Uc]
            cm = lambda cl: (lambda c, u: np.nanmean(rc.iou(c)[..., cl], -1))           # noqa: E731
            r = {}
            for arm in ('U_keep', 'U_naive', 'U_gate'):
                r[arm] = {nm: rc.strip(rc.boot_terms(ds, U_, [(1, arm), (-1, 'R_U')], cm(cl)))
                          for nm, cl in (('unlabelled', Uc), ('labelled', seen), ('land', meta['real']))}
            if unit == 'syn':
                pa = [plan[ds]['partner']]
                for arm in ('U_keep', 'U_gate'):
                    r[arm]['partner'] = rc.strip(rc.boot_terms(ds, U_, [(1, arm), (-1, 'R_U')], cm(pa)))
            r['classes'] = [meta['classes'][c] for c in Uc]
            R[unit][ds] = r
    T, S_ = R.get('third', {}), R.get('syn', {})
    full = lambda X: len(X) == len(DATASETS)                                              # noqa: E731
    P.append(('V1 ⭐', '25 tiles, third unit: keep − ref ≥ −1.0 on unlabelled classes, ≥ 4 of 5',
              '; '.join('%s %s' % (ds[:4], fmt(v['U_keep']['unlabelled'])) for ds, v in T.items()),
              (sum(v['U_keep']['unlabelled']['est'] >= -1.0 for v in T.values()) >= 4) if full(T) else None))
    P.append(('V2', 'third unit: keep − ref on labelled ≥ +1.0, interval > 0, ≥ 4 of 5',
              '; '.join('%s %s' % (ds[:4], fmt(v['U_keep']['labelled'])) for ds, v in T.items()),
              (sum(v['U_keep']['labelled']['est'] >= 1.0 and v['U_keep']['labelled']['lo'] > 0 for v in T.values()) >= 4)
              if full(T) else None))
    P.append(('V3', 'third unit: land-cover keep − ref > 0, interval > 0, ≥ 4 of 5',
              '; '.join('%s %s' % (ds[:4], fmt(v['U_keep']['land'])) for ds, v in T.items()),
              (sum(v['U_keep']['land']['lo'] > 0 for v in T.values()) >= 4) if full(T) else None))
    P.append(('V4 ⭐', 'near-synonym unit: the labelled partner loses ≥ 5 IoU under keep, ≥ 3 of 5',
              '; '.join('%s %s %s' % (ds[:4], plan[ds]['partner_name'], fmt(v['U_keep']['partner'])) for ds, v in S_.items()),
              (sum(v['U_keep']['partner']['est'] <= -5.0 for v in S_.values()) >= 3) if full(S_) else None))
    P.append(('V5 ⭐', 'near-synonym unit, gate: gate − ref ≥ −1.0 on the partner and on the held class, ≥ 4 of 5',
              '; '.join('%s %s / %s' % (ds[:4], fmt(v['U_gate']['partner']), fmt(v['U_gate']['unlabelled']))
                        for ds, v in S_.items()),
              (sum(v['U_gate']['partner']['est'] >= -1.0 and v['U_gate']['unlabelled']['est'] >= -1.0
                   for v in S_.values()) >= 4) if full(S_) else None))
    P.append(('V6', 'third unit: gate land-cover ≥ keep − 0.5, ≥ 4 of 5',
              '; '.join('%s %+.2f' % (ds[:4], v['U_gate']['land']['est'] - v['U_keep']['land']['est']) for ds, v in T.items()),
              (sum(v['U_gate']['land']['est'] >= v['U_keep']['land']['est'] - 0.5 for v in T.values()) >= 4) if full(T) else None))
    mark = lambda v: '—' if v is None else ('✅' if v else '⛔')                           # noqa: E731
    L = ['# Classes never labelled at 25 tiles — scorecard (generated)', '',
         'Pre-registration: `prereg/predict_revision_gpu2.md` (part V). Differences against the reference (scales and '
         'thresholds on the labelled classes, no network), IoU, mean of three draws, 95% scene intervals.', '',
         '| | prediction | measured | |', '|---|---|---|---|'] + ['| %s | %s | %s | %s |' % (k, t, m, mark(v)) for k, t, m, v in P]
    for unit, X in R.items():
        L += ['', '## Unit %s' % unit, '', '| dataset | unlabelled | rule | unlabelled | labelled | land-cover | partner |',
              '|---|---|---|---|---|---|---|']
        for ds, v in X.items():
            for arm in ('U_keep', 'U_naive', 'U_gate'):
                L.append('| %s | %s | %s | %s | %s | %s | %s |' % (ds, ', '.join(v['classes']), arm, fmt(v[arm]['unlabelled']),
                                                                fmt(v[arm]['labelled']), fmt(v[arm]['land']),
                                                                fmt(v[arm]['partner']) if 'partner' in v[arm] else ''))
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(predictions=[dict(id=k, text=t, measured=m, ok=v) for k, t, m, v in P],
                                            results=R, plan=plan), indent=1))
    for k, t, m, v in P:
        print('| %s | %s | %s |' % (k, m, mark(v)))


# ============================================================================ self-test
def selftest(_a):
    import fusion_ext as fe

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg)
        if not c:
            raise SystemExit('UNSEEN25-SELFTEST FAIL')
    C = np.array([[50, 0, 0, 0], [0, 80, 20, 0], [0, 5, 90, 5], [0, 0, 1, 99]], float)
    check(syn_pick(C, [1, 2, 3])[1:] == (1, 2), 'syn_pick: the class absorbing the largest share is held out')
    rs = np.random.default_rng(0)
    nc, bg, U = 4, 0, [2]
    S16 = rs.random((500, nc)).astype(np.float32)
    lp = np.log(rs.dirichlet(np.ones(nc), 500)).astype(np.float32)
    keep = fe.neutral(lp, U)
    opt = (1.0, np.ones(nc), np.full(nc, 0.1), 0.0)
    ref = (0.0, np.ones(nc), np.full(nc, 0.1), 0.0)
    g = gated(S16, keep, ref, opt, U, bg)
    dk = fe.decide_fused(S16, keep, opt[1], opt[2], opt[0], bg)
    dr = fe.decide_fused(S16, None, ref[1], ref[2], 0.0, bg)
    check(np.all(g[np.isin(g, U)] == dr[np.isin(g, U)]), 'gate: an unlabelled class only where the reference agrees')
    check(np.all(g[~np.isin(dk, U)] == dk[~np.isin(dk, U)]), 'gate: labelled decisions of the neutral rule are kept')
    check(len({sc.student_seed(d, N, p) + o for d in DRAWS for p in 'ab' for o in OFF.values()}) == 12,
          'network seeds are distinct across units and draws')
    print('UNSEEN25-SELFTEST PASS')


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    q = sp.add_parser('plan')
    q.add_argument('--json', default=str(PLAN))
    for name in ('students', 'score'):
        q = sp.add_parser(name)
        q.add_argument('--unit', choices=['third', 'syn'], required=True)
        q.add_argument('--dataset', required=True)
        q.add_argument('--draws', default='0,1,2')
        q.add_argument('--img-cal', required=True)
        q.add_argument('--out', required=True)
        if name == 'students':
            q.add_argument('--student-weights', required=True)
            q.add_argument('--limit-iters', type=int, default=0)
        else:
            q.add_argument('--img-ev', required=True)
            q.add_argument('--limit', type=int, default=0)
    c = sp.add_parser('card')
    c.add_argument('--dir', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', required=True)
    a = p.parse_args()
    {'selftest': selftest, 'plan': cmd_plan, 'students': cmd_students, 'score': cmd_score, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
