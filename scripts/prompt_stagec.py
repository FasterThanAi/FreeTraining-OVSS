"""Stage C: learned concept prompts against a trained student, at equal labels on the same tiles
(prereg/predict_prompt_stagec.md). Builds on Stage B (scripts/prompt_stageb.py): the same draws, the same nested
calibration subsets, the same EV300, the same learned residuals (~/outputs/promptb/R_*.pt).

Per dataset, recorded draw d (0, 1, 2) and n in 5 / 25 / 200 labelled tiles, all scored on the draw's EV300:
  P_C    published prompts + both levers (Stage B's arm, recomputed and gated)
  L_B    learned prompts + refitted tau (Stage B's arm, recomputed through the published pipeline and gated)
  SS     a SegFormer-B2 student trained on all n tiles, alone (argmax)
  FS     published SAM 3 scores fused with the student:  argmax_c [log s_c + log w_c + a * log p_c],  keep if s >= tau
  LFS    the same fusion with the LEARNED-prompt scores
FS and LFS are built identically (student_distill.py's rule): two students cross-fitted on the halves of the n tiles,
alpha from {0, .25, .5, 1, 2, 4} (0 = no student), w and tau refitted for every alpha on the same calibration pixels,
the alpha with the best calibration objective kept. So LFS - FS isolates what learned prompts add once a student is fused.

    python scripts/prompt_stagec.py selftest                                            # CPU
    python scripts/prompt_stagec.py students --dataset loveda --img-cal CAL --out ~/outputs/promptc --student-weights W
    cd ~/SegEarth-OV-3 && python ~/FreeTraining-OVSS/scripts/prompt_stagec.py score --dataset loveda \\
        --config configs/cfg_loveda.py --img-ev EV --img-cal CAL --out ~/outputs/promptc --promptb ~/outputs/promptb
    python scripts/prompt_stagec.py ceiling --dir ~/outputs/promptc                    # H0 (draw 0, n = 25)
    python scripts/prompt_stagec.py score-card --dir ~/outputs/promptc --md results/promptc/SCORECARD.md --json ...
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc  # noqa: E402
import prompt_stageb as sb   # noqa: E402

REPO = pc.REPO
DATASETS = pc.DATASETS
NB = pc.NB
SEED = 0
DRAWS = [0, 1, 2]
BUDGETS = [5, 25, 200]
ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]          # student_distill.py's grid
PX = 10000                                        # calibration pixels per tile for the fusion fit (as recorded)
STUDENT = dict(arch='segformer-b2', iters=2000, batch=8, crop=512, lr=6e-5, accum=1)   # the recorded SegFormer-B2
CEIL_N, CEIL_DRAW, CEIL_BAR, CEIL_K = 25, 0, 0.5, 3
L_TOL = 0.05                                      # G-L: recomputed L_B land-cover within this of Stage B's


# ============================================================================ pure pieces (numpy)
def halves(cn, draw, n):
    """Cross-fitting split of the n calibration tiles: a = first n // 2 of a seeded permutation, b = the rest."""
    perm = [cn[i] for i in np.random.default_rng([SEED, draw, n, 13]).permutation(len(cn))]
    return sorted(perm[:len(cn) // 2]), sorted(perm[len(cn) // 2:])


def student_seed(draw, n, part):
    return 100 * draw + 10 * BUDGETS.index(n) + {'a': 0, 'b': 1, 'f': 2}[part]


def ncp_of(nc, bg):
    return max(nc, bg + 1)


def conf_labels(g1, dec, nc, ncp):
    """g1: 1-based ground truth of labelled pixels; dec: decided class (may be the sink) -> (nc, ncp) confusion."""
    return np.bincount((g1.astype(np.int64) - 1) * ncp + dec.astype(np.int64), minlength=nc * ncp).reshape(nc, ncp)


def decide_tau(S16, tau, bg, nb=NB):
    """Per-pixel L_B decision, the rule confusion_at scores: argmax of the raw score, keep if its bin >= the edge of
    tau[pred], else the catch-all / sink. S16: (N, nc) float16-rounded scores."""
    pred = np.argmax(S16, 1)
    conf = S16[np.arange(len(S16)), pred]
    b = np.clip((conf * nb).astype(np.int32), 0, nb - 1)
    edges = np.clip(np.rint(np.asarray(tau, float) * nb).astype(int), 0, nb)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, len(edges) - 1)])
    return np.where(keep, pred, bg)


def fit_fusion(S, Lp, G, bg, nc):
    """student_distill's rule: (alpha, w, tau, objective) for every alpha, fitted on the same calibration pixels;
    the chosen index starts at alpha = 0 and moves only on a strict improvement (ties keep the simpler rule)."""
    from student_distill import fit_rule
    opts = []
    for al in ALPHAS:
        w, t, ob = fit_rule(S, Lp if al else None, G, al, bg, nc)
        opts.append((al, np.asarray(w, float), np.asarray(t, float), float(ob)))
    best = 0
    for i, o in enumerate(opts):
        if o[3] > opts[best][3] + 1e-9:
            best = i
    return opts, best


def fused_conf(S16, Lp, g1, opt, bg, nc):
    from proto_head import hist_split
    from tau_oracle import confusion_at
    al, w, t, _ = opt
    H = hist_split(S16, Lp if al else None, g1.astype(np.int32), w, al, nc, NB)
    return confusion_at(H, t, bg, NB)


def eval_tile(Pc, Ll, gt, lp, taus, opts, bg, nc):
    """All arms on one evaluation tile. Pc / Ll: (nc, h, w) published (cache) and learned (exact) scores; gt (h, w)
    1-based, 0 unlabelled; lp: student log-probs {'a','b','f'} (nc, h, w). Returns {arm: (nc, ncp) confusion} and
    the G-pix check."""
    ncp = ncp_of(nc, bg)
    m = gt > 0
    g1 = gt[m].astype(np.int64)
    P16 = Pc.astype(np.float16).astype(np.float32)[:, m].T
    L16 = Ll.astype(np.float16).astype(np.float32)[:, m].T
    out = dict(P_A=sb.conf_of(pc.hist_of(Pc, gt), taus['pub'], bg),
               P_C=sb.conf_of(pc.hist_of(Pc, gt, taus['w_c']), taus['tau_c'], bg),
               L_B=sb.conf_of(pc.hist_of(Ll, gt), taus['tau_L'], bg))
    pa, pb = np.exp(lp['a'][:, m].T), np.exp(lp['b'][:, m].T)
    lpx = np.log(np.maximum((pa + pb) / 2, 1e-12)).astype(np.float32)        # the cross-fitted pair, averaged
    for arm, S16 in (('FS', P16), ('LFS', L16)):
        for j, o in enumerate(opts[arm]):
            out['%s_%d' % (arm, j)] = fused_conf(S16, lpx, g1, o, bg, nc)
    ss = np.argmax(lp['f'][:, m], 0)
    out['SS'] = conf_labels(g1, ss, nc, ncp)
    out['SSx'] = conf_labels(g1, np.argmax(lpx, 1), nc, ncp)
    dL = decide_tau(L16, taus['tau_L'], bg)
    pix_ok = bool(np.array_equal(conf_labels(g1, dL, nc, ncp), out['L_B']))
    t = g1 - 1
    orc = np.where(dL == t, dL, np.where(ss == t, ss, dL))                     # peeking: L_B or SS right
    out['ORC'] = conf_labels(g1, orc, nc, ncp)
    return out, pix_ok


# ============================================================================ students (GPU, no SAM 3)
def gt_label(f):
    g = np.load(f)['gt'].astype(np.int64)
    return np.where(g > 0, g - 1, 255).astype(np.uint8)


def student_args(weights, iters=None, batch=None, accum=None):
    st = dict(STUDENT)
    if iters:
        st['iters'] = iters
    if batch:
        st['batch'] = batch
    if accum:
        st['accum'] = accum
    return SimpleNamespace(student_weights=weights, no_pretrained=False, **st)


def train_one(items, nc, seed, args, log):
    """student_distill.train_student unchanged; on out-of-memory, batch 4 x 2 accumulation (same effective batch,
    as the recorded runner did)."""
    import torch
    from student_distill import train_student
    try:
        return train_student(items, nc, args, seed, torch, log), args.batch
    except RuntimeError as e:
        if 'out of memory' not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        log('    out of memory at batch %d -> batch 4 x 2 accumulation' % args.batch)
        a2 = SimpleNamespace(**{**vars(args), 'batch': 4, 'accum': 2})
        return train_student(items, nc, a2, seed, torch, log), 4


def cmd_students(a):
    import torch
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ('students_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    img_cal = Path(a.img_cal).expanduser()
    draws = DRAWS if a.draws is None else [int(x) for x in a.draws.split(',')]
    budgets = BUDGETS if a.budgets is None else [int(x) for x in a.budgets.split(',')]
    for d in draws:
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        nc = S['nc']
        for n in budgets:
            cn = sb.cal_subset(S, n)
            ha, hb = halves(cn, d, n)
            for part, tiles in (('a', ha), ('b', hb), ('f', cn)):
                ck = out / ('stu_%s_d%d_n%d_%s.pt' % (a.dataset, d, n, part))
                if ck.exists() and not a.limit_iters:
                    continue
                items = [(sb.img_of(s, img_cal), (lambda f: lambda: gt_label(f))(S['files_cal'][s])) for s in tiles]
                args = student_args(a.student_weights, iters=a.limit_iters or None)
                log('  %s draw %d n%d student %s: %d tiles, %d iters' % (a.dataset, d, n, part, len(tiles), args.iters))
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                model, bs = train_one(items, nc, student_seed(d, n, part), args, log)
                info = dict(seconds=time.time() - t0, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
                            batch=bs, tiles=tiles, iters=args.iters)
                log('    %.0f s, peak %.0f MB' % (info['seconds'], info['peak_mb']))
                if a.limit_iters:
                    per = info['seconds'] / max(args.iters, 1)
                    log('  smoke: %.2f s/iter -> %.0f min per %d-iter student' % (per, per * STUDENT['iters'] / 60,
                                                                                  STUDENT['iters']))
                    return
                torch.save(model.state_dict(), ck)
                (out / (ck.stem + '.json')).write_text(json.dumps(info))
    log('STUDENTS %s DONE' % a.dataset)


# ============================================================================ score (GPU: SAM 3 + students)
def load_student(path, nc, torch):
    from student_distill import build_model
    m = build_model(nc, STUDENT['arch'], torch, pretrained=False)
    m.load_state_dict(torch.load(path, map_location='cpu'))
    return m.to('cuda').eval()


def cmd_score(a):
    import torch
    from fair_eval import load_tile, cache_stride
    from student_distill import predict_logp
    out = Path(a.out).expanduser()
    pb = Path(a.promptb).expanduser()
    logf = open(out / ('score_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    draws = DRAWS if a.draws is None else [int(x) for x in a.draws.split(',')]
    budgets = BUDGETS if a.budgets is None else [int(x) for x in a.budgets.split(',')]
    rng_px = None
    for d in draws:
        S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
        G.check_cls(S)
        nc, bg, real = S['nc'], S['bg'], S['real']
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        pub = dict(np.load(pb / ('pub_%s_d%d.npz' % (a.dataset, d))))
        pmeta = json.loads(str(pub.pop('meta')))
        if list(pub['ev']) != list(S['ev300']):
            raise SystemExit('⛔ G-sub: Stage B evaluation tiles differ from this selection')
        for n in budgets:
            f = out / ('C_%s_d%d_n%d.npz' % (a.dataset, d, n))
            if f.exists() and not a.limit:
                log('  %s draw %d n%d: done before' % (a.dataset, d, n))
                continue
            cn = sb.cal_subset(S, n)
            Lz = np.load(pb / ('L_%s_d%d_n%d.npz' % (a.dataset, d, n)))
            Lmeta = json.loads(str(Lz['meta']))
            if sorted(Lmeta['cal']) != sorted(cn) or sorted(pmeta['params'][str(n)]['cal']) != sorted(cn):
                raise SystemExit('⛔ G-sub: calibration subset differs from Stage B (%s draw %d n %d)' % (a.dataset, d, n))
            R = pc.make_residual(len(G.words)).to(G.dev)
            R.load_state_dict(torch.load(pb / ('R_%s_d%d_n%d.pt' % (a.dataset, d, n)), map_location=G.dev))
            par = pmeta['params'][str(n)]
            taus = dict(pub=np.full(nc, S['tau']), w_c=np.array(par['w']), tau_c=np.array(par['tau_c']),
                        tau_L=np.array(Lmeta['tau']))
            ha, hb = halves(cn, d, n)
            stu = {p: load_student(out / ('stu_%s_d%d_n%d_%s.pt' % (a.dataset, d, n, p)), nc, torch)
                   for p in ('a', 'b', 'f')}

            def lp_at(model, path, files, s, k):
                full = np.load(files[s])['gt'].shape
                return predict_logp(model, path, torch, full)[:, ::k, ::k]
            # ---- calibration pixels: published and learned scores, cross-fitted student log-probs
            rng_px = np.random.default_rng([SEED, d, n, 17])
            Sp, Sl, Lp, Gs = [], [], [], []
            for s in (cn[:a.limit] if a.limit else cn):
                Pc, gt = load_tile(S['files_cal'][s], kc)
                Ll, _ = G.exact(sb.img_of(s, img_cal), S['grid'], R)
                other = stu['b'] if s in ha else stu['a']
                lp = lp_at(other, sb.img_of(s, img_cal), S['files_cal'], s, kc)
                if Ll.shape[1:] != gt.shape or lp.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: %s scores %s / student %s, gt %s' % (s, Ll.shape, lp.shape, gt.shape))
                idx = np.flatnonzero(gt.ravel() > 0)
                if not len(idx):
                    continue
                idx = rng_px.choice(idx, min(PX, len(idx)), replace=False)
                Sp.append(Pc.reshape(nc, -1)[:, idx].T)
                Sl.append(Ll.astype(np.float16).astype(np.float32).reshape(nc, -1)[:, idx].T)
                Lp.append(lp.reshape(nc, -1)[:, idx].T)
                Gs.append(gt.ravel()[idx])
            Sp, Sl, Lp = (np.concatenate(x).astype(np.float32) for x in (Sp, Sl, Lp))
            Gs = np.concatenate(Gs).astype(np.int32)
            t0 = time.time()
            opts = {}
            for arm, Sx in (('FS', Sp), ('LFS', Sl)):
                o, best = fit_fusion(Sx, Lp, Gs, bg, nc)
                opts[arm], opts[arm + '_best'] = o, best
                log('  %s draw %d n%d %s: alpha %s, calibration objective %s' % (
                    a.dataset, d, n, arm, o[best][0], ' '.join('%.2f' % x[3] for x in o)))
            fit_s = time.time() - t0
            # ---- evaluation tiles
            ev = S['ev300'][:a.limit] if a.limit else S['ev300']
            acc = {}
            pix_ok, sec = True, []
            for s in ev:
                Pc, gt = load_tile(S['files_ev'][s], S['k'])
                Ll, dt = G.exact(sb.img_of(s, img_ev), S['grid'], R)
                sec.append(dt)
                lp = {p: lp_at(stu[p], sb.img_of(s, img_ev), S['files_ev'], s, S['k']) for p in stu}
                if Ll.shape[1:] != gt.shape or any(v.shape[1:] != gt.shape for v in lp.values()):
                    raise SystemExit('⛔ G-gt: %s' % s)
                o, ok = eval_tile(Pc, Ll, gt, lp, taus, {'FS': opts['FS'], 'LFS': opts['LFS']}, bg, nc)
                pix_ok &= ok
                for k_, v in o.items():
                    acc.setdefault(k_, []).append(v)
            arr = {k_: np.stack(v) for k_, v in acc.items()}
            arr['FS'] = arr['FS_%d' % opts['FS_best']]
            arr['LFS'] = arr['LFS_%d' % opts['LFS_best']]
            # ---- gates against Stage B
            nev = len(ev)
            gB = dict(P_A=bool(np.array_equal(arr['P_A'], pub['P_A'][:nev])),
                      P_C=bool(np.array_equal(arr['P_C'], pub['P_C_%d' % n][:nev])))
            lb_now = sb.land_of(arr['L_B'].sum(0), real)
            lb_rec = sb.land_of(Lz['L_B'][:nev].sum(0), real)
            same = float(np.mean([np.array_equal(x, y) for x, y in zip(arr['L_B'], Lz['L_B'][:nev])]))
            log('  %s draw %d n%d gates: P_A %s P_C %s (exact); L_B %.3f vs Stage B %.3f (%.0f%% of tiles identical); '
                'per-pixel L_B %s' % (a.dataset, d, n, gB['P_A'], gB['P_C'], lb_now, lb_rec, 100 * same, pix_ok))
            if not (gB['P_A'] and gB['P_C']):
                raise SystemExit('⛔ G-B: the published arms do not reproduce Stage B')
            if abs(lb_now - lb_rec) > L_TOL:
                raise SystemExit('⛔ G-L: learned prompts give %.3f, Stage B recorded %.3f' % (lb_now, lb_rec))
            if not pix_ok:
                raise SystemExit('⛔ G-pix: the per-pixel L_B decision differs from the histogram path')
            lands = {k_: sb.land_of(arr[k_].sum(0), real) for k_ in ('P_C', 'L_B', 'SS', 'FS', 'LFS', 'ORC')}
            log('    %s draw %d n%d: ' % (a.dataset, d, n) + '  '.join('%s %.2f' % kv for kv in lands.items()))
            info = dict(alphas=dict(FS=opts['FS'][opts['FS_best']][0], LFS=opts['LFS'][opts['LFS_best']][0]),
                        objectives={k_: [o[3] for o in opts[k_]] for k_ in ('FS', 'LFS')},
                        gates=dict(G_B=gB, L_now=lb_now, L_rec=lb_rec, L_same_tiles=same, pix=pix_ok),
                        exact_s_per_tile=float(np.mean(sec)), fit_s=fit_s,
                        students={p: json.loads((out / ('stu_%s_d%d_n%d_%s.json' % (a.dataset, d, n, p))).read_text())
                                  for p in ('a', 'b', 'f')
                                  if (out / ('stu_%s_d%d_n%d_%s.json' % (a.dataset, d, n, p))).exists()},
                        real=real, bg=bg, nc=nc, classes=S['rec']['classes'], halves=[ha, hb])
            if a.limit:
                log('  smoke (%d tiles): exact %.2f s/tile, fusion fit %.0f s' % (len(ev), info['exact_s_per_tile'], fit_s))
                return
            np.savez_compressed(f, ev=np.array(ev), meta=json.dumps(info), **arr)
    log('SCORE %s DONE' % a.dataset)


# ============================================================================ ceiling (H0) and scorecard
def load_units(d):
    d = Path(d).expanduser()
    U = {}
    for ds in DATASETS:
        for n in BUDGETS:
            fs = [d / ('C_%s_d%d_n%d.npz' % (ds, k, n)) for k in DRAWS]
            if not all(f.is_file() for f in fs):
                continue
            draws = []
            for f in fs:
                z = dict(np.load(f))
                meta = json.loads(str(z.pop('meta')))
                draws.append(dict(pub=dict(ev=z.pop('ev')), meta=meta, **z))
            U.setdefault(ds, {})[n] = draws
    return U


def ceiling(d):
    """H0, peeking: with alpha chosen on the EVALUATION tiles, how much do learned prompts add to student fusion?"""
    d = Path(d).expanduser()
    res = {}
    for ds in DATASETS:
        f = d / ('C_%s_d%d_n%d.npz' % (ds, CEIL_DRAW, CEIL_N))
        if not f.is_file():
            continue
        z = np.load(f)
        real = json.loads(str(z['meta']))['real']
        best = {arm: max(sb.land_of(z['%s_%d' % (arm, j)].sum(0), real) for j in range(len(ALPHAS)))
                for arm in ('FS', 'LFS')}
        res[ds] = dict(FS=best['FS'], LFS=best['LFS'], room=best['LFS'] - best['FS'])
    ok = sum(v['room'] >= CEIL_BAR for v in res.values()) >= CEIL_K
    return res, ok


def cmd_ceiling(a):
    res, ok = ceiling(a.dir)
    lines = ['# Stage C, H0: the ceiling check (prereg/predict_prompt_stagec.md §5)', '',
             'Draw %d, n = %d, alpha chosen with hindsight on the evaluation tiles for both arms (peeking). '
             'Bar: LFS − FS ≥ +%.1f land-cover on ≥ %d of 5.' % (CEIL_DRAW, CEIL_N, CEIL_BAR, CEIL_K), '',
             '| dataset | FS (peek) | LFS (peek) | room |', '|---|---|---|---|']
    lines += ['| %s | %.2f | %.2f | %+.2f |' % (ds, v['FS'], v['LFS'], v['room']) for ds, v in res.items()]
    lines += ['', 'H0 %s (%d datasets present)' % ('✅ CEILING PASS: the full run proceeds' if ok else
                                                  '⛔ CEILING FAIL: C2 cannot pass; the full run is not made', len(res))]
    txt = '\n'.join(lines) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    print('CEILING PASS' if ok else 'CEILING FAIL')


def predictions(res):
    ds = [d for d in DATASETS if d in res]

    def ci_pos(x):
        return x is not None and x[1] > 0
    g = lambda n, k: {d: res[d].get(n, {}).get(k) for d in ds}  # noqa: E731
    fmt = lambda v: ', '.join('%s %s' % (d, ('%+.2f [%+.2f, %+.2f]' % x) if x else 'missing') for d, x in v.items())  # noqa: E731
    c1, c2, c3, c4 = g(25, 'LB_SS'), g(25, 'LFS_FS'), g(200, 'LFS_FS'), g(200, 'SS_LB')
    return [
        ('C1', '⭐', 'with 25 labelled tiles, learned prompts + τ beat a SegFormer-B2 student trained on the same 25: '
         'L_B − SS > 0 with its scene interval > 0 on ≥ 3 of 5', fmt(c1), sum(ci_pos(x) for x in c1.values()) >= 3),
        ('C2', '⭐', 'with 25 labelled tiles, learned prompts add to student fusion: LFS − FS > 0 with its interval > 0 '
         'on ≥ 3 of 5', fmt(c2), sum(ci_pos(x) for x in c2.values()) >= 3),
        ('C3', '', 'with 200 tiles they still add: LFS − FS > 0 with its interval > 0 on ≥ 3 of 5', fmt(c3),
         sum(ci_pos(x) for x in c3.values()) >= 3),
        ('C4', '', 'with 200 tiles the student alone is stronger than learned prompts: SS − L_B > 0 on ≥ 3 of 5', fmt(c4),
         sum(x is not None and x[0] > 0 for x in c4.values()) >= 3)]


def branch(ok):
    if ok['C1'] and ok['C2']:
        b = ['C1 ✅ C2 ✅: with 25 labelled tiles, learned prompts beat a student and add to student fusion. The method '
             'write-up follows (few-label learned concept prompts, and prompts + student fusion as the full recipe), after '
             'a fresh prior-art search.' + ('' if ok['C3'] else ' C3 ⛔: the claim is restricted to the few-label regime.')]
    elif ok['C1']:
        b = ['C1 ✅ C2 ⛔: at 25 tiles learned prompts beat a student alone but add nothing once a student is fused. The '
             'recommended recipe is student fusion with the published prompts; learned prompts are reported in the audit '
             '(where to spend labels), not as a method paper.']
    else:
        b = ['C1 ⛔: a student trained on the same 25 tiles already matches learned prompts. Learned prompts are not a '
             'method; they are reported in the audit, and the method direction is CLOSED.']
    b.append('C4 %s: %s' % ('✅' if ok['C4'] else '⛔', 'at 200 tiles a student alone is stronger, as recorded before.'
                            if ok['C4'] else 'at 200 tiles learned prompts match or beat a student alone on these tiles.'))
    return b


def cmd_card(a):
    U = load_units(a.dir)
    res = {}
    for ds, byn in U.items():
        r = {}
        for n, draws in byn.items():
            real = draws[0]['meta']['real']
            allc = list(range(draws[0]['meta']['nc']))
            A = lambda k: (lambda u: u[k])  # noqa: E731
            r[n] = dict(
                LB_SS=sb.diff_ci(ds, draws, A('L_B'), A('SS'), real),
                LFS_FS=sb.diff_ci(ds, draws, A('LFS'), A('FS'), real),
                SS_LB=sb.diff_ci(ds, draws, A('SS'), A('L_B'), real),
                FS_PC=sb.diff_ci(ds, draws, A('FS'), A('P_C'), real),
                LFS_LB=sb.diff_ci(ds, draws, A('LFS'), A('L_B'), real),
                SSx_SS=sb.diff_ci(ds, draws, A('SSx'), A('SS'), real),
                full_LFS_FS=sb.diff_ci(ds, draws, A('LFS'), A('FS'), allc),
                full_LB_SS=sb.diff_ci(ds, draws, A('L_B'), A('SS'), allc),
                land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in draws]))
                      for k in ('P_A', 'P_C', 'L_B', 'SS', 'SSx', 'FS', 'LFS', 'ORC')},
                alphas={k: [u['meta']['alphas'][k] for u in draws] for k in ('FS', 'LFS')},
                per_class=dict(LB_SS=sb.per_class(draws, A('L_B'), A('SS')),
                               LFS_FS=sb.per_class(draws, A('LFS'), A('FS'))),
                gates=[u['meta']['gates'] for u in draws],
                cost=dict(exact=float(np.mean([u['meta']['exact_s_per_tile'] for u in draws])),
                          fit=float(np.mean([u['meta']['fit_s'] for u in draws])),
                          student_s=float(np.mean([v['seconds'] for u in draws for v in u['meta']['students'].values()]))
                          if all(u['meta']['students'] for u in draws) else None,
                          student_mb=float(np.max([v['peak_mb'] for u in draws for v in u['meta']['students'].values()]))
                          if all(u['meta']['students'] for u in draws) else None),
                classes=draws[0]['meta']['classes'], real=real)
        res[ds] = r
    P = predictions(res)
    ok = {k: o for k, _, _, _, o in P}
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % x) if x else '—'  # noqa: E731
    L = ['# Learned concept prompts, Stage C: against a trained student (prereg/predict_prompt_stagec.md)', '',
         'Generated by `scripts/prompt_stagec.py score-card`. Land-cover (real-class) mIoU differences, mean of three '
         'recorded draws, 95%% scene-bootstrap intervals (draw-paired, %d resamples). L_B = learned prompts + τ; '
         'SS = SegFormer-B2 student on the same n tiles, alone; FS / LFS = published / learned SAM 3 scores fused with '
         'the cross-fitted students (α, w, τ fitted on the same n tiles); P_C = published prompts + both levers.'
         % sb.B_BOOT, '', '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, '✅' if o else '⛔') for k, st, p, m, o in P]
    L += ['', '**Branches:**', ''] + ['- ' + b for b in branch(ok)]
    for ds, r in res.items():
        L += ['', '## %s' % ds, '', '| n | P_C | L_B | SS | FS | LFS | L_B − SS | LFS − FS | full: LFS − FS | FS − P_C | '
              'LFS − L_B | α FS / LFS | ⛔ oracle (L_B or SS right) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for n in BUDGETS:
            if n not in r:
                continue
            c = r[n]
            la = c['land']
            L.append('| %d | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s | %s | %s | %s | %s / %s | %.2f |' % (
                n, la['P_C'], la['L_B'], la['SS'], la['FS'], la['LFS'], f(c['LB_SS']), f(c['LFS_FS']),
                f(c['full_LFS_FS']), f(c['FS_PC']), f(c['LFS_LB']), c['alphas']['FS'], c['alphas']['LFS'], la['ORC']))
        for n in (25, 200):
            if n not in r:
                continue
            pcl = r[n]['per_class']
            g = lambda v, i: ('%+.2f' % v[i]) if v is not None and v[i] is not None else '—'  # noqa: E731
            L += ['', 'Per-class IoU differences, n = %d (mean of three draws; * = catch-all):' % n, '',
                  '| class | L_B − SS | LFS − FS |', '|---|---|---|']
            for i, name in enumerate(r[n]['classes']):
                L.append('| %s%s | %s | %s |' % (name, '' if i in r[n]['real'] else '*', g(pcl['LB_SS'], i),
                                                 g(pcl['LFS_FS'], i)))
        co = [r[n]['cost'] for n in BUDGETS if n in r]
        st = [c['student_s'] for c in co if c['student_s']]
        L += ['', 'Cost: %s per student (2000 iterations, peak %s MB); %.2f s per tile scored; fusion fit %.0f s per unit.' % (
            ('%.1f min' % (np.mean(st) / 60)) if st else '—',
            ('%.0f' % max(c['student_mb'] for c in co if c['student_mb'])) if st else '—',
            np.mean([c['exact'] for c in co]), np.mean([c['fit'] for c in co]))]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per={ds: {str(n): v for n, v in r.items()} for ds, r in res.items()},
                                                predictions=[dict(id=k, star=s_, prediction=p, measured=m, ok=o)
                                                             for k, s_, p, m, o in P]), indent=1, default=str))


# ============================================================================ self-test (CPU)
def selftest(a):
    import torch
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    rng = np.random.default_rng(0)
    # cross-fitting split
    cn = ['t%03d' % i for i in range(25)]
    ha, hb = halves(cn, 1, 25)
    h5 = halves(cn[:5], 0, 5)
    check(not set(ha) & set(hb) and sorted(ha + hb) == cn and len(ha) == 12 and len(h5[0]) == 2 and len(h5[1]) == 3
          and halves(cn, 1, 25) == (ha, hb) and halves(cn, 2, 25) != (ha, hb),
          'cross-fitting halves: disjoint, cover the n tiles, deterministic, differ by draw (n = 5: 2 + 3)')
    check(len({student_seed(d, n, p) for d in DRAWS for n in BUDGETS for p in 'abf'}) == 27,
          'student seeds are distinct for every draw, budget and part')
    # the per-pixel decision equals the histogram path (G-pix), with a catch-all and with a sink
    for nc, bg in ((5, 0), (4, 4)):
        L = rng.uniform(0, 1, (nc, 40, 40)).astype(np.float32)
        gt = rng.integers(0, nc + 1, (40, 40))
        tau = rng.uniform(0, 0.6, nc)
        m = gt > 0
        L16 = L.astype(np.float16).astype(np.float32)[:, m].T
        dec = decide_tau(L16, tau, bg)
        ref = sb.conf_of(pc.hist_of(L, gt), tau, bg)
        check(np.array_equal(conf_labels(gt[m], dec, nc, ncp_of(nc, bg)), ref),
              'G-pix logic: per-pixel L_B decision = histogram confusion (nc %d, bg %d%s)' % (nc, bg,
                                                                                         ', sink' if bg >= nc else ''))
    # fusion fit: an informative student is chosen, an uninformative one is not; alpha = 0 is the levers' rule
    nc, bg, N = 4, 0, 6000
    G = rng.integers(1, nc + 1, N).astype(np.int32)
    Sx = rng.uniform(0, 1, (N, nc)).astype(np.float32)
    Sx[np.arange(N), G - 1] += rng.uniform(-0.3, 0.6, N)
    Sx = np.clip(Sx, 0, 1).astype(np.float16).astype(np.float32)
    good = np.log(np.full((N, nc), 0.05, np.float32))
    good[np.arange(N), G - 1] = np.log(0.85)
    flat = np.log(np.full((N, nc), 1.0 / nc, np.float32))
    o_g, b_g = fit_fusion(Sx, good, G, bg, nc)
    o_f, b_f = fit_fusion(Sx, flat, G, bg, nc)
    from student_distill import fit_rule
    w0, t0, ob0 = fit_rule(Sx, None, G, 0.0, bg, nc)
    check(o_g[b_g][0] > 0 and o_g[b_g][3] > o_g[0][3] + 5, 'fusion fit picks α > 0 for an informative student '
          '(α %s, objective %.1f → %.1f)' % (o_g[b_g][0], o_g[0][3], o_g[b_g][3]))
    check(o_f[b_f][0] == 0.0, 'fusion fit keeps α = 0 when the student carries nothing (ties keep the simpler rule)')
    check(np.allclose(o_g[0][1], w0) and np.allclose(o_g[0][2], t0) and abs(o_g[0][3] - ob0) < 1e-9,
          'the α = 0 option is exactly the levers refitted on the same pixels')
    # eval_tile: arms are consistent with each other
    h, w_ = 24, 24
    Pc = rng.uniform(0, 1, (nc, h, w_)).astype(np.float32)
    gt = rng.integers(0, nc + 1, (h, w_))
    lp = {p: np.log(np.full((nc, h, w_), 1.0 / nc, np.float32)) for p in 'abf'}
    lp['f'] = np.log(np.where(np.arange(nc)[:, None, None] == np.maximum(gt - 1, 0)[None], 0.9, 0.1 / 3)).astype(np.float32)
    taus = dict(pub=np.full(nc, 0.3), w_c=np.array([1.0, 1.2, 0.8, 1.0]), tau_c=np.full(nc, 0.25), tau_L=np.full(nc, 0.2))
    opts = {arm: [(al, np.ones(nc), np.full(nc, 0.2), 0.0) for al in ALPHAS] for arm in ('FS', 'LFS')}
    o, pok = eval_tile(Pc, Pc, gt, lp, taus, opts, bg, nc)
    ref_PC = sb.conf_of(pc.hist_of(Pc, gt, taus['w_c']), taus['tau_c'], bg)
    m = gt > 0
    check(pok and np.array_equal(o['P_C'], ref_PC) and np.array_equal(o['FS_0'], o['LFS_0'])
          and np.array_equal(o['FS_0'], o['L_B']) and np.trace(o['SS']) == int(m.sum())
          and all(v.sum() == int(m.sum()) for v in o.values()),
          'eval_tile: P_C = Stage B rule; FS = LFS when the scores agree; α = 0 with τ_L = L_B; a perfect student '
          'is right everywhere; every arm counts every labelled pixel')
    check(np.trace(o['ORC']) >= max(np.trace(o['L_B']), np.trace(o['SS'])),
          'the oracle (L_B or SS right) is at least as right as either')
    # grid alignment: a student prediction at the cache grid, subsampled by k, matches load_tile(k)
    from fair_eval import load_tile
    tmp = Path(tempfile.mkdtemp(prefix='promptc_'))
    try:
        z = dict(logits=rng.uniform(0, 1, (nc, 37, 51)).astype(np.float16), gt=rng.integers(0, nc + 1, (37, 51)).astype(np.uint8))
        np.savez(tmp / 't.npz', **z)
        for k in (1, 2, 4):
            L_, g_ = load_tile(tmp / 't.npz', k)
            fake = np.zeros((nc,) + z['gt'].shape)[:, ::k, ::k]
            check(fake.shape[1:] == g_.shape == L_.shape[1:], 'grid: student logits[:, ::%d, ::%d] align with '
                  'load_tile(k = %d) (odd sizes)' % (k, k, k))
        # the student wrapper: student_distill.train_student on images on disk (tiny arch, CPU)
        from PIL import Image
        files, items = {}, []
        for i in range(4):
            im = (rng.uniform(0, 255, (40, 40, 3))).astype(np.uint8)
            Image.fromarray(im).save(tmp / ('s%d.png' % i))
            g = np.where(im[..., 0] > 127, 2, 1).astype(np.uint8)
            np.savez(tmp / ('s%d.npz' % i), gt=g, logits=np.zeros((2, 40, 40), np.float16))
            files['s%d' % i] = tmp / ('s%d.npz' % i)
            items.append((tmp / ('s%d.png' % i), (lambda f: lambda: gt_label(f))(files['s%d' % i])))
        y = gt_label(files['s0'])
        check(set(np.unique(y)) <= {0, 1, 255}, 'student labels: class i+1 -> i, unlabelled -> 255 (ignored)')
        args = SimpleNamespace(arch='tiny', iters=30, batch=2, crop=32, lr=3e-3, accum=1, student_weights=None,
                               no_pretrained=True)
        from student_distill import train_student, predict_logp
        m1 = train_student(items, 2, args, 7, torch, lambda *x: None)
        m2 = train_student(items, 2, args, 7, torch, lambda *x: None)
        p1 = predict_logp(m1, tmp / 's0.png', torch, (40, 40))
        p2 = predict_logp(m2, tmp / 's0.png', torch, (40, 40))
        acc_ = float((p1.argmax(0) == y).mean())
        check(p1.shape == (2, 40, 40) and np.allclose(p1, p2) and acc_ > 0.6,
              'student training is deterministic for a seed and learns (CPU, tiny arch; train-tile accuracy %.2f)' % acc_)
        # scorer + ceiling on synthetic units
        for f in tmp.glob('*'):
            f.unlink()
        nc, bg = 4, 0
        ev = np.array(['potsdam_t%02d' % t for t in range(12)])

        def confs(level, seed):
            r_ = np.random.default_rng(seed)
            o_ = np.zeros((12, nc, nc), np.int64)
            for t in range(12):
                for c in range(nc):
                    o_[t, c, c] = 100 + level
                    o_[t, c, (c + 1) % nc] = 20 + r_.integers(0, 5)
            return o_
        for ds in DATASETS:
            for k in DRAWS:
                for n in BUDGETS:
                    arr = dict(P_A=confs(0, k), P_C=confs(5, k), L_B=confs(20, k), SS=confs(10 if n < 200 else 40, k),
                               SSx=confs(5, k), ORC=confs(50, k))
                    for j in range(len(ALPHAS)):
                        arr['FS_%d' % j] = confs(12 + j, k)
                        arr['LFS_%d' % j] = confs(22 + j if ds != 'dlrsd' else 12 + j, k)
                    arr['FS'], arr['LFS'] = arr['FS_2'], arr['LFS_2']
                    meta = dict(alphas=dict(FS=0.5, LFS=0.5), objectives={}, gates={}, exact_s_per_tile=0.6, fit_s=10.0,
                                students={p: dict(seconds=600.0, peak_mb=7000.0) for p in 'abf'}, real=[1, 2, 3], bg=0,
                                nc=nc, classes=['bg', 'a', 'b', 'c'], halves=[[], []])
                    np.savez_compressed(tmp / ('C_%s_d%d_n%d.npz' % (ds, k, n)), ev=ev, meta=json.dumps(meta), **arr)
        keep = dict(sb.SCENE)
        for ds in DATASETS:
            sb.SCENE[ds] = dict(scene_re=r'(t\d)')
        res_c, ok_c = ceiling(tmp)
        check(ok_c and len(res_c) == 5 and res_c['loveda']['room'] > 0.5 and abs(res_c['dlrsd']['room']) < 1e-9,
              'ceiling: hindsight α for both arms, room = best LFS − best FS (4 of 5 above the bar)')
        cmd_card(SimpleNamespace(dir=str(tmp), md=str(tmp / 'S.md'), json=str(tmp / 'S.json')))
        sb.SCENE.update(keep)
        txt = (tmp / 'S.md').read_text()
        row = lambda k: [ln for ln in txt.splitlines() if ln.startswith('| %s |' % k)][0]  # noqa: E731
        check(row('C1').rstrip().endswith('✅ |') and row('C2').rstrip().endswith('✅ |')
              and row('C4').rstrip().endswith('✅ |') and 'C1 ✅ C2 ✅' in txt and '| a | ' in txt,
              'scorer: C1 ✅ (prompts > student at 25), C2 ✅ (4 of 5 add), C4 ✅ (student stronger at 200), branch, '
              'per-class table')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    b1 = branch(dict(C1=True, C2=False, C3=False, C4=True))
    b2 = branch(dict(C1=False, C2=False, C3=False, C4=False))
    b3 = branch(dict(C1=True, C2=True, C3=False, C4=True))
    check('C1 ✅ C2 ⛔' in b1[0] and 'CLOSED' in b2[0] and 'few-label regime' in b3[0] and b2[1].startswith('C4 ⛔'),
          'branches: C2 ⛔ -> audit, C1 ⛔ -> closed, C3 ⛔ -> few-label claim only')
    print('PROMPT-STAGEC-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('students')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--img-cal', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--student-weights', required=True)
    p.add_argument('--draws', default=None)
    p.add_argument('--budgets', default=None)
    p.add_argument('--limit-iters', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sub.add_parser('score')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--promptb', required=True)
    p.add_argument('--draws', default=None)
    p.add_argument('--budgets', default=None)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sub.add_parser('ceiling')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p = sub.add_parser('score-card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    {'selftest': selftest, 'students': cmd_students, 'score': cmd_score, 'ceiling': cmd_ceiling,
     'score-card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
