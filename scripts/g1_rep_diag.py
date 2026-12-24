#!/usr/bin/env python
"""Root cause of the G1 stop at G-rep (19 Nov 2026, LoveDA draw 1, 25 tiles: fused 49.66 vs Stage C 52.48, network
alone 51.59 vs 51.56). Descriptive, CPU only (the GPU belongs to the T10 re-open); nothing here is a prediction.

Hypothesis from the logs: the retrained networks reproduce Stage C, the fusion objective too (per alpha within 0.03),
but alpha 0.25 and 0.5 are tied (Stage C 54.67 / 54.70 -> 0.5; now 54.69 / 54.68 -> 0.25), and the flip of alpha
alone moves the evaluation score by ~2.8.

Test, on the retrained networks of that cell (label_curve.py's own code paths, networks on the CPU in fp32):
  R0 gate   the refitted objective per alpha equals the logged one within 0.05 (CPU fp32 vs GPU bf16)
  R1 gate   the fused score at the chosen alpha equals the logged 49.66 within 0.3
  R2        the fused score at alpha 0.5 (Stage C's choice) is within 1.0 (G-rep's tolerance) of Stage C's 52.48
  plus the fused score at every alpha, and, from the run log, the objective margin best - runner-up of every G1 cell.

    python scripts/g1_rep_diag.py selftest
    python scripts/g1_rep_diag.py run --json results/label_curve/g1_rep_diag.json
    python scripts/g1_rep_diag.py margins --log ~/logs/revision_gpu.log
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path('~/fable_outputs/label_curve').expanduser()
IMG = '/home/priyanshu/SegEarth-OV-3/data/LoveDA/img_dir/val'
LOGGED_OBJ = [52.91, 54.69, 54.68, 54.68, 53.70, 52.12]
LOGGED_FS, STAGEC_FS, STAGEC_ALPHA = 49.66, 52.48, 0.5
RX = re.compile(r'curve (\w+) draw (\d) n(\d+) fit: alpha ([\d.]+), objective ([\d. ]+)')


def margins(text):
    """Every G1 fit line -> (dataset, draw, n, alpha, best - runner-up objective)."""
    rows = []
    for m in RX.finditer(text):
        ob = sorted((float(x) for x in m.group(5).split()), reverse=True)
        rows.append((m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4)), round(ob[0] - ob[1], 2)))
    return rows


def cmd_margins(a):
    rows = margins(Path(a.log).expanduser().read_text(errors='replace'))
    seen = {}
    for r in rows:
        seen[r[:3]] = r                                      # last fit of a cell wins (reruns)
    rows = sorted(seen.values())
    close = [r for r in rows if r[4] <= 0.05]
    print('G1 fits: %d cells; best - runner-up objective <= 0.05 on %d: %s' % (
        len(rows), len(close), ', '.join('%s d%d n%d (%.2f)' % (r[0], r[1], r[2], r[4]) for r in close)))
    return rows


def cmd_run(a):
    import torch
    torch.set_num_threads(a.threads)
    import label_curve as lc
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import prompt_stagec as sc
    import fusion_ext as fe
    from fair_eval import load_tile
    from student_distill import build_model, predict_logp

    def load_cpu(path, nc, torch_):
        m = build_model(nc, sc.STUDENT['arch'], torch_, pretrained=False)
        m.load_state_dict(torch_.load(path, map_location='cpu'))
        return m.eval()
    ds, d, n = 'loveda', 1, 25
    S = lc.sel('curve', ds, d)
    nc, bg, real = S['nc'], S['bg'], S['real']
    ev = list(S['ev300'])
    lev = np.load(OUT / ('lev_%s_d%d.npz' % (ds, d)))
    par = json.loads(str(lev['meta']))['params'][str(n)]
    cn = lc.subset('curve', S, n)
    if sorted(par['cal']) != sorted(cn):
        raise SystemExit('labelled tiles differ from the lever fit')
    ha, _ = sc.halves(cn, d, n)
    stu = {p: load_cpu(OUT / ('stu_G_%s_d%d_n%d_%s.pt' % (ds, d, n, p)), nc, torch) for p in ('a', 'b', 'f')}
    t0 = time.time()
    P3, _, Lp, Gs = fe.cal_pixels(S, None, cn, ha, stu, IMG, d, n, torch, a.limit)
    opts, best = sc.fit_fusion(P3, Lp, Gs, bg, nc)
    obj = [o[3] for o in opts]
    print('fit (%.0f s): alpha %s, objective %s' % (time.time() - t0, opts[best][0], ' '.join('%.2f' % x for x in obj)))
    r0 = bool(a.limit) or max(abs(x - y) for x, y in zip(obj, LOGGED_OBJ)) <= 0.05
    acc = {i: [] for i in range(len(opts))}
    ss = []
    tiles = ev[:a.limit] if a.limit else ev
    for j, s in enumerate(tiles):
        A, gt = load_tile(S['files_ev'][s], S['k'])
        m = gt > 0
        g1 = gt[m].astype(np.int64)
        full = np.load(S['files_ev'][s])['gt'].shape
        lps = {p: predict_logp(stu[p], sb.img_of(s, IMG), torch, full)[:, ::S['k'], ::S['k']] for p in ('a', 'b', 'f')}
        lpx = np.log(np.maximum((np.exp(lps['a'][:, m].T) + np.exp(lps['b'][:, m].T)) / 2, 1e-12)).astype(np.float32)
        A16 = A.astype(np.float16).astype(np.float32)[:, m].T
        for i, o in enumerate(opts):
            acc[i].append(sc.fused_conf(A16, lpx, g1, o, bg, nc))
        ss.append(sc.conf_labels(g1, np.argmax(lps['f'][:, m].T, 1), nc, sc.ncp_of(nc, bg)))
        if (j + 1) % 25 == 0:
            print('  %d / %d tiles  (%.0f s)' % (j + 1, len(tiles), time.time() - t0), flush=True)
    fs = {opts[i][0]: sb.land_of(np.stack(v).sum(0), real) for i, v in acc.items()}
    ssv = sb.land_of(np.stack(ss).sum(0), real)
    z = np.load(Path('~/outputs/promptc').expanduser() / ('C_%s_d%d_n%d.npz' % (ds, d, n)))
    was = sb.land_of(z['FS'][:len(tiles)].sum(0), real)
    chosen = fs[opts[best][0]]
    r1 = bool(a.limit) or abs(chosen - LOGGED_FS) <= 0.3
    r2 = abs(fs[STAGEC_ALPHA] - was) <= lc.REP_TOL
    print('fused land-cover by alpha: %s' % '  '.join('%s: %.2f' % (k, v) for k, v in fs.items()))
    print('network alone %.2f (logged 51.59, Stage C 51.56); Stage C fused on these tiles %.2f' % (ssv, was))
    print('R0 objective reproduces the GPU fit: %s' % ('ok' if r0 else 'FAIL'))
    print('R1 chosen alpha %s gives %.2f (logged %.2f): %s' % (opts[best][0], chosen, LOGGED_FS, 'ok' if r1 else 'FAIL'))
    print('R2 alpha %.2f gives %.2f vs Stage C %.2f (|diff| %.2f, tolerance %.1f): %s' % (
        STAGEC_ALPHA, fs[STAGEC_ALPHA], was, abs(fs[STAGEC_ALPHA] - was), lc.REP_TOL, 'within' if r2 else 'NOT within'))
    res = dict(cell=[ds, d, n], tiles=len(tiles), objective=obj, logged_objective=LOGGED_OBJ, alpha_chosen=opts[best][0],
               fused_by_alpha=fs, network_alone=ssv, stagec_fused=was, stagec_alpha=STAGEC_ALPHA,
               R0=r0, R1=r1, R2=r2, device='cpu fp32 (run: cuda bf16 autocast)',
               margins=[list(r) for r in cmd_margins(argparse.Namespace(log=a.log))])
    if a.json and not a.limit:
        Path(a.json).write_text(json.dumps(res, indent=1))
        print('wrote', a.json)
    print('G1-REP-DIAG DONE' if (r0 and r1) else 'G1-REP-DIAG GATE FAILED (the CPU path does not reproduce the run)')


def selftest(_a):
    t = ('  curve loveda draw 1 n25 fit: alpha 0.25, objective 52.91 54.69 54.68 54.68 53.70 52.12\n'
         '  curve potsdam draw 0 n10 fit: alpha 0.0, objective 60.00 59.00 58.00 57.00 56.00 55.00\n'
         '  curve loveda draw 1 n25 fit: alpha 0.5, objective 52.91 54.60 54.70 54.68 53.70 52.12\n')
    r = margins(t)
    assert r[0] == ('loveda', 1, 25, 0.25, 0.01) and r[1][4] == 1.0, r
    assert len(r) == 3 and r[2][4] == 0.02
    print('G1-REP-DIAG-SELFTEST PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    q = sp.add_parser('run')
    q.add_argument('--json', default='')
    q.add_argument('--limit', type=int, default=0)
    q.add_argument('--threads', type=int, default=12)
    q.add_argument('--log', default='~/logs/revision_gpu.log')
    g = sp.add_parser('margins')
    g.add_argument('--log', default='~/logs/revision_gpu.log')
    a = ap.parse_args()
    dict(selftest=selftest, run=cmd_run, margins=cmd_margins)[a.cmd](a)
