"""Where fine-tuned SAM 3's pixels come from (prereg/predict_sam3ft_pixels.md). Descriptive, n = 25 and n = 5.

For every labelled pixel of the EV300 tiles, the published SegEarth-OV3 decision (published tau, from the recorded cache
scores: exactly arm P_A) and the fine-tuned decision (phase P1/P2's FT) are kept together, as a per-tile transition
count T[gt class, published decision, fine-tuned decision]. The phases saved only per-tile confusion matrices, which
give each model's totals but not which pixel moved where.

  n25  phase P1's fine-tune, reloaded from W_<ds>_d<d>_n25.pt (bf16), at its recorded tau. G-W: within 0.30 of the
       recorded FT (the ensemble control's tolerance).
  n5   the 5-tile weights were not kept: phase P2's unit is retrained with the same tiles, tile order, seed and recipe,
       tau refitted on the same 5 tiles. GPU training is not bit-reproducible, so the rerun is a second model; its
       difference to the record is reported (G-rerun, a reported check, not a stop).

    python scripts/sam3ft_pixels.py selftest                                                       # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_pixels.py run --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft --units n25,n5                          # GPU
    python scripts/sam3ft_pixels.py card --dir ~/fable_outputs/sam3ft --md results/sam3ft/SCORECARD_pixels.md \\
        --json results/sam3ft/sam3ft_pixels.json                                                       # CPU
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import sam3_finetune as ft    # noqa: E402

GW_TOL = 0.30                  # as prereg/predict_sam3ft_ensemble.md (G-W)
UNITS = ('n25', 'n5')
X_MAJ = 3                      # "on >= 3 of 5"


# ============================================================================ pure pieces
def decide_px(L, gt, tau, bg, nb=pc.NB):
    """Per-pixel decision of the segmentor's rule, identical to conf_of(hist_of(L, gt), tau, bg): scores rounded to
    float16, argmax, confidence binned into nb bins, kept if bin >= rint(tau * nb), else the catch-all / sink.
    Returns (decision, gt class) for the labelled pixels (gt > 0), in row-major order."""
    L16 = np.asarray(L).astype(np.float16).astype(np.float32)
    g = np.asarray(gt)
    m = g > 0
    S = L16[:, m].T
    pred = S.argmax(1)
    conf = S[np.arange(len(pred)), pred]
    b = np.clip((conf * nb).astype(np.int32), 0, nb - 1)
    edges = np.clip(np.rint(np.asarray(tau, float) * nb).astype(int), 0, nb)
    keep = (pred != bg) & (b >= edges[np.minimum(pred, len(edges) - 1)])
    return np.where(keep, pred, bg).astype(np.int64), g[m].astype(np.int64) - 1


def transitions(gcls, a, b, nc, ncp):
    """T[g, a, b]: pixels of true class g decided a by the published model and b by the fine-tuned one."""
    idx = (gcls * ncp + a) * ncp + b
    return np.bincount(idx, minlength=nc * ncp * ncp).reshape(nc, ncp, ncp).astype(np.int64)


def outcome(dec, g, bg):
    """0 correct, 1 wrong class, 2 discarded (catch-all / sink)."""
    return np.where(dec == g, 0, np.where(dec == bg, 2, 1))


def summarise(T, real, bg):
    """Shares from summed transitions. Land-cover pixels: 3 x 3 (published outcome x fine-tuned outcome).
    Catch-all pixels (where the catch-all is a ground-truth class): discarded / given a class, both models."""
    nc, ncp, _ = T.shape
    M = np.zeros((3, 3))
    for g in real:
        for a in range(ncp):
            for b in range(ncp):
                n = T[g, a, b]
                if n:
                    oa = 0 if a == g else (2 if a == bg else 1)
                    ob = 0 if b == g else (2 if b == bg else 1)
                    M[oa, ob] += n
    tot = M.sum()
    r = dict(land_px=float(tot), M=(M / max(tot, 1)).tolist())
    P = M / max(tot, 1) * 100
    r['pub'] = dict(correct=P[0].sum(), wrong=P[1].sum(), disc=P[2].sum())
    r['ft'] = dict(correct=P[:, 0].sum(), wrong=P[:, 1].sum(), disc=P[:, 2].sum())
    row = lambda i: M[i] / max(M[i].sum(), 1) * 100  # noqa: E731
    r['of_disc'] = dict(zip(('correct', 'wrong', 'disc'), row(2)))     # published discarded -> fine-tuned
    r['of_wrong'] = dict(zip(('correct', 'wrong', 'disc'), row(1)))
    r['of_correct'] = dict(zip(('correct', 'wrong', 'disc'), row(0)))
    r['disc_px'] = float(M[2].sum())
    r['gain'] = dict(disc_to_correct=P[2, 0], wrong_to_correct=P[1, 0], correct_to_wrong=-P[0, 1],
                     correct_to_disc=-P[0, 2])
    r['net_correct'] = float(P[:, 0].sum() - P[0].sum())
    new = P[1, 0] + P[2, 0]
    r['new_from_wrong'] = float(P[1, 0] / new * 100) if new > 0 else float('nan')
    if bg < nc:                                                         # a ground-truth catch-all exists
        c = T[bg]
        ctot = c.sum()
        r['catch'] = dict(px=float(ctot), pub_given=float(c[np.arange(ncp) != bg].sum() / max(ctot, 1) * 100),
                          ft_given=float(c[:, np.arange(ncp) != bg].sum() / max(ctot, 1) * 100),
                          disc_to_given=float(c[bg, np.arange(ncp) != bg].sum() / max(ctot, 1) * 100),
                          given_to_disc=float(c[np.arange(ncp) != bg, bg].sum() / max(ctot, 1) * 100))
    return r


# ============================================================================ GPU
def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    import sam3ft_ens as en
    out = Path(a.out).expanduser()
    logf = open(out / ('px_%s.txt' % a.dataset), 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(a.dataset, a.config)
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    first = True
    for tag in a.units.split(','):
        if tag not in UNITS:
            raise SystemExit('⛔ unknown unit %s' % tag)
        for d in [int(x) for x in a.draws.split(',')]:
            f = out / ('PX_%s_d%d_%s.npz' % (a.dataset, d, tag))
            if f.exists() and not a.limit:
                log('  %s draw %d %s: done before' % (a.dataset, d, tag))
                continue
            S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=d)
            G.check_cls(S)
            nc, bg, real = S['nc'], S['bg'], S['real']
            ncp = max(nc, bg + 1)
            kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
            tau_pub = np.full(nc, S['tau'])
            if first:
                ft.gate_init(G, S, img_ev, log, 'G-init')
                first = False
            zf = np.load(out / ('F_%s_d%d_%s.npz' % (a.dataset, d, tag)))
            mf = json.loads(str(zf['meta']))
            pub = np.load(ft.PBD / ('pub_%s_d%d.npz' % (a.dataset, d)))
            cn = sb.cal_subset(S, int(tag[1:]))
            if sorted(mf['cal']) != sorted(cn):
                raise SystemExit('⛔ G-sub: calibration tiles differ from the recorded unit')
            if not (list(zf['ev']) == list(pub['ev']) == list(S['ev300'])):
                raise SystemExit('⛔ G-sub: evaluation tiles differ from the recorded unit / Stage B')
            ev = S['ev300'][:a.limit] if a.limit else S['ev300']
            _, trained = ft.param_groups(G.sam, 0)
            snap = ft.snapshot(trained)
            info = None
            if tag == 'n25':
                W = torch.load(out / ('W_%s_d%d_n25.pt' % (a.dataset, d)), map_location='cpu')
                en.load_weights(trained, W)
                del W
                tau_F = np.asarray(mf['tau'], float)
            else:
                spec = ft.unit_spec('n5')
                cal_t = cn[:a.limit] if a.limit else cn
                torch.cuda.reset_peak_memory_stats()
                _, info = ft.train_ft(G, cal_t, lambda s: sb.img_of(s, img_cal),
                                      lambda s: load_tile(S['files_cal'][s], 1)[1], spec, seed=ft.sb_seed(d, 'n5'),
                                      log=log, steps=3 if a.limit else None)
                info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
                lo = info['loss']
                if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
                    ft.restore(trained, snap)
                    raise SystemExit('⛔ G-loss: the rerun did not learn (%s)' % lo)
                Hc = np.zeros((nc, nc, pc.NB), np.int64)
                for s in cal_t:
                    L, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
                    _, gt = load_tile(S['files_cal'][s], kc)
                    if L.shape[1:] != gt.shape:
                        raise SystemExit('⛔ G-gt: calibration tile %s scores %s, gt %s' % (s, L.shape, gt.shape))
                    Hc += pc.hist_of(L, gt)
                tau_F = pc.fit(Hc, bg)
            Ts, confF = [], []
            for i, s in enumerate(ev):
                Lp, gtp = load_tile(S['files_ev'][s], S['k'])
                L, _ = G.exact(sb.img_of(s, img_ev), S['grid'], None)
                _, gt = load_tile(S['files_ev'][s], S['k'])
                if L.shape[1:] != gt.shape or Lp.shape[1:] != gt.shape or not np.array_equal(gt, gtp):
                    raise SystemExit('⛔ G-gt: %s scores %s / cache %s, gt %s' % (s, L.shape, Lp.shape, gt.shape))
                da, g = decide_px(Lp, gt, tau_pub, bg)
                db, g2 = decide_px(L, gt, tau_F, bg)
                T = transitions(g, da, db, nc, ncp)
                # ---- G-pub: the published side equals the recorded arm P_A on this tile, exactly
                if not (np.array_equal(g, g2) and np.array_equal(T.sum(2), pub['P_A'][i])):
                    raise SystemExit('⛔ G-pub: %s tile %s: per-pixel published decisions differ from P_A' % (a.dataset, s))
                # ---- G-px: the fine-tuned side equals the histogram route of the phases, exactly
                cF = sb.conf_of(pc.hist_of(L, gt), tau_F, bg)
                if not np.array_equal(T.sum(1), cF):
                    raise SystemExit('⛔ G-px: %s tile %s: per-pixel fine-tuned decisions differ from the histogram'
                                     % (a.dataset, s))
                Ts.append(T)
                confF.append(cF)
            if not ft.restore(trained, snap):
                raise SystemExit('⛔ G-restore: weights did not come back')
            ft.gate_init(G, S, img_ev, log, 'G-restore')
            land_now = sb.land_of(np.sum(confF, 0), real)
            land_rec = sb.land_of(zf['FT_B'][:len(ev)].sum(0), real)
            if tag == 'n25':
                log('  %s d%d n25 G-W: reloaded %.2f vs recorded %.2f (limit %.2f)' % (a.dataset, d, land_now, land_rec,
                                                                                    GW_TOL))
                if abs(land_now - land_rec) > GW_TOL and not a.limit:
                    raise SystemExit('⛔ G-W: the reloaded fine-tune does not reproduce phase 1')
            else:
                log('  %s d%d n5 G-rerun (reported, not a stop): rerun %.2f vs recorded %.2f (%+.2f); tau %s vs %s'
                    % (a.dataset, d, land_now, land_rec, land_now - land_rec,
                       np.round(tau_F, 3).tolist(), np.round(mf['tau'], 3).tolist()))
            r = summarise(np.sum(Ts, 0), real, bg)
            log('    %s d%d %s: published discarded %.2f%% of land-cover px; of those, FT correct %.1f%%, wrong %.1f%%, '
                'still discarded %.1f%%; FT fixes %.1f%% of published-wrong; breaks %.1f%% of published-correct'
                % (a.dataset, d, tag, r['pub']['disc'], r['of_disc']['correct'], r['of_disc']['wrong'],
                   r['of_disc']['disc'], r['of_wrong']['correct'], 100 - r['of_correct']['correct']))
            if a.limit:
                log('  smoke ok')
                return
            np.savez_compressed(f, ev=np.array(ev), T=np.stack(Ts), FT=np.stack(confF), meta=json.dumps(dict(
                tau=list(map(float, tau_F)), tau_rec=mf['tau'], land=float(land_now), land_rec=float(land_rec),
                info=info, real=real, bg=bg, nc=nc, classes=S['rec']['classes'])))
    log('PIXELS %s DONE' % a.dataset)


# ============================================================================ scorecard (CPU)
def card_px(d_out):
    d_out = Path(d_out).expanduser()
    res = {}
    for ds in ft.DATASETS:
        for tag in UNITS:
            fs = [d_out / ('PX_%s_d%d_%s.npz' % (ds, k, tag)) for k in ft.DRAWS]
            if not all(f.is_file() for f in fs):
                continue
            Ts, per, metas = [], [], []
            for f in fs:
                z = np.load(f)
                m = json.loads(str(z['meta']))
                T = z['T'].sum(0)
                Ts.append(T)
                metas.append(m)
                per.append(summarise(T, m['real'], m['bg']))
            r = summarise(np.sum(Ts, 0), metas[0]['real'], metas[0]['bg'])
            r['draws'] = per
            r['land'] = [m['land'] for m in metas]
            r['land_rec'] = [m['land_rec'] for m in metas]
            res.setdefault(ds, {})[tag] = r
    P = []

    def verdict(tag, fn):
        v = [bool(fn(res[ds][tag])) for ds in ft.DATASETS if ds in res and tag in res[ds]]
        return bool(sum(v) >= X_MAJ) if len(v) == len(ft.DATASETS) else None
    P.append(('X1', '⭐', 'at 5 tiles most of fine-tuning\'s newly correct land-cover pixels were given a wrong class by '
              'the published model, not discarded: wrong→correct > discarded→correct on ≥ 3 of 5', 'n5',
              lambda r: r['gain']['wrong_to_correct'] > r['gain']['disc_to_correct']))
    P.append(('X2', '', 'the same at 25 tiles', 'n25',
              lambda r: r['gain']['wrong_to_correct'] > r['gain']['disc_to_correct']))
    P.append(('X3', '', 'at 5 tiles fine-tuning labels correctly fewer than half of the land-cover pixels the published '
              'model discarded, on ≥ 3 of 5', 'n5', lambda r: r['of_disc']['correct'] < 50.0))
    out = []
    for i, star, txt, tag, fn in P:
        meas = ', '.join('%s %s' % (ds, ('%.1f / %.1f' % (res[ds][tag]['gain']['wrong_to_correct'],
                                                           res[ds][tag]['gain']['disc_to_correct'])) if i != 'X3'
                                    else '%.1f%%' % res[ds][tag]['of_disc']['correct'])
                         for ds in ft.DATASETS if ds in res and tag in res[ds]) or 'missing'
        out.append((i, star, txt, meas, verdict(tag, fn)))
    return res, out


def cmd_card(a):
    res, P = card_px(a.dir)
    mk = lambda o: '⏳ pending' if o is None else ('✅' if o else '⛔')  # noqa: E731
    L = ['# Where fine-tuned SAM 3\'s pixels come from: scorecard (prereg/predict_sam3ft_pixels.md)', '',
         'Generated by `scripts/sam3ft_pixels.py card`. Descriptive. Every labelled pixel of the EV300 tiles (UAVid: 70 '
         'frames), three draws pooled. Published = SegEarth-OV3 at the published threshold (arm P_A, exactly). '
         'FT = SAM 3 fine-tuned on the n tiles: at 25 the recorded weights reloaded; at 5 a same-seed rerun (the '
         '5-tile weights were not kept). Outcomes of a land-cover pixel: correct, wrong class, discarded (sent to the '
         'catch-all, or DLRSD\'s unscored sink).', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (i, s, t, m, mk(o)) for i, s, t, m, o in P]
    L += ['', 'X1 / X2 measured as wrong→correct / discarded→correct, % of land-cover pixels.', '']
    for ds, byt in res.items():
        for tag, r in byt.items():
            L += ['## %s, %s' % (ds, tag), '',
                  'FT land-cover mIoU per draw: this run %s, recorded %s.' % (
                      ' / '.join('%.2f' % x for x in r['land']), ' / '.join('%.2f' % x for x in r['land_rec'])), '',
                  'Land-cover pixels (%.1f M), %% of all; rows = published outcome, columns = fine-tuned outcome:' %
                  (r['land_px'] / 1e6), '', '| published \\ FT | correct | wrong class | discarded | total |',
                  '|---|---|---|---|---|']
            M = np.asarray(r['M']) * 100
            for k, nm in enumerate(('correct', 'wrong class', 'discarded')):
                L.append('| %s | %.2f | %.2f | %.2f | %.2f |' % (nm, M[k, 0], M[k, 1], M[k, 2], M[k].sum()))
            L.append('| total | %.2f | %.2f | %.2f | 100 |' % tuple(M.sum(0)))
            g = r['gain']
            L += ['', '- Of the pixels the published model **discarded** (%.2f M): FT correct %.1f%%, wrong class %.1f%%, '
                  'still discarded %.1f%% (per draw: %s).' % (
                      r['disc_px'] / 1e6, r['of_disc']['correct'], r['of_disc']['wrong'], r['of_disc']['disc'],
                      ' / '.join('%.1f' % x['of_disc']['correct'] for x in r['draws'])),
                  '- Of the pixels it gave a **wrong class**: FT correct %.1f%%; of those it got **right**: FT keeps '
                  '%.1f%%, wrong class %.1f%%, discarded %.1f%%.' % (
                      r['of_wrong']['correct'], r['of_correct']['correct'], r['of_correct']['wrong'],
                      r['of_correct']['disc']),
                  '- Change in correct land-cover pixels %+.2f points = discarded→correct %+.2f, wrong→correct %+.2f, '
                  'correct→wrong %+.2f, correct→discarded %+.2f.' % (
                      r['net_correct'], g['disc_to_correct'], g['wrong_to_correct'], g['correct_to_wrong'],
                      g['correct_to_disc'])]
            if 'catch' in r:
                c = r['catch']
                L.append('- Catch-all pixels (%.1f M): given a land-cover class by published %.1f%%, by FT %.1f%% '
                         '(discarded→given %.1f%%, given→discarded %.1f%%).' % (
                             c['px'] / 1e6, c['pub_given'], c['ft_given'], c['disc_to_given'], c['given_to_disc']))
            L.append('')
    md = '\n'.join(L) + '\n'
    print(md)
    if a.md:
        Path(a.md).write_text(md)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=i, text=t, measured=m, ok=o)
                                                                      for i, _, t, m, o in P]), indent=1, default=float))


# ============================================================================ self-test (CPU)
def selftest(_a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    rng = np.random.default_rng(0)
    # 1. per-pixel decisions sum to the histogram route exactly (catch-all inside, and a DLRSD-style sink)
    for nc, bg in ((7, 0), (6, 5), (5, 5)):
        ncp = max(nc, bg + 1)
        good = True
        for t in range(6):
            L = rng.random((nc, 23, 31)).astype(np.float32)
            L[:, :2, :] = 0.145                                         # ties and a value on a bin edge
            gt = rng.integers(0, nc + 1, (23, 31))
            ta, tb = rng.uniform(0.1, 0.9, nc), rng.uniform(0.1, 0.9, nc)
            ta[0] = 0.145
            Lb = np.clip(L + rng.normal(0, 0.2, L.shape), 0, 1).astype(np.float32)
            da, g = decide_px(L, gt, ta, bg)
            db, _ = decide_px(Lb, gt, tb, bg)
            T = transitions(g, da, db, nc, ncp)
            good &= np.array_equal(T.sum(2), sb.conf_of(pc.hist_of(L, gt), ta, bg))
            good &= np.array_equal(T.sum(1), sb.conf_of(pc.hist_of(Lb, gt), tb, bg))
            good &= int(T.sum()) == int((gt > 0).sum())
        check(good, 'nc %d bg %d: per-pixel transitions sum to conf_of(hist_of) on both sides, exactly' % (nc, bg))
    # 2. summary arithmetic on a hand-made case: land classes 1, 2; catch-all 0
    T = np.zeros((3, 3, 3), np.int64)
    T[1, 0, 1] = 30            # discarded -> correct
    T[1, 0, 0] = 10            # discarded -> discarded
    T[1, 2, 1] = 20            # wrong -> correct
    T[2, 2, 2] = 35            # correct -> correct
    T[2, 2, 1] = 5             # correct -> wrong
    T[0, 0, 1] = 8             # catch-all discarded -> given
    T[0, 0, 0] = 2
    r = summarise(T, [1, 2], 0)
    check(abs(r['of_disc']['correct'] - 75.0) < 1e-9 and abs(r['of_disc']['disc'] - 25.0) < 1e-9 and
          abs(r['of_wrong']['correct'] - 100.0) < 1e-9 and abs(r['of_correct']['wrong'] - 12.5) < 1e-9,
          'summary shares (75 / 25 of discarded, 100 of wrong fixed, 12.5 of correct broken)')
    check(abs(r['net_correct'] - (30 + 20 - 5) / 100 * 100) < 1e-9 and abs(r['catch']['disc_to_given'] - 80.0) < 1e-9
          and abs(r['new_from_wrong'] - 40.0) < 1e-9, 'net change %+.1f = 30 + 20 − 5; catch-all 80%% newly given'
          % r['net_correct'])
    # 3. the card on fake units: verdicts pending without all datasets; computed with all
    import tempfile
    old = ft.DATASETS
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ft.DATASETS = ['a1', 'a2', 'a3', 'a4', 'a5']
        for j, ds in enumerate(ft.DATASETS[:4]):
            for k in ft.DRAWS:
                for tag in UNITS:
                    TT = np.stack([T] * 4)
                    if j < 3:                                           # wrong->correct larger on 3 datasets
                        TT[:, 1, 2, 1] = 40
                    meta = json.dumps(dict(real=[1, 2], bg=0, nc=3, land=50.0, land_rec=50.1, tau=[0.5] * 3))
                    np.savez(tdp / ('PX_%s_d%d_%s.npz' % (ds, k, tag)), ev=np.arange(4), T=TT, meta=meta)
        _, P = card_px(tdp)
        check(all(o is None for *_, o in P), 'a dataset missing: verdicts pending')
        for k in ft.DRAWS:
            for tag in UNITS:
                np.savez(tdp / ('PX_a5_d%d_%s.npz' % (k, tag)), ev=np.arange(4), T=np.stack([T] * 4),
                         meta=json.dumps(dict(real=[1, 2], bg=0, nc=3, land=50.0, land_rec=50.0, tau=[0.5] * 3)))
        _, P = card_px(tdp)
        v = {i: o for i, *_, o in P}
        check(v['X1'] is True and v['X2'] is True and v['X3'] is False, 'verdicts with 5 of 5: %s' % v)
        cmd_card(argparse.Namespace(dir=str(tdp), md=str(tdp / 'c.md'), json=str(tdp / 'c.json')))
        check('## a1, n25' in (tdp / 'c.md').read_text() and json.loads((tdp / 'c.json').read_text())['per'],
              'card writes markdown and JSON')
    ft.DATASETS = old
    print('SAM3FT-PIXELS-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-ev', required=True)
    p.add_argument('--img-cal')
    p.add_argument('--out', required=True)
    p.add_argument('--units', default='n25,n5')
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fair-dir', default=str(pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
