#!/usr/bin/env python3
"""Map-scale label propagation, phase 1 (prereg/predict_memory_prop1.md): in-area labels at 5 and 25 tiles.

Per dataset and draw, n labelled tiles L_n are drawn inside the evaluated split (L_5 the first 5 of L_25). Targets
A_n: unlabelled dataset tiles exactly one tile E/S/W/N of a labelled tile (the only distance with a measured gain in
phase 0). R_n: up to 200 tiles drawn from the rest of the map; whole-map confusions are C_A + (|rest| / |R|) C_R.
Arms: P (published), PR (propagated where claimed on A, P elsewhere), FT (SAM 3 fine-tuned on L_n, the recorded
recipe, tau refitted on L_n), FTPR (propagated where claimed on A, FT elsewhere). Scored on the recorded grid.

  python scripts/memory_prop1.py selftest
  cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/memory_prop1.py plan --dataset potsdam --config configs/cfg_potsdam.py --out O
  cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/memory_prop1.py prop --dataset potsdam --config ... --out O   # GPU
  cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/memory_prop1.py ft --dataset potsdam --config ... --out O     # GPU
  python scripts/memory_prop1.py card --dirs potsdam=O1,... --md results/memory_prop/SCORECARD_phase1.md --json ...
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_prop as mp  # noqa: E402

DRAWS = [0, 1, 2]
BUDGETS = [5, 25]
R_SIZE = 200
P_MIN = 0.999
SEL = {}


# ============================================================================ plan (pure)
def shift(box, di):
    x0, y0, x1, y1 = box
    dx, dy = mp.DIRS[di]
    w, h = x1 - x0, y1 - y0
    return (x0 + dx * w, y0 + dy * h, x1 + dx * w, y1 + dy * h)


def make_plan(boxes, ds, draws=DRAWS, budgets=BUDGETS, r_size=R_SIZE):
    """boxes {stem: (area, box)}. Per draw: L (nested), per budget A (targets), R (rest sample), weight, paths."""
    at = {(a, b): s for s, (a, b) in boxes.items()}
    stems = sorted(boxes)
    out = {}
    for d in draws:
        rng = np.random.default_rng([d, zlib.crc32(ds.encode())])
        L = [stems[i] for i in rng.choice(len(stems), size=max(budgets), replace=False)]
        paths = []                                         # every labelled tile at the largest budget, every direction
        for l in L:
            a, b = boxes[l]
            for di in mp.DIRS:
                t = at.get((a, shift(b, di)))
                if t is not None:
                    paths.append((l, t, di))
        per = {}
        for n in budgets:
            Ln = set(L[:n])
            A = sorted({t for l, t, _ in paths if l in Ln and t not in Ln})
            rest = sorted(set(stems) - Ln - set(A))
            r2 = np.random.default_rng([d, zlib.crc32(ds.encode()), n])
            R = sorted(rest[i] for i in r2.choice(len(rest), size=min(r_size, len(rest)), replace=False))
            per[n] = dict(L=L[:n], A=A, R=R, n_rest=len(rest), weight=len(rest) / max(len(R), 1),
                          paths=[p for p in paths if p[0] in Ln and p[1] not in Ln])
        out[d] = dict(L=L, paths=paths, per=per)
    return out


# ============================================================================ arms (pure)
def combine(props):
    """props: [(dec, conf)] for one target from several labelled neighbours. Per pixel the path with the largest
    max logit; claimed where that logit > 0. Returns (dec, claimed)."""
    if not props:
        return None, None
    conf = np.stack([c for _, c in props]).astype(np.float32)
    i = conf.argmax(0)
    dec = np.take_along_axis(np.stack([d for d, _ in props]), i[None], 0)[0]
    return dec.astype(np.int64), conf.max(0) > 0


def arms_of(gt, p, ft, dec, claimed, nc):
    """Confusions of P, PR, FT, FTPR on one tile (dec None: not a target, PR = P and FTPR = FT)."""
    C = lambda x: mp.confusion(gt, x, nc)  # noqa: E731
    out = dict(P=C(p))
    if ft is not None:
        out['FT'] = C(ft)
    if dec is None:
        out['PR'] = out['P']
        if ft is not None:
            out['FTPR'] = out['FT']
    else:
        out['PR'] = C(np.where(claimed, dec, p))
        if ft is not None:
            out['FTPR'] = C(np.where(claimed, dec, ft))
    return out


def gt_grid(raw, rzl, nc, grid):
    import context_pad as cp
    return cp.gt_from_raw(raw, rzl, nc)[::grid, ::grid]


# ============================================================================ GPU: propagation
def cmd_prop(a):
    sys.path.insert(0, os.getcwd())
    from PIL import Image
    import context_pad as cp
    import context_spill as cs
    import prompt_ceiling as pc
    out = Path(a.out).expanduser()
    plan = json.loads((out / 'plan.json').read_text())
    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    names = cp.class_names(a.config)
    nc = len(names)
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}').convert('RGB'))  # noqa: E731
    load_raw = lambda s: np.array(Image.open(ann_dir / f'{s}{aext}'))                # noqa: E731
    boxes = {s: (v[0], tuple(v[1])) for s, v in plan['boxes'].items()}
    th, tw = plan['tile']
    grid = plan['grid']
    by = {}
    for s, (ar, b) in boxes.items():
        by.setdefault(ar, []).append((s, b))
    areas = {n: mp.Area(n, t, th, tw, plan['layout']) for n, t in by.items()}
    tr = mp.build_tracker(Path(a.seg3).expanduser(), Path(a.ckpt).expanduser())
    track = mp.make_track(tr)
    bg = plan['bg']
    real = [c for c in range(nc) if c != bg]
    (out / 'prop').mkdir(exist_ok=True)
    self_C = np.zeros((nc, nc), np.int64)
    t0, nd = time.time(), 0
    for d in map(str, DRAWS):
        dst = out / 'prop' / f'd{d}.npz'
        if dst.exists():
            continue
        paths = plan['draws'][d]['paths'][:a.limit or None]
        res = {}
        for ar_name in sorted({boxes[l][0] for l, _, _ in paths}):
            ar = areas[ar_name]
            ar.load(load_img, load_raw)
            for l, t, di in [p for p in paths if boxes[p[0]][0] == ar_name]:
                fr = mp.path_boxes(boxes[l][1], di, steps=2)
                if mp.overlap(fr[0], fr[1]) * 2 != tw * th or mp.overlap(fr[0], fr[2]) or tuple(fr[2]) != tuple(boxes[t][1]):
                    raise SystemExit(f'⛔ G-geom: path {l} -> {t} ({di}) is not a half-overlap walk onto the target tile')
                crops = [ar.crop(f) for f in fr]
                a_gt = cp.gt_from_raw(crops[0][1], rzl, nc)
                cond = mp.cond_masks(a_gt, nc)
                o = track([c[0] for c in crops], cond, [0, 2])
                d0, _ = mp.decide(*o[0], bg)
                self_C += mp.confusion(a_gt, d0, nc)
                cls, lg = o[2]
                dec, _ = mp.decide(cls, lg, bg)
                conf = lg.max(0) if len(cls) else np.full(lg.shape[1:], -1.0, np.float32)
                res[f'{l}|{t}|{di}'] = (dec[::grid, ::grid].astype(np.uint8), conf[::grid, ::grid].astype(np.float16))
                nd += 1
            ar.unload()
            g = mp.miou(self_C, real)
            if g < mp.SELF_MIN:
                raise SystemExit(f'⛔ G-self: frame-0 reproduction {g:.2f} < {mp.SELF_MIN}')
        keys = list(res)
        np.savez_compressed(dst, keys=np.array(keys), dec=np.stack([res[k][0] for k in keys]),
                            conf=np.stack([res[k][1] for k in keys]))
        print(f'  draw {d}: {len(keys)} paths, G-self {mp.miou(self_C, real):.2f}, {(time.time() - t0) / 60:.1f} min', flush=True)
    (out / 'prop' / '_done').write_text(json.dumps(dict(self=mp.miou(self_C, real), paths=nd,
                                                        minutes=(time.time() - t0) / 60)))
    print('MEMPROP1 PROP DONE', flush=True)


# ============================================================================ GPU: fine-tune and scoring
def cmd_ft(a):
    import torch
    from PIL import Image
    import context_pad as cp
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as sf
    import sam3ft_scope as zs
    out = Path(a.out).expanduser()
    plan = json.loads((out / 'plan.json').read_text())
    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    nc, bg, grid = plan['nc'], plan['bg'], plan['grid']
    load_raw = lambda s: np.array(Image.open(ann_dir / f'{s}{aext}'))  # noqa: E731
    img_of = lambda s: sb.img_of(s, img_dir)                           # noqa: E731
    enc = lambda s: (lambda g: np.where(g < nc, g + 1, 0))(cp.gt_from_raw(load_raw(s), rzl, nc))  # noqa: E731
    G = sb.GPU(a.dataset, a.config)
    S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=0)
    G.check_cls(S)
    if S['nc'] != nc or S['bg'] != bg or S['grid'] != grid:
        raise SystemExit('⛔ G-sub: the record\'s classes / catch-all / grid differ from the plan')
    tau_pub = np.full(nc, S['tau'])
    img_ev = Path(a.img_ev).expanduser()
    sf.gate_init(G, S, img_ev, print, 'G-init')
    (out / 'ft').mkdir(exist_ok=True)

    def dec_of(path, tau):
        L, dt = G.exact(path, grid, None)
        return zs.decide_grid(L, tau, bg).reshape(L.shape[1:]), dt

    for d in map(str, DRAWS):
        dst = out / 'ft' / f'd{d}.npz'
        if dst.exists():
            print(f'  draw {d}: done before', flush=True)
            continue
        pd_ = plan['draws'][d]
        pz = np.load(out / 'prop' / f'd{d}.npz')
        prop = {str(k): (pz['dec'][i].astype(np.int64), pz['conf'][i]) for i, k in enumerate(pz['keys'])}
        need = sorted({t for n in BUDGETS for reg in ('A', 'R') for t in pd_['per'][str(n)][reg][:a.limit or None]})
        Pdec, GT = {}, {}
        for i, s in enumerate(need):
            Pdec[s], _ = dec_of(img_of(s), tau_pub)
            GT[s] = gt_grid(load_raw(s), rzl, nc, grid)
            if Pdec[s].shape != GT[s].shape:
                raise SystemExit(f'⛔ G-gt: {s} decision {Pdec[s].shape} vs ground truth {GT[s].shape}')
            if d == '0' and i < 3:                       # G-P: our grid rule equals the segmentor's own decision
                r = G.inference_model(G.model, str(img_of(s)))
                pred = r.pred_sem_seg.data[0].cpu().numpy()[::grid, ::grid]
                ag = float((pred == Pdec[s]).mean())
                print(f'  G-P {s}: grid rule vs segmentor decision agreement {ag:.6f}', flush=True)
                if ag < P_MIN:
                    raise SystemExit(f'⛔ G-P: {ag:.6f} < {P_MIN}')
        recs = []
        for n in BUDGETS:
            per = pd_['per'][str(n)]
            spec = sf.unit_spec(f'n{n}')
            _, trained = sf.param_groups(G.sam, spec['top'])
            snap = sf.snapshot(trained)
            torch.cuda.reset_peak_memory_stats()
            steps = 3 if a.limit else spec['steps']
            _, info = sf.train_ft(G, per['L'], img_of, enc, spec, seed=1000 * int(d) + n, log=print, steps=steps)
            info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            if not a.limit and not (len(info['loss']) >= 2 and info['loss'][-1] < info['loss'][0]):
                sf.restore(trained, snap)
                raise SystemExit(f'⛔ G-loss: the training loss did not fall ({info["loss"]})')
            Hc = np.zeros((nc, nc, pc.NB), np.int64)
            for s in per['L']:
                L, _ = G.exact(img_of(s), grid, None)
                g = enc(s)[::grid, ::grid]
                Hc += pc.hist_of(L, g)
            tau_F = pc.fit(Hc, bg)
            sec = []
            tg = {}
            for l, t, di in per['paths']:
                k = f'{l}|{t}|{di}'
                if k not in prop:
                    if a.limit:
                        continue
                    raise SystemExit(f'⛔ G-sub: no propagation stored for path {k}')
                tg.setdefault(t, []).append(prop[k])
            for region in ('A', 'R'):
                for s in per[region][:a.limit or None]:
                    ft, dt = dec_of(img_of(s), tau_F)
                    sec.append(dt)
                    dec, claimed = combine(tg.get(s, [])) if region == 'A' else (None, None)
                    if dec is not None and dec.shape != GT[s].shape:
                        raise SystemExit(f'⛔ G-gt: propagated {dec.shape} vs ground truth {GT[s].shape} on {s}')
                    C = arms_of(GT[s], Pdec[s], ft, dec, claimed, nc)
                    recs.append(dict(n=n, region=region, tile=s, area=plan['boxes'][s][0],
                                     claimed=float(claimed[GT[s] < nc].mean()) if dec is not None and (GT[s] < nc).any() else None,
                                     **{k: v.tolist() for k, v in C.items()}))
            ok = sf.restore(trained, snap)
            if not ok:
                raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
            sf.gate_init(G, S, img_ev, print, 'G-restore')
            print(f'  draw {d} n={n}: {len(per["A"])} targets, {len(per["R"])} rest tiles (weight {per["weight"]:.2f}); '
                  f'{info["s_per_step"]:.2f} s/step, {np.mean(sec):.2f} s/tile, peak {info["peak_mb"]:.0f} MB', flush=True)
            if a.limit:
                print('  smoke ok', flush=True)
                return
        (dst.with_suffix('.json')).write_text(json.dumps(dict(recs=recs, tau_pub=float(S['tau']))))
        np.savez_compressed(dst, ok=np.array([1]))
    (out / 'ft' / '_done').write_text('ok\n')
    print('MEMPROP1 FT DONE', flush=True)


def cmd_plan(a):
    from PIL import Image
    import context_pad as cp
    import context_spill as cs
    import prompt_ceiling as pc
    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    names = cp.class_names(a.config)
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}').convert('RGB'))  # noqa: E731
    th, tw = load_img(stems[0]).shape[:2]
    if a.layout:
        boxes, unplaced, _ = cs.load_layout(a.layout, stems, th, tw)
    else:
        boxes, unplaced = cp.boxes_for(stems, cp.choose_order(stems, load_img, print)), []
    S = pc.selection(a.dataset, a.fair_dir, a.alt_root, draw=0)
    pl = make_plan(boxes, a.dataset)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    js = dict(dataset=a.dataset, config=a.config, layout=bool(a.layout), tile=[th, tw], grid=int(S['grid']), nc=len(names),
              bg=int(S['bg']), classes=names, unplaced=unplaced, boxes={s: [v[0], list(v[1])] for s, v in boxes.items()},
              draws={str(d): dict(L=v['L'], paths=v['paths'],
                                  per={str(n): dict(L=p['L'], A=p['A'], R=p['R'], n_rest=p['n_rest'], weight=p['weight'],
                                                    paths=p['paths']) for n, p in v['per'].items()})
                     for d, v in pl.items()})
    (out / 'plan.json').write_text(json.dumps(js))
    for d, v in pl.items():
        print(f'  draw {d}: ' + '; '.join(f"n={n}: {len(p['A'])} targets, {len(p['paths'])} paths, rest {p['n_rest']} "
                                         f"(R {len(p['R'])})" for n, p in v['per'].items()), flush=True)
    print(f'  {len(boxes)} tiles placed, {len(unplaced)} unplaced; grid {S["grid"]}', flush=True)


# ============================================================================ scorecard
def pooled(recs, n, arm, region, nc):
    C = np.zeros((nc, nc))
    for r in recs:
        if r['n'] == n and (region == 'whole' or r['region'] == region):
            C += np.asarray(r[arm], float) * (r['w'] if region == 'whole' and r['region'] == 'R' else 1.0)
    return C


def boot(recs, n, ka, kb, region, keep, nc, reps=mp.B_RESAMPLES, seed=0):
    areas = sorted({r['area'] for r in recs})
    by = {x: [r for r in recs if r['area'] == x] for x in areas}

    def stat(sel):
        rr = [r for x in sel for r in by[x]]
        return mp.miou(pooled(rr, n, ka, region, nc), keep) - mp.miou(pooled(rr, n, kb, region, nc), keep)
    pt = stat(areas)
    rng = np.random.default_rng(seed)
    bs = [stat(list(rng.choice(areas, size=len(areas), replace=True))) for _ in range(reps)]
    bs = [b for b in bs if np.isfinite(b)]
    return [pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def load_recs(d):
    d = Path(d).expanduser()
    plan = json.loads((d / 'plan.json').read_text())
    recs = []
    for dr in map(str, DRAWS):
        js = json.loads((d / 'ft' / f'd{dr}.json').read_text())
        for r in js['recs']:
            r['w'] = plan['draws'][dr]['per'][str(r['n'])]['weight']
            r['draw'] = dr
            recs.append(r)
    return plan, recs


def score_ds(plan, recs):
    nc, bg = plan['nc'], plan['bg']
    real = [c for c in range(nc) if c != bg]
    allc = list(range(nc))
    S = dict(arms={}, ci={}, desc={})
    for n in BUDGETS:
        for region in ('A', 'whole'):
            for arm in ('P', 'PR', 'FT', 'FTPR'):
                C = pooled(recs, n, arm, region, nc)
                S['arms'][f'{arm}_{n}_{region}'] = dict(land=mp.miou(C, real), full=mp.miou(C, allc))
            for ka, kb in (('FTPR', 'FT'), ('PR', 'P'), ('PR', 'FT'), ('FT', 'P')):
                S['ci'][f'{ka}_{kb}_{n}_{region}'] = boot(recs, n, ka, kb, region, real, nc)
            S['ci'][f'FTPR_FT_{n}_{region}_full'] = boot(recs, n, 'FTPR', 'FT', region, allc, nc)
        A = [r for r in recs if r['n'] == n and r['region'] == 'A']
        cl = [r['claimed'] for r in A if r['claimed'] is not None]
        S['desc'][f'targets_{n}'] = len(A) / len(DRAWS)
        S['desc'][f'claimed_{n}'] = float(np.mean(cl)) if cl else None
        tot = len(plan['boxes'])
        S['desc'][f'map_share_{n}'] = float(np.mean([len(plan['draws'][d]['per'][str(n)]['A']) / tot for d in plan['draws']]))
    return S


def predictions(S):
    ds = list(S)
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'  # noqa: E731
    pos = lambda v: v[0] > 0 and v[1] > 0                    # noqa: E731
    P = []
    for pid, star, text, key in (
            ('M1', '⭐', 'propagation adds to the fine-tune where it acts: FTPR − FT on target tiles, n = 25', 'FTPR_FT_25_A'),
            ('M2', '', 'the same with 5 labelled tiles: FTPR − FT on target tiles, n = 5', 'FTPR_FT_5_A'),
            ('M3', '', 'a training-free use of 5 tiles: PR − P over the whole map, n = 5', 'PR_P_5_whole'),
            ('M4', '', 'it shows at map scale: FTPR − FT over the whole map, n = 25', 'FTPR_FT_25_whole')):
        P.append((pid, star, text + ' > 0, interval above 0, on ≥ 2 of 3', ', '.join(f"{d} {f(S[d]['ci'][key])}" for d in ds),
                  sum(pos(S[d]['ci'][key]) for d in ds) >= 2))
    safe = all(S[d]['ci'][f'FTPR_FT_{n}_A'][0] >= -1.0 and S[d]['ci'][f'FTPR_FT_{n}_A_full'][0] >= -1.0
               for d in ds for n in BUDGETS)
    P.append(('M5', '', 'safety: FTPR − FT on target tiles not below −1.0 at n = 5 or 25 on any dataset (land-cover and full)',
              ', '.join(f"{d} {S[d]['ci']['FTPR_FT_5_A'][0]:+.2f} / {S[d]['ci']['FTPR_FT_25_A'][0]:+.2f}" for d in ds), safe))
    return P


def branch(P):
    v = {p[0]: p[4] for p in P}
    if v['M1'] and v['M4']:
        return ('M1 ✅ M4 ✅: propagation is a training-free addition to the fine-tune in the mapped area; a paragraph in the '
                'equal-label paper; a phase 2 (with FTS, more budgets) needs its own pre-registration and, above a day, the '
                'user\'s approval.')
    if v['M1']:
        return 'M1 ✅ M4 ⛔: a local gain only, too diluted to matter at map scale; reported as such, no method claim.'
    return ('M1 ⛔: the fine-tune already carries what the memory carries next to a labelled tile; root-cause check, then '
            'reported as a measured negative.')


def cmd_card(a):
    S, plans = {}, {}
    for item in a.dirs.split(','):
        name, d = item.split('=')
        plans[name], recs = load_recs(d)
        S[name] = score_ds(plans[name], recs)
    P = predictions(S)
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'  # noqa: E731
    L = ['# Map-scale label propagation, phase 1 (in-area labels): scorecard (generated by `scripts/memory_prop1.py card`)', '',
         'Pre-registration: `prereg/predict_memory_prop1.md`. Land-cover mIoU (catch-all excluded) on the recorded grid; '
         'three draws pooled; intervals: 95% bootstrap over areas (1000 resamples), paired by tile. "target" = unlabelled '
         'tiles one tile E/S/W/N of a labelled tile; "whole" = targets + (rest / sample) × a 200-tile sample of the rest.',
         '', '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += [f'| {i} | {s} | {t} | {m} | {"✅" if ok else "⛔"} |' for i, s, t, m, ok in P]
    L += ['', f'**Branch (pre-registered):** {branch(P)}', '']
    for name, r in S.items():
        L += [f'## {name}', '', '| n | region | P | PR | FT | FTPR | FTPR − FT | PR − P | PR − FT | FT − P |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for n in BUDGETS:
            for region in ('A', 'whole'):
                ar = r['arms']
                L.append(f"| {n} | {'targets' if region == 'A' else 'whole map'} | " +
                         ' | '.join(f"{ar[f'{k}_{n}_{region}']['land']:.2f}" for k in ('P', 'PR', 'FT', 'FTPR')) + ' | ' +
                         ' | '.join(f(r['ci'][f'{x}_{n}_{region}']) for x in ('FTPR_FT', 'PR_P', 'PR_FT', 'FT_P')) + ' |')
        L += ['', 'Full mIoU on targets, FT / FTPR: ' + '; '.join(
            f"n={n} {r['arms'][f'FT_{n}_A']['full']:.2f} / {r['arms'][f'FTPR_{n}_A']['full']:.2f}" for n in BUDGETS),
              'Targets per draw / claimed share / share of the map: ' + '; '.join(
            f"n={n} {r['desc'][f'targets_{n}']:.0f} / {100 * (r['desc'][f'claimed_{n}'] or 0):.1f}% / "
            f"{100 * r['desc'][f'map_share_{n}']:.1f}%" for n in BUDGETS), '']
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(per=S, predictions=[dict(id=i, text=t, measured=m, ok=bool(ok))
                                                                for i, _, t, m, ok in P], branch=branch(P)), indent=1))
    print('\n'.join(L[:8 + len(P)]))


# ============================================================================ self-test (CPU)
def selftest():
    ok = True
    tw = th = 10
    boxes = {f'{a}_{i}_{j}': (a, (i * tw, j * th, (i + 1) * tw, (j + 1) * th)) for a in 'pq' for i in range(7) for j in range(6)}
    pl = make_plan(boxes, 'x', r_size=20)
    for d, v in pl.items():
        L = v['L']
        ok &= len(L) == 25 and len(set(L)) == 25 and v['per'][5]['L'] == L[:5]
        for n, p in v['per'].items():
            Ln = set(p['L'])
            ok &= not (Ln & set(p['A'])) and not (Ln & set(p['R'])) and not (set(p['A']) & set(p['R']))
            ok &= p['n_rest'] == len(boxes) - len(Ln) - len(p['A']) and len(p['R']) == min(20, p['n_rest'])
            for l, t, di in p['paths']:
                a1, b1 = boxes[l]
                a2, b2 = boxes[t]
                dx, dy = mp.DIRS[di]
                ok &= a1 == a2 and b2[0] - b1[0] == dx * tw and b2[1] - b1[1] == dy * th and l in Ln and t in p['A']
            # the targets are exactly the unlabelled edge-neighbours of labelled tiles, found by independent geometry
            nb = set()
            for l in Ln:
                a1, b1 = boxes[l]
                for s2, (a2, b2) in boxes.items():
                    ddx, ddy = b2[0] - b1[0], b2[1] - b1[1]
                    if a2 == a1 and (abs(ddx), abs(ddy)) in ((tw, 0), (0, th)) and b2[2] - b2[0] == tw:
                        nb.add(s2)
            ok &= len(p['A']) > 0 and set(p['A']) == nb - Ln
        ok &= set(v['per'][5]['A']) <= set(v['per'][25]['A']) | set(v['per'][25]['L'])
    ok &= make_plan(boxes, 'x', r_size=20)[1]['L'] == pl[1]['L'] and make_plan(boxes, 'y', r_size=20)[1]['L'] != pl[1]['L']
    # combine: per pixel the most confident path; claimed where its logit > 0
    d1, c1 = np.array([[1, 1, 2]]), np.array([[2.0, -1.0, 0.5]])
    d2, c2 = np.array([[0, 2, 0]]), np.array([[1.0, -0.5, 3.0]])
    dec, cl = combine([(d1, c1), (d2, c2)])
    ok &= dec.tolist() == [[1, 2, 0]] and cl.tolist() == [[True, False, True]]
    ok &= combine([]) == (None, None)
    # arms: PR overrides P only where claimed; on rest tiles PR == P and FTPR == FT
    gt = np.array([[0, 1, 2, 3]])
    p, ft = np.array([[2, 2, 2, 2]]), np.array([[0, 1, 1, 1]])
    dec, cl = np.array([[0, 0, 2, 0]]), np.array([[True, False, True, False]])
    A = arms_of(gt, p, ft, dec, cl, 4)
    ok &= np.array_equal(A['PR'], mp.confusion(gt, np.array([[0, 2, 2, 2]]), 4))
    ok &= np.array_equal(A['FTPR'], mp.confusion(gt, np.array([[0, 1, 2, 1]]), 4))
    B = arms_of(gt, p, ft, None, None, 4)
    ok &= np.array_equal(B['PR'], B['P']) and np.array_equal(B['FTPR'], B['FT'])
    # whole-map estimator: with R = all of the rest (weight 1) it equals the exact sum; weights scale R only
    nc = 3
    CA, CR = np.diag([4, 4, 4]), np.diag([1, 2, 3])
    recs = [dict(n=5, region='A', area='p', w=2.0, P=CA.tolist()), dict(n=5, region='R', area='p', w=2.0, P=CR.tolist())]
    ok &= np.array_equal(pooled(recs, 5, 'P', 'whole', nc), CA + 2 * CR) and np.array_equal(pooled(recs, 5, 'P', 'A', nc), CA)
    # bootstrap of identical arms is exactly 0
    recs = [dict(n=5, region=r, area=a, w=1.5, P=np.diag([3, 1, 2]).tolist(), FT=np.diag([3, 1, 2]).tolist())
            for a in 'pqr' for r in 'AR']
    ok &= boot(recs, 5, 'P', 'FT', 'whole', [0, 1], nc) == [0.0, 0.0, 0.0]
    # predictions on a fake world where FTPR adds on every dataset
    fake = {}
    rng = np.random.default_rng(3)
    for ds in 'xyz':
        rr = []
        for a in 'pqrs':
            for n in BUDGETS:
                for region in 'AR':
                    base = np.diag([6, 6, 6]) + rng.integers(0, 2, (3, 3))
                    up = base + (np.diag([3, 3, 0]) if region == 'A' else 0)
                    rr.append(dict(n=n, region=region, area=a, w=3.0, claimed=0.5, P=base.tolist(), FT=base.tolist(),
                                   PR=up.tolist(), FTPR=up.tolist()))
        plan = dict(nc=3, bg=2, boxes={str(i): 0 for i in range(10)},
                    draws={'0': {'per': {'5': {'A': [1]}, '25': {'A': [1, 2]}}}})
        fake[ds] = score_ds(plan, rr)
    P = predictions(fake)
    ok &= [p[4] for p in P] == [True, True, True, True, True]
    print('MEMPROP1-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    for c in ('plan', 'prop', 'ft'):
        p = sp.add_parser(c)
        p.add_argument('--dataset', required=True)
        p.add_argument('--config', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--layout', default=None)
        p.add_argument('--fair-dir', default=None)
        p.add_argument('--alt-root', default='~/outputs/resolve_hist')
        p.add_argument('--img-ev', default=None)
        p.add_argument('--limit', type=int, default=0)
        p.add_argument('--seg3', default='~/SegEarth-OV-3')
        p.add_argument('--ckpt', default='~/SegEarth-OV-3/weights/sam3/sam3.pt')
    c = sp.add_parser('card')
    c.add_argument('--dirs', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    if a.cmd != 'card' and a.fair_dir is None:
        import prompt_ceiling as pc
        a.fair_dir = str(pc.FAIR)
    dict(plan=cmd_plan, prop=cmd_prop, ft=cmd_ft, card=cmd_card)[a.cmd](a)


if __name__ == '__main__':
    main()
