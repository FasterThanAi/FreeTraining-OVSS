#!/usr/bin/env python3
"""Does the specification still matter once SAM 3 is fine-tuned? (prereg/predict_spec_ft.md)

Two vocabularies per cell, everything else identical (tiles, draws, seeds, steps, recipe, tau refit, scoring):
  UAVid (its published class definitions, configs/definition_terms.json):
    P  the published words (the record)           D  published words + the definition's included nouns (OR)
  Legend swap (LoveDA, Potsdam, Vaihingen; two merges each, legend_swap.MERGES):
    NAME  the merged class queried by its new name    DEF  the merged class queried by its members' words
For each vocabulary: the zero-label arm (published tau), and SAM 3 fine-tuned on n labelled tiles with that vocabulary
(sam3_finetune.train_ft, unchanged), tau refitted on the same tiles. UAVid also runs the never-labelled unit (n = 200,
road and vegetation never labelled) with both vocabularies.

  python scripts/spec_ft.py selftest
  python scripts/spec_ft.py prepare --out O                     # vocabulary files + derived configs (CPU)
  cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/spec_ft.py run --cell uavid --out O --img-ev EV --img-cal CAL
  python scripts/spec_ft.py card --out O --md results/spec_ft/SCORECARD.md --json results/spec_ft/spec_ft.json
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
SEG3 = Path('~/SegEarth-OV-3').expanduser()
TERMS = REPO / 'configs' / 'definition_terms.json'
DRAWS = [0, 1, 2]
GATE_ZERO = 0.05           # zero-label arms vs their records (land-cover mIoU)
GATE_REP = 1.0             # UAVid FT with the published words vs the recorded FT, per draw
MERGES = {'loveda': [('vegetation', ['forest', 'agricultural']), ('built-up area', ['building', 'road'])],
          'potsdam': [('vegetation', ['grass', 'tree']), ('built-up area', ['building', 'road'])],
          'vaihingen': [('vegetation', ['grass', 'tree']), ('built-up area', ['building', 'road'])]}
SWAP_STRIDE = {'loveda': 8, 'potsdam': 4, 'vaihingen': 4}
CFG = {'uavid': 'cfg_uavid.py', 'loveda': 'cfg_loveda.py', 'potsdam': 'cfg_potsdam.py', 'vaihingen': 'cfg_vaihingen.py'}


def slug(s):
    return s.replace(' ', '_').replace('-', '_')


# ============================================================================ vocabularies (pure)
def read_cls(path):
    return [[w.strip() for w in line.split(',') if w.strip()] for line in Path(path).read_text().splitlines() if line.strip()]


def uavid_vocab(published, terms):
    """published: lines of cls_uavid.txt (lists). D = each class's published words + its definition's OR nouns."""
    names = [ws[0] for ws in published]
    T = terms['datasets']['uavid']['classes']
    if sorted(T) != sorted(names):
        raise SystemExit('⛔ definition terms classes differ from cls_uavid.txt')
    P = [list(ws) for ws in published]
    D = [list(ws) + [w for w in T[ws[0]]['or'] if w not in ws] for ws in published]
    for ws, c in zip(P, names):
        if T[c]['published'] != ws:
            raise SystemExit(f'⛔ {c}: published words {T[c]["published"]} in the terms differ from cls_uavid.txt {ws}')
    return dict(P=P, D=D)


def swap_vocab(published, name, members):
    """Merged legend: the merged class takes the first member's place, the second is removed (legend_swap.merge_map).
    NAME: the merged class's line is the new name; DEF: its line is both members' published words."""
    heads = [ws[0] for ws in published]
    i, j = heads.index(members[0]), heads.index(members[1])
    NAME, DEF = [], []
    for k, ws in enumerate(published):
        if k == j:
            continue
        if k == i:
            NAME.append([name])
            DEF.append(list(published[i]) + [w for w in published[j] if w not in published[i]])
        else:
            NAME.append(list(ws))
            DEF.append(list(ws))
    return dict(NAME=NAME, DEF=DEF)


def merge_map(nc, i, j):
    """Old class index -> new index (as legend_swap.merge_map): j joins i, indices above j shift down."""
    keep = [c for c in range(nc) if c != j]
    pos = {c: n for n, c in enumerate(keep)}
    return np.array([pos[i] if c == j else pos[c] for c in range(nc)])


def remap_enc(gt, mp):
    """Encoded gt (0 unlabelled, c + 1 class c) through an old -> new class map."""
    out = np.zeros_like(gt)
    m = gt > 0
    out[m] = mp[gt[m] - 1] + 1
    return out


def cells():
    out = [dict(cell='uavid', ds='uavid', kind='defs', arms=['P', 'D'], budgets=[5, 25], unseen=True)]
    for ds, ms in MERGES.items():
        for name, members in ms:
            out.append(dict(cell=f'{ds}__{slug(name)}', ds=ds, kind='swap', name=name, members=members,
                            arms=['NAME', 'DEF'], budgets=[25], unseen=False))
    return out


def write_vocab(out):
    """Vocabulary files and derived configs (mmengine _base_ = the dataset's config, classname_path replaced)."""
    out = Path(out).expanduser()
    (out / 'vocab').mkdir(parents=True, exist_ok=True)
    terms = json.loads(TERMS.read_text())
    plan = {}
    for c in cells():
        pub = read_cls(SEG3 / 'configs' / f'cls_{c["ds"]}.txt')
        V = uavid_vocab(pub, terms) if c['kind'] == 'defs' else swap_vocab(pub, c['name'], c['members'])
        extra = ''
        m = re.search(r'bg_idx\s*=\s*(\d+)', (SEG3 / 'configs' / CFG[c['ds']]).read_text())
        if m and c['kind'] == 'swap':           # the catch-all's index moves when a class before it is removed
            heads = [ws[0] for ws in pub]
            mp = merge_map(len(pub), heads.index(c['members'][0]), heads.index(c['members'][1]))
            extra = f', bg_idx={int(mp[int(m.group(1))])}'
        for arm, lines in V.items():
            f = out / 'vocab' / f'{c["cell"]}_{arm}.txt'
            f.write_text('\n'.join(','.join(ws) for ws in lines) + '\n')
            cfg = out / 'vocab' / f'{c["cell"]}_{arm}.py'
            cfg.write_text(f"_base_ = ['{SEG3 / 'configs' / CFG[c['ds']]}']\nmodel = dict(classname_path='{f}'{extra})\n")
            plan[f'{c["cell"]}_{arm}'] = dict(config=str(cfg), vocab=lines, n_words=sum(len(w) for w in lines))
    (out / 'vocab' / 'plan.json').write_text(json.dumps(plan, indent=1))
    return plan


# ============================================================================ metrics (pure)
def iou(C):
    C = np.asarray(C, float)
    nc = C.shape[-2]
    tp = C[..., np.arange(nc), np.arange(nc)]
    den = C.sum(-1) + C.sum(-2)[..., :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def miou(C, keep):
    return np.nanmean(iou(C)[..., keep], axis=-1)


def diff(draws_a, draws_b, Ws, keep):
    """Mean over draws of mIoU(a) - mIoU(b) (per-tile confusions, draw-paired scene weights W: B x T)."""
    est, bs = [], []
    for A, B, W in zip(draws_a, draws_b, Ws):
        da = miou(np.einsum('bt,tij->bij', W, A.astype(float)), keep) - miou(np.einsum('bt,tij->bij', W, B.astype(float)), keep)
        est.append(da[0])
        bs.append(da)
    b = np.mean(bs, 0)[1:]
    return [float(np.mean(est)), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]


# ============================================================================ GPU run
def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as sf
    out = Path(a.out).expanduser()
    plan = json.loads((out / 'vocab' / 'plan.json').read_text())
    cell = next(c for c in cells() if c['cell'] == a.cell)
    ds = cell['ds']
    img_ev, img_cal = Path(a.img_ev).expanduser(), Path(a.img_cal or a.img_ev).expanduser()
    (out / 'units').mkdir(parents=True, exist_ok=True)
    logf = open(out / f'log_{a.cell}.txt', 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    rec_ld = json.loads((REPO / 'results' / 'legend_swap' / f'{ds}.json').read_text()) if cell['kind'] == 'swap' else None
    rec_dq = json.loads((REPO / 'results' / 'definition_queries' / 'uavid.json').read_text()) if cell['kind'] == 'defs' else None
    want = a.units.split(',') if a.units else [str(n) for n in cell['budgets']] + (['U'] if cell['unseen'] else [])
    arms = [x for x in cell['arms'] if not a.arms or x in a.arms.split(',')]
    units = [(arm, n) for n in cell['budgets'] if str(n) in want for arm in arms]
    if cell['unseen'] and 'U' in want:
        units += [(arm, 'U') for arm in arms]
    by_arm = {}
    for arm, n in units:
        by_arm.setdefault(arm, []).append(n)
    for arm, ns in by_arm.items():
        key = f'{a.cell}_{arm}'
        todo = [(d, n) for d in DRAWS for n in ns if not (out / 'units' / f'{key}_d{d}_n{n}.npz').exists()]
        if not todo:
            log(f'  {key}: done before')
            continue
        G = sb.GPU(ds, plan[key]['config'])
        words = list(G.words)
        if [w for ws in plan[key]['vocab'] for w in ws] != words:
            raise SystemExit(f'⛔ G-vocab: the model\'s query words {words} differ from the vocabulary file')
        log(f'#### {key}: {len(words)} words over {int(G.qidx.max()) + 1} classes')
        for d in DRAWS:
            S = pc.selection(ds, a.fair_dir, a.alt_root, draw=d)
            nc0, bg0, real0 = S['nc'], S['bg'], S['real']
            if cell['kind'] == 'swap':
                heads = [str(c).lower() for c in S['rec']['classes']]
                i, j = heads.index(cell['members'][0]), heads.index(cell['members'][1])
                mp = merge_map(nc0, i, j)
                nc, bg = nc0 - 1, int(mp[bg0])
                real = sorted({int(mp[r]) for r in real0})
                merged = int(mp[i])
            else:
                mp, nc, bg, real, merged = np.arange(nc0), nc0, bg0, real0, None
            if int(G.qidx.max()) + 1 != nc or int(G.model.bg_idx) != bg or abs(float(G.model.prob_thd) - S['tau']) > 1e-9:
                raise SystemExit(f'⛔ G-cls: vocabulary classes {int(G.qidx.max()) + 1} / bg {G.model.bg_idx} / tau '
                                 f'{G.model.prob_thd}; expected {nc} / {bg} / {S["tau"]}')
            kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
            tau_pub = np.full(nc, S['tau'])
            ev = S['ev300']
            gt_ev = {s: remap_enc(load_tile(S['files_ev'][s], S['k'])[1], mp) for s in ev}
            # ---- zero-label arm and its gate (before any training); logits of 5 tiles kept for G-restore
            zf = out / 'units' / f'{key}_d{d}_zero.npz'
            ref5 = {}
            if True:                              # recomputed every pass: its logits are G-restore's reference
                confA, conf_s, sec = [], [], []
                s_gate = SWAP_STRIDE.get(ds, 8) // S['grid'] if cell['kind'] == 'swap' else 8 // S['grid']
                for t, s in enumerate(ev):
                    L, dt = G.exact(sb.img_of(s, img_ev), S['grid'], None)
                    sec.append(dt)
                    if t < 5:
                        ref5[s] = L
                    g = gt_ev[s]
                    if L.shape[1:] != g.shape:
                        raise SystemExit(f'⛔ G-gt: {s} scores {L.shape}, gt {g.shape}')
                    confA.append(sb.conf_of(pc.hist_of(L, g), tau_pub, bg))
                    if d == 0:
                        conf_s.append(sb.conf_of(pc.hist_of(L[:, ::s_gate, ::s_gate], g[::s_gate, ::s_gate]), tau_pub, bg))
                confA = np.stack(confA)
                zero = float(miou(confA.sum(0), real))
                # G-zero: the record of the same zero-label arm
                if d == 0:
                    z8 = float(miou(np.sum(conf_s, 0), real))
                    if cell['kind'] == 'swap':
                        c = next(c for c in rec_ld['cells'] if c['name'] == cell['name'])
                        ref = c['arms']['A_name' if arm == 'NAME' else 'A_def'][0]
                    else:
                        ref = rec_dq['arms']['P_A' if arm == 'P' else 'D']['land']
                    ok = abs(z8 - ref) <= GATE_ZERO
                    log(f'  {key} G-zero (draw 0, stride {s_gate * S["grid"]}): {z8:.2f} vs record {ref:.2f} {"✅" if ok else "⛔"}')
                    if not ok:
                        raise SystemExit('⛔ G-zero: the zero-label arm does not reproduce its record')
                if cell['kind'] == 'defs' and arm == 'P':
                    pub = np.load(Path('~/outputs/promptb').expanduser() / f'pub_uavid_d{d}.npz')
                    if list(pub['ev']) != list(ev) or not np.array_equal(pub['P_A'], confA):
                        raise SystemExit(f'⛔ G-zero: draw {d} published arm differs from the recorded P_A confusions')
                    log(f'  {key} G-zero draw {d}: published arm equals the recorded P_A confusions exactly ✅')
                np.savez_compressed(zf, ev=np.array(ev), A=confA, meta=json.dumps(dict(nc=nc, bg=bg, real=real, merged=merged,
                                                                                    s_per_tile=float(np.mean(sec)))))
                log(f'  {key} draw {d}: zero-label land-cover {zero:.2f} ({np.mean(sec):.2f} s/tile)')
            for n in ns:
                f = out / 'units' / f'{key}_d{d}_n{n}.npz'
                if f.exists():
                    continue
                tag = 'U' if n == 'U' else f'n{n}'
                spec = sf.unit_spec(tag)
                cn = sb.cal_subset(S, spec['n'])
                U = sb.unseen_classes(real) if spec['unseen'] else []
                skip = [q for q in range(len(words)) if int(G.qidx[q]) in U]
                _, trained = sf.param_groups(G.sam, spec['top'])
                snap = sf.snapshot(trained)
                torch.cuda.reset_peak_memory_stats()
                cache_gt = lambda s: remap_enc(load_tile(S['files_cal'][s], 1)[1], mp)  # noqa: E731
                steps = 3 if a.limit else spec['steps']
                _, info = sf.train_ft(G, cn, lambda s: sb.img_of(s, img_cal), cache_gt, spec,
                                      seed=sf.sb_seed(d, spec['sb_unit']), ignore=U, skip=skip, log=log, steps=steps)
                info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
                lo = info['loss']
                if not a.limit and not (len(lo) >= 2 and lo[-1] < lo[0]):
                    sf.restore(trained, snap)
                    raise SystemExit(f'⛔ G-loss: the training loss did not fall ({lo})')
                Hc = np.zeros((nc, nc, pc.NB), np.int64)
                for s in cn:
                    L, _ = G.exact(sb.img_of(s, img_cal), S['grid'], None)
                    g = remap_enc(load_tile(S['files_cal'][s], kc)[1], mp)
                    if L.shape[1:] != g.shape:
                        raise SystemExit(f'⛔ G-gt: calibration tile {s} scores {L.shape}, gt {g.shape}')
                    Hc += pc.hist_of(L, g)
                if U:
                    tau_F = pc.fit(sb.zero_rows(Hc, U), bg)
                    tau_F[U] = S['tau']
                else:
                    tau_F = pc.fit(Hc, bg)
                confB, confFA = [], []
                for s in (ev[:a.limit] if a.limit else ev):
                    L, _ = G.exact(sb.img_of(s, img_ev), S['grid'], None)
                    H = pc.hist_of(L, gt_ev[s])
                    confB.append(sb.conf_of(H, tau_F, bg))
                    confFA.append(sb.conf_of(H, tau_pub, bg))
                ok = sf.restore(trained, snap)
                if not ok:
                    raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
                mx = max(float(np.abs(G.exact(sb.img_of(s, img_ev), S['grid'], None)[0] - ref5[s]).max()) for s in ref5)
                log(f'  {key} G-restore: max |delta| over 5 tiles {mx:.4f} {"✅" if mx <= 1e-3 else "⛔"}')
                if mx > 1e-3:
                    raise SystemExit('⛔ G-restore: the restored model does not reproduce its own zero-label logits')
                ftB = float(miou(np.sum(confB, 0), real))
                log(f'  {key} draw {d} {tag}: FT {ftB:.2f} ({len(cn)} tiles, {steps} steps, {info["s_per_step"]:.2f} s/step, '
                    f'peak {info["peak_mb"]:.0f} MB)')
                if a.limit:
                    log('  smoke ok')
                    return
                if cell['kind'] == 'defs' and arm == 'P' and tag != 'U':        # G-rep: the recorded FT
                    rz = np.load(Path('~/fable_outputs/sam3ft').expanduser() / f'F_uavid_d{d}_{tag}.npz')
                    rec = float(miou(rz['FT_B'].sum(0), real))
                    okr = abs(ftB - rec) <= GATE_REP
                    log(f'  {key} G-rep draw {d} {tag}: {ftB:.2f} vs recorded FT {rec:.2f} {"✅" if okr else "⛔"}')
                    if not okr:
                        raise SystemExit('⛔ G-rep: the published-words fine-tune does not reproduce the record')
                np.savez_compressed(f, ev=np.array(ev[:len(confB)]), B=np.stack(confB), FA=np.stack(confFA),
                                    meta=json.dumps(dict(info=info, tau=list(map(float, tau_F)), cal=cn, unseen=U, nc=nc,
                                                         bg=bg, real=real, merged=merged, words=words)))
        del G
        torch.cuda.empty_cache()
    log(f'SPECFT {a.cell} DONE')


# ============================================================================ scorecard
def load_cell(out, c):
    import prompt_stageb as sb
    out = Path(out).expanduser()
    R = {}
    for arm in c['arms']:
        for d in DRAWS:
            z = np.load(out / 'units' / f'{c["cell"]}_{arm}_d{d}_zero.npz')
            R[(arm, 'zero', d)] = z['A']
            meta = json.loads(str(z['meta']))
            ev = [str(t) for t in z['ev']]
            for n in c['budgets'] + (['U'] if c['unseen'] else []):
                u = np.load(out / 'units' / f'{c["cell"]}_{arm}_d{d}_n{n}.npz')
                R[(arm, n, d)] = u['B']
                R[(arm, f'{n}A', d)] = u['FA']
                if n == 'U':
                    R[('U', d)] = json.loads(str(u['meta']))['unseen']
            R[('W', d)] = sb.boot_weights(sb.scene_keys(c['ds'], ev), d)
    return R, meta


def score(out):
    S = {}
    for c in cells():
        R, meta = load_cell(out, c)
        real = meta['real']
        Ws = [R[('W', d)] for d in DRAWS]
        a0, a1 = c['arms']
        r = dict(ds=c['ds'], kind=c['kind'], arms={}, ci={})
        keys = ['zero'] + c['budgets']
        for arm in c['arms']:
            for k in keys:
                r['arms'][f'{arm}_{k}'] = float(np.mean([miou(R[(arm, k, d)].sum(0), real) for d in DRAWS]))
        for k in keys:
            r['ci'][f'gap_{k}'] = diff([R[(a1, k, d)] for d in DRAWS], [R[(a0, k, d)] for d in DRAWS], Ws, real)
        for n in c['budgets']:
            r['ci'][f'ftgain_{a0}_{n}'] = diff([R[(a0, n, d)] for d in DRAWS], [R[(a0, 'zero', d)] for d in DRAWS], Ws, real)
            r['ci'][f'spec_vs_ft_{n}'] = diff([R[(a1, 'zero', d)] for d in DRAWS], [R[(a0, n, d)] for d in DRAWS], Ws, real)
            g0, gn = r['ci']['gap_zero'][0], r['ci'][f'gap_{n}'][0]
            r[f'retained_{n}'] = gn / g0 if abs(g0) > 1e-9 else None
            ft = r['ci'][f'ftgain_{a0}_{n}'][0]
            r[f'share_{n}'] = g0 / ft if abs(ft) > 1e-9 else None
        if c['unseen']:
            U = R[('U', 0)]
            seen = [x for x in real if x not in U]
            for arm in c['arms']:
                r['arms'][f'{arm}_U_never'] = float(np.mean([miou(R[(arm, 'U', d)].sum(0), U) for d in DRAWS]))
                r['arms'][f'{arm}_U_lab'] = float(np.mean([miou(R[(arm, 'U', d)].sum(0), seen) for d in DRAWS]))
                r['arms'][f'{arm}_zero_never'] = float(np.mean([miou(R[(arm, 'zero', d)].sum(0), U) for d in DRAWS]))
            r['ci']['U_never'] = diff([R[(a1, 'U', d)] for d in DRAWS], [R[(a0, 'U', d)] for d in DRAWS], Ws, U)
            r['ci']['U_lab'] = diff([R[(a1, 'U', d)] for d in DRAWS], [R[(a0, 'U', d)] for d in DRAWS], Ws, seen)
            r['ci']['zero_never'] = diff([R[(a1, 'zero', d)] for d in DRAWS], [R[(a0, 'zero', d)] for d in DRAWS], Ws, U)
            r['unseen'] = U
        S[c['cell']] = r
    return S


def predictions(S):
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'  # noqa: E731
    pos = lambda v: v[0] > 0 and v[1] > 0                    # noqa: E731
    sw = [k for k, r in S.items() if r['kind'] == 'swap']
    u = S['uavid']
    P = [('F1', '⭐', 'the specification still adds after fine-tuning (legend swap, 25 tiles): FT_def − FT_name > 0, interval above 0, on ≥ 4 of 6 cells',
          ', '.join(f"{k} {f(S[k]['ci']['gap_25'])}" for k in sw), sum(pos(S[k]['ci']['gap_25']) for k in sw) >= 4),
         ('F2', '⭐', 'the same with UAVid\'s published definitions, 25 frames: FT_D − FT_P > 0, interval above 0',
          f(u['ci']['gap_25']), pos(u['ci']['gap_25'])),
         ('F3', '', 'UAVid, 5 frames: FT_D − FT_P > 0, interval above 0', f(u['ci']['gap_5']), pos(u['ci']['gap_5'])),
         ('F4', '', 'fine-tuning absorbs part of the specification: the gap after fine-tuning is smaller than before it '
          '(gap_25 < gap_zero) on ≥ 5 of the 7 cells',
          ', '.join(f"{k} {S[k]['ci']['gap_25'][0]:+.2f} vs {S[k]['ci']['gap_zero'][0]:+.2f}" for k in S),
          sum(S[k]['ci']['gap_25'][0] < S[k]['ci']['gap_zero'][0] for k in S) >= 5),
         ('F5', '', 'definitions help never-labelled classes after fine-tuning (UAVid, 200 frames, road and vegetation never '
          'labelled): FT_D − FT_P on never-labelled mIoU > 0, interval above 0', f(u['ci']['U_never']), pos(u['ci']['U_never'])),
         ('F6', '', 'safety: in that unit the definitions cost the labelled classes at most 1.0 (FT_D − FT_P on labelled ≥ −1.0)',
          f(u['ci']['U_lab']), u['ci']['U_lab'][0] >= -1.0)]
    return P


def branch(P):
    v = {p[0]: p[4] for p in P}
    if v['F1'] and v['F2']:
        return ('F1 ✅ F2 ✅: the specification still adds once SAM 3 is fine-tuned. Write the definition, then fine-tune; a '
                'method claim ("specification-aware fine-tuning") needs the prior-art reading on prompt choice during '
                'fine-tuning first.')
    if v['F1'] or v['F2']:
        return ('One of F1 / F2 passes: the specification adds after fine-tuning on some legends only; reported per cell, no '
                'general claim.')
    return ('F1 ⛔ F2 ⛔: fine-tuning learns the legend by itself; the zero-label share of the fine-tune gain that a definition '
            'buys is reported, and training-free prompt-writing methods are positioned as substitutes for a few labelled tiles.')


def cmd_card(a):
    S = score(a.out)
    P = predictions(S)
    f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'  # noqa: E731
    L = ['# Does the specification still matter once SAM 3 is fine-tuned? Scorecard (generated by `scripts/spec_ft.py card`)', '',
         'Pre-registration: `prereg/predict_spec_ft.md`. Land-cover mIoU (catch-all excluded), mean of three draws, recorded '
         'EV300 tiles (UAVid 70 frames), recorded calibration subsets, seeds and recipe; intervals: 95% scene bootstrap, '
         'draw-paired. gap = specification arm − name arm (DEF − NAME, D − P).', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += [f'| {i} | {s} | {t} | {m} | {"✅" if ok else "⛔"} |' for i, s, t, m, ok in P]
    L += ['', f'**Branch (pre-registered):** {branch(P)}', '',
          '| cell | arms | zero labels: name / spec | gap, zero labels | FT(25): name / spec | gap after FT(25) | retained | '
          'spec at zero labels − FT name (25) | share of the FT gain a definition buys |',
          '|---|---|---|---|---|---|---|---|---|']
    for k, r in S.items():
        a0, a1 = ('P', 'D') if r['kind'] == 'defs' else ('NAME', 'DEF')
        L.append(f"| {k} | {a0}/{a1} | {r['arms'][f'{a0}_zero']:.2f} / {r['arms'][f'{a1}_zero']:.2f} | {f(r['ci']['gap_zero'])} | "
                 f"{r['arms'][f'{a0}_25']:.2f} / {r['arms'][f'{a1}_25']:.2f} | {f(r['ci']['gap_25'])} | "
                 f"{(r['retained_25'] if r['retained_25'] is not None else float('nan')):.2f} | {f(r['ci']['spec_vs_ft_25'])} | "
                 f"{(r['share_25'] if r['share_25'] is not None else float('nan')):.2f} |")
    u = S['uavid']
    L += ['', f"UAVid, 5 frames: FT_P {u['arms']['P_5']:.2f}, FT_D {u['arms']['D_5']:.2f}, gap {f(u['ci']['gap_5'])}; "
              f"retained {u['retained_5']:.2f}.",
          f"UAVid never-labelled unit (200 frames; never labelled: classes {u['unseen']}): never-labelled mIoU zero labels "
          f"P {u['arms']['P_zero_never']:.2f} / D {u['arms']['D_zero_never']:.2f}; after fine-tuning P {u['arms']['P_U_never']:.2f} / "
          f"D {u['arms']['D_U_never']:.2f} ({f(u['ci']['U_never'])}); labelled P {u['arms']['P_U_lab']:.2f} / "
          f"D {u['arms']['D_U_lab']:.2f} ({f(u['ci']['U_lab'])})."]
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(per=S, predictions=[dict(id=i, text=t, measured=m, ok=bool(ok)) for i, _, t, m, ok in P],
                                            branch=branch(P)), indent=1, default=float))
    print('\n'.join(L[:8 + len(P)]))


# ============================================================================ self-test (CPU)
def selftest():
    ok = True
    pub = [['background'], ['building', 'house'], ['road'], ['water'], ['barren', 'bareland', 'soil'], ['forest', 'tree'], ['agricultural']]
    V = swap_vocab(pub, 'vegetation', ['forest', 'agricultural'])
    ok &= V['NAME'] == [['background'], ['building', 'house'], ['road'], ['water'], ['barren', 'bareland', 'soil'], ['vegetation']]
    ok &= V['DEF'][5] == ['forest', 'tree', 'agricultural'] and len(V['DEF']) == 6
    V2 = swap_vocab(pub, 'built-up area', ['building', 'road'])
    ok &= V2['NAME'][1] == ['built-up area'] and V2['DEF'][1] == ['building', 'house', 'road'] and ['road'] not in V2['DEF']
    # merge map equals legend_swap's (the record's arithmetic)
    import legend_swap as ls
    for members in (['forest', 'agricultural'], ['building', 'road']):
        heads = [w[0] for w in pub]
        mp_ls = ls.merge_map(heads, 0, list(range(1, 7)), members)[0]
        ok &= np.array_equal(merge_map(7, heads.index(members[0]), heads.index(members[1])), mp_ls)
    mp = merge_map(7, 5, 6)
    g = np.array([[0, 1, 6, 7, 3]])
    ok &= remap_enc(g, mp).tolist() == [[0, 1, 6, 6, 3]]
    ok &= np.array_equal(remap_enc(g, mp), ls.remap_gt(g, mp))
    ok &= int(merge_map(6, 1, 0)[5]) == 4 and int(merge_map(6, 2, 3)[5]) == 4 and int(merge_map(7, 5, 6)[0]) == 0
    # UAVid definition vocabulary
    terms = json.loads(TERMS.read_text())
    upub = [[w] for w in ['background', 'building', 'road', 'car', 'tree', 'vegetation', 'human']]
    U = uavid_vocab(upub, terms)
    ok &= U['P'] == upub and U['D'][3][:2] == ['car', 'bus'] and U['D'][0] == ['background'] and len(U['D']) == 7
    ok &= all(U['D'][k][0] == upub[k][0] for k in range(7))
    # cells
    cs = cells()
    ok &= len(cs) == 7 and cs[0]['unseen'] and sum(c['kind'] == 'swap' for c in cs) == 6
    # metrics and the paired bootstrap
    C = np.array([[[5, 1, 0], [0, 4, 1], [1, 0, 6]]])
    ok &= abs(miou(C.sum(0), [0, 1, 2]) - np.mean([5 / 7, 4 / 6, 6 / 8]) * 100) < 1e-9
    W = np.ones((5, 1))
    ok &= diff([C], [C], [W], [0, 1]) == [0.0, 0.0, 0.0]
    better = C + np.array([[[2, 0, 0], [0, 2, 0], [0, 0, 0]]])
    ok &= diff([better], [C], [W], [0, 1])[0] > 0
    # predictions on fake cells: every gap positive, absorbed by FT
    fake = {}
    for k, kind in [('uavid', 'defs')] + [(f'c{i}', 'swap') for i in range(6)]:
        r = dict(kind=kind, ci={'gap_zero': [4.0, 2.0, 6.0], 'gap_25': [1.0, 0.5, 1.5], 'gap_5': [2.0, 1.0, 3.0],
                                'U_never': [3.0, 1.0, 5.0], 'U_lab': [0.2, -0.3, 0.6]}, arms={})
        fake[k] = r
    P = predictions(fake)
    ok &= [p[4] for p in P] == [True] * 6
    fake['uavid']['ci']['gap_25'] = [-0.5, -1.0, 0.1]
    ok &= predictions(fake)[1][4] is False
    for i in range(6):                         # F1 must read the gap AFTER fine-tuning, not the zero-label gap
        fake[f'c{i}']['ci']['gap_25'] = [-0.4, -1.0, 0.2]
    ok &= predictions(fake)[0][4] is False
    # the interval comes from the resamples only (row 0 of W is the identity and must not enter it)
    A2 = np.stack([np.diag([4, 4, 4]), np.array([[1, 3, 0], [0, 4, 0], [0, 0, 4]])])
    B2 = np.stack([np.diag([4, 4, 4]), np.diag([4, 4, 4])])
    W2 = np.array([[1.0, 1.0]] + [[2.0, 0.0]] * 9)
    d2 = diff([A2], [B2], [W2], [0, 1, 2])
    ok &= abs(d2[1]) < 1e-9 and abs(d2[2]) < 1e-9 and abs(d2[0]) > 1e-6
    print('SPECFT-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('prepare')
    p.add_argument('--out', required=True)
    r = sp.add_parser('run')
    r.add_argument('--cell', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--img-ev', required=True)
    r.add_argument('--img-cal')
    r.add_argument('--fair-dir', default=None)
    r.add_argument('--alt-root', default='~/outputs/resolve_hist')
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--units', default='')
    r.add_argument('--arms', default='')
    c = sp.add_parser('card')
    c.add_argument('--out', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    if a.cmd == 'prepare':
        for k, v in write_vocab(a.out).items():
            print(f'  {k}: {v["n_words"]} words')
        return
    if a.cmd == 'run':
        if a.fair_dir is None:
            import prompt_ceiling as pc
            a.fair_dir = str(pc.FAIR)
        cmd_run(a)
    else:
        cmd_card(a)


if __name__ == '__main__':
    main()
