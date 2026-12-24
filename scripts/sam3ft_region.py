"""Fine-tuned SAM 3 with labels from one LoveDA region (prereg/predict_sam3ft_region.md).

G3's design (scripts/label_curve.py region_sel / subset): labelled tiles from the (d+1)-th largest region of the
reassembled LoveDA layout, 300 evaluation tiles outside it, n = 25 and 200. Here SAM 3 is fine-tuned on those tiles
(scripts/sam3_finetune.py's recipe, objective and tau refit) and compared with G3's recorded arms on the same tiles.

    python scripts/sam3ft_region.py selftest                                                        # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_region.py run --config configs/cfg_loveda.py \\
        --img EV --out ~/fable_outputs/sam3ft                                                        # GPU
    python scripts/sam3ft_region.py card --dir ~/fable_outputs/sam3ft --md results/sam3ft/SCORECARD_region.md --json ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_ceiling as pc   # noqa: E402
import prompt_stageb as sb    # noqa: E402
import sam3_finetune as ft    # noqa: E402
import label_curve as lc      # noqa: E402

DS = 'loveda'
BUDGETS = [25, 200]
SEED0 = 9700                   # 9700 + 100 d + {25: 0, 200: 1}


def r_seed(d, n):
    return SEED0 + 100 * d + BUDGETS.index(n)


def cmd_run(a):
    import torch
    from fair_eval import load_tile, cache_stride
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    lcd = Path(a.lc_dir).expanduser()
    logf = open(out / 'region_loveda.txt', 'a')

    def log(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()
    G = sb.GPU(DS, a.config)
    img = Path(a.img).expanduser()
    first = True
    for d in [int(x) for x in a.draws.split(',')]:
        S = lc.region_sel(d)                       # raises G-reg if an evaluation tile is in the labelled region
        G.check_cls(S)
        nc, bg, real = S['nc'], S['bg'], S['real']
        kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
        tau_pub = np.full(nc, S['tau'])
        lev = json.loads((lcd / ('levR_loveda_d%d.json' % d)).read_text())
        if lev['ev'] != list(S['ev300']) or lev['cal'] != S['cal']:
            raise SystemExit('⛔ G-sub: region tiles differ from G3\'s lever fit (draw %d)' % d)
        if first:
            ft.gate_init(G, S, img, log, 'G-init')
            first = False
        for n in BUDGETS:
            f = out / ('FR_loveda_d%d_n%d.npz' % (d, n))
            if f.exists() and not a.limit:
                log('  region d%d n%d: done before' % (d, n))
                continue
            cn = lc.subset('region', S, n)
            if sorted(lev['params'][str(n)]['cal']) != sorted(cn):
                raise SystemExit('⛔ G-sub: labelled tiles differ from G3 (d%d n%d)' % (d, n))
            zr = np.load(lcd / ('R_loveda_d%d_n%d.npz' % (d, n)))
            if [str(e) for e in zr['ev']] != list(S['ev300']):
                raise SystemExit('⛔ G-sub: evaluation tiles differ from G3\'s unit (d%d n%d)' % (d, n))
            if a.limit:
                cn = cn[:a.limit]
            spec = ft.unit_spec('n%d' % n)
            steps = 3 if a.limit else spec['steps']
            log('  region d%d (region %d, %d tiles) n%d: %d labelled tiles, %d steps, seed %d' % (
                d, S['region'], S['region_size'], n, len(cn), steps, r_seed(d, n)))
            _, trained = ft.param_groups(G.sam, 0)
            snap = ft.snapshot(trained)
            torch.cuda.reset_peak_memory_stats()
            cache_gt = lambda s: load_tile(S['files_cal'][s], 1)[1]  # noqa: E731
            _, info = ft.train_ft(G, cn, lambda s: sb.img_of(s, img), cache_gt, spec, seed=r_seed(d, n), log=log,
                                  steps=steps)
            info['peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            lo = info['loss']
            info['loss_fell'] = bool(len(lo) >= 2 and lo[-1] < lo[0])
            if not a.limit and not info['loss_fell']:
                ft.restore(trained, snap)
                raise SystemExit('⛔ G-loss: the training loss did not fall (%s)' % lo)
            Hc = np.zeros((nc, nc, pc.NB), np.int64)
            for s in cn:
                L, _ = G.exact(sb.img_of(s, img), S['grid'], None)
                _, gt = load_tile(S['files_cal'][s], kc)
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: labelled tile %s scores %s, gt %s' % (s, L.shape, gt.shape))
                Hc += pc.hist_of(L, gt)
            tau_F = pc.fit(Hc, bg)
            ev = S['ev300'][:a.limit] if a.limit else S['ev300']
            confB, confA, sec = [], [], []
            for s in ev:
                L, dt = G.exact(sb.img_of(s, img), S['grid'], None)
                sec.append(dt)
                _, gt = load_tile(S['files_ev'][s], S['k'])
                if L.shape[1:] != gt.shape:
                    raise SystemExit('⛔ G-gt: %s scores %s, gt %s' % (s, L.shape, gt.shape))
                H = pc.hist_of(L, gt)
                confB.append(sb.conf_of(H, tau_F, bg))
                confA.append(sb.conf_of(H, tau_pub, bg))
            info['exact_s_per_tile'] = float(np.mean(sec))
            info['restored_exact'] = ft.restore(trained, snap)
            if not info['restored_exact']:
                raise SystemExit('⛔ G-restore: the original weights did not come back bit for bit')
            info['restore_gate'] = ft.gate_init(G, S, img, log, 'G-restore')
            nev = len(ev)
            lands = dict(FT=sb.land_of(np.sum(confB, 0), real), FT_A=sb.land_of(np.sum(confA, 0), real),
                         **{k: sb.land_of(zr[k][:nev].sum(0), real) for k in ('P_A', 'P_C', 'SS', 'FS')})
            log('    region d%d n%d: FT %.2f, FT_A %.2f | G3: zero labels %.2f, tuned %.2f, network %.2f, fused %.2f '
                '(EV %d); %.2f s/step, peak %.0f MB' % ((d, n) + tuple(lands[k] for k in ('FT', 'FT_A', 'P_A', 'P_C', 'SS',
                                                                                         'FS')) + (nev, info['s_per_step'],
                                                                                                   info['peak_mb'])))
            if a.limit:
                log('  smoke ok')
                return
            np.savez_compressed(f, ev=np.array(ev), FT_B=np.stack(confB), FT_A=np.stack(confA),
                                meta=json.dumps(dict(info=info, tau=list(map(float, tau_F)), cal=cn, spec=spec,
                                                     seed=r_seed(d, n), region=S['region'], region_size=S['region_size'],
                                                     real=real, bg=bg, nc=nc)))
    log('REGION loveda DONE')


# ============================================================================ scorecard (CPU)
def units(d_out, lcd):
    """Per region draw: G3's recorded arms and FT on the same evaluation tiles (revision_cpu's unit layout)."""
    U = []
    for d in lc.DRAWS:
        u = None
        for n in BUDGETS:
            g, fr = lcd / ('R_loveda_d%d_n%d.npz' % (d, n)), d_out / ('FR_loveda_d%d_n%d.npz' % (d, n))
            if not (g.is_file() and fr.is_file()):
                return None
            z, zf = np.load(g), np.load(fr)
            if [str(e) for e in z['ev']] != [str(e) for e in zf['ev']]:
                raise SystemExit('⛔ region d%d n%d: evaluation tiles differ between G3 and FT' % (d, n))
            mt = json.loads(str(z['meta']))
            if u is None:
                u = dict(ev=[str(e) for e in z['ev']], real=mt['real'], bg=mt['bg'], draw=d, A={'P_A': z['P_A']},
                         region=mt['region'])
            for k in ('P_C', 'SS', 'FS'):
                u['A']['%s_%d' % (k, n)] = z[k]
            u['A']['FT_%d' % n] = zf['FT_B']
            u['A']['FTA_%d' % n] = zf['FT_A']
        U.append(u)
    return U


def random_split_gain(d_out):
    """P1's FT − P_A at 25 on LoveDA's recorded draws (random split; Stage C's P_A on the same tiles)."""
    v = []
    for d in ft.DRAWS:
        f, c = d_out / ('F_loveda_d%d_n25.npz' % d), ft.PCD / ('C_loveda_d%d_n25.npz' % d)
        if not (f.is_file() and c.is_file()):
            return None
        zf, zc = np.load(f), np.load(c)
        real = json.loads(str(zf['meta']))['real']
        v.append(sb.land_of(zf['FT_B'].sum(0), real) - sb.land_of(zc['P_A'].sum(0), real))
    return float(np.mean(v))


def card_region(d_out, lcd, rnd=None):
    import revision_cpu as rc
    U = units(d_out, lcd)
    if U is None:
        return None, [(k, s_, p, 'not all units scored', None) for k, s_, p in (
            ('R1', '⭐', 'FT − FS at 25 > 0 with interval > 0'), ('R2', '', 'FT − P_A at 25 < +1.0'),
            ('R3', '', 'FT − P_A at 200 < +1.0'), ('R4', '', 'FT − P_A (regions, 25) below the random split'))]
    rnd = random_split_gain(d_out) if rnd is None else rnd
    terms = {}
    for n in BUDGETS:
        for nm, t in (('FT - zero labels', [(1, 'FT_%d' % n), (-1, 'P_A')]),
                      ('FT (published tau) - zero labels', [(1, 'FTA_%d' % n), (-1, 'P_A')]),
                      ('FT - tuned', [(1, 'FT_%d' % n), (-1, 'P_C_%d' % n)]),
                      ('FT - network alone', [(1, 'FT_%d' % n), (-1, 'SS_%d' % n)]),
                      ('FT - fused', [(1, 'FT_%d' % n), (-1, 'FS_%d' % n)]),
                      ('tuned - zero labels', [(1, 'P_C_%d' % n), (-1, 'P_A')]),
                      ('fused - zero labels', [(1, 'FS_%d' % n), (-1, 'P_A')])):
            terms['%s|%d' % (nm, n)] = t
    cells = {k: dict(land=rc.strip(rc.boot_terms(DS, U, t, rc.M_LAND)), full=rc.strip(rc.boot_terms(DS, U, t, rc.M_FULL)))
             for k, t in terms.items()}
    land = {k: float(np.mean([sb.land_of(u['A'][k].sum(0), u['real']) for u in U])) for k in U[0]['A']}
    fm = lambda x: '%+.2f [%+.2f, %+.2f]' % (x['est'], x['lo'], x['hi'])  # noqa: E731
    r1, r2, r3 = cells['FT - fused|25']['land'], cells['FT - zero labels|25']['land'], cells['FT - zero labels|200']['land']
    P = [('R1', '⭐', 'fine-tuning is safer than fusion out of region: FT − FS at 25 > 0 with interval > 0', fm(r1),
          r1['est'] > 0 and r1['lo'] > 0),
         ('R2', '', 'fine-tuning does not rescue labels from another region: FT − P_A at 25 < +1.0', fm(r2), r2['est'] < 1.0),
         ('R3', '', 'nor at 200: FT − P_A at 200 < +1.0', fm(r3), r3['est'] < 1.0),
         ('R4', '', 'the region costs the fine-tune: FT − P_A (regions, 25) below the random split (P1)',
          '%+.2f vs %s' % (r2['est'], '%+.2f' % rnd if rnd is not None else 'missing'),
          None if rnd is None else r2['est'] < rnd)]
    return dict(cells=cells, land=land, regions=[u['region'] for u in U], random_split_gain=rnd), P


def cmd_card(a):
    res, P = card_region(Path(a.dir).expanduser(), Path(a.lc_dir).expanduser())
    L = ['# Fine-tuned SAM 3 with labels from one LoveDA region: scorecard (prereg/predict_sam3ft_region.md)', '',
         'Generated by `scripts/sam3ft_region.py card`. LoveDA, labelled tiles from one region of the reassembled layout '
         '(G3\'s regions, subsets and evaluation tiles), mean of three regions, 95%% scene-bootstrap intervals '
         '(region-paired, %d resamples). FT = SAM 3 fine-tuned on the region tiles, τ refitted on them; zero labels = '
         'published SegEarth-OV3; tuned, network alone, fused = G3\'s recorded arms.' % sb.B_BOOT, '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, ft.mark(o)) for k, st, p, m, o in P]
    if res:
        f = lambda x: '%+.2f [%+.2f, %+.2f]' % (x['est'], x['lo'], x['hi'])  # noqa: E731
        L += ['', 'Regions: %s.' % res['regions'], '', '| difference | n | land-cover | full |', '|---|---|---|---|']
        for k, v in res['cells'].items():
            nm, n = k.split('|')
            L.append('| %s | %s | %s | %s |' % (nm.replace(' - ', ' − '), n, f(v['land']), f(v['full'])))
        L += ['', '| arm | land-cover (mean of regions) |', '|---|---|']
        L += ['| %s | %.2f |' % (k, v) for k, v in sorted(res['land'].items())]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=k, star=s_, prediction=p, measured=m, ok=o)
                                                                      for k, s_, p, m, o in P]), indent=1))


def selftest(_a):
    import tempfile
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    check(len({r_seed(d, n) for d in lc.DRAWS for n in BUDGETS}) == 6, 'seeds distinct per region and budget')
    check(ft.unit_spec('n25')['steps'] == 250 and ft.unit_spec('n200')['steps'] == 1000, 'steps 250 / 1000 (P1\'s units)')
    check(BUDGETS == lc.REGION, 'budgets are G3\'s')
    rng = np.random.default_rng(3)

    def conf(bias):
        C = rng.integers(50, 100, (12, 3, 3)).astype(np.int64)
        for c in range(3):
            C[:, c, c] += 200 + bias
        return C
    ev = np.array(['%d' % (3000 + i) for i in range(12)])
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for d in lc.DRAWS:
            for n in BUDGETS:
                np.savez(tdp / ('R_loveda_d%d_n%d.npz' % (d, n)), ev=ev, P_A=conf(100), P_C=conf(80), SS=conf(-150),
                         FS=conf(60), meta=json.dumps(dict(real=[1, 2], bg=0, region=d)))
                np.savez(tdp / ('FR_loveda_d%d_n%d.npz' % (d, n)), ev=ev, FT_B=conf(95), FT_A=conf(90), meta='{}')
        try:
            res, P = card_region(tdp, tdp, rnd=5.0)
            o = [x[-1] for x in P]
            c = res['cells']
            check(c['FT - fused|25']['land']['est'] > 0 and c['FT - network alone|25']['land']['est'] > 0
                  and c['FT - zero labels|25']['land']['est'] < 0.5,
                  'card pairing (FT − FS %+.2f, FT − SS %+.2f, FT − P_A %+.2f)' % (
                      c['FT - fused|25']['land']['est'], c['FT - network alone|25']['land']['est'],
                      c['FT - zero labels|25']['land']['est']))
            check(o[1] is True and o[2] is True and o[3] is True, 'R2-R4 verdicts on a losing fine-tune (%s)' % o)
        except Exception as e:  # noqa: BLE001
            check(False, 'card raised %r' % e)
        (tdp / 'FR_loveda_d2_n200.npz').unlink()
        r0, P0 = card_region(tdp, tdp, rnd=5.0)
        check(r0 is None and all(x[-1] is None for x in P0), 'a missing unit: verdicts pending')
    print('SAM3FT-REGION-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--config', required=True)
    p.add_argument('--img', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--lc-dir', default=str(ft.LCD))
    p.add_argument('--draws', default='0,1,2')
    p.add_argument('--limit', type=int, default=0)
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--lc-dir', default=str(ft.LCD))
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'run': cmd_run, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    main()
