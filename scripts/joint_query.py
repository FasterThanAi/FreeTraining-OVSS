#!/usr/bin/env python3
"""Joint query on the two gap-heavy datasets: does "all class names in one prompt" tell which gaps to fill?

Pre-registration: prereg/predict_joint_query.md (a new experiment after the ceiling of predict_joint_fill.md failed
its five-dataset kill line). LoveDA and UAVid only, published SegEarth-OV3, no labelled tile.

  run    (GPU, in ~/SegEarth-OV-3, env segov3 read-only): one extra query per tile, the joint phrase, through the
         unmodified SegEarth-OV3 pipeline; its score map is stored on the grid of the reference cache.
  score  (CPU): fill / veto / both, the matched-amount control, selector quality, scene intervals.

  python scripts/joint_query.py selftest
  (cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/joint_query.py run --dataset loveda --out ~/fable_outputs/joint)
  python scripts/joint_query.py score --dir ~/fable_outputs/joint --md results/joint_query/SCORECARD.md
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
NB = 200
SEED = 2026
B_BOOT = 1000
TOL = 0.005
DS = {'loveda': dict(config='configs/cfg_loveda.py', img='data/LoveDA/img_dir/val', ext='.png', gate_word='road'),
      'uavid': dict(config='configs/cfg_uavid.py', img='data/UAVid/img_dir/val', ext='.png', gate_word='road')}
JOIN = {'comma': ', ', 'or': ' or '}
PRIMARY = 'comma'
GW_MEAN, GW_MAX, GW_TILES = 1e-3, 3e-2, 20
Q1_GAIN, Q3_R = 1.0, 0.5
BREAKEVEN = {'loveda': 0.22, 'uavid': 0.25}        # from results/joint_fill/CEILING.md (K3, at half the right gaps)


def phrases(cls_path, bg):
    """The first prompt word of every class except the catch-all, in config order, joined two ways."""
    words = [ln.split(',')[0].strip() for ln in Path(cls_path).read_text().splitlines() if ln.strip()]
    real = [w for i, w in enumerate(words) if i != bg]
    return {k: j.join(real) for k, j in JOIN.items()}, words


def bins(x):
    return np.clip((np.asarray(x, np.float32) * NB).astype(np.int32), 0, NB - 1)


# ============================================================================ run (GPU)
def cmd_run(a):
    import torch
    from mmseg.apis import inference_model, init_model
    import prompt_ceiling as pc
    from fair_eval import cache_stride
    ds, D = a.dataset, DS[a.dataset]
    S = pc.selection(ds, a.fair_dir, a.alt_root, draw=0)
    rec = S['rec']
    out = Path(a.out).expanduser() / ds
    out.mkdir(parents=True, exist_ok=True)
    cs = cache_stride(S['ev_cache'])
    sys.path.insert(0, os.getcwd())
    import segearthov3_segmentor  # noqa: F401  (registers the model; the runner starts us in the clone)
    ms = pc.MAX_SIDE.get(ds, 0)                              # the recorded UAVid cache was made with max_side 1008
    model = init_model(D['config'], device='cuda', cfg_options={'model.max_side': ms} if ms else None)
    if int(getattr(model, 'max_side', 0) or 0) != ms:
        raise SystemExit('⛔ not the instrumented segmentor, or max_side != %d' % ms)
    from mmengine.config import Config
    cls_path = Config.fromfile(D['config']).model.classname_path
    ph, words = phrases(cls_path, S['bg'])
    if len(words) != S['nc']:
        raise SystemExit('⛔ G-cls: %d lines in %s, %d classes in the record' % (len(words), cls_path, S['nc']))
    print('%s: joint phrases %s' % (ds, json.dumps(ph)), flush=True)

    def single(word):
        model.query_words = [word]
        model.query_idx = torch.tensor([0], dtype=torch.int64, device=model.query_idx.device)
        model.num_cls, model.num_queries = 1, 1

    def score(stem):
        r = inference_model(model, '%s/%s%s' % (D['img'], stem, D['ext']))
        lg = r.seg_logits.data.float()
        if lg.shape[0] != 1:
            raise SystemExit('⛔ the single-query path returned %d maps' % lg.shape[0])
        return lg[0, ::cs, ::cs].cpu().numpy()

    ev = sorted(S['ev'])
    if a.limit:
        ev = ev[:a.limit]
    # G-word: a single class word through this path reproduces that class's cached score map
    single(D['gate_word'])
    ci = rec['classes'].index(D['gate_word'])
    dm, dx = [], []
    for stem in ev[:GW_TILES]:
        with np.load(S['files_ev'][stem]) as z:
            ref = z['logits'][ci].astype(np.float32)
        v = score(stem)
        if v.shape != ref.shape:
            raise SystemExit('⛔ G-shape: %s: %s here, %s in the cache' % (stem, v.shape, ref.shape))
        d = np.abs(v.astype(np.float16).astype(np.float32) - ref)
        dm.append(float(d.mean()))
        dx.append(float(d.max()))
    gw = dict(word=D['gate_word'], mean=float(np.mean(dm)), max=float(np.max(dx)), tiles=len(dm))
    print('  G-word: `%s` against the cache on %d tiles: mean |d| %.5f, max %.4f' % (gw['word'], gw['tiles'],
                                                                                   gw['mean'], gw['max']), flush=True)
    if gw['mean'] > GW_MEAN or gw['max'] > GW_MAX:
        raise SystemExit('⛔ G-word: the single-query path does not reproduce the cached map')
    meta = dict(dataset=ds, phrases=ph, gate=gw, cost={})
    for tag, phrase in ph.items():
        single(phrase)
        (out / tag).mkdir(exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t0, n = time.time(), 0
        for i, stem in enumerate(ev):
            f = out / tag / ('%s.npz' % stem)
            if not f.is_file():
                np.savez_compressed(f, j=score(stem).astype(np.float16))
                n += 1
            if (i + 1) % 200 == 0:
                print('    %s %d/%d' % (tag, i + 1, len(ev)), flush=True)
        meta['cost'][tag] = dict(s_per_tile=(time.time() - t0) / max(1, n), tiles=n,
                                 peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        print('  %s: %d tiles, %.2f s/tile, peak %.1f GB' % (tag, n, meta['cost'][tag]['s_per_tile'],
                                                            meta['cost'][tag]['peak_gb']), flush=True)
    (out / 'meta.json').write_text(json.dumps(meta))
    print('RUN %s DONE' % ds, flush=True)


# ============================================================================ score (CPU)
_G = {}


def tile_arms(L, gt, J, tau, bg):
    """One tile on the record's grid. Returns per-arm confusions and gap statistics.
    L (nc, H, W) scores, gt (H, W) 0 = ignore, J: dict tag -> (H, W) joint score."""
    nc = L.shape[0]
    ncp = max(nc, bg + 1)
    e = int(np.clip(np.rint(tau * NB), 0, NB))
    m = gt > 0
    g = gt[m].astype(np.int64) - 1
    S = L[:, m].T.astype(np.float32)
    top = S.argmax(1)
    b = bins(S[np.arange(len(top)), top])
    keep = (top != bg) & (b >= e)
    gap = (top != bg) & ~keep
    right = gap & (g == top)

    def conf(dec):
        return np.bincount(g * ncp + dec, minlength=nc * ncp).reshape(nc, ncp).astype(np.float64)

    out = {'A': conf(np.where(keep, top, bg))}
    st = dict(gap=int(gap.sum()), right=int(right.sum()))
    H = np.zeros((nc, nc, NB), np.int64)
    np.add.at(H, (g, top, b), 1)
    for tag, Jm in J.items():
        fire = bins(Jm[m]) >= e
        out['fill_' + tag] = conf(np.where(keep | (gap & fire), top, bg))
        out['veto_' + tag] = conf(np.where(keep & fire, top, bg))
        out['both_' + tag] = conf(np.where((keep | gap) & fire, top, bg))
        st['filled_' + tag] = int((gap & fire).sum())
        st['filled_right_' + tag] = int((right & fire).sum())
        st['kept'] = int(keep.sum())
        st['vetoed_' + tag] = int((keep & ~fire).sum())
        st['fire_' + tag] = int(fire.sum())
    st['n'] = int(m.sum())
    return out, st, H


def _tile(stem):
    from fair_eval import load_tile
    S, d, tags = _G['S'], _G['d'], _G['tags']
    L, gt = load_tile(S['files_ev'][stem], S['k'])
    J = {}
    for tag in tags:
        with np.load(d / tag / ('%s.npz' % stem)) as z:
            J[tag] = z['j'][::S['k'], ::S['k']].astype(np.float32)
        if J[tag].shape != gt.shape:
            raise SystemExit('⛔ G-shape: %s %s: joint map %s, labels %s' % (stem, tag, J[tag].shape, gt.shape))
    return (stem,) + tile_arms(L, gt, J, S['tau'], S['bg'])


def miou(C, real):
    C = np.asarray(C, np.float64)
    nc = C.shape[-2]
    tp = C[..., np.arange(nc), np.arange(nc)]
    den = C.sum(-1) + C.sum(-2)[..., :nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(den > 0, 100.0 * tp / den, np.nan)
    return np.nanmean(v[..., real], -1), np.nanmean(v, -1), v


def control_conf(H, tau, bg, n_fill):
    """Lower the threshold for every class until about n_fill gap pixels are kept (the smallest lowering that
    fills at least n_fill). H (T, nc, nc, NB). Returns (per-tile confusion, bin edge used, pixels filled)."""
    import heo_audit as ha
    e = int(np.clip(np.rint(tau * NB), 0, NB))
    nc = H.shape[1]
    nonbg = [p for p in range(nc) if p != bg]
    per_bin = H[:, :, nonbg, :].sum((0, 1, 2))
    best = e
    for cand in range(e, -1, -1):
        best = cand
        if per_bin[cand:e].sum() >= n_fill:
            break
    return ha.conf_tiles(H, np.full(nc, best / NB), bg), best, int(per_bin[best:e].sum())


def score_dataset(d, ds, fair_dir, alt_root, workers):
    import multiprocessing as mp
    import point_budget as pb
    import prompt_ceiling as pc
    S = pc.selection(ds, fair_dir, alt_root, draw=0)
    nc, bg, real, tau = S['nc'], S['bg'], S['real'], S['tau']
    meta = json.loads((d / ds / 'meta.json').read_text())
    tags = list(meta['phrases'])
    ev = sorted(S['ev'])
    _G.update(S=S, d=d / ds, tags=tags)
    arms, stats, Hs = {}, {}, {}
    with mp.get_context('fork').Pool(workers) as pool:
        for stem, o, st, H in pool.imap_unordered(_tile, ev, chunksize=4):
            arms[stem], stats[stem], Hs[stem] = o, st, H
    names = list(arms[ev[0]])
    C = {a: np.stack([arms[s][a] for s in ev]) for a in names}
    H = np.stack([Hs[s] for s in ev])
    tot = {k: int(sum(stats[s][k] for s in ev)) for k in stats[ev[0]]}
    ctl = {}
    for tag in tags:
        C['ctl_' + tag], eb, nf = control_conf(H, tau, bg, tot['filled_' + tag])
        ctl[tag] = dict(tau=eb / NB, filled=nf)
    A = float(miou(C['A'].sum(0), real)[0])
    if abs(A - S['s0']['A_land']) > TOL:
        raise SystemExit('⛔ G-A: %s: %.3f, the record says %.3f' % (ds, A, S['s0']['A_land']))
    keys = pb.scene_keys_of(ds, ev)
    uniq = sorted(set(keys))
    g = np.array([uniq.index(k) for k in keys])
    rb = np.random.default_rng([SEED, 91])
    Wb = np.ones((B_BOOT, len(uniq)))
    for b in range(1, B_BOOT):
        Wb[b] = np.bincount(rb.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
    boot = {}
    for a, c in C.items():
        sc = np.zeros((len(uniq),) + c.shape[1:])
        np.add.at(sc, g, c)
        boot[a] = [miou((Wb @ sc.reshape(len(uniq), -1)).reshape((B_BOOT,) + c.shape[1:]), real)[i] for i in (0, 1)]

    def diff(x, y, i=0):
        v = boot[x][i] - boot[y][i]
        return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]

    res = dict(dataset=ds, classes=S['rec']['classes'], real=real, tau=tau, n_ev=len(ev), scenes=len(uniq),
               phrases=meta['phrases'], gate=meta['gate'], cost=meta['cost'], gateA=[A, S['s0']['A_land']],
               land={a: float(boot[a][0][0]) for a in C}, full={a: float(boot[a][1][0]) for a in C},
               per_class={a: [float(x) for x in miou(C[a].sum(0), real)[2]] for a in C}, tot=tot, control=ctl, d={})
    for tag in tags:
        wrong = tot['gap'] - tot['right']
        res['d'][tag] = dict(
            fill=diff('fill_' + tag, 'A'), veto=diff('veto_' + tag, 'A'), both=diff('both_' + tag, 'A'),
            ctl=diff('ctl_' + tag, 'A'), fill_ctl=diff('fill_' + tag, 'ctl_' + tag),
            fill_full=diff('fill_' + tag, 'A', 1),
            r=tot['filled_right_' + tag] / max(1, tot['right']),
            f=(tot['filled_' + tag] - tot['filled_right_' + tag]) / max(1, wrong),
            fire=tot['fire_' + tag] / max(1, tot['n']), vetoed=tot['vetoed_' + tag] / max(1, tot['kept']))
    return res


def predictions(R):
    dss = list(R)
    n = len(dss)
    P = []
    fmt = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)

    def add(pid, text, cells, k, need, star=False):
        P.append(dict(id=pid, text=text, cells=cells, passed=int(k), need=int(need), ok=bool(k >= need), star=star))

    p = PRIMARY
    c = {ds: R[ds]['d'][p]['fill'] for ds in dss}
    add('Q1', 'fill by the joint map gains >= %+.1f land-cover with its interval above 0, on both datasets' % Q1_GAIN,
        {ds: fmt(c[ds]) for ds in dss}, sum(v[0] >= Q1_GAIN and v[1] > 0 for v in c.values()), n, star=True)
    c = {ds: R[ds]['d'][p]['fill_ctl'] for ds in dss}
    add('Q2', 'the joint map\'s location matters: fill beats lowering the threshold by the same number of pixels '
        '(interval above 0), on both', {ds: fmt(c[ds]) for ds in dss}, sum(v[1] > 0 for v in c.values()), n)
    c = {ds: (R[ds]['d'][p]['r'], R[ds]['d'][p]['f']) for ds in dss}
    add('Q3', 'selector quality: it fires on >= %d%% of the right gaps and on fewer of the wrong gaps than the '
        'break-even share of the ceiling (LoveDA 22%%, UAVid 25%%), on both' % round(100 * Q3_R),
        {ds: 'right %.0f%%, wrong %.0f%%' % (100 * c[ds][0], 100 * c[ds][1]) for ds in dss},
        sum(v[0] >= Q3_R and v[1] <= BREAKEVEN[ds] for ds, v in c.items()), n)
    c = {ds: R[ds]['d'][p]['fill_full'] for ds in dss}
    add('Q4', 'fill does not lower full mIoU by more than 0.5, on both', {ds: fmt(c[ds]) for ds in dss},
        sum(v[0] >= -0.5 for v in c.values()), n)
    c = {ds: R[ds]['d'][p]['veto'] for ds in dss}
    add('Q5', 'veto does not help: veto − A <= 0, on both', {ds: fmt(c[ds]) for ds in dss},
        sum(v[0] <= 0 for v in c.values()), n)
    c = {ds: R[ds]['d']['or']['fill'][0] - R[ds]['d'][p]['fill'][0] for ds in dss}
    add('Q6', 'the wording does not decide it: the " or " phrase changes fill − A by less than 0.5, on both',
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(abs(v) < 0.5 for v in c.values()), n)
    return P


def branch(P):
    ok = {p['id']: p['ok'] for p in P}
    if ok['Q1'] and ok['Q2']:
        return ('Q1 and Q2 hold: on the two gap-heavy datasets a joint query tells which gaps to fill, with no label. '
                'Next: a prior-art search and a second pipeline before any claim; it is not a rule for all datasets.')
    if ok['Q1']:
        return 'Q1 holds, Q2 fails: the gain is "fill more", not the joint map. Reported as a threshold effect.'
    return ('Q1 fails: the joint query does not find the right gaps. Closed; the measured selector quality says why. '
            'No other wording, rule or threshold is tried on these tiles.')


def cmd_score(a):
    d = Path(a.dir).expanduser()
    R = {ds: score_dataset(d, ds, a.fair_dir, a.alt_root, a.workers) for ds in DS if (d / ds / 'meta.json').is_file()}
    P = predictions(R)
    L = ['# Joint query on LoveDA and UAVid: scorecard', '',
         'Generated by `scripts/joint_query.py score`. Pre-registration: `prereg/predict_joint_query.md`.',
         'Published SegEarth-OV3, no labelled tile, the record\'s draw-0 evaluation tiles. Land-cover mIoU unless '
         'marked full; intervals are 95% scene bootstraps. Primary joint phrase: comma-joined class names.', '',
         '## Predictions', '', '| | prediction | ' + ' | '.join(R) + ' | passed | verdict |',
         '|---|---|' + '---|' * (len(R) + 2)]
    for p in P:
        L.append('| %s%s | %s | %s | %d (need %d) | %s |' % (p['id'], ' ⭐' if p['star'] else '', p['text'],
                 ' | '.join(p['cells'][ds] for ds in R), p['passed'], p['need'], '✅' if p['ok'] else '⛔'))
    L += ['', '**Branch:** ' + branch(P), '', '## Arms (change over the published rule A)', '',
          '| dataset | phrase | A | fill | veto | both | control (same amount) | fill − control | fill, full mIoU |',
          '|---|---|---|---|---|---|---|---|---|']
    f3 = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)
    for ds, r in R.items():
        for tag, x in r['d'].items():
            L.append('| %s | "%s" | %.2f | %s | %s | %s | %s | %s | %s |' % (
                ds, r['phrases'][tag], r['land']['A'], f3(x['fill']), f3(x['veto']), f3(x['both']), f3(x['ctl']),
                f3(x['fill_ctl']), f3(x['fill_full'])))
    L += ['', '## What the joint map does', '',
          '| dataset | phrase | fires on (labelled pixels) | of the right gaps | of the wrong gaps | of kept pixels '
          'vetoed | control threshold | gaps | right gaps |', '|---|---|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        for tag, x in r['d'].items():
            L.append('| %s | %s | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.3f | %.1f%% | %.1f%% |' % (
                ds, tag, 100 * x['fire'], 100 * x['r'], 100 * x['f'], 100 * x['vetoed'], r['control'][tag]['tau'],
                100 * r['tot']['gap'] / r['tot']['n'], 100 * r['tot']['right'] / max(1, r['tot']['gap'])))
    L += ['', '## Per class, primary phrase (IoU): A / fill / veto', '']
    for ds, r in R.items():
        L.append('- %s: ' % ds + '; '.join('%s %.1f / %.1f / %.1f' % (
            r['classes'][c], r['per_class']['A'][c], r['per_class']['fill_' + PRIMARY][c],
            r['per_class']['veto_' + PRIMARY][c]) for c in r['real']))
    L += ['', '## Gates and cost', '']
    for ds, r in R.items():
        L.append('- %s: A %.3f, record %.3f (%d tiles, %d scenes); G-word `%s` mean |d| %.5f, max %.4f; '
                 % (ds, *r['gateA'], r['n_ev'], r['scenes'], r['gate']['word'], r['gate']['mean'], r['gate']['max'])
                 + '; '.join('%s %.2f s/tile, peak %.1f GB' % (t, c['s_per_tile'], c['peak_gb'])
                             for t, c in r['cost'].items()))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt)
        Path(a.md).with_name('joint_query.json').write_text(json.dumps(dict(results=R, predictions=P,
                                                                             branch=branch(P)), indent=1))


# ============================================================================ self-test
def selftest(a):
    import tempfile
    import heo_audit as ha
    from tau_oracle import confusion_at
    ok = True

    def check(c, msg):
        nonlocal ok
        print('  %s %s' % ('✅' if c else '⛔', msg))
        ok = ok and bool(c)

    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / 'cls.txt'
        p.write_text('background\nbuilding,house\nroad\nwater\n')
        ph, words = phrases(p, 0)
        check(ph == {'comma': 'building, road, water', 'or': 'building or road or water'} and len(words) == 4,
              'joint phrases: first word of each real class, two joiners')
    rng = np.random.default_rng(0)
    for nc, bg in ((5, 0), (6, 5)):
        L = rng.random((nc, 20, 24)).astype(np.float16).astype(np.float32)
        gt = rng.integers(0, nc + 1, (20, 24))
        tau = 0.8
        ones, zeros = np.ones((20, 24), np.float32), np.zeros((20, 24), np.float32)
        o, st, H = tile_arms(L, gt, {'all': ones, 'none': zeros}, tau, bg)
        ref = confusion_at(H, np.full(nc, tau), bg, NB)[:, :o['A'].shape[1]]
        ref0 = confusion_at(H, np.zeros(nc), bg, NB)[:, :o['A'].shape[1]]
        check(np.array_equal(o['A'], ref), 'A equals the record\'s rule (%d classes, catch-all %d)' % (nc, bg))
        check(np.array_equal(o['fill_all'], ref0) and np.array_equal(o['fill_none'], ref),
              'fill with a joint map that fires everywhere is threshold 0; one that never fires is A')
        check(np.array_equal(o['veto_all'], ref) and o['veto_none'][:, [c for c in range(o['A'].shape[1]) if c != bg]].sum() == 0,
              'veto with a map that fires everywhere is A; one that never fires removes every class')
        check(st['filled_all'] == st['gap'] and st['filled_none'] == 0 and st['filled_right_all'] == st['right'],
              'gap counts add up')
        Cc, eb, nf = control_conf(H[None], tau, bg, st['gap'] // 2)
        check(nf >= st['gap'] // 2 and eb < int(round(tau * NB)) and abs(Cc.sum() - (gt > 0).sum()) < 1e-6,
              'the control lowers the threshold until at least the same number of gaps is filled')
        check(np.array_equal(control_conf(H[None], tau, bg, 0)[0][0], ref), 'the control with nothing to fill is A')
    mk = lambda v: [v, v - 0.3, v + 0.3]
    R = {ds: dict(d={'comma': dict(fill=mk(2.0), veto=mk(-1.0), both=mk(1.0), ctl=mk(0.5), fill_ctl=mk(1.5),
                                    fill_full=mk(1.0), r=0.6, f=0.1),
                     'or': dict(fill=mk(2.2))}) for ds in DS}
    v = {p['id']: p['ok'] for p in predictions(R)}
    check(all(v.values()), 'verdicts follow the bars when everything holds')
    R['uavid']['d']['comma']['fill'] = mk(0.2)
    P = predictions(R)
    check(not P[0]['ok'] and 'Closed' in branch(P), 'Q1 failing on one dataset closes it')
    print('JOINT-QUERY-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    r = sp.add_parser('run')
    s = sp.add_parser('score')
    for q in (r, s):
        q.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
        q.add_argument('--alt-root', default='~/outputs/resolve_hist')
    r.add_argument('--dataset', required=True, choices=list(DS))
    r.add_argument('--out', required=True)
    r.add_argument('--limit', type=int, default=0)
    s.add_argument('--dir', required=True)
    s.add_argument('--md', default=None)
    s.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    {'selftest': selftest, 'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
