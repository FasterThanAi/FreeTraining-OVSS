"""Fine-tuned SAM 3 with never-labelled pixels as negatives for the labelled words (prereg/predict_sam3ft_neg.md).

P3 (prereg/predict_sam3_finetune.md, unit U) inherited Stage B's rule: pixels of the never-labelled classes are set to
unlabelled, "neither positives nor negatives for any query". A user who draws every labelled class on a tile also
knows the rest of the tile is none of them. This arm keeps exactly P3's recipe, tiles, seeds, tile order, steps, tau
rule and scoring, and changes one thing: in training, pixels of never-labelled classes are NEGATIVES for every
labelled word (target 0, inside the loss mask). The never-labelled words stay out of training (P3's `skip`), so
their own maps are never trained towards 0 on their own pixels. Implementation: a wrapper around
`sam3_finetune.train_ft` that relabels those pixels to NEG (> every class index + 1, so no labelled word's target is
1 there) and passes `ignore=()`; nothing else in sam3_finetune is touched.

    python scripts/sam3ft_neg.py selftest                                                          # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_neg.py train --dataset loveda \\
        --config configs/cfg_loveda.py --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft_neg     # GPU
    python scripts/sam3ft_neg.py card --dir ~/fable_outputs/sam3ft_neg --md results/sam3ft/SCORECARD_neg.md \\
        --json results/sam3ft/sam3ft_neg.json                                                       # CPU
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sam3_finetune as ft          # noqa: E402
import prompt_stageb as sb          # noqa: E402
from sam3ft_unseen_flow import flow  # noqa: E402

NEG = 250                       # label value for "never-labelled here": a negative for every labelled word
REC = Path('~/fable_outputs/sam3ft').expanduser()           # P3's recorded U units (F_<ds>_d<d>_U.npz)
SCOPE_JSON = ft.REPO / 'results' / 'sam3ft' / 'sam3ft_scope.json'   # phase 0: retrain distances (G-rep), noise
LOSING = ['loveda', 'vaihingen', 'uavid', 'dlrsd']          # F6 < -0.5 in P3's record (fixed before the run)
COMPETE = ['potsdam', 'vaihingen', 'dlrsd']                 # competition route rose most (unseen_flow.json)
_ORIG = ft.train_ft


# ============================================================================ the one change
def neg_gt(gt, ignore):
    """Pixels of the ignored (never-labelled) classes -> NEG; the label grid is otherwise unchanged."""
    g = np.array(gt, copy=True)
    if len(ignore):
        g[np.isin(g, np.array([c + 1 for c in ignore], dtype=np.int64))] = NEG
    return g


def train_ft_neg(G, tiles, img_dir, get_gt, spec, seed, ignore=(), skip=(), log=None, steps=None):
    """P3's train_ft with never-labelled pixels as negatives for labelled words. The never-labelled words must be
    skipped (else their own pixels would become negatives for them)."""
    ignore = list(ignore)
    qcls = {q: int(G.qidx[q]) for q in range(len(G.words))}
    if any(qcls[q] in ignore for q in qcls if q not in skip):
        raise SystemExit('⛔ G-skip: a never-labelled word is trained; its own pixels would be negatives for it')
    if max(qcls.values()) + 1 >= NEG:
        raise SystemExit('⛔ G-neg: a class index reaches the NEG label value %d' % NEG)
    trained, info = _ORIG(G, tiles, img_dir, lambda s: neg_gt(get_gt(s), ignore), spec, seed, ignore=(), skip=skip,
                          log=log, steps=steps)
    info['negatives'] = dict(rule='never-labelled pixels are negatives for labelled words', classes=ignore, NEG=NEG)
    return trained, info


def install():
    ft.train_ft = train_ft_neg


# ============================================================================ GPU
def cmd_train(a):
    if a.units != 'U':
        raise SystemExit('this arm is defined for the never-labelled unit U only')
    install()
    ft.cmd_train(a)


# ============================================================================ scorecard (CPU)
def load(ds, ndir, rdir=REC):
    draws = []
    for d in ft.DRAWS:
        p = ft.PBD / ('pub_%s_d%d.npz' % (ds, d))
        fr, fn = Path(rdir) / ('F_%s_d%d_U.npz' % (ds, d)), Path(ndir) / ('F_%s_d%d_U.npz' % (ds, d))
        if not (p.is_file() and fr.is_file() and fn.is_file()):
            return None
        u = dict(pub=dict(np.load(p)))
        for k, f in (('R', fr), ('N', fn)):
            z = dict(np.load(f))
            z['meta'] = json.loads(str(z['meta']))
            if list(z['ev']) != list(u['pub']['ev']):
                raise SystemExit('⛔ G-sub: %s draw %d %s: evaluation tiles differ from Stage B' % (ds, d, k))
            u[k] = z
        mr, mn = u['R']['meta'], u['N']['meta']
        for key in ('cal', 'unseen', 'real', 'bg', 'nc'):
            if mr[key] != mn[key]:
                raise SystemExit('⛔ G-same: %s draw %d: %s differs from P3 (%s vs %s)' % (ds, d, key, mn[key], mr[key]))
        if mn['spec'] != mr['spec'] or not mn['info'].get('negatives'):
            raise SystemExit('⛔ G-same: %s draw %d: recipe differs from P3, or the negatives rule was not applied' % (ds, d))
        draws.append(u)
    return draws


def noise(ds, js=SCOPE_JSON):
    """Phase 0's same-seed retrain of P3 vs P3's record: |mean over draws| of the never-labelled and labelled mIoU."""
    try:
        rep = json.loads(Path(js).read_text())['per'][ds]['rep']
    except (OSError, KeyError, ValueError, TypeError):
        return None
    return dict(U=abs(float(np.mean([x['U_ft'] - x['U_rec'] for x in rep]))),
                Lab=abs(float(np.mean([x['Lab_ft'] - x['Lab_rec'] for x in rep]))) if all('Lab_ft' in x for x in rep)
                else None,
                land=abs(float(np.mean([x['land_ft'] - x['land_rec'] for x in rep]))))


def score(ds, draws, nu=None):
    m = draws[0]['R']['meta']
    U, real, bg = m['unseen'], m['real'], m['bg']
    seen = [c for c in real if c not in U]
    g = lambda k: (lambda u: u['pub']['P_U'] if k == 'P' else u[k]['FT_B'])  # noqa: E731
    D = lambda a_, b_, cls: sb.diff_ci(ds, draws, g(a_), g(b_), cls)          # noqa: E731
    pooled = lambda k: sum(g(k)(u).sum(0).astype(float) for u in draws)       # noqa: E731
    return dict(classes=[m['classes'][c] for c in U], unseen=U, noise=nu,
                N_FT_U=D('N', 'R', U), FT_P_U=D('R', 'P', U), N_P_U=D('N', 'P', U),
                N_FT_Lab=D('N', 'R', seen), FT_P_Lab=D('R', 'P', seen), N_FT_land=D('N', 'R', real),
                flow={k: flow(pooled(k), U, real, bg) for k in ('P', 'R', 'N')},
                per_class=dict(N_FT=sb.per_class(draws, g('N'), g('R')), N_P=sb.per_class(draws, g('N'), g('P'))),
                cost=dict(s_per_step=float(np.mean([u['N']['meta']['info']['s_per_step'] for u in draws])),
                          peak_mb=float(np.max([u['N']['meta']['info']['peak_mb'] for u in draws]))))


def beyond(x, nu):
    return nu is None or x > nu


def predictions(res):
    def n_of(dsets, test):
        ok = [d for d in dsets if d in res and test(res[d])]
        return len(ok), ok

    def rec(r):                      # N recovers at least half of FT's never-labelled loss, beyond rerun noise
        loss = -r['FT_P_U'][0]
        gain = r['N_FT_U'][0]
        return loss > 0 and gain >= 0.5 * loss and r['N_FT_U'][1] > 0 and beyond(gain, (r['noise'] or {}).get('U'))
    P = []
    k, ok = n_of(LOSING, rec)
    P.append(('N1', True, 'never-labelled loss halved: N − FT on never-labelled ≥ ½(P − FT), interval > 0, beyond rerun '
              'noise, on ≥ 3 of the 4 losing datasets', '%d of 4 %s' % (k, ok), k >= 3))
    k, ok = n_of(ft.DATASETS, lambda r: r['N_FT_Lab'][0] >= -1.0)
    P.append(('N2', False, 'labelled classes kept: N − FT on labelled ≥ −1.0 on ≥ 4 of 5', '%d of 5 %s' % (k, ok), k >= 4))
    k, ok = n_of(COMPETE, lambda r: r['flow']['N']['to_labelled'] <= r['flow']['P']['to_labelled']
                 + 0.5 * (r['flow']['R']['to_labelled'] - r['flow']['P']['to_labelled']))
    P.append(('N3', False, 'the competition route closes: never-labelled pixels given to labelled classes fall at least '
              'half way from FT back to P, on ≥ 2 of Potsdam, Vaihingen, DLRSD', '%d of 3 %s' % (k, ok), k >= 2))
    k, ok = n_of(ft.DATASETS, lambda r: r['N_P_U'][0] >= -0.5)
    P.append(('N4', False, 'no cost to the open vocabulary: N − P on never-labelled ≥ −0.5 on ≥ 4 of 5',
              '%d of 5 %s' % (k, ok), k >= 4))
    k, ok = n_of(ft.DATASETS, lambda r: r['N_FT_land'][1] > 0)
    P.append(('N5', False, 'land-cover (all real classes) N − FT interval > 0 on ≥ 3 of 5', '%d of 5 %s' % (k, ok), k >= 3))
    return P


def cmd_card(a):
    res = {}
    for ds in ft.DATASETS:
        draws = load(ds, Path(a.dir).expanduser(), Path(a.rec_dir).expanduser())
        if draws is not None:
            res[ds] = score(ds, draws, noise(ds, a.scope_json))
    if not res:
        raise SystemExit('no complete dataset in %s' % a.dir)
    P = predictions(res)
    f = lambda t: 'n/a' if t is None else '%+.2f [%+.2f, %+.2f]' % t  # noqa: E731
    L = ['# Never-labelled pixels as negatives (prereg/predict_sam3ft_neg.md): scorecard', '',
         'Generated by `scripts/sam3ft_neg.py card`. Land-cover IoU differences, mean of 3 draws, scene interval. '
         'N = this arm; FT = P3 (recorded); P = published (P_U).', '',
         '| id | prediction | measured | verdict |', '|---|---|---|---|']
    L += ['| %s%s | %s | %s | %s |' % (i, ' ⭐' if s else '', p, m, '✅' if ok else '⛔') for i, s, p, m, ok in P]
    L += ['', '| dataset | never labelled | FT − P (U) | N − FT (U) | N − P (U) | N − FT (labelled) | N − FT (land) | '
          'rerun noise U |', '|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
            ds, ', '.join(r['classes']), f(r['FT_P_U']), f(r['N_FT_U']), f(r['N_P_U']), f(r['N_FT_Lab']),
            f(r['N_FT_land']), 'n/a' if not r['noise'] else '%.2f' % r['noise']['U']))
    L += ['', 'Never-labelled pixels, three draws pooled (%): kept / to labelled / discarded, P → FT → N.', '']
    for ds, r in res.items():
        L.append('- %s: ' % ds + '; '.join('%s %s' % (k, ' → '.join('%.1f' % r['flow'][a_][k] for a_ in 'PRN'))
                                           for k in ('kept', 'to_labelled', 'discarded')))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, predictions=[dict(id=i, star=s, prediction=p, measured=m, ok=ok)
                                                                      for i, s, p, m, ok in P]), indent=1))


# ============================================================================ self-test (CPU)
def selftest(_a):
    import torch
    good = True

    def check(c, msg):
        nonlocal good
        good &= bool(c)
        print(('ok   ' if c else 'FAIL ') + msg)

    gt = np.array([[0, 1, 2], [3, 2, 1]], np.int32)               # class c is label c + 1; 0 = no label
    check(np.array_equal(neg_gt(gt, [1]), [[0, 1, NEG], [3, NEG, 1]]), 'never-labelled class 1 (label 2) -> NEG')
    check(np.array_equal(neg_gt(gt, []), gt) and neg_gt(gt, [1]) is not gt, 'no unit: unchanged; input not modified')
    check(np.array_equal(gt, [[0, 1, 2], [3, 2, 1]]), 'the caller\'s grid is untouched')
    # the loss mask and targets the original loop builds from a NEG grid (lines `m = g_ > 0`, `y = g_ == q + 1`)
    g_ = torch.as_tensor(neg_gt(gt, [1]))
    m = g_ > 0
    y0 = (g_ == 0 + 1).float()
    check(bool(m[0, 2]) and bool(m[1, 1]) and float(y0[0, 2]) == 0 and float(y0[1, 1]) == 0,
          'NEG pixels are inside the loss mask with target 0 for a labelled word')
    check(not bool(m[0, 0]), 'unlabelled pixels (0) stay outside the loss mask')
    g_old = torch.as_tensor(np.where(np.isin(gt, [2]), 0, gt))  # P3: ignored -> 0
    check(not bool((g_old > 0)[0, 2]), 'P3 for contrast: the same pixel is outside the mask')

    # the wrapper: passes ignore=(), keeps skip, relabels through get_gt, refuses an un-skipped never-labelled word
    class FakeG:
        words = ['a', 'b', 'c']
        qidx = np.array([0, 1, 2])
    seen = {}

    def fake(G, tiles, img_dir, get_gt, spec, seed, ignore=(), skip=(), log=None, steps=None):
        seen.update(ignore=tuple(ignore), skip=tuple(skip), gt=get_gt(tiles[0]), steps=steps)
        return [], {}
    global _ORIG
    saved, _ORIG = _ORIG, fake
    try:
        _, info = train_ft_neg(FakeG(), ['t'], None, lambda s: gt, {}, 0, ignore=[1], skip=[1], steps=7)
        check(seen['ignore'] == () and seen['skip'] == (1,) and seen['steps'] == 7, 'wrapper: ignore=(), skip kept')
        check(np.array_equal(seen['gt'], neg_gt(gt, [1])) and info['negatives']['classes'] == [1], 'wrapper relabels')
        try:
            train_ft_neg(FakeG(), ['t'], None, lambda s: gt, {}, 0, ignore=[1], skip=[])
            check(False, 'G-skip stops a trained never-labelled word')
        except SystemExit as e:
            check('G-skip' in str(e), 'G-skip stops a trained never-labelled word')
    finally:
        _ORIG = saved
    install()
    check(ft.train_ft is train_ft_neg, 'install() replaces the function cmd_train calls')
    ft.train_ft = _ORIG

    # predictions on a hand-made result
    def r(ftp, nft, nftlab, np_u, land_lo, fl, nu=None):
        return dict(FT_P_U=(ftp, ftp - 1, ftp + 1), N_FT_U=(nft, nft - 1, nft + 1), N_FT_Lab=(nftlab, 0, 0),
                    N_P_U=(np_u, 0, 0), N_FT_land=(0, land_lo, 1), flow=dict(P=dict(to_labelled=fl[0]),
                    R=dict(to_labelled=fl[1]), N=dict(to_labelled=fl[2])), noise=None if nu is None else dict(U=nu))
    res = dict(loveda=r(-10, 6, 0, -4, 0.1, (10, 10, 10)), potsdam=r(1, 0, 0, 1, 0.1, (5, 16, 8)),
               vaihingen=r(-18, 10, -2, -8, -1, (4, 23, 12)), uavid=r(-5, 2, 0, -3, 0.1, (4, 8, 4)),
               dlrsd=r(-5, 2, 0, -1, 0.1, (19, 33, 30)))
    P = {i: ok for i, _, _, _, ok in predictions(res)}
    check(not P['N1'] and P['N2'] and P['N3'] and not P['N4'] and P['N5'],
          'predictions: N1 2 of 4 ⛔ (UAVid, DLRSD 2 < 2.5), N2 4 of 5, N3 potsdam+vaihingen, N4 1 of 5, N5 4 of 5')
    res['uavid'] = r(-5, 3, 0, -3, 0.1, (4, 8, 4), nu=3.5)
    P = {i: ok for i, _, _, _, ok in predictions(res)}
    check(not P['N1'], 'N1: a gain within rerun noise does not count')
    res['uavid'] = r(-5, 3, 0, -3, 0.1, (4, 8, 4), nu=1.0)
    P = {i: ok for i, _, _, _, ok in predictions(res)}
    check(P['N1'], 'N1: 3 of 4 when UAVid recovers half beyond noise')
    print('SAM3FT-NEG-SELFTEST', 'PASS' if good else 'FAIL')
    return good


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('train')
    p.add_argument('--dataset', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--img-cal')
    p.add_argument('--img-ev', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--fair-dir', default=str(ft.pc.FAIR))
    p.add_argument('--alt-root', default='~/outputs/resolve_hist')
    p.add_argument('--units', default='U')
    p.add_argument('--draws')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--save-weights', action='store_true')
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--rec-dir', default=str(REC))
    p.add_argument('--scope-json', default=str(SCOPE_JSON))
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'train': cmd_train, 'card': cmd_card}[a.cmd](a)


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        main()
