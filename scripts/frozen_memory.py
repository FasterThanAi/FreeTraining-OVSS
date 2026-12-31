#!/usr/bin/env python
"""Frozen memory as a use of the labelled tiles (prereg/predict_frozen_memory.md). Nothing is trained.
  python scripts/frozen_memory.py selftest
  python scripts/frozen_memory.py run --dataset loveda [--features /dev/shm/memory28] [--limit N]      # GPU; writes ~/fable_outputs/frozen_memory/<dataset>.npz
  python scripts/frozen_memory.py card                                                                 # CPU; results/frozen_memory/{frozen_memory.json,SCORECARD.md}
Independent of frozen_memory/*.py (another assistant's code); only the feature files (32 x 32 x 1024, unit length, DINOv3 ViT-L/16 satellite) are shared."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('~/fable_outputs/frozen_memory').expanduser()
CURVE = Path('~/fable_outputs/label_curve').expanduser()
DS = ('loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd')
CACHE = dict(loveda=('loveda_full_all',) * 2, potsdam=('potsdam_full',) * 2, dlrsd=('dlrsd_full',) * 2, vaihingen=('vaihingen_train_full', 'vaihingen_full'), uavid=('uavid_train_full', 'uavid_val_full'))
K, TEMP, GRID, NB = 20, .04, 32, 200


# ------------------------------------------------------------------ the method
def patch_of(h, w):
    """Patch index (row-major, 32 x 32) of every pixel of an h x w label grid."""
    return (np.arange(h) * GRID // h)[:, None] * GRID + (np.arange(w) * GRID // w)[None]


def shares(gt, nc, drop=()):
    """gt (h, w), 0-based, negative = no label -> (kept patches, class shares). Classes in drop count as no label."""
    p, g = patch_of(*gt.shape).ravel(), gt.ravel()
    ok = (g >= 0) & ~np.isin(g, list(drop))
    c = np.zeros((GRID * GRID, nc))
    np.add.at(c, (p[ok], g[ok]), 1.)
    keep = np.flatnonzero(c.sum(1))
    return keep, c[keep] / c[keep].sum(1, keepdims=True)


def vote(q, keys, val, torch):
    """q (1024, d), keys (m, d), val (m, nc) -> (nc, 32, 32)."""
    s, i = torch.topk(q @ keys.T, K, dim=1)
    return torch.einsum('pk,pkc->cp', torch.softmax(s.float() / TEMP, 1), val[i]).reshape(-1, GRID, GRID)


def evidence(S, tau, bg, torch):
    """Zero-label scores (nc, h, w) -> s / (max + tau); the catch-all counts at least tau (a sink row is added when it is not a class)."""
    m = S.max(0).values
    if bg < len(S):
        S = S.clone()
        S[bg] = S[bg].clamp_min(tau)
    else:
        S = torch.cat([S, torch.full_like(S[:1], tau)])
    return S / (m + tau)


def published(S, tau, bg, torch):
    """The recorded rule: argmax, kept if the binned score reaches the binned threshold."""
    m, p = S.max(0)
    return torch.where((m * NB).long().clamp(0, NB - 1) >= round(tau * NB), p, torch.full_like(p, bg))


def fused(v, E, torch):
    v = torch.nn.functional.interpolate(v[None], E.shape[1:], mode='bilinear', align_corners=False)[0]
    if len(E) > len(v):
        v = torch.cat([v, torch.zeros_like(v[:1])])
    return (v + E).argmax(0)


# ------------------------------------------------------------------ data
def draws(ds):
    J = json.loads((ROOT / 'benchmark/splits' / (ds + '.json')).read_text())
    D = [dict(draw=d['draw'], cal=sorted(d['cal200']), n5=sorted(d['n5']), n25=sorted(d['n25']), ev=d['ev300']) for d in J['draws']]
    for i in range(3, 10):
        r = json.loads((CURVE / ('levD_%s_d%d.json' % (ds, i))).read_text())
        o = [str(x) for x in np.random.default_rng([0, i, 7]).permutation(sorted(r['cal']))]
        if sorted(o[:25]) != sorted(r['params']['25']['cal']):
            raise SystemExit('G-sub: %s draw %d: the 25 tiles differ from the record' % (ds, i))
        D.append(dict(draw=i, cal=sorted(r['cal']), n5=sorted(o[:5]), n25=sorted(o[:25]), ev=r['ev']))
    for d in D:
        if set(d['cal']) & set(d['ev']) or not set(d['n5']) <= set(d['n25']) <= set(d['cal']):
            raise SystemExit('G-sub: %s draw %d: tiles overlap' % (ds, d['draw']))
    return J, D


def reference(ds, i, n=25):
    z = np.load(CURVE / ('D_%s_d%d_n25.npz' % (ds, i)) if i > 2 else ROOT / 'benchmark/arms' / ('arms_%s_d%d%s.npz' % (ds, i, '' if n == 25 else '_n%d' % n)))
    return {k: z[k] for k in z.files if k != 'meta'}


def run(a):
    import torch
    J, D = draws(a.dataset)
    nc, real, tau = len(J['classes']), J['land_cover'], J['published_tau']
    bg = nc if J['catch_all'] is None else J['catch_all']
    W, fc, fe = max(nc, bg + 1), *[Path(a.features) / c for c in CACHE[a.dataset]]
    cc, ce = [Path('~/outputs').expanduser() / c / 'cache' for c in CACHE[a.dataset]]
    st = {}
    for c in (cc, ce):
        m = json.loads((c / '_meta.json').read_text()) if (c / '_meta.json').exists() else {}
        st[c] = J['grid_stride'] // (m.get('stride') or 1)
    dev, U = torch.device('cuda'), [real[p::3] for p in range(3)]
    need, banks = sorted({t for d in D for t in d['n25']}), {}
    lab = {t: np.load(cc / (t + '.npz'))['gt'][::st[cc], ::st[cc]].astype(int) - 1 for t in need}
    key = {t: np.load(fc / (t + '.npy')) for t in need}
    for d in D:
        for name, tiles, drop in [('5', d['n5'], ()), ('25', d['n25'], ())] + ([('U%d' % p, d['n25'], U[p]) for p in range(3)] if d['draw'] == 0 else []):
            q = [shares(lab[t], nc, drop) for t in tiles]
            v = np.concatenate([x[1] for x in q])
            if drop and v[:, drop].any():
                raise SystemExit('G-u: an unlabelled class has a vote')
            banks[d['draw'], name] = (torch.from_numpy(np.concatenate([key[t][x[0]] for t, x in zip(tiles, q)])).to(dev), torch.from_numpy(v).float().to(dev))
    where = {}
    for d in D:
        for t in d['ev'][:a.limit or None]:
            where.setdefault(t, []).append(d['draw'])
    res, zero, t0 = {}, {}, time.time()
    for n, (t, ds_) in enumerate(sorted(where.items())):
        with np.load(ce / (t + '.npz')) as z:
            S = torch.from_numpy(z['logits'][:, ::st[ce], ::st[ce]].astype(np.float16).astype(np.float32)).to(dev)
            g = torch.from_numpy(z['gt'][::st[ce], ::st[ce]].astype(np.int64) - 1).to(dev)
        f = torch.from_numpy(np.load(fe / (t + '.npy'))).to(dev)
        E, pa, ok = evidence(S, tau, bg, torch), published(S, tau, bg, torch), g >= 0
        conf = lambda p: torch.bincount(g[ok] * W + p[ok], minlength=nc * W).reshape(nc, W).cpu().numpy().astype(np.int32)   # noqa: E731
        zero[t] = conf(pa)
        for i in ds_:
            for (j, name), (X, V) in banks.items():
                if j != i:
                    continue
                p = fused(vote(f, X, V, torch), E, torch)
                res[i, name, t] = conf(p)
                if name[0] == 'U':
                    u = torch.zeros(W, dtype=torch.bool, device=dev)
                    u[U[int(name[1])]] = True
                    if (u[p] & (p != pa)).any():
                        raise SystemExit('G-u: an unlabelled class gained a pixel')
                    q = torch.where(u[pa], pa, p)
                    if not torch.equal(u[q], u[pa]):
                        raise SystemExit('G-u: deferral does not restore the original decisions')
                    res[i, name + 'D', t] = conf(q)
        if n % 200 == 0:
            print(a.dataset, n, len(where), '%.0f s' % (time.time() - t0), flush=True)
    out = {}
    for d in D:
        i, ev = d['draw'], d['ev'][:a.limit or None]
        r = reference(a.dataset, i)
        if list(map(str, r['ev']))[:len(ev)] != list(map(str, ev)) or not np.array_equal(np.stack([zero[t] for t in ev]), r['P_A'][:len(ev)]):
            raise SystemExit('G-zero: %s draw %d does not repeat the recorded zero-label counts' % (a.dataset, i))
        for name in sorted({k[1] for k in res if k[0] == i}):
            out['d%d_%s' % (i, name)] = np.stack([res[i, name, t] for t in ev])
    print('G-zero exact on %d draws; %.0f s for %d tiles' % (len(D), time.time() - t0, len(where)))
    if not a.limit:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / (a.dataset + '.npz'), **out)
        print('RUN_DONE', a.dataset)


# ------------------------------------------------------------------ scores
def iou(c, real):
    d = np.diagonal(c, axis1=-2, axis2=-1)
    u = c.sum(-1) + c.sum(-2)[..., :d.shape[-1]] - d
    return 100 * np.mean(d[..., real] / np.maximum(u[..., real], 1), -1)


_SC = {}


def scene_of(ds, t):
    """The paper's scenes (prompt_stageb.scene_keys), checked against the released split files. A first version read UAVid's seven parts as one scene (fixed before
    any interval was reported)."""
    if ds not in _SC:
        import prompt_stageb as sb
        J = json.loads((ROOT / 'benchmark/splits' / (ds + '.json')).read_text())
        for d in J['draws']:
            k = list(d['scene'])
            if list(map(str, sb.scene_keys(ds, k))) != [str(d['scene'][x]) for x in k]:
                raise SystemExit('G-scene: %s: scenes differ from the released splits' % ds)
        _SC[ds] = {}
    if t not in _SC[ds]:
        import prompt_stageb as sb
        _SC[ds][t] = str(sb.scene_keys(ds, [t])[0])
    return _SC[ds][t]


def boot(A, B, tiles, ds, cols, scene=None, n=2000):
    """A, B: lists (one per draw) of per-tile counts. Mean over draws of mIoU(A) - mIoU(B) on cols; scenes resampled once for all draws."""
    sc = [np.array([scene[t] if scene else scene_of(ds, t) for t in ev]) for ev in tiles]
    names = np.unique(np.concatenate(sc))
    ix = [np.searchsorted(names, s) for s in sc]
    r = np.random.default_rng(0)
    w = np.vstack([np.ones(len(names)), r.multinomial(len(names), np.ones(len(names)) / len(names), n)])
    d = np.zeros((n + 1, len(A)))
    for i, (a, b) in enumerate(zip(A, B)):
        s = []
        for x in (a, b):
            t = np.zeros((len(names), *x.shape[1:]))
            np.add.at(t, ix[i], x)
            s.append(iou(np.tensordot(w, t, 1), cols))
        d[:, i] = s[0] - s[1]
    m = d.mean(1)
    return dict(d=round(float(m[0]), 2), ci=np.round(np.percentile(m[1:], [2.5, 97.5]), 2).tolist(), draws=np.round(d[0], 2).tolist(), scenes=len(names))


def card(_):
    R, V = {}, []
    for ds in DS:
        J, D = draws(ds)
        z, real = np.load(OUT / (ds + '.npz')), J['land_cover']
        other = np.load(ROOT / 'frozen_memory' / (ds + '.npz'))
        x = dict(classes=J['classes'])
        for n, col in (('5', 4), ('25', 5)):
            gap = [abs(float(iou(z['d%d_%s' % (i, n)].sum(0), real) - iou(other['d%d' % i][:, col].sum(0), real))) for i in range(3)]
            if max(gap) > .1:
                raise SystemExit('G-same: %s %s tiles: %s' % (ds, n, gap))
            x['gap' + n] = round(max(gap), 4)
            for tag, sel in (('old', range(3)), ('new', range(3, 10)), ('ten', range(10))):
                ev, A = [D[i]['ev'] for i in sel], [z['d%d_%s' % (i, n)] for i in sel]
                r25 = [reference(ds, i) for i in sel]
                y = dict(memory=round(float(np.mean([iou(a.sum(0), real) for a in A])), 2), zero=round(float(np.mean([iou(r['P_A'].sum(0), real) for r in r25])), 2))
                y['zero_diff'] = boot(A, [r['P_A'] for r in r25], ev, ds, real)
                if n == '25':
                    y['tuned_diff'], y['fusion_diff'] = [boot(A, [r[k] for r in r25], ev, ds, real) for k in ('P_C', 'FS')]
                if tag == 'old':
                    ref = [reference(ds, i, int(n)) for i in sel]
                    y['arms'] = {k: dict(land=round(float(np.mean([iou(r[k].sum(0), real) for r in ref])), 2), diff=boot(A, [r[k] for r in ref], ev, ds, real)) for k in ('P_A', 'P_C', 'FS', 'FT', 'LR', 'FTS', 'FTE', 'FTES', 'LRS') if all(k in r for r in ref)}
                x[tag + n] = y
        import frozen_memory_held as fh
        x['held'] = fh.cells(ds, J, D[0], z, iou, boot)
        R[ds] = x
    h = [c for ds in DS for c in R[ds]['held']]
    n5, dl = R['loveda']['new5']['zero_diff'], R['dlrsd']['new5']['zero_diff']
    V.append(('M1', n5['ci'][0] > 0 and sum(v > 0 for v in n5['draws']) >= 6, 'LoveDA, 5 tiles, new draws: %+.2f %s, positive in %d of 7' % (n5['d'], n5['ci'], sum(v > 0 for v in n5['draws']))))
    for i, k in (('M2', 'zero_diff'), ('M3', 'tuned_diff')):
        w = [ds for ds in DS if R[ds]['new25'][k]['ci'][0] > 0]
        V.append((i, len(w) >= 4, '%d of 5 (%s)' % (len(w), ', '.join('%s %+.2f %s' % (ds, R[ds]['new25'][k]['d'], R[ds]['new25'][k]['ci']) for ds in DS))))
    V.append(('M4', dl['ci'][1] < 0, 'DLRSD, 5 tiles, new draws: %+.2f %s' % (dl['d'], dl['ci'])))
    V.append(('M5', sum(c['mem_ft']['d'] < 0 for c in h) >= 14 and all(c['defer_exact'] for c in h), 'below the fine-tune in %d of %d, interval below 0 in %d; deferral exact in %d' % (sum(c['mem_ft']['d'] < 0 for c in h), len(h), sum(c['mem_ft']['ci'][1] < 0 for c in h), sum(c['defer_exact'] for c in h))))
    o = ROOT / 'results/frozen_memory'
    o.mkdir(exist_ok=True)
    (o / 'frozen_memory.json').write_text(json.dumps(dict(per=R, verdicts=[dict(id=i, ok=bool(k), text=t) for i, k, t in V]), indent=1))
    L = ['# Frozen memory: scorecard', '', 'Generated by `scripts/frozen_memory.py card` from `prereg/predict_frozen_memory.md`. Land-cover mIoU; 95% intervals over scenes, draws paired.', '', '| | verdict | measured |', '|---|---|---|']
    L += ['| %s | %s | %s |' % (i, 'holds' if k else 'FAILS', t) for i, k, t in V]
    L += ['', '| dataset | tiles | draws | zero-label | memory | - zero-label | - tuned rule | - frozen fusion |', '|---|---|---|---|---|---|---|---|']
    f = lambda e: '%+.2f [%.2f, %.2f]' % (e['d'], *e['ci']) if e else ''   # noqa: E731
    L += ['| %s | %s | %s | %.2f | %.2f | %s | %s | %s |' % (ds, n, dict(old='0-2', new='3-9')[t], R[ds][t + n]['zero'], R[ds][t + n]['memory'], f(R[ds][t + n]['zero_diff']), f(R[ds][t + n].get('tuned_diff')), f(R[ds][t + n].get('fusion_diff'))) for ds in DS for n in ('5', '25') for t in ('old', 'new')]
    L += ['', '| unlabelled classes (25 tiles, draw 0) | zero-label | memory | fine-tune | memory - fine-tune | memory + deferral, labelled classes - fine-tune + deferral |', '|---|---|---|---|---|---|']
    L += ['| %s: %s | %.2f | %.2f | %.2f | %s | %s |' % (c['ds'], ', '.join(c['names']), c['zero'], c['memory'], c['ft'], f(c['mem_ft']), f(c['lab_defer'])) for c in h]
    (o / 'SCORECARD.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def selftest(_):
    import torch
    r, ok = np.random.default_rng(0), {}
    g = np.array([[0, 0, 1, -1], [0, 1, 1, 2]]).repeat(32, 0).repeat(32, 1)                                   # 64 x 128: each patch is 2 x 4 pixels
    k, v = shares(g, 3)
    ok['shares'] = len(k) == 7 * 128 and np.allclose(v.sum(1), 1) and v[0].tolist() == [1, 0, 0] and 24 not in k and v[list(k).index(16 * 32 + 31)].tolist() == [0, 0, 1]
    k2, v2 = shares(g, 3, drop=(1,))
    ok['drop'] = not v2[:, 1].any() and len(k2) == 4 * 128
    ok['patch'] = patch_of(300, 200)[299, 199] == 1023 and patch_of(300, 200)[9, 6] == 0 and patch_of(300, 200)[10, 7] == 33
    q, X = [torch.nn.functional.normalize(torch.from_numpy(r.standard_normal((n, 8))).float(), dim=1) for n in (1024, 50)]
    Y = torch.from_numpy(r.dirichlet(np.ones(3), 50)).float()
    a = vote(q, X, Y, torch)
    s = (q[77] @ X.T).numpy()
    o = np.argsort(-s)[:K]
    e = np.exp((s[o] - s[o].max()) / TEMP)
    ok['vote'] = np.allclose(a[:, 77 // 32, 77 % 32].numpy(), (e[:, None] * Y.numpy()[o]).sum(0) / e.sum(), atol=1e-5)
    S = torch.from_numpy(r.random((3, 40, 40))).float()
    for bg, name in ((0, 'catch-all'), (3, 'sink')):
        p = fused(torch.zeros(3, 32, 32), evidence(S, .7, bg, torch), torch)
        m, w = S.max(0)
        far = (m - .7).abs() > .01                                                                           # away from the binned threshold the empty memory must give the published map
        ok['empty memory = published, ' + name] = bool((p == published(S, .7, bg, torch))[far].all())
    c = np.array([[[3, 1], [0, 4]]])
    ok['iou'] = abs(iou(c[0], [0, 1]) - 100 * (3 / 4 + 4 / 5) / 2) < 1e-9
    b = boot([np.repeat(c, 6, 0)], [np.repeat(c, 6, 0)], [list('abcdef')], '', [0, 1], scene={x: x for x in 'abcdef'})
    ok['boot of equal arms'] = b['d'] == 0 and b['ci'] == [0, 0]
    print('FROZEN-MEMORY selftest', 'PASS' if all(ok.values()) else 'FAIL', ok)
    return 0 if all(ok.values()) else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('selftest', 'run', 'card'))
    ap.add_argument('--dataset')
    ap.add_argument('--features', default='/dev/shm/memory28')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    sys.exit(dict(selftest=selftest, run=run, card=card)[a.cmd](a))
