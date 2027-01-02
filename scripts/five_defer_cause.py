#!/usr/bin/env python
"""Cause of the G-rep stop on LoRA, DLRSD draw 3 (prereg/predict_five_defer.md, amendment A1).
  side --path rec|new --config C --img-ev DIR   GPU, from ~/SegEarth-OV-3: one code path with training replaced by 'record every input, load the saved weights'
  report [--exact-only] | selftest              CPU: the reading rule of the amendment"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'benchmark')]
import evaluate as E             # noqa: E402
import five_defer as D           # noqa: E402
import five_draws as fd          # noqa: E402

MAIN = D.OUT
DIAG, ARM, DRAW, SPAN = MAIN / 'diag', 'LR', 3, 1.5
REC_F, NEW_F = 'F_dlrsd_d3_L5.npz', 'LR_d3.npz'


def digest(x):
    """A hash of nested tensors, arrays, lists and plain values."""
    h = hashlib.sha256()

    def go(v):
        if hasattr(v, 'detach'):
            v = v.detach().cpu()
            v = (v.float() if v.is_floating_point() else v).numpy()
        if isinstance(v, np.ndarray):
            h.update(str((v.shape, v.dtype)).encode() + np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode())
                go(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b'[%d' % len(v))
            for y in v:
                go(y)
        elif isinstance(v, (str, int, float, bool, type(None))):
            h.update(repr(v).encode())
        else:
            raise SystemExit('⛔ digest: cannot hash %s' % type(v))
    go(x)
    return h.hexdigest()


def side(a):
    import torch
    import sam3_finetune as ft
    import sam3ft_lora as lo
    out = DIAG / a.path
    out.mkdir(parents=True, exist_ok=True)
    W = torch.load(MAIN / 'W_LR_d3.pt', map_location='cpu', weights_only=True)
    inst = lo.install

    def fake(G, tiles, img_dir, get_gt, spec, seed, ignore=(), skip=(), log=None, steps=None):
        groups, trained = ft.param_groups(G.sam, spec['top'])
        cap = dict(tiles=list(tiles), images=[hashlib.sha256(Path(img_dir(s)).read_bytes()).hexdigest() for s in tiles], labels=[digest(np.asarray(get_gt(s))) for s in tiles],
                   spec={k: spec[k] for k in sorted(spec)}, seed=int(seed), ignore=list(ignore), skip=list(skip), steps=int(steps or spec['steps']),
                   start=digest([(n, p) for n, p in trained]), groups=[{k: v for k, v in g.items() if k != 'params'} for g in groups], words=list(G.words),
                   text=digest(G.txt), qidx=digest(np.asarray([int(q) for q in G.qidx])), size=repr(G.ms), thr=float(G.conf_thr), model=digest([(n, p) for n, p in G.sam.named_parameters()]))
        (out / 'inputs.json').write_text(json.dumps(cap, indent=1))
        if sorted(W) != sorted(n for n, _ in trained):
            raise SystemExit('⛔ other weight names')
        with torch.no_grad():
            for n, p in trained:
                p.copy_(W[n].to(p.device, p.dtype))
        return trained, dict(loss=[1.0, 0.5], s_per_step=0.0)

    def install():
        inst()
        ft.train_ft = fake
    lo.install = install
    if a.path == 'rec':
        fd.cmd_train(argparse.Namespace(arm=ARM, dataset='dlrsd', config=a.config, img_ev=a.img_ev, img_cal=a.img_ev, draws=str(DRAW), out=str(out), limit=0))
    else:
        D.OUT, D.REP_EACH = out, 99.0
        D.cmd_run(argparse.Namespace(arm=ARM, config=a.config, img_ev=a.img_ev, draws=str(DRAW), limit=0))
    print('SIDE %s DONE' % a.path)


def same(ca, cb, za, zb, ta, tb):
    """Names of everything that differs between the two paths."""
    bad = [k for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)]
    return bad + ([] if np.array_equal(za, zb) else ['score counts']) + ([] if np.array_equal(ta, tb) else ['thresholds'])


def reading(bad, runs):
    if bad:
        return 'CODE FAULT', 'the two paths differ in: ' + ', '.join(bad)
    s = max(runs) - min(runs)
    return ('TRAINING NOISE' if s >= SPAN else 'UNEXPLAINED'), 'the recorded code alone spans %.2f over %d same-seed runs (limit %.1f)' % (s, len(runs), SPAN)


def report(a):
    ca, cb = (json.loads((DIAG / p / 'inputs.json').read_text()) for p in ('rec', 'new'))
    r, n = np.load(DIAG / 'rec' / REC_F), np.load(DIAG / 'new' / NEW_F)
    bad = same(ca, cb, r['FT_B'], n['X'], json.loads(str(r['meta']))['tau'], json.loads(str(n['meta']))['tau']['X'])
    land = np.array(E.split('dlrsd')['land_cover'])
    print('Exact test: %d training inputs, the thresholds and the counts of %d tiles compared; %s' % (len(ca), len(n['X']), 'all identical ✅' if not bad else '⛔ differ: %s' % bad))
    if a.exact_only:
        print('EXACT', 'FAIL' if bad else 'PASS')
        return
    names = json.loads(str(r['meta']))['classes']
    U, rows = json.loads(str(np.load(MAIN / NEW_F)['meta']))['U'], [('recorded run', fd.OUT / 'LR' / REC_F, 'FT_B')]
    rows += [('recorded code, rerun %d' % i, DIAG / ('rerun%d' % i) / REC_F, 'FT_B') for i in (1, 2, 3)] + [('gate run (new path)', MAIN / NEW_F, 'X')]
    lab, v, I = [c for c in land if c not in U], [], []
    print('\n| run | land-cover mIoU | labelled classes | missing classes | `dock` IoU |\n|---|---|---|---|---|')
    for t, f, k in rows:
        x = E.iou(np.load(f)[k].sum(0).astype(float))
        v.append(float(np.nanmean(x[land])))
        I.append(x)
        print('| %s | %.2f | %.2f | %.2f | %.1f |' % (t, v[-1], np.nanmean(x[lab]), np.nanmean(x[U]), x[names.index('dock')]))
    sp = np.ptp(np.stack(I), 0)
    print('\nIoU range over the five runs, per class: ' + ', '.join('%s%s %.1f' % (names[c], ' (missing)' if c in U else '', sp[c]) for c in sorted(land, key=lambda c: -sp[c])))
    k, why = reading(bad, v[:4])
    print('\n**Reading by the rule: %s** (%s).\n' % (k, why))
    print('CAUSE', k)


def selftest(_):
    z, c = np.arange(6).reshape(2, 3), dict(seed=1, text='a')
    ok = [not same(c, dict(c), z, z.copy(), [.1], [.1]), same(c, dict(c, seed=2), z, z, [.1], [.1]) == ['seed'], same(c, c, z, z + 1, [.1], [.2]) == ['score counts', 'thresholds'],
          same(c, dict(seed=1), z, z, [], []) == ['text'], digest([z, {'a': 1}]) == digest([z.copy(), {'a': 1}]) != digest([z + 1, {'a': 1}]),
          reading(['seed'], [1, 9])[0] == 'CODE FAULT', reading([], [27.0, 28.5])[0] == 'TRAINING NOISE', reading([], [27.0, 28.4])[0] == 'UNEXPLAINED']
    print('CAUSE-SELFTEST', 'PASS' if all(ok) else 'FAIL %s' % ok)
    sys.exit(not all(ok))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = p.add_subparsers(dest='cmd', required=True)
    s = q.add_parser('side')
    s.add_argument('--path', choices=('rec', 'new'), required=True)
    s.add_argument('--config', required=True)
    s.add_argument('--img-ev', required=True)
    s.set_defaults(f=side)
    s = q.add_parser('report')
    s.add_argument('--exact-only', action='store_true')
    s.set_defaults(f=report)
    q.add_parser('selftest').set_defaults(f=selftest)
    a = p.parse_args()
    a.f(a)
