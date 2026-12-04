#!/usr/bin/env python
"""Yan's text predictor s_c on our never-labelled classes (prereg/predict_yan_sc.md, Y1-Y4). CPU only.

s_c = max_j cos(t_c, t_j), j over the labelled words of the unit; t = SAM 3's text vector (primary: mean of
text_memory_resized over non-padding tokens; secondary: end-of-text token of the 1024-d encoder output).
Outcome: Delta_c = IoU_FT(c) - IoU_P(c), mean of the three recorded draws, at 25 (anchor25 record) and 200 tiles
(scope record).

    python scripts/yan_sc.py selftest
    CUDA_VISIBLE_DEVICES= python scripts/yan_sc.py run       # env segov3, reads ~/SegEarth-OV-3 weights
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEG = Path('~/SegEarth-OV-3').expanduser()
OUT = ROOT / 'results' / 'yan_sc'
DS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
REC25 = ROOT / 'results/sam3ft/sam3ft_anchor25.json'
REC200 = ROOT / 'results/sam3ft/sam3ft_scope.json'
PREFIX = 'detector.backbone.language_backbone.'
NPERM, SEED = 10000, 0


# ---------------------------------------------------------------- statistics
def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):                       # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def centre(x, groups):
    x, groups = np.asarray(x, float), np.asarray(groups)
    out = x.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = x[m] - x[m].mean()
    return out


def perm_p(s, d, groups, stratified, nperm=NPERM, seed=SEED):
    """one-sided p of rho < observed (rho negative expected): share of permutations with rho <= observed."""
    rng = np.random.default_rng(seed)
    s, d, groups = np.asarray(s, float), np.asarray(d, float), np.asarray(groups)
    stat = (lambda s_: spearman(centre(s_, groups), centre(d, groups))) if stratified else \
        (lambda s_: spearman(s_, d))
    obs = stat(s)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    hits = 0
    for _ in range(nperm):
        sp = s.copy()
        if stratified:
            for ix in idx:
                sp[ix] = s[rng.permutation(ix)]
        else:
            sp = s[rng.permutation(len(s))]
        hits += stat(sp) <= obs + 1e-12
    return obs, (hits + 1) / (nperm + 1)


def s_c(vecs, unseen, seen):
    """vecs: (n_classes, d) L2-normalised. returns {c: max_j cos} for c in unseen."""
    return {c: float(max(vecs[c] @ vecs[j] for j in seen)) for c in unseen}


# ---------------------------------------------------------------- records
def outcomes():
    a = json.load(open(REC25))
    s = json.load(open(REC200))
    rows, gates = [], {}
    for ds in DS:
        x, y = a['per'][ds], s['per'][ds]
        assert x['U'] == y['U'] and x['seen'] == y['seen'] and x['classes'] == y['classes'], ds
        d25 = {c: x['per_class']['FT'][c] - x['per_class']['P'][c] for c in x['U']}
        d200 = {c: y['per_class']['FT'][c] - y['per_class']['P'][c] for c in y['U']}
        g25 = float(np.mean(list(d25.values()))) - a['room']['line'][ds]['FT_P_U']
        g200 = float(np.mean(list(d200.values()))) - (y['mean']['FT']['U'] - y['mean']['P']['U'])
        gates[ds] = dict(rec25=g25, rec200=g200)
        for c in x['U']:
            rows.append(dict(ds=ds, c=c, name=x['classes'][c], d25=d25[c], d200=d200[c],
                             p=x['per_class']['P'][c], ft25=x['per_class']['FT'][c], ft200=y['per_class']['FT'][c]))
    return a, rows, gates


# ---------------------------------------------------------------- SAM 3 text vectors
def load_encoder():
    import torch
    sys.path.insert(0, str(SEG))
    from sam3.model_builder import _create_text_encoder
    enc = _create_text_encoder(str(SEG / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'))
    sd = torch.load(SEG / 'weights/sam3/sam3.pt', map_location='cpu', mmap=True, weights_only=False)
    sd = sd.get('model', sd)
    sub = {k[len(PREFIX):]: v for k, v in sd.items() if k.startswith(PREFIX)}
    res = enc.load_state_dict(sub, strict=False)
    miss, extra = list(res.missing_keys), list(res.unexpected_keys)
    enc.eval()
    return enc, len(sub), miss, extra


def encode(enc, phrases):
    """returns (primary (n, 256), secondary (n, 1024)) L2-normalised, float64."""
    import torch
    with torch.no_grad():
        mask, mem, _ = enc(list(phrases), device='cpu')         # mask True = padding; mem (seq, b, 256)
        valid = (~mask).float().T.unsqueeze(-1)                  # (seq, b, 1)
        prim = (mem * valid).sum(0) / valid.sum(0)
        tok = enc.tokenizer(list(phrases), context_length=enc.context_length)
        _, x = enc.encoder(tok)                                  # (b, seq, 1024)
        sec = x[torch.arange(x.shape[0]), tok.argmax(dim=-1)]
    f = lambda t: (t / t.norm(dim=-1, keepdim=True)).double().numpy()
    return f(prim), f(sec)


def class_vectors(enc, names):
    """names: list of 'a,b' strings (one per class). class vector = normalised mean of its phrases' vectors."""
    P, S = [], []
    for nm in names:
        ph = [p.strip() for p in nm.split(',') if p.strip()]
        p, s = encode(enc, ph)
        P.append(p.mean(0)); S.append(s.mean(0))
    n = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True)
    return n(np.array(P)), n(np.array(S))


def vocab(ds):
    return [l.strip() for l in open(SEG / 'configs' / ('cls_%s.txt' % ds)) if l.strip()]


# ---------------------------------------------------------------- run
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    a, rows, gates = outcomes()
    ok_rec = all(abs(g['rec25']) <= 0.01 and abs(g['rec200']) <= 0.01 for g in gates.values())
    print('G-rec', {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in gates.items()}, '✅' if ok_rec else '⛔')
    if not ok_rec:
        raise SystemExit('G-rec failed: stop')
    enc, n, miss, extra = load_encoder()
    ok_load = n > 0 and not miss and not extra
    print('G-load: %d tensors, missing %d, unexpected %d %s' % (n, len(miss), len(extra), '✅' if ok_load else '⛔'))
    if not ok_load:
        raise SystemExit('G-load failed: stop (missing %s, unexpected %s)' % (miss[:5], extra[:5]))
    p1, s1 = encode(enc, ['road', 'low vegetation', 'building,house'])
    p2, s2 = encode(enc, ['road', 'low vegetation', 'building,house'])
    det = float(max(np.abs(p1 - p2).max(), np.abs(s1 - s2).max()))
    print('G-det: max |delta| %.3g %s' % (det, '✅' if det == 0 else '⛔'))
    if det != 0:
        raise SystemExit('G-det failed: stop')

    words = {}
    for ds in DS:
        names = vocab(ds)
        rec = a['per'][ds]['classes']
        if len(names) != len(rec):
            raise SystemExit('vocabulary %s has %d classes, record %d' % (ds, len(names), len(rec)))
        for nm, rc in zip(names, rec):
            if nm.split(',')[0].strip() != rc:
                raise SystemExit('vocabulary order %s: %r vs record %r' % (ds, nm, rc))
        P, S = class_vectors(enc, names)
        x = a['per'][ds]
        sp, ss = s_c(P, x['U'], x['seen']), s_c(S, x['U'], x['seen'])
        near_p = {c: x['seen'][int(np.argmax([P[c] @ P[j] for j in x['seen']]))] for c in x['U']}
        for r in rows:
            if r['ds'] == ds:
                r['s'] = sp[r['c']]; r['s_eot'] = ss[r['c']]; r['nearest'] = x['classes'][near_p[r['c']]]
        words[ds] = names

    g = [r['ds'] for r in rows]
    res = {}
    for b in ('25', '200'):
        d = [r['d' + b] for r in rows]
        rho, p = perm_p([r['s'] for r in rows], d, g, stratified=True)
        rho_raw, p_raw = perm_p([r['s'] for r in rows], d, g, stratified=False)
        rho_eot, p_eot = perm_p([r['s_eot'] for r in rows], d, g, stratified=True)
        res[b] = dict(rho=rho, p=p, rho_raw=rho_raw, p_raw=p_raw, rho_eot=rho_eot, p_eot=p_eot)
    within = {}
    for ds in DS[:4]:
        rr = [r for r in rows if r['ds'] == ds]
        hi = max(rr, key=lambda r: r['s'])
        lo = min(rr, key=lambda r: r['s'])
        within[ds] = dict(hi=hi['name'], lo=lo['name'], ok=hi['d25'] < lo['d25'])
    rr = [r for r in rows if r['ds'] == 'dlrsd']
    rho_dlr = spearman([r['s'] for r in rr], [r['d25'] for r in rr])

    preds = [
        dict(id='Y1', star='⭐', prediction='25 tiles: primary rho(s_c, Delta_c) < 0 with stratified permutation p < 0.05',
             measured='rho %+.2f, p %.3f (raw pooled %+.2f, p %.3f)' % (res['25']['rho'], res['25']['p'],
                                                                         res['25']['rho_raw'], res['25']['p_raw']),
             ok=res['25']['rho'] < 0 and res['25']['p'] < 0.05),
        dict(id='Y2', star='', prediction='200 tiles: the same',
             measured='rho %+.2f, p %.3f (raw pooled %+.2f, p %.3f)' % (res['200']['rho'], res['200']['p'],
                                                                         res['200']['rho_raw'], res['200']['p_raw']),
             ok=res['200']['rho'] < 0 and res['200']['p'] < 0.05),
        dict(id='Y3', star='', prediction='two-class datasets: the higher-s_c class has the lower Delta at 25 tiles on >= 3 of 4',
             measured=', '.join('%s %s' % (k, '✓' if v['ok'] else '✗') for k, v in within.items())
             + ' (DLRSD within rho %+.2f, descriptive)' % rho_dlr,
             ok=sum(v['ok'] for v in within.values()) >= 3),
        dict(id='Y4', star='', prediction='end-of-text vector gives rho of the same sign as the primary at both budgets',
             measured='25: %+.2f vs %+.2f; 200: %+.2f vs %+.2f' % (res['25']['rho_eot'], res['25']['rho'],
                                                                 res['200']['rho_eot'], res['200']['rho']),
             ok=all(np.sign(res[b]['rho_eot']) == np.sign(res[b]['rho']) for b in ('25', '200'))),
    ]
    out = dict(rows=rows, stats=res, within=within, rho_dlrsd_within=rho_dlr, gates=dict(rec=gates, load=n, det=det),
               words=words, predictions=preds)
    json.dump(out, open(OUT / 'yan_sc.json', 'w'), indent=1)
    card(out)


def card(out):
    L = ['# Yan\'s text predictor on our never-labelled classes: scorecard', '',
         'Generated by `scripts/yan_sc.py` from `prereg/predict_yan_sc.md`. s_c = max cosine of a never-labelled class '
         'to the labelled words (SAM 3 text vectors); Delta = IoU after fine-tuning (FT) − published (P), mean of three '
         'draws. Descriptive (14 classes per budget).', '',
         '| id | | prediction | measured | |', '|---|---|---|---|---|']
    for p in out['predictions']:
        L.append('| %s | %s | %s | %s | %s |' % (p['id'], p['star'], p['prediction'], p['measured'],
                                                 '✅' if p['ok'] else '⛔'))
    L += ['', '| dataset | class | nearest labelled word | s_c | s_c (end-of-text) | P | Delta 25 | Delta 200 |',
          '|---|---|---|---|---|---|---|---|']
    for r in out['rows']:
        L.append('| %s | %s | %s | %.3f | %.3f | %.2f | %+.2f | %+.2f |' % (
            r['ds'], r['name'], r['nearest'], r['s'], r['s_eot'], r['p'], r['d25'], r['d200']))
    open(OUT / 'SCORECARD.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


# ---------------------------------------------------------------- self-test
def selftest():
    ok = True
    ok &= abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    ok &= abs(spearman([1, 2, 2, 3], [1, 2, 2, 3]) - 1) < 1e-12               # ties
    ok &= np.allclose(rankdata([3, 1, 2, 2]), [3, 0, 1.5, 1.5])
    g = ['a', 'a', 'b', 'b']
    ok &= np.allclose(centre([1, 3, 10, 20], g), [-1, 1, -5, 5])
    # perfect within-group negative association, opposite between groups: stratified sees it, raw may not
    s = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.15, 0.85]
    d = [5, -5, 104, 96, 3, -3, 205, 195]
    gg = ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']
    rho, p = perm_p(s, d, gg, stratified=True, nperm=2000)
    ok &= rho < -0.95 and p <= 1 / 16 + 0.02          # 2^4 within-group orders; centring mixes magnitudes, so not exactly -1
    rho0, p0 = perm_p([0.5] * 8, d, gg, stratified=True, nperm=200)
    ok &= p0 == 1.0                                                          # constant s: no evidence
    v = np.eye(3)
    v[2] = [0.6, 0.8, 0]
    ok &= abs(s_c(v, [2], [0, 1])[2] - 0.8) < 1e-12
    _, rows, gates = outcomes()
    ok &= len(rows) == 14
    ok &= all(abs(x['rec25']) <= 0.01 and abs(x['rec200']) <= 0.01 for x in gates.values())
    print('YAN-SC-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    cmd = sys.argv[1:2]
    if cmd == ['selftest']:
        sys.exit(0 if selftest() else 1)
    if cmd == ['run']:
        run()
    else:
        raise SystemExit(__doc__)
