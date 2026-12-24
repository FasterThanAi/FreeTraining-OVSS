"""Concept-bank decoding, stage 1: the peeking ceiling (prereg/predict_concept_bank.md).

Question: do SAM 3's score maps for concepts that are NOT in the legend ("greenhouse", "shadow", "paddy field" ...)
carry information about the legend classes that the legend's own score maps lack? Each class is decoded as a
weighted combination of concept maps; the weights are fitted on the evaluation tiles themselves (peeking), so this
is an upper bound for any honest fit of the same form. SAM 3's weights are never touched.

    python scripts/concept_ceiling.py --self-test                                   # CPU, synthetic worlds
    python scripts/concept_ceiling.py prepare --dataset loveda --out ~/outputs/concept_bank/loveda
    (GPU) cache_word_scores.py --pool <out>/pool.json --tiles <out>/tiles.txt --stride <s> --out <out>/cache
    python scripts/concept_ceiling.py score --dataset loveda --cache ~/outputs/concept_bank/loveda/cache \
        --out results/concept_bank/loveda.json

Arms (all on the draw-0 EV300 tiles, at the bank cache's stride, labelled pixels only):
  P_A   published SegEarth-OV3 (legend words composed by max, published tau)              -- recomputed here
  P_C   the record's draw-0 scale + thresholds fitted on the 200 calibration tiles (honest)  -- recomputed here
  P_C*  scale + thresholds fitted on the EV300 tiles themselves (peeking levers)
  L     softmax regression on the legend's own word channels (peeking)
  Cp    the same on legend + bank channels, weights constrained >= 0 (peeking; descriptive only: in a multinomial
        argmax a negative weight can be replaced by positive weights on the rivals, so Cs vs Cp is not a test)
  Cs    the same, signed weights (peeking): the ceiling
  *_h   split-half: fitted on half the EV300 scenes, scored on the other half and vice versa (descriptive)
Decision for L / Cp / Cs: argmax over all classes, the catch-all included (it is a class of the fit).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))

BANK = REPO / 'configs' / 'concept_bank.json'
EPS = 1e-3            # features: log(score + EPS)
PX_PER_TILE = 2000    # fit subsample of labelled pixels per tile (seeded)
L2 = 1e-4
ITERS = 300
SEED = 0
GATE_MAXABS, GATE_AGREE, GATE_PA = 0.02, 0.999, 0.05


# ============================================================================ the fit (torch, CPU)
def fit_softmax(X, y, nc, nonneg=False, iters=ITERS, l2=L2, seed=SEED):
    """Class-balanced multinomial logistic regression, full batch L-BFGS. X (n, d) standardised, y (n,) in [0, nc).
    nonneg: W = softplus(V) >= 0 (biases free). Returns (W (nc, d), b (nc,))."""
    import torch
    torch.manual_seed(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    cnt = np.bincount(y, minlength=nc).astype(float)
    wcls = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1), 0.0)
    wcls = wcls / (wcls[y].mean())
    wt = torch.tensor(wcls, dtype=torch.float32)
    d = X.shape[1]
    V = torch.zeros(nc, d, requires_grad=True)
    b = torch.zeros(nc, requires_grad=True)
    opt = torch.optim.LBFGS([V, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn='strong_wolfe')
    sp = torch.nn.functional.softplus

    def W_of():
        return sp(V - 4.0) if nonneg else V           # softplus(-4) ~ 0.018: starts near zero

    def closure():
        opt.zero_grad()
        W = W_of()
        loss = torch.nn.functional.cross_entropy(Xt @ W.T + b, yt, weight=wt) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return W_of().numpy().astype(np.float64), b.detach().numpy().astype(np.float64)


def feats(Lw, chans, mu, sd):
    """Lw (K, h, w) word scores -> (h*w, d) standardised log features of the chosen channels."""
    F = np.log(Lw[chans].reshape(len(chans), -1).T.astype(np.float64) + EPS)
    return (F - mu) / sd


def confusion(gt, pred, nc):
    m = gt > 0
    g = gt[m].astype(np.int64) - 1
    return np.bincount(g * nc + pred[m], minlength=nc * nc).reshape(nc, nc)


def iou(C):
    nc = C.shape[0]
    tp = np.diag(C).astype(float)
    den = C.sum(1) + C[:, :nc].sum(0) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100.0 * tp / den, np.nan)


def scores(C, real):
    v = iou(C)
    return dict(land=float(np.nanmean(v[real])), full=float(np.nanmean(v)), per_class=[None if np.isnan(x) else float(x) for x in v])


class Probe:
    """One arm: channels, fitted on a set of tiles, applied to tiles."""

    def __init__(self, chans, nc, nonneg):
        self.chans, self.nc, self.nonneg = list(chans), nc, nonneg

    def fit(self, tiles, get, rng):
        Xs, ys = [], []
        for t in tiles:
            Lw, gt = get(t)
            m = (gt > 0).reshape(-1)
            idx = np.flatnonzero(m)
            if len(idx) == 0:
                continue
            sel = rng.choice(idx, min(PX_PER_TILE, len(idx)), replace=False)
            Xs.append(np.log(Lw[self.chans].reshape(len(self.chans), -1).T[sel].astype(np.float64) + EPS))
            ys.append(gt.reshape(-1)[sel].astype(np.int64) - 1)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.W, self.b = fit_softmax((X - self.mu) / self.sd, y, self.nc, self.nonneg)
        return self

    def predict(self, Lw):
        h, w = Lw.shape[1:]
        z = feats(Lw, self.chans, self.mu, self.sd) @ self.W.T + self.b
        return z.argmax(1).reshape(h, w)

    def confusion(self, tiles, get):
        C = np.zeros((self.nc, self.nc), np.int64)
        for t in tiles:
            Lw, gt = get(t)
            C += confusion(gt, self.predict(Lw), self.nc)
        return C


def run_arms(tiles, halves, get, legend_ch, bank_ch, nc, real, log=print):
    """The three probe arms, peeking (fit = score tiles) and split-half."""
    arms = dict(L=(legend_ch, False), Cp=(legend_ch + bank_ch, True), Cs=(legend_ch + bank_ch, False))
    out, probes = {}, {}
    for name, (ch, nn) in arms.items():
        t0 = time.time()
        p = Probe(ch, nc, nn).fit(tiles, get, np.random.default_rng([SEED, 1]))
        probes[name] = p
        out[name] = scores(p.confusion(tiles, get), real)
        C = np.zeros((nc, nc), np.int64)
        for a, b in ((0, 1), (1, 0)):
            q = Probe(ch, nc, nn).fit(halves[a], get, np.random.default_rng([SEED, 2, a]))
            C += q.confusion(halves[b], get)
        out[name + '_h'] = scores(C, real)
        log('    %-3s %3d channels  peek land %.2f full %.2f | split-half land %.2f  (%.0f s)'
            % (name, len(ch), out[name]['land'], out[name]['full'], out[name + '_h']['land'], time.time() - t0))
    return out, probes


def top_weights(p, words, classes, k=5):
    """Readable definitions: the k largest positive and negative weights per class (standardised units)."""
    res = {}
    for c, name in enumerate(classes):
        w = p.W[c]
        o = np.argsort(w)
        res[name] = dict(pos=[(words[p.chans[i]], round(float(w[i]), 3)) for i in o[::-1][:k]],
                         neg=[(words[p.chans[i]], round(float(w[i]), 3)) for i in o[:k]])
    return res


# ============================================================================ prepare (CPU)
def cmd_prepare(a):
    import prompt_ceiling as pc
    B = json.loads(BANK.read_text())
    D = B['datasets'][a.dataset]
    S = pc.selection(a.dataset, draw=0)
    if S['rec']['classes'] != D['classes']:
        raise SystemExit('⛔ class order differs from the record: %s vs %s' % (S['rec']['classes'], D['classes']))
    lw = {w for v in D['legend'].values() for w in v}
    bank = [w for w in B['bank'] if w not in lw]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pool = dict(dataset=a.dataset, prereg=B['prereg'], classes=D['classes'], bg=D['bg'], tau=D['tau'],
                pool=D['legend'], bank=bank, reference_vocabularies=dict(published=D['legend']))
    (out / 'pool.json').write_text(json.dumps(pool, indent=1))
    tiles = sorted(set(S['cal']) | set(S['ev300']))
    (out / 'tiles.txt').write_text('\n'.join(tiles) + '\n')
    print('%s: %d legend words + %d bank concepts = %d queries; %d tiles (200 cal + 300 EV300, draw 0), stride %d'
          % (a.dataset, len(lw), len(bank), len(lw) + len(bank), len(tiles), D['stride']))


# ============================================================================ score (CPU)
def cmd_score(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from argmax_reorder import fit_scale, hist_at
    from fair_eval import load_tile
    B = json.loads(BANK.read_text())
    D = B['datasets'][a.dataset]
    cache = Path(a.cache).expanduser()
    meta = json.loads((cache / '_meta.json').read_text())
    words, owner, s = meta['words'], meta['owner'], int(meta['stride'])
    if s != D['stride']:
        raise SystemExit('⛔ cache stride %d, pre-registered %d' % (s, D['stride']))
    S = pc.selection(a.dataset, draw=0)
    nc, bg, real, tau = S['nc'], S['bg'], S['real'], S['tau']
    classes = S['rec']['classes']
    if classes != D['classes'] or meta['classes'] != classes:
        raise SystemExit('⛔ class order differs between record, bank config and cache')
    legend_ch = [i for i, o in enumerate(owner) if o >= 0]
    bank_ch = [i for i, o in enumerate(owner) if o < 0]
    by_cls = [[i for i, o in enumerate(owner) if o == c] for c in range(nc)]
    ev = S['ev300']
    if S['cs'] != 1:
        raise SystemExit('⛔ the recorded cache is not full resolution (stride %d)' % S['cs'])

    def get(t):
        z = np.load(cache / ('%s.npz' % t))
        return z['words'].astype(np.float32), z['gt'].astype(np.int32)

    # ---- gates: the bank cache's legend channels are the recorded cache
    G = dict(maxabs=0.0, agree_num=0, agree_den=0, gt_equal=True, tiles=len(ev))
    Hev, Hrec = {}, {}
    for t in ev:
        Lw, gt = get(t)
        Lc = np.stack([Lw[ix].max(0) for ix in by_cls])
        Lr, gr = load_tile(S['files_ev'][t], s)
        if Lr.shape != Lc.shape or not np.array_equal(gr, gt):
            G['gt_equal'] = False
            continue
        m = gt > 0
        G['maxabs'] = max(G['maxabs'], float(np.abs(Lc - Lr).max()))
        G['agree_num'] += int((Lc.argmax(0)[m] == Lr.argmax(0)[m]).sum())
        G['agree_den'] += int(m.sum())
        Hev[t], Hrec[t] = pc.hist_of(Lc, gt), pc.hist_of(Lr, gr)
    G['agree'] = G['agree_num'] / max(G['agree_den'], 1)
    tp = np.full(nc, tau)
    pa = sb.land_of(sum(sb.conf_of(Hev[t], tp, bg) for t in Hev), real) if Hev else float('nan')
    pr = sb.land_of(sum(sb.conf_of(Hrec[t], tp, bg) for t in Hrec), real) if Hrec else float('nan')
    G['P_A_bank'], G['P_A_rec'] = pa, pr
    G['ok'] = bool(G['gt_equal'] and G['maxabs'] <= GATE_MAXABS and G['agree'] >= GATE_AGREE and abs(pa - pr) <= GATE_PA)
    print('  gates: gt equal %s, max|bank - record| %.4f (<= %.2f), argmax agreement %.5f (>= %.3f), '
          'P_A bank %.2f vs record %.2f (within %.2f) -> %s'
          % (G['gt_equal'], G['maxabs'], GATE_MAXABS, G['agree'], GATE_AGREE, pa, pr, GATE_PA, '✅' if G['ok'] else '⛔'))
    res = dict(dataset=a.dataset, stride=s, n_legend=len(legend_ch), n_bank=len(bank_ch), words=words, gates=G,
               prereg='prereg/predict_concept_bank.md')
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    if not G['ok']:
        res['stopped'] = 'gate'
        outp.write_text(json.dumps(res, indent=1))
        raise SystemExit('⛔ GATE FAILED: nothing built on this cache may be quoted (root cause first)')

    # ---- published arms on the bank grid
    arms = {}
    arms['P_A'] = scores(sum(sb.conf_of(Hev[t], tp, bg) for t in ev), real)
    s0 = S['s0']
    w_rec, tc_rec = np.asarray(s0['w'], float), np.asarray(s0['tau_c'], float)

    def comp(t):
        Lw, gt = get(t)
        return np.stack([Lw[ix].max(0) for ix in by_cls]), gt
    arms['P_C'] = scores(sum(sb.conf_of(pc.hist_of(*comp(t), w_rec), tc_rec, bg) for t in ev), real)
    # peeking levers: scale + thresholds fitted on the EV300 pixels (the same subsample size as the probes)
    rng = np.random.default_rng([SEED, 3])
    Sx, Gx = [], []
    for t in ev:
        Lc, gt = comp(t)
        m = np.flatnonzero((gt > 0).reshape(-1))
        sel = rng.choice(m, min(PX_PER_TILE, len(m)), replace=False)
        Sx.append(Lc.reshape(nc, -1).T[sel].astype(np.float16).astype(np.float32))
        Gx.append(gt.reshape(-1)[sel])
    Sx, Gx = np.concatenate(Sx), np.concatenate(Gx)
    grid = np.exp(np.linspace(np.log(sb.W_MIN), np.log(sb.W_MAX), sb.W_STEPS))
    w_pk, _ = fit_scale(Sx, Gx, bg, nc, pc.NB, grid, 'real', sb.ROUNDS, sb.ROUNDS, verbose=False)
    tc_pk = pc.fit(hist_at(Sx, Gx, w_pk, nc, pc.NB), bg)
    arms['P_C*'] = scores(sum(sb.conf_of(pc.hist_of(*comp(t), w_pk), tc_pk, bg) for t in ev), real)
    for k in ('P_A', 'P_C', 'P_C*'):
        print('    %-4s land %.2f full %.2f' % (k, arms[k]['land'], arms[k]['full']))

    # ---- probes
    keys = sb.scene_keys(a.dataset, ev)
    uniq = sorted(set(keys))
    perm = list(np.random.default_rng([SEED, 5]).permutation(uniq))
    A = set(perm[: len(uniq) // 2])
    halves = ([t for t, k in zip(ev, keys) if k in A], [t for t, k in zip(ev, keys) if k not in A])
    pr_arms, probes = run_arms(ev, halves, get, legend_ch, bank_ch, nc, real)
    arms.update(pr_arms)
    res.update(arms=arms, scenes=len(uniq), halves=[len(h) for h in halves],
               definitions=top_weights(probes['Cs'], words, classes), definitions_Cp=top_weights(probes['Cp'], words, classes))
    res['diff'] = {k: arms['Cs'][m] - arms[b][m] for k, b, m in
                   [('Cs-P_C', 'P_C', 'land'), ('Cs-L', 'L', 'land'), ('Cs-Cp', 'Cp', 'land'), ('Cs-P_C*', 'P_C*', 'land'),
                    ('Cs-P_C full', 'P_C', 'full'), ('Cs-L full', 'L', 'full')]}
    res['diff']['Cs_h-P_C'] = arms['Cs_h']['land'] - arms['P_C']['land']
    res['diff']['Cs_h-L_h'] = arms['Cs_h']['land'] - arms['L_h']['land']
    outp.write_text(json.dumps(res, indent=1))
    print('  ' + '  '.join('%s %+.2f' % kv for kv in res['diff'].items()))
    print('SCORED %s -> %s' % (a.dataset, outp))


# ============================================================================ scorecard (generated from the predictions)
BARS = [('K1', 'Cs-P_C', 3.0, 'ceiling over the honest levers (200 calibration tiles) >= +3.0'),
        ('K2', 'Cs-L', 1.5, 'bank channels over the legend-only probe >= +1.5')]


def cmd_card(a):
    R = {ds: json.loads(Path(f).read_text()) for ds, f in zip(a.datasets, a.files)}
    lines = ['# Concept-bank decoding, stage 1: scorecard (generated by `scripts/concept_ceiling.py card`)', '',
             'Pre-registration: `prereg/predict_concept_bank.md`. Land-cover mIoU (catch-all excluded) unless marked full.',
             'All probe arms peek (fitted on the tiles they are scored on), except the split-half rows.', '']
    lines += ['| arm | ' + ' | '.join(R) + ' |', '|---|' + '---|' * len(R)]
    for k in ['P_A', 'P_C', 'P_C*', 'L', 'Cp', 'Cs', 'L_h', 'Cp_h', 'Cs_h']:
        lines.append('| %s | ' % k + ' | '.join('%.2f (full %.2f)' % (r['arms'][k]['land'], r['arms'][k]['full'])
                                               if 'arms' in r else '—' for r in R.values()) + ' |')
    lines += ['', '| prediction | bar | ' + ' | '.join(R) + ' | verdict |', '|---|---|' + '---|' * len(R) + '---|']
    verdict = {}
    for name, key, bar, txt in BARS:
        v = [r['diff'][key] if 'diff' in r else float('nan') for r in R.values()]
        ok = [x >= bar for x in v]
        need = len(R)
        verdict[name] = sum(ok) >= need
        lines.append('| %s %s | %+.1f on %s | ' % (name, txt, bar, 'all' if need == len(R) else '>= 1') +
                     ' | '.join('%+.2f' % x for x in v) + ' | %s |' % ('✅' if verdict[name] else '⛔'))
    lines += ['', '**Branch (pre-registered):** ' + (
        'K1 and K2 pass: stage 2 (honest fits at n = 5 / 25 / 200, three draws) may be pre-registered.'
        if verdict['K1'] and verdict['K2'] else
        'K1 or K2 fails: concept-bank decoding is CLOSED as a method on these datasets; no second bank, feature or fit '
        'is tried on these tiles.'),
        '', 'Gates: ' + '; '.join('%s %s (max|Δ| %.4f, agreement %.5f, P_A %.2f vs %.2f)' % (
            ds, '✅' if r['gates']['ok'] else '⛔', r['gates']['maxabs'], r['gates']['agree'], r['gates']['P_A_bank'],
            r['gates']['P_A_rec']) for ds, r in R.items())]
    for ds, r in R.items():
        if 'definitions' in r:
            lines += ['', '## Fitted definitions, %s (signed probe, standardised weights; descriptive)' % ds, '']
            # JSON turns the (word, weight) tuples into lists, and '%' reads a list as one argument
            # (crash 29 Nov 12:31, after both datasets were scored); tuple() makes it the pair again.
            for c, d in r['definitions'].items():
                lines.append('- **%s**: + %s; − %s' % (c, ', '.join('%s %.2f' % tuple(x) for x in d['pos']),
                                                     ', '.join('%s %.2f' % tuple(x) for x in d['neg'])))
    Path(a.out).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


# ============================================================================ self-test
def self_test():
    rng = np.random.default_rng(0)
    nc, h, w = 3, 24, 24
    real = [1, 2]

    def world(kind, n=40):
        """Legend channels 0..2 (one per class), bank channels 3..9. In 'bank' worlds class 2 vs 1 is decided by a
        bank channel the legend does not see, with a NEGATIVE weight on channel 4; in 'null' worlds the legend
        carries everything."""
        T = {}
        for i in range(n):
            gt = rng.integers(1, nc + 1, (h, w))
            L = rng.random((10, h, w)).astype(np.float32) * 0.3
            for c in range(nc):
                L[c][gt == c + 1] += 0.12 if kind == 'null' else 0.25     # null: noisy legend, nothing else
            if kind == 'bank':
                L[[1, 2]] = np.where(np.isin(gt, [2, 3]), 0.5, L[[1, 2]])    # legend cannot split classes 1 and 2
                L[3][gt == 2] += 0.6                                        # class 1 <-> concept 3 high
                L[4][gt == 3] *= 0.05                                       # class 2 <-> concept 4 ABSENT (negative)
            T[str(i)] = (np.clip(L, 0, 1), gt.astype(np.int32))
        return T
    for kind in ('bank', 'null'):
        T = world(kind)
        tiles = sorted(T)
        get = T.__getitem__
        res, probes = run_arms(tiles, (tiles[:20], tiles[20:]), get, [0, 1, 2], list(range(3, 10)), nc, real,
                               log=lambda *x: None)
        dL = res['Cs']['land'] - res['L']['land']
        dH = res['Cs_h']['land'] - res['L_h']['land']
        print('  %s world: L %.1f  Cp %.1f  Cs %.1f  (Cs - L %+.1f, split-half %+.1f)'
              % (kind, res['L']['land'], res['Cp']['land'], res['Cs']['land'], dL, dH))
        if kind == 'bank':
            assert dL > 20 and dH > 20, 'the bank world must show a large bank gain'
            # NOT asserted: Cs > Cp. In a multinomial argmax a negative weight on class c can be replaced by positive
            # weights on its rivals, so positive-only matched signed here (found by this self-test, 27 Nov;
            # the signed-vs-positive prediction was dropped from the pre-registration before any real run).
            assert res['Cp']['land'] - res['L']['land'] > 20, 'positive-only must also find the bank concept'
        else:
            assert abs(dL) < 1.0 and abs(dH) < 1.5, 'no false bank gain in the null world'
    # confusion / iou against brute force
    gt = rng.integers(0, 4, (30, 30))
    pr = rng.integers(0, 3, (30, 30))
    C = confusion(gt, pr, 3)
    m = gt > 0
    for c in range(3):
        tp = ((gt - 1 == c) & (pr == c) & m).sum()
        un = (((gt - 1 == c) | (pr == c)) & m).sum()
        assert abs(iou(C)[c] - 100 * tp / un) < 1e-9
    print('self-test passed: bank world found by Cs and Cp, noisy null world gives no false gain, IoU exact')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sp = ap.add_subparsers(dest='cmd')
    p = sp.add_parser('prepare')
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('score')
    p.add_argument('--dataset', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('card')
    p.add_argument('--datasets', nargs='+', required=True)
    p.add_argument('--files', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    dict(prepare=cmd_prepare, score=cmd_score, card=cmd_card)[a.cmd](a)


if __name__ == '__main__':
    main()
