"""The label-free PAIRWISE prompt check, at scale: does exclusivity predict the sign of
every single-word vocabulary change?

vocab_labelfree.py closed exclusivity as a SEARCH (it rewards words that grab the
undetectable catch-all) but it agreed with the label on 4 of 4 scorable swaps. Four is
not evidence. This scores EVERY single-word decision a word cache allows, relative to the
published vocabulary:

  replace  class c's word set -> {w}            for every pool word w of c
  add      class c's word set -> published + w   for every pool word not in it
  remove   class c's word set -> published - w   where the published set has >1 word

Duplicates (same resulting set) are scored once. For each decision:
  dE = exclusivity change, dC = coverage change (control), dmIoU at the published tau.
A decision is SCORABLE if |dmIoU| >= 0.2; exclusivity AGREES if sign(dE) == sign(dmIoU).
Labels are read only to score. Statistic, sample (8192 px/tile, seed 0) and the 0.2 bar
are inherited unchanged from vocab_labelfree.py.

Pre-registration: prereg/predict_vocab_pairwise.md.

    python scripts/vocab_pairwise.py --words ~/outputs/loveda_words/cache --md ~/outputs/vpw/loveda.md
    python scripts/test_vocab_pairwise.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vocab_labelfree as V                                     # noqa: E402

SCORABLE = 0.2
GATE_TOL = 0.3
GATE_REFS = ('published', 'lowveg')        # references with a recorded eval.py number


# ----------------------------------------------------------------- helpers
def sign_test_p(k, n):
    """One-sided binomial P(X >= k | n, 0.5)."""
    if n == 0:
        return float('nan')
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float('nan')

    def rank(x):
        o = np.argsort(x, kind='mergesort')
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        for v in np.unique(x):                     # average ties
            m = x == v
            r[m] = r[m].mean()
        return r
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def decisions(owner_sets, published):
    """-> list of (cls, family, word_idx, new_set). Replacement labels win on duplicates."""
    out, seen = [], set()
    for c, pool in enumerate(owner_sets):
        pub = tuple(sorted(published[c]))
        cand = []
        for w in pool:
            cand.append(('replace', w, (w,)))
        for w in pool:
            if w not in pub:
                cand.append(('add', w, tuple(sorted(set(pub) | {w}))))
            elif len(pub) > 1:
                cand.append(('remove', w, tuple(sorted(set(pub) - {w}))))
        for fam, w, v in cand:
            if v == pub or (c, v) in seen:
                continue
            seen.add((c, v))
            out.append((c, fam, w, v))
    return out


def summarise(rows, key='dE'):
    sc = [r for r in rows if abs(r['dmiou']) >= SCORABLE]
    ag = [r for r in sc if (r[key] > 0) == (r['dmiou'] > 0)]
    n, k = len(sc), len(ag)
    return dict(n=n, k=k, rate=(100 * k / n) if n else float('nan'), p=sign_test_p(k, n))


# ----------------------------------------------------------------- run
def run(args, log=print):
    meta, X, G, ntiles = V.load_words(args.words, args.px, args.limit)
    classes, bg, tau, words = meta['classes'], int(meta['bg']), float(meta['tau']), meta['words']
    owner = meta['owner']
    nc = len(classes)
    owner_sets = [[i for i, o in enumerate(owner) if o == c] for c in range(nc)]
    pf = Path(args.pool or meta.get('pool_file', '')).expanduser()
    if not pf.is_file():
        raise SystemExit(f'pool file {pf} not found; pass --pool')
    P = json.loads(pf.read_text())
    wpos = {w: i for i, w in enumerate(words)}
    refs = {n: [tuple(sorted(wpos[w] for w in v[cls])) for cls in classes]
            for n, v in P['reference_vocabularies'].items()}
    log(f'{P.get("dataset", "?")}: {ntiles} tiles, {len(G)} px, {len(words)} words, tau {tau}')

    gates = {}
    for n, v in refs.items():
        m = V.miou_at(V.compose(X, v), G, tau, bg, nc)[0]
        r = P.get('recorded_eval', {}).get(n)
        gates[n] = dict(miou=m, recorded=r,
                        ok=None if (r is None or n not in GATE_REFS) else abs(m - r) <= GATE_TOL)
        log(f'  ref {n:10s} {m:.2f}' + ('' if r is None else f'  recorded {r:.2f}'))

    pub = refs['published']
    S = V.compose(X, pub)
    E0, C0 = V.exclusivity(S), V.coverage(S)
    m0, r0, _ = V.miou_at(S, G, tau, bg, nc)
    rows = []
    for c, fam, w, v in decisions(owner_sets, pub):
        S[:, c] = X[:, list(v)].max(1)
        m, r, _ = V.miou_at(S, G, tau, bg, nc)
        rows.append(dict(cls=classes[c], c=c, catchall=(c == bg), family=fam,
                         word=words[w], new='+'.join(words[i] for i in v),
                         dE=V.exclusivity(S) - E0, dC=V.coverage(S) - C0,
                         dmiou=m - m0, dreal=r - r0))
        S[:, c] = X[:, list(pub[c])].max(1)
    log(f'  {len(rows)} decisions')

    # one-step label-free vocabulary: per REAL class, the max-dE decision if dE > 0
    def one_step(key):
        v = list(pub)
        for c in range(nc):
            if c == bg:
                continue
            cand = [(r[key], r) for r in rows if r['c'] == c]
            if not cand:
                continue
            best = max(cand, key=lambda t: t[0])
            if best[0] > 0:
                v[c] = tuple(sorted(wpos[x] for x in best[1]['new'].split('+')))
        return v, V.miou_at(V.compose(X, v), G, tau, bg, nc)[0]
    vE, mE = one_step('dE')
    vO, mO = one_step('dmiou')                       # PEEKS: per-class best single change
    real = [r for r in rows if not r['catchall']]
    catch = [r for r in rows if r['catchall']]
    sr = [r for r in real if abs(r['dmiou']) >= SCORABLE]
    res = dict(dataset=P.get('dataset', '?'), gates=gates, base=m0, rows=rows,
               real=summarise(real), catch=summarise(catch), all=summarise(rows),
               real_cov=summarise(real, 'dC'), catch_cov=summarise(catch, 'dC'),
               rho_real=spearman([r['dE'] for r in sr], [r['dmiou'] for r in sr]),
               fam={f: summarise([r for r in real if r['family'] == f])
                    for f in ('replace', 'add', 'remove')},
               one_step=dict(miou=mE, vocab=['+'.join(words[i] for i in x) for x in vE]),
               oracle_step=dict(miou=mO, vocab=['+'.join(words[i] for i in x) for x in vO]))
    return res, dict(tiles=ntiles, px=len(G))


# ----------------------------------------------------------------- predictions
def _rate_ok(s, need, bar):
    if s['n'] < need:
        return f'{s["k"]}/{s["n"]} (UNDERPOWERED, < {need})', False
    ok = s['rate'] >= bar and s['p'] < 0.05
    return f'{s["k"]}/{s["n"]} = {s["rate"]:.0f}%, sign-test p {s["p"]:.3g}', ok


def predictions(res):
    """The pre-registered list; the verdict table is generated from it."""
    d, out = res['dataset'], []
    gate = [(n, g) for n, g in res['gates'].items() if g['ok'] is not None]
    out.append(('G0', 'gated references reproduce recorded mIoU within 0.3',
                ', '.join(f'{n} {g["miou"]:.2f}/{g["recorded"]:.2f}' for n, g in gate),
                all(g['ok'] for _, g in gate) and bool(gate)))
    if d == 'LoveDA':
        v, ok = _rate_ok(res['real'], 8, 70)
        out.append(('P1 ⭐ kill', 'real-class decisions: agreement ≥ 70% and p < 0.05 (≥ 8 scorable)',
                    v, ok))
        c = res['catch']
        out.append(('P2', 'catch-all decisions: agreement ≤ 50%',
                    f'{c["k"]}/{c["n"]}', c['n'] > 0 and c['rate'] <= 50))
        a, b = res['real']['rate'], res['real_cov']['rate']
        out.append(('P3', 'real-class: exclusivity agreement ≥ coverage agreement + 15 points',
                    f'{a:.0f}% vs {b:.0f}%', not math.isnan(a) and not math.isnan(b) and a >= b + 15))
        out.append(('P5', 'Spearman(dE, dmIoU) over scorable real-class decisions ≥ 0.5',
                    f'{res["rho_real"]:+.3f}', res['rho_real'] >= 0.5))
    if d == 'Potsdam':
        v, ok = _rate_ok(res['real'], 5, 70)
        out.append(('P4 ⭐ out of sample', 'real-class decisions: agreement ≥ 70% and p < 0.05 '
                    '(≥ 5 scorable)', v, ok))
        g = [r for r in res['rows'] if r['cls'] == 'grass' and r['new'] == 'low vegetation']
        if g:
            r = g[0]
            out.append(('P4b', 'grass → low vegetation: dE < 0 (label: −2.71)',
                        f'dE {r["dE"]:+.5f}, dmIoU {r["dmiou"]:+.2f}', r['dE'] < 0))
    base, m1 = res['base'], res['one_step']['miou']
    out.append(('P6', 'one-step label-free vocabulary (real classes) ≥ published − 0.3',
                f'{m1:.2f} vs {base:.2f} ({m1 - base:+.2f})', m1 >= base - 0.3))
    return out


def report(res, info, args):
    L = [f'# Pairwise prompt check — {res["dataset"]}\n',
         f'- cache `{args.words}` | tiles {info["tiles"]} | sampled px {info["px"]} '
         f'({args.px}/tile, seed {V.SEED}) | scorable |ΔmIoU| ≥ {SCORABLE}\n',
         '## Verdicts (prereg/predict_vocab_pairwise.md)\n',
         '| | prediction | measured | |', '|---|---|---|---|']
    for pid, txt, val, ok in predictions(res):
        L.append(f'| {pid} | {txt} | {val} | {"✅" if ok else "⛔"} |')
    L += ['\n## Agreement summary\n', '| set | exclusivity | coverage (control) |', '|---|---|---|']
    for nm, a, b in (('real classes', res['real'], res['real_cov']),
                     ('catch-all', res['catch'], res['catch_cov'])):
        L.append(f'| {nm} | {a["k"]}/{a["n"]} ({a["rate"]:.0f}%, p {a["p"]:.3g}) | '
                 f'{b["k"]}/{b["n"]} ({b["rate"]:.0f}%) |')
    for f, s in res['fam'].items():
        L.append(f'| real, `{f}` | {s["k"]}/{s["n"]} | — |')
    L.append(f'\nSpearman(ΔE, ΔmIoU), scorable real classes: {res["rho_real"]:+.3f}')
    L.append(f'\nOne-step label-free vocabulary: **{res["one_step"]["miou"]:.2f}** '
             f'(published {res["base"]:.2f}; per-class oracle step {res["oracle_step"]["miou"]:.2f}, '
             f'peeks) — `{"; ".join(res["one_step"]["vocab"])}`')
    L += ['\n## Every decision\n',
          '| class | family | new set | ΔE | Δcov | ΔmIoU | Δexcl | scorable | E agrees |',
          '|---|---|---|---|---|---|---|---|---|']
    for r in sorted(res['rows'], key=lambda r: (r['catchall'], r['cls'], -r['dmiou'])):
        sc = abs(r['dmiou']) >= SCORABLE
        ag = (r['dE'] > 0) == (r['dmiou'] > 0)
        L.append(f'| {r["cls"]}{" (catch-all)" if r["catchall"] else ""} | {r["family"]} | '
                 f'{r["new"]} | {r["dE"]:+.5f} | {r["dC"]:+.5f} | {r["dmiou"]:+.2f} | '
                 f'{r["dreal"]:+.2f} | {"yes" if sc else "no"} | '
                 + (('✅' if ag else '⛔') if sc else '—') + ' |')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--words', required=True)
    ap.add_argument('--pool', default=None)
    ap.add_argument('--px', type=int, default=V.PX_PER_TILE)
    ap.add_argument('--limit', type=int, default=0, help='smoke test only')
    ap.add_argument('--md', default=None)
    args = ap.parse_args()
    res, info = run(args)
    text = report(res, info, args)
    print('\n' + text)
    if args.md:
        p = Path(args.md).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f'\nwritten: {p}')


if __name__ == '__main__':
    main()
