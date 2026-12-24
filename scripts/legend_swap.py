"""Legend-swap test: specification vs recognition on the same pixels (prereg/predict_legend_swap.md).

The ground truth is re-labelled by a merge two classes -> one (e.g. forest + agricultural -> "vegetation"). Nothing
visual changes; only the convention does. Three ways of telling frozen SAM 3 (SegEarth-OV3) the new convention:
  name   the merged class is scored by SAM 3's map for the new NAME ("vegetation")           -- one new query
  def    the merged class is scored by max over the members' maps ("forest or agricultural")  -- a one-line definition
  C_x(k) per-class scale + thresholds fitted on k labelled tiles of the new legend, on top of arm x
Measures: the specification gap def - name with no labels, the same gap at equal labels (C_def(k) - C_name(k)),
and, descriptively, the smallest k with C_name(k) >= def (confounded: the levers also fix other classes).

    python scripts/legend_swap.py --self-test
    python scripts/legend_swap.py prepare --dataset loveda --out ~/fable_outputs/legend_swap/loveda
    (GPU) cache_word_scores.py --pool <out>/pool.json --tiles <out>/tiles_<split>.txt --stride s --out <out>/cache_<split>
    python scripts/legend_swap.py score --dataset loveda --dir ~/fable_outputs/legend_swap/loveda --out results/legend_swap/loveda.json
    python scripts/legend_swap.py card --files results/legend_swap/*.json --out results/legend_swap/SCORECARD.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))

# ---- fixed 27 Nov 2026, before any name map exists ------------------------------------------------------------------
MERGES = {
    'loveda': [('vegetation', ['forest', 'agricultural']), ('built-up area', ['building', 'road'])],
    'potsdam': [('vegetation', ['grass', 'tree']), ('built-up area', ['building', 'road'])],
    'vaihingen': [('vegetation', ['grass', 'tree']), ('built-up area', ['building', 'road'])],
}
ALT = {'vegetation': 'vegetated land', 'built-up area': 'urban area'}    # second phrasing: descriptive only
DATA = {
    'loveda': dict(config='configs/cfg_loveda.py', stride=8,
                   dirs=dict(ev=('data/LoveDA/img_dir/val', 'data/LoveDA/ann_dir/val'))),
    'potsdam': dict(config='configs/cfg_potsdam.py', stride=4,
                    dirs=dict(ev=('data/Potsdam/img_dir/val', 'data/Potsdam/ann_dir/val'))),
    'vaihingen': dict(config='configs/cfg_vaihingen.py', stride=4,
                      dirs=dict(ev=('data/Vaihingen/img_dir/val', 'data/Vaihingen/ann_dir/val'),
                                cal=('data/Vaihingen/img_dir/train', 'data/Vaihingen/ann_dir/train'))),
}
BUDGETS = [5, 25, 200]
S1_BAR, S1_REFUTE = 3.0, 1.0
GATE_MAXABS, GATE_AGREE = 0.02, 0.999


# ============================================================================ legend arithmetic (pure numpy)
def merge_map(classes, bg, real, members):
    """Old class index -> new index. The merged class takes the first member's place; the second is removed."""
    i, j = (classes.index(m) for m in members)
    keep = [c for c in range(len(classes)) if c != j]
    pos = {c: n for n, c in enumerate(keep)}
    mp = np.array([pos[i] if c == j else pos[c] for c in range(len(classes))])
    return mp, int(mp[bg]), sorted({int(mp[r]) for r in real}), int(mp[i]), keep


def remap_gt(gt, mp):
    out = np.zeros_like(gt)
    m = gt > 0
    out[m] = mp[gt[m] - 1] + 1
    return out


def legend_scores(L, keep, merged_new, merged_score):
    """L (nc, h, w) original class scores -> (nc-1, h, w) with the merged class's channel replaced."""
    Lp = L[keep].copy()
    Lp[merged_new] = merged_score
    return Lp


def merge_confusion(C, mp, n_new):
    """Original (nc, ncol) confusion -> merged (n_new, n_new) by summing rows and columns (ncol == nc here)."""
    out = np.zeros((n_new, n_new), np.int64)
    np.add.at(out, (mp[:, None], mp[None, :]), C)
    return out


# ============================================================================ arms (uses the project's lever code)
def tile_conf(L, gt, taus, bg, w=None):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    return np.asarray(sb.conf_of(pc.hist_of(L, gt, w), taus, bg), np.int64)


def fit_levers(tiles_L, bg, nc):
    """Scale + thresholds on every labelled pixel of the given (L, gt) tiles, the recorded recipe (fair_eval
    defaults)."""
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from argmax_reorder import fit_scale, hist_at
    Sx = np.concatenate([L[:, gt > 0].T for L, gt in tiles_L]).astype(np.float16).astype(np.float32)
    Gx = np.concatenate([gt[gt > 0] for _, gt in tiles_L])
    grid = np.exp(np.linspace(np.log(sb.W_MIN), np.log(sb.W_MAX), sb.W_STEPS))
    w, _ = fit_scale(Sx, Gx, bg, nc, pc.NB, grid, 'real', sb.ROUNDS, sb.ROUNDS, verbose=False)
    tc = pc.fit(hist_at(Sx, Gx, w, nc, pc.NB), bg)
    return np.asarray(w, float), np.asarray(tc, float)


def land(C, real):
    import prompt_stageb as sb
    v = sb.iou_batch(np.asarray(C)[None])[0]
    return float(np.nanmean(v[real])), float(np.nanmean(v)), [None if np.isnan(x) else float(x) for x in v]


def boot_diff(Ca, Cb, keys, real, draw=0):
    """Paired scene bootstrap of land(Ca) - land(Cb); Ca, Cb (n_tiles, k, k). Returns est, lo, hi (95%)."""
    import prompt_stageb as sb
    W = sb.boot_weights(keys, draw)
    A = np.tensordot(W, Ca, 1)
    B = np.tensordot(W, Cb, 1)
    da = np.nanmean(sb.iou_batch(A)[:, real], 1) - np.nanmean(sb.iou_batch(B)[:, real], 1)
    return float(da[0]), float(np.percentile(da[1:], 2.5)), float(np.percentile(da[1:], 97.5))


def score_merge(ev, cal_sets, getL, getN, classes, bg, real, tau, name, members, keys, log=print):
    """One (dataset, merge) cell. getL(t) -> (L (nc,h,w), gt) recorded class scores; getN(t, word) -> name map."""
    nc = len(classes)
    mp, bg2, real2, mnew, keep = merge_map(classes, bg, real, members)
    n2 = nc - 1
    i, j = (classes.index(m) for m in members)
    t_pub, t_pub2 = np.full(nc, tau), np.full(n2, tau)

    def arm(t, kind, word=name):
        L, gt = getL(t)
        g2 = remap_gt(gt, mp)
        if kind == 'def':
            s = np.maximum(L[i], L[j])
        elif kind == 'name':
            s = getN(t, word)
        elif kind == 'both':
            s = np.maximum(np.maximum(L[i], L[j]), getN(t, word))
        return legend_scores(L, keep, mnew, s), g2

    res = dict(name=name, members=members, merged_index=mnew, real=real2, bg=bg2, arms={}, per_tile={})
    # gate G-def: the definition arm equals the original predictions with labels merged, exactly
    Corig = sum(tile_conf(*getL(t), t_pub, bg) for t in ev)
    stacks = {}
    for kind, word in [('name', name), ('def', name), ('both', name), ('alt', ALT[name])]:
        k2 = 'name' if kind == 'alt' else kind
        stacks[kind] = np.stack([tile_conf(*arm(t, k2, word), t_pub2, bg2) for t in ev])
    res['gate_def'] = bool(np.array_equal(merge_confusion(Corig, mp, n2), stacks['def'].sum(0)))
    for kind, S in stacks.items():
        res['arms']['A_' + kind] = land(S.sum(0), real2)
    # levers on k labelled tiles of the new legend
    for kind in ('name', 'def'):
        for k in BUDGETS:
            w, tc = fit_levers([arm(t, kind) for t in cal_sets[k]], bg2, n2)
            S = np.stack([tile_conf(*arm(t, kind), tc, bg2, w) for t in ev])
            stacks['C_%s_%d' % (kind, k)] = S
            res['arms']['C_%s_%d' % (kind, k)] = land(S.sum(0), real2)
    res['gap'] = boot_diff(stacks['def'], stacks['name'], keys, real2)
    res['gap_alt'] = boot_diff(stacks['def'], stacks['alt'], keys, real2)
    dv = res['arms']['A_def'][0]
    price = next((str(k) for k in [0] + BUDGETS
                  if (res['arms']['A_name'][0] if k == 0 else res['arms']['C_name_%d' % k][0]) >= dv), '>200')
    res['price'] = price
    res['gap_200'] = boot_diff(stacks['C_def_200'], stacks['C_name_200'], keys, real2)   # S2: at equal labels
    res['gap_25'] = boot_diff(stacks['C_def_25'], stacks['C_name_25'], keys, real2)
    m = res['arms']
    log('    %-14s gate-def %s | A_name %.2f  A_def %.2f  (gap %+.2f [%+.2f, %+.2f]; alt %+.2f) | C_name 5/25/200 '
        '%.2f %.2f %.2f | C_def 5/25/200 %.2f %.2f %.2f | price %s'
        % (name, '✅' if res['gate_def'] else '⛔', m['A_name'][0], m['A_def'][0], *res['gap'], res['gap_alt'][0],
           m['C_name_5'][0], m['C_name_25'][0], m['C_name_200'][0], m['C_def_5'][0], m['C_def_25'][0],
           m['C_def_200'][0], price))
    return res


# ============================================================================ prepare / score / card
def cmd_prepare(a):
    import prompt_ceiling as pc
    S = pc.selection(a.dataset, draw=0)
    D = DATA[a.dataset]
    words = [n for n, _ in MERGES[a.dataset]] + [ALT[n] for n, _ in MERGES[a.dataset]]
    vocab = {c: [c] for c in S['rec']['classes']} if a.dataset != 'loveda' else None
    if a.dataset == 'loveda':
        vocab = json.loads((REPO / 'configs' / 'concept_bank.json').read_text())['datasets']['loveda']['legend']
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pool = dict(dataset=a.dataset, prereg='prereg/predict_legend_swap.md', classes=S['rec']['classes'],
                bg=S['bg'], tau=S['tau'], pool=vocab, bank=words, reference_vocabularies=dict(published=vocab))
    (out / 'pool.json').write_text(json.dumps(pool, indent=1))
    if 'cal' in D['dirs']:
        (out / 'tiles_ev.txt').write_text('\n'.join(sorted(S['ev300'])) + '\n')
        (out / 'tiles_cal.txt').write_text('\n'.join(sorted(S['cal'])) + '\n')
    else:
        (out / 'tiles_ev.txt').write_text('\n'.join(sorted(set(S['ev300']) | set(S['cal']))) + '\n')
    print('%s: %d legend words + %d names; splits %s; stride %d'
          % (a.dataset, sum(len(v) for v in vocab.values()), len(words), list(D['dirs']), D['stride']))


def cmd_score(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile
    D = DATA[a.dataset]
    s = D['stride']
    base = Path(a.dir).expanduser()
    S = pc.selection(a.dataset, draw=0)
    classes, bg, real, tau = S['rec']['classes'], S['bg'], S['real'], S['tau']
    cache = {sp: base / ('cache_' + sp) for sp in D['dirs']}
    meta = {sp: json.loads((c / '_meta.json').read_text()) for sp, c in cache.items()}
    for sp, m in meta.items():
        if int(m['stride']) != s or m['classes'] != classes:
            raise SystemExit('⛔ %s cache: stride %s / classes differ from the pre-registration' % (sp, m['stride']))
    words = meta['ev']['words']
    owner = meta['ev']['owner']
    by_cls = [[q for q, o in enumerate(owner) if o == c] for c in range(len(classes))]
    split_of = {t: ('cal' if 'cal' in cache and t in S['cal'] else 'ev') for t in set(S['ev300']) | set(S['cal'])}
    files = {t: (S['files_cal'][t] if (S['sep'] and t in S['cal']) else S['files_ev'][t]) for t in split_of}
    memo = {}

    def load(t):
        if t not in memo:
            z = np.load(cache[split_of[t]] / ('%s.npz' % t))
            memo[t] = (z['words'].astype(np.float32), z['gt'].astype(np.int32))
        return memo[t]

    from fair_eval import cache_stride
    cs_ev = cache_stride(S['ev_cache'])
    cs_cal = cache_stride(S['cal_cache']) if S['sep'] else cs_ev
    for c in {cs_ev, cs_cal}:
        if s % c:
            raise SystemExit('⛔ recorded cache stride %d does not divide %d' % (c, s))
    rec_k = {t: s // (cs_cal if (S['sep'] and t in S['cal']) else cs_ev) for t in split_of}
    G = dict(maxabs=0.0, num=0, den=0, gt_equal=True)

    def getL(t):
        L, gt = load_tile(files[t], rec_k[t])
        return L, gt

    for t in split_of:                                  # gate G-leg on every tile (EV300 and calibration)
        Lw, gw = load(t)
        Lr, gr = getL(t)
        Lc = np.stack([Lw[ix].max(0) for ix in by_cls])
        if Lc.shape != Lr.shape or not np.array_equal(gw, gr):
            G['gt_equal'] = False
            break
        m = gr > 0
        G['maxabs'] = max(G['maxabs'], float(np.abs(Lc - Lr).max()))
        G['num'] += int((Lc.argmax(0)[m] == Lr.argmax(0)[m]).sum())
        G['den'] += int(m.sum())
    G['agree'] = G['num'] / max(G['den'], 1)
    G['ok'] = bool(G['gt_equal'] and G['maxabs'] <= GATE_MAXABS and G['agree'] >= GATE_AGREE)
    print('  G-leg: gt equal %s, max|Δ| %.4f, agreement %.5f -> %s'
          % (G['gt_equal'], G['maxabs'], G['agree'], '✅' if G['ok'] else '⛔'))
    out = dict(dataset=a.dataset, stride=s, gates=dict(leg=G), prereg='prereg/predict_legend_swap.md', cells=[])
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    if not G['ok']:
        out['stopped'] = 'gate'
        outp.write_text(json.dumps(out, indent=1))
        raise SystemExit('⛔ G-leg failed: root cause first')
    wi = {w: q for q, w in enumerate(words)}

    def getN(t, word):
        return load(t)[0][wi[word]]
    ev = S['ev300']
    cal_sets = {k: sb.cal_subset(S, k) for k in BUDGETS}
    keys = sb.scene_keys(a.dataset, ev)
    for name, members in MERGES[a.dataset]:
        out['cells'].append(score_merge(ev, cal_sets, getL, getN, classes, bg, real, tau, name, members, keys))
    out['gates']['def'] = all(c['gate_def'] for c in out['cells'])
    outp.write_text(json.dumps(out, indent=1))
    if not out['gates']['def']:
        raise SystemExit('⛔ G-def failed: the definition arm is not the merged original (code fault)')
    print('SCORED %s -> %s' % (a.dataset, outp))


def cmd_card(a):
    R = [json.loads(Path(f).read_text()) for f in a.files]
    cells = [(r['dataset'], c) for r in R for c in r.get('cells', [])]
    L = ['# Legend-swap test: scorecard (generated by `scripts/legend_swap.py card`)', '',
         'Pre-registration: `prereg/predict_legend_swap.md`. Land-cover mIoU on the new legend, draw-0 EV300 tiles, '
         'paired scene intervals.', '',
         '| dataset | merge | A_name | A_def | def − name [95%] | alt phrasing gap | C_name 5 / 25 / 200 | '
         'C_def 5 / 25 / 200 | gap at 25 tiles | gap at 200 tiles [95%] | price (descriptive) |', '|' + '---|' * 11]
    for ds, c in cells:
        m = c['arms']
        L.append('| %s | %s = %s | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | %+.2f | %.2f / %.2f / %.2f | %.2f / %.2f / %.2f '
                 '| %+.2f | %+.2f [%+.2f, %+.2f] | %s tiles |'
                 % (ds, c['name'], ' + '.join(c['members']), m['A_name'][0], m['A_def'][0], *c['gap'],
                    c['gap_alt'][0], m['C_name_5'][0], m['C_name_25'][0], m['C_name_200'][0], m['C_def_5'][0],
                    m['C_def_25'][0], m['C_def_200'][0], c['gap_25'][0], *c['gap_200'], c['price']))
    n = len(cells)
    s1 = sum(c['gap'][0] >= S1_BAR and c['gap'][1] > 0 for _, c in cells)
    ref = sum(c['gap'][0] <= S1_REFUTE for _, c in cells)
    s2 = sum(c['gap_200'][0] > 0 and c['gap_200'][1] > 0 for _, c in cells)
    v1, v2 = s1 >= 4, s2 >= 4
    L += ['', '| prediction | result | verdict |', '|---|---|---|',
          '| S1 ⭐ def − name ≥ +%.1f with interval > 0 on ≥ 4 of %d cells | %d of %d | %s |' % (S1_BAR, n, s1, n, '✅' if v1 else '⛔'),
          '| S2 ⭐ the definition still adds at 200 labelled tiles (C_def(200) − C_name(200) > 0, interval > 0) on ≥ 4 of %d | %d of %d | %s |'
          % (n, s2, n, '✅' if v2 else '⛔'),
          '| refutation line: def − name ≤ +%.1f on ≥ 4 of %d | %d of %d | %s |'
          % (S1_REFUTE, n, ref, n, 'REFUTED' if ref >= 4 else 'not triggered'), '',
          'Gates: ' + '; '.join('%s G-leg %s, G-def %s' % (r['dataset'], '✅' if r['gates']['leg']['ok'] else '⛔',
                                                            '✅' if r['gates'].get('def') else '⛔') for r in R)]
    L += ['', '**Branch (pre-registered):** ' + (
        'REFUTED: SAM 3 reads these conventions from the merged name; the specification thesis is wrong for merges.'
        if ref >= 4 else
        'S1 and S2 pass: a written definition carries what neither the name nor 200 tiles of calibration carry; stage 2 '
        '(the datasets\' published class definitions on the original legends, and FT on the new legend) may be '
        'pre-registered.' if v1 and v2 else
        'Mixed: report per cell; no thesis claim beyond the passing cells.')]
    Path(a.out).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


# ============================================================================ self-test
def self_test():
    rng = np.random.default_rng(0)
    classes, bg, real, tau = ['bg', 'a', 'b', 'c'], 0, [1, 2, 3], 0.3
    mp, bg2, real2, mnew, keep = merge_map(classes, bg, real, ['b', 'c'])
    assert list(mp) == [0, 1, 2, 2] and bg2 == 0 and real2 == [1, 2] and mnew == 2 and keep == [0, 1, 2]
    gt = np.array([[0, 1, 2, 3, 4]])
    assert remap_gt(gt, mp).tolist() == [[0, 1, 2, 3, 3]]
    C = rng.integers(0, 9, (4, 4))
    M = merge_confusion(C, mp, 3)
    assert M[2, 2] == C[2:, 2:].sum() and M.sum() == C.sum()
    T = {}
    for n in range(24):
        g = rng.integers(1, 5, (32, 32)).astype(np.int32)
        L = (rng.random((4, 32, 32)) * 0.4).astype(np.float32)
        for c in range(4):
            L[c][g == c + 1] += 0.5
        T[str(n)] = (np.clip(L, 0, 1), g)
    good = {t: np.maximum(L[2], L[3]) for t, (L, _) in T.items()}          # a name that means "b or c"
    bad = {t: L[2] for t, (L, _) in T.items()}                             # a name that means only "b"
    ev, cal = sorted(T)[:12], sorted(T)[12:]
    cal_sets = {k: cal[:min(k, 12)] for k in BUDGETS}
    keys = [str(int(t) // 3) for t in ev]
    ALT['merged'] = 'merged_alt'
    for nm, N, want in (('good', good, 0.0), ('bad', bad, 3.0)):
        r = score_merge(ev, cal_sets, T.__getitem__, lambda t, w, N=N: N[t], classes, bg, real, tau, 'merged',
                        ['b', 'c'], keys, log=lambda *x: None)
        assert r['gate_def'], 'G-def must hold on synthetic data'
        if nm == 'good':
            assert abs(r['gap'][0]) < 1e-9 and r['price'] == '0', r['gap']
        else:
            assert r['gap'][0] > want and r['gap'][1] > 0, r['gap']
        print('  %s name: gap %+.2f [%+.2f, %+.2f], price %s, C_name_200 %.1f vs def %.1f'
              % (nm, *r['gap'], r['price'], r['arms']['C_name_200'][0], r['arms']['A_def'][0]))
    print('self-test passed: merge arithmetic, G-def identity, a faithful name gives gap 0 / price 0, '
          'a partial name gives a positive gap')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sp = ap.add_subparsers(dest='cmd')
    p = sp.add_parser('prepare')
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('score')
    p.add_argument('--dataset', required=True)
    p.add_argument('--dir', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('card')
    p.add_argument('--files', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    dict(prepare=cmd_prepare, score=cmd_score, card=cmd_card)[a.cmd](a)


if __name__ == '__main__':
    main()
