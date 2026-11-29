"""Definition queries: a benchmark's written class definition as SAM 3 queries (prereg/predict_definition_queries.md).

UAVid only (the one benchmark of five whose source defines its classes; docs/CLASS_DEFINITIONS.md). Each noun the
definition lists as included is a separate SAM 3 query, composed by max (OR); each noun it lists as excluded is a
veto query (NOT). The terms are fixed in configs/definition_terms.json. SegEarth-OV3 frozen; no word is chosen by
looking at labels (except the peeking ceiling O).

    python scripts/definition_queries.py --self-test
    python scripts/definition_queries.py prepare --out ~/fable_outputs/definition_queries/uavid
    (GPU, from ~/SegEarth-OV-3) cache_word_scores.py --config configs/cfg_uavid.py --max-side 1008 \
        --pool <out>/pool.json --tiles <out>/tiles_<split>.txt --stride 8 --out <out>/cache_<split>
    python scripts/definition_queries.py score --dir ~/fable_outputs/definition_queries/uavid \
        --out results/definition_queries/uavid.json
    python scripts/definition_queries.py card --file results/definition_queries/uavid.json \
        --out results/definition_queries/SCORECARD.md

Arms (land-cover = catch-all excluded; full = all classes; draw-0 evaluation frames, published tau 0.3):
  P_A     published words (the record)
  N       the benchmark's own class name ("clutter", "low vegetation", ...)
  D_only  max over {benchmark name} + the definition's OR terms
  D       max over {published word} + OR terms (the method)
  Dn      D with the veto: class score -> 0 where the max of its NOT terms exceeds it
  O       peeking ceiling: per class a subset of {published} + OR terms and NOT on/off, chosen on the evaluation
          labels by coordinate ascent from P_A (amendment A0 in the pre-registration)
  P_C(k), D_C(k)  P_A or D + per-class scale and thresholds fitted on k = 5 / 25 / 200 calibration frames
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))

TERMS = REPO / 'configs' / 'definition_terms.json'
PREREG = 'prereg/predict_definition_queries.md'
DS = 'uavid'
STRIDE = 8                 # amendment A0: disk (11 GB free on 29 Nov); the gates compare on the same grid
MAX_SIDE = 1008            # the recorded UAVid cache (prompt_ceiling.MAX_SIDE)
BUDGETS = [5, 25, 200]
CEIL_BAR, M1_BAR, M2_BAR, M4_BAR = 2.0, 2.0, 1.0, -3.0
GATE_MAXABS, GATE_AGREE, GATE_PA = 0.02, 0.999, 0.05
O_ROUNDS = 3


# ============================================================================ the terms
def load_specs(classes, T=None):
    """{class: dict(published=[...], name=str, or=[...], not=[...])} in the record's class order."""
    T = T or json.loads(TERMS.read_text())
    C = T['datasets'][DS]['classes']
    if sorted(C) != sorted(classes):
        raise SystemExit('⛔ term file classes %s differ from the record %s' % (sorted(C), sorted(classes)))
    return {c: dict(published=list(C[c]['published']), name=C[c]['benchmark_name'], OR=list(C[c]['or']),
                    NOT=list(C[c]['not'])) for c in classes}


def query_words(specs, classes):
    """Published words first (owned by their class, the record's composition), then every new word once."""
    pool = {c: specs[c]['published'] for c in classes}
    seen = {w for v in pool.values() for w in v}
    new = []
    for key in ('name', 'OR', 'NOT'):
        for c in classes:
            for w in ([specs[c][key]] if key == 'name' else specs[c][key]):
                if w not in seen:
                    seen.add(w)
                    new.append(w)
    return pool, new


# ============================================================================ arms (pure numpy)
def arm_words(spec, kind):
    if kind == 'P_A':
        return spec['published'], False
    if kind == 'N':
        return [spec['name']], False
    if kind == 'D_only':
        return [spec['name']] + spec['OR'], False
    if kind == 'D':
        return spec['published'] + spec['OR'], False
    if kind == 'Dn':
        return spec['published'] + spec['OR'], True
    raise ValueError(kind)


def class_score(Lw, wi, words, nots, veto):
    s = Lw[[wi[w] for w in words]].max(0)
    if veto and nots:
        v = Lw[[wi[w] for w in nots]].max(0)
        s = np.where(v > s, np.zeros_like(s), s)
    return s


def compose(Lw, wi, specs, classes, choice):
    """choice {class: (words, veto)} -> (nc, h, w) class scores."""
    return np.stack([class_score(Lw, wi, choice[c][0], specs[c]['NOT'], choice[c][1]) for c in classes])


def arm_choice(specs, classes, kind):
    return {c: arm_words(specs[c], kind) for c in classes}


def options(spec):
    """Every option O may pick for one class: a non-empty subset of {published} + OR, veto on/off (off only if the
    class has no NOT term)."""
    base = spec['published'] + spec['OR']
    subs = [list(s) for r in range(1, len(base) + 1) for s in itertools.combinations(base, r)]
    vetos = (False, True) if spec['NOT'] else (False,)
    return [(s, v) for s in subs for v in vetos]


def search_O(tiles_Lw, wi, specs, classes, bg, real, tau, rounds=O_ROUNDS, log=print):
    """Coordinate ascent over per-class options, land-cover mIoU at the published tau on the given (peeked) tiles.
    tiles_Lw: list of (Lw (n_words, h, w), gt). The search uses a direct pixel rule (argmax, below tau -> bg; ties to
    the lower index, as np.argmax); the reported O is re-scored by the project's exact path."""
    nc = len(classes)
    Wd = np.concatenate([Lw[:, gt > 0] for Lw, gt in tiles_Lw], 1).astype(np.float32)   # (n_words, n_px)
    G = np.concatenate([gt[gt > 0] for _, gt in tiles_Lw]).astype(np.int64) - 1
    cur = arm_choice(specs, classes, 'P_A')

    def csc(c, opt):
        return class_score(Wd, wi, opt[0], specs[c]['NOT'], opt[1])

    def land_px(S):
        pred = S.argmax(0)
        conf = S.max(0)
        pred = np.where(conf < tau, bg, pred)
        Cm = np.bincount(G * nc + pred, minlength=nc * nc).reshape(nc, nc)
        tp = np.diag(Cm).astype(float)
        den = Cm.sum(0) + Cm.sum(1) - tp
        with np.errstate(invalid='ignore', divide='ignore'):
            v = np.where(den > 0, 100 * tp / den, np.nan)
        return float(np.nanmean(v[real]))

    S = np.stack([csc(c, cur[c]) for c in classes])
    best = land_px(S)
    start = best
    for r in range(rounds):
        changed = False
        for ci, c in enumerate(classes):
            opts = options(specs[c])
            if len(opts) == 1:
                continue
            for opt in opts:
                if opt == cur[c]:
                    continue
                S2 = S.copy()
                S2[ci] = csc(c, opt)
                v = land_px(S2)
                if v > best + 1e-9:
                    best, cur, S, changed = v, {**cur, c: opt}, S2, True
        log('    O search round %d: land %.2f (start %.2f)' % (r + 1, best, start))
        if not changed:
            break
    return cur, best


# ============================================================================ scoring
def score_all(ev, cal_sets, get_ev, get_cal, wi, specs, classes, bg, real, tau, keys, log=print):
    """get_ev(t) / get_cal(t) -> (Lw (n_words, h, w), gt). Returns the result dict (the ceiling gate may stop it)."""
    import legend_swap as ls
    nc = len(classes)
    tp = np.full(nc, tau)
    res = dict(arms={}, per_class={}, diffs={})

    def stack(choice, w=None, taus=tp):
        return np.stack([ls.tile_conf(compose(Lw, wi, specs, classes, choice), gt, taus, bg, w)
                         for Lw, gt in map(get_ev, ev)])

    def put(name, S):
        lc, fu, pcl = ls.land(S.sum(0), real)
        res['arms'][name] = dict(land=lc, full=fu)
        res['per_class'][name] = pcl
        return S

    st = {}
    st['P_A'] = put('P_A', stack(arm_choice(specs, classes, 'P_A')))
    # G-max: with every added term's map at 0, D and Dn equal P_A exactly (an identity; a failure is a code fault)
    added = [w for c in classes for w in specs[c]['OR'] + specs[c]['NOT']]

    def zeroed(t):
        Lw, gt = get_ev(t)
        Z = Lw.copy()
        Z[[wi[w] for w in added]] = 0
        return Z, gt
    gm = True
    for kind in ('D', 'Dn'):
        Z = np.stack([ls.tile_conf(compose(Lw, wi, specs, classes, arm_choice(specs, classes, kind)), gt, tp, bg)
                      for Lw, gt in map(zeroed, ev)])
        gm = gm and bool(np.array_equal(Z, st['P_A']))
    res['gate_max'] = gm
    log('  G-max (D, Dn with added maps at 0 == P_A exactly): %s' % ('✅' if gm else '⛔'))
    if not gm:
        res['stopped'] = 'G-max'
        return res
    # ceiling first
    oc, o_fast = search_O([get_ev(t) for t in ev], wi, specs, classes, bg, real, tau, log=log)
    st['O'] = put('O', stack(oc))
    res['O_choice'] = {c: dict(words=oc[c][0], veto=oc[c][1]) for c in classes}
    res['O_search_land'] = o_fast
    ceil = res['arms']['O']['land'] - res['arms']['P_A']['land']
    res['ceiling'] = dict(value=ceil, bar=CEIL_BAR, ok=bool(ceil >= CEIL_BAR))
    log('  ceiling O − P_A land %+.2f (bar +%.1f) -> %s' % (ceil, CEIL_BAR, '✅' if ceil >= CEIL_BAR else '⛔ STOP'))
    if ceil < CEIL_BAR:
        res['stopped'] = 'ceiling'
        return res
    for kind in ('N', 'D_only', 'D', 'Dn'):
        st[kind] = put(kind, stack(arm_choice(specs, classes, kind)))
    # levers on k calibration frames
    for kind, nm in (('P_A', 'P_C'), ('D', 'D_C')):
        ch = arm_choice(specs, classes, kind)
        for k in BUDGETS:
            tl = [(compose(Lw, wi, specs, classes, ch), gt) for Lw, gt in map(get_cal, cal_sets[k])]
            w, tc = ls.fit_levers(tl, bg, nc)
            st['%s_%d' % (nm, k)] = put('%s_%d' % (nm, k), stack(ch, w, tc))
    for name, a, b in (('M1 D_only-N', 'D_only', 'N'), ('M2 D-P_A', 'D', 'P_A'), ('M3 D_C25-P_C25', 'D_C_25', 'P_C_25'),
                       ('M5 Dn-D', 'Dn', 'D'), ('O-P_A', 'O', 'P_A'), ('D-N', 'D', 'N'),
                       ('D_C200-P_C200', 'D_C_200', 'P_C_200'), ('D_C5-P_C5', 'D_C_5', 'P_C_5')):
        res['diffs'][name] = ls.boot_diff(st[a], st[b], keys, real)
    dv = res['arms']['D']['land']
    res['price_D'] = next((str(k) for k in BUDGETS if res['arms']['P_C_%d' % k]['land'] >= dv), '>200')
    res['share_of_ceiling'] = (dv - res['arms']['P_A']['land']) / ceil
    for n in ('P_A', 'N', 'D_only', 'D', 'Dn', 'O', 'P_C_25', 'D_C_25'):
        log('    %-7s land %.2f full %.2f' % (n, res['arms'][n]['land'], res['arms'][n]['full']))
    log('  ' + '  '.join('%s %+.2f [%+.2f, %+.2f]' % (k, *v) for k, v in res['diffs'].items()))
    return res


# ============================================================================ prepare / score / card
def cmd_prepare(a):
    import prompt_ceiling as pc
    S = pc.selection(DS, draw=0)
    classes = S['rec']['classes']
    specs = load_specs(classes)
    pool, new = query_words(specs, classes)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    P = dict(dataset=DS, prereg=PREREG, classes=classes, bg=S['bg'], tau=S['tau'], pool=pool, bank=new,
             reference_vocabularies=dict(published=pool))
    (out / 'pool.json').write_text(json.dumps(P, indent=1))
    (out / 'tiles_ev.txt').write_text('\n'.join(sorted(S['ev300'])) + '\n')
    (out / 'tiles_cal.txt').write_text('\n'.join(sorted(S['cal'])) + '\n')
    print('%s: %d published words + %d new queries (%s); %d evaluation + %d calibration frames, stride %d'
          % (DS, sum(len(v) for v in pool.values()), len(new), ', '.join(new), len(S['ev300']), len(S['cal']), STRIDE))


def cmd_score(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import cache_stride, load_tile
    base = Path(a.dir).expanduser()
    S = pc.selection(DS, draw=0)
    classes, bg, real, tau = S['rec']['classes'], S['bg'], S['real'], S['tau']
    specs = load_specs(classes)
    cache = {sp: base / ('cache_' + sp) for sp in ('ev', 'cal')}
    meta = {sp: json.loads((c / '_meta.json').read_text()) for sp, c in cache.items()}
    for sp, m in meta.items():
        if int(m['stride']) != STRIDE or m['classes'] != classes:
            raise SystemExit('⛔ %s cache: stride %s / classes differ from the pre-registration' % (sp, m['stride']))
    words, owner = meta['ev']['words'], meta['ev']['owner']
    if meta['cal']['words'] != words:
        raise SystemExit('⛔ the two caches have different word lists')
    wi = {w: q for q, w in enumerate(words)}
    by_cls = [[q for q, o in enumerate(owner) if o == c] for c in range(len(classes))]
    ev, cal = list(S['ev300']), list(S['cal'])
    if not S['sep']:
        raise SystemExit('⛔ UAVid record should have a separate calibration cache')
    cs_ev, cs_cal = cache_stride(S['ev_cache']), cache_stride(S['cal_cache'])
    for c in (cs_ev, cs_cal):
        if STRIDE % c:
            raise SystemExit('⛔ recorded cache stride %d does not divide %d' % (c, STRIDE))
    memo = {}

    def load(sp, t):
        if (sp, t) not in memo:
            z = np.load(cache[sp] / ('%s.npz' % t))
            memo[(sp, t)] = (z['words'].astype(np.float32), z['gt'].astype(np.int32))
        return memo[(sp, t)]

    # ---- G-rec: the published-word channels of the new caches reproduce the record (every frame, both splits)
    G = dict(maxabs=0.0, num=0, den=0, gt_equal=True)
    Hn, Hr = [], []
    for sp, tiles, files, k in (('ev', ev, S['files_ev'], STRIDE // cs_ev), ('cal', cal, S['files_cal'], STRIDE // cs_cal)):
        for t in tiles:
            Lw, gw = load(sp, t)
            Lr, gr = load_tile(files[t], k)
            Lc = np.stack([Lw[ix].max(0) for ix in by_cls])
            if Lc.shape != Lr.shape or not np.array_equal(gw, gr):
                G['gt_equal'] = False
                G['first_bad'] = '%s %s %s vs %s' % (sp, t, Lc.shape, Lr.shape)
                break
            m = gr > 0
            G['maxabs'] = max(G['maxabs'], float(np.abs(Lc - Lr).max()))
            G['num'] += int((Lc.argmax(0)[m] == Lr.argmax(0)[m]).sum())
            G['den'] += int(m.sum())
            if sp == 'ev':
                Hn.append(pc.hist_of(Lc, gw))
                Hr.append(pc.hist_of(Lr, gr))
    G['agree'] = G['num'] / max(G['den'], 1)
    tp = np.full(len(classes), tau)
    G['P_A_new'] = sb.land_of(sum(sb.conf_of(h, tp, bg) for h in Hn), real) if Hn else float('nan')
    G['P_A_rec'] = sb.land_of(sum(sb.conf_of(h, tp, bg) for h in Hr), real) if Hr else float('nan')
    G['ok'] = bool(G['gt_equal'] and G['maxabs'] <= GATE_MAXABS and G['agree'] >= GATE_AGREE
                   and abs(G['P_A_new'] - G['P_A_rec']) <= GATE_PA)
    print('  G-rec: gt equal %s, max|Δ| %.4f (<= %.2f), agreement %.5f (>= %.3f), P_A %.2f vs record %.2f -> %s'
          % (G['gt_equal'], G['maxabs'], GATE_MAXABS, G['agree'], GATE_AGREE, G['P_A_new'], G['P_A_rec'],
             '✅' if G['ok'] else '⛔'))
    out = dict(dataset=DS, stride=STRIDE, words=words, prereg=PREREG, gates=dict(rec=G), n_ev=len(ev), n_cal=len(cal))
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    if not G['ok']:
        out['stopped'] = 'G-rec'
        outp.write_text(json.dumps(out, indent=1))
        raise SystemExit('⛔ G-rec failed: root cause first')
    keys = sb.scene_keys(DS, ev)
    out['scenes'] = len(set(keys))
    cal_sets = {k: sb.cal_subset(S, k) for k in BUDGETS}
    r = score_all(ev, cal_sets, lambda t: load('ev', t), lambda t: load('cal', t), wi, specs, classes, bg, real, tau,
                  keys)
    out.update(r)
    out['classes'] = classes
    out['real'] = real
    outp.write_text(json.dumps(out, indent=1))
    if out.get('stopped') == 'G-max':
        raise SystemExit('⛔ G-max failed: code fault')
    print('SCORED %s -> %s%s' % (DS, outp, ' (stopped at the ceiling gate)' if out.get('stopped') else ''))


def cmd_smoke_check(a):
    """Early G-rec on the smoke frames: labels identical to the record and published channels within 0.02."""
    import prompt_ceiling as pc
    from fair_eval import cache_stride, load_tile
    d = Path(a.dir).expanduser()
    S = pc.selection(DS, draw=0)
    meta = json.loads((d / '_meta.json').read_text())
    by_cls = [[q for q, o in enumerate(meta['owner']) if o == c] for c in range(len(S['rec']['classes']))]
    k = STRIDE // cache_stride(S['ev_cache'])
    worst, n = 0.0, 0
    for f in sorted(d.glob('*.npz')):
        z = np.load(f)
        Lc = np.stack([z['words'].astype(np.float32)[ix].max(0) for ix in by_cls])
        Lr, gr = load_tile(S['files_ev'][f.stem], k)
        if Lc.shape != Lr.shape or not np.array_equal(z['gt'].astype(np.int32), gr):
            raise SystemExit('⛔ smoke G-rec: %s labels or shape differ from the record (%s vs %s)' % (f.stem, Lc.shape, Lr.shape))
        worst = max(worst, float(np.abs(Lc - Lr).max()))
        n += 1
    if n == 0 or worst > GATE_MAXABS:
        raise SystemExit('⛔ smoke G-rec: %d frames, max|Δ| %.4f (limit %.2f)' % (n, worst, GATE_MAXABS))
    print('smoke G-rec passed: %d frames, labels identical, max|Δ| %.4f' % (n, worst))


def verdicts(r):
    d = r['diffs']
    v = {}
    v['M1'] = d['M1 D_only-N'][0] >= M1_BAR and d['M1 D_only-N'][1] > 0
    v['M2'] = d['M2 D-P_A'][0] >= M2_BAR and d['M2 D-P_A'][1] > 0
    v['M3'] = d['M3 D_C25-P_C25'][0] > 0 and d['M3 D_C25-P_C25'][1] > 0
    real = r['real']
    pa, dd = r['per_class']['P_A'], r['per_class']['D']
    loss = {r['classes'][c]: dd[c] - pa[c] for c in real if pa[c] is not None and dd[c] is not None}
    v['M4'] = all(x >= M4_BAR for x in loss.values())
    v['M5'] = d['M5 Dn-D'][0] > 0 and d['M5 Dn-D'][1] > 0
    return v, loss


def cmd_card(a):
    r = json.loads(Path(a.file).read_text())
    ok = lambda b: '✅' if b else '⛔'  # noqa: E731
    L = ['# Definition queries (UAVid pilot): scorecard (generated by `scripts/definition_queries.py card`)', '',
         'Pre-registration: `%s`. Draw-0 evaluation frames (%d, %s scenes), published τ 0.3, stride %d. Land-cover = '
         'catch-all excluded. Intervals: paired scene bootstrap (UAVid has few scenes; they are wide).'
         % (PREREG, r.get('n_ev', 0), r.get('scenes', '?'), r['stride']), '',
         'Gates: G-rec %s (max|Δ| %.4f, agreement %.5f, P_A %.2f vs record %.2f)' % (
             ok(r['gates']['rec']['ok']), r['gates']['rec']['maxabs'], r['gates']['rec']['agree'],
             r['gates']['rec']['P_A_new'], r['gates']['rec']['P_A_rec'])
         + ('; G-max %s' % ok(r['gate_max']) if 'gate_max' in r else '')]
    if 'ceiling' in r:
        c = r['ceiling']
        L += ['', 'Ceiling first: O − P_A = %+.2f land-cover (bar ≥ +%.1f) %s' % (c['value'], c['bar'], ok(c['ok']))]
    if r.get('stopped'):
        L += ['', '**STOPPED at %s.** No zero-label arm is scored (pre-registered).' % r['stopped']]
        if r.get('stopped') == 'ceiling':
            L += ['', '**Branch (pre-registered):** perfect use of the definition\'s words buys too little; the method is '
                  'closed on these tiles. The descriptive finding (most benchmarks publish no class definitions) stands.']
        Path(a.out).write_text('\n'.join(L) + '\n')
        print('\n'.join(L))
        return
    A = r['arms']
    order = ['P_A', 'N', 'D_only', 'D', 'Dn', 'O', 'P_C_5', 'D_C_5', 'P_C_25', 'D_C_25', 'P_C_200', 'D_C_200']
    L += ['', '| arm | land-cover | full |', '|---|---|---|']
    L += ['| %s | %.2f | %.2f |' % (k, A[k]['land'], A[k]['full']) for k in order]
    cls = r['classes']
    show = ['P_A', 'N', 'D_only', 'D', 'Dn', 'O']
    L += ['', '| class | ' + ' | '.join(show) + ' | D − P_A |', '|---|' + '---|' * (len(show) + 1)]
    for i, c in enumerate(cls):
        vals = [r['per_class'][k][i] for k in show]
        dd = (vals[3] - vals[0]) if None not in (vals[0], vals[3]) else float('nan')
        L.append('| %s%s | ' % (c, ' (catch-all)' if i not in r['real'] else '') +
                 ' | '.join('—' if x is None else '%.2f' % x for x in vals) + ' | %+.2f |' % dd)
    v, loss = verdicts(r)
    d = r['diffs']
    fmt = lambda k: '%+.2f [%+.2f, %+.2f]' % tuple(d[k])  # noqa: E731
    worst = min(loss, key=loss.get)
    L += ['', '| id | prediction | measured | verdict |', '|---|---|---|---|',
          '| M1 ⭐ | the written definition beats the bare benchmark name: D_only − N ≥ +%.1f, interval > 0 | %s | %s |'
          % (M1_BAR, fmt('M1 D_only-N'), ok(v['M1'])),
          '| M2 ⭐ | the method beats published SegEarth-OV3: D − P_A ≥ +%.1f, interval > 0 | %s | %s |'
          % (M2_BAR, fmt('M2 D-P_A'), ok(v['M2'])),
          '| M3 | definitions still add with 25 labelled frames: D_C(25) − P_C(25) > 0, interval > 0 | %s | %s |'
          % (fmt('M3 D_C25-P_C25'), ok(v['M3'])),
          '| M4 | no land-cover class loses more than 3.0 IoU, D vs P_A | worst %s %+.2f | %s |'
          % (worst, loss[worst], ok(v['M4'])),
          '| M5 | the NOT clause adds: Dn − D > 0, interval > 0 | %s | %s |' % (fmt('M5 Dn-D'), ok(v['M5']))]
    L += ['', 'Descriptive: D − N %s; O − P_A %s; D_C(5) − P_C(5) %s; D_C(200) − P_C(200) %s; price of D in labelled '
          'frames (smallest k with P_C(k) ≥ D) %s; share of the ceiling D reaches %.0f%%.'
          % (fmt('D-N'), fmt('O-P_A'), fmt('D_C5-P_C5'), fmt('D_C200-P_C200'), r['price_D'],
             100 * r['share_of_ceiling'])]
    L += ['', 'O (peeking) picked: ' + '; '.join('%s {%s}%s' % (c, ', '.join(o['words']), ' + NOT' if o['veto'] else '')
                                                  for c, o in r['O_choice'].items())]
    if v['M1'] and v['M2']:
        br = ('M1 and M2 pass: a definition-query paragraph in the equal-label paper, as a zero-label step priced in '
              'labelled frames. One dataset (G-src found no other), so no method claim.')
    elif v['M1']:
        br = ('M1 passes, M2 fails: definitions beat names but not the hand-rewritten published words. This supports '
              'the thesis (hand-rewriting transmits specification); no method claim.')
    elif v['M2']:
        br = 'M1 fails, M2 passes: not a pre-registered branch; reported per prediction, no claim.'
    else:
        br = ('M1 fails: with the legend swap\'s S1 passing, written definitions help for merges but not for the real '
              'legend. Reported; the method is closed on these tiles.')
    L += ['', '**Branch (pre-registered):** ' + br]
    Path(a.out).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


# ============================================================================ self-test
def self_test():
    rng = np.random.default_rng(0)
    T = {'datasets': {DS: {'classes': {
        'background': dict(published=['background'], benchmark_name='clutter', **{'or': [], 'not': []}),
        'car': dict(published=['car'], benchmark_name='car', **{'or': ['bus', 'truck'], 'not': ['bicycle']}),
        'veg': dict(published=['vegetation'], benchmark_name='low vegetation', **{'or': ['grass'], 'not': []}),
        'road': dict(published=['road'], benchmark_name='road', **{'or': [], 'not': []})}}}}
    classes = ['background', 'car', 'veg', 'road']
    bg, real, tau = 0, [1, 2, 3], 0.3
    specs = load_specs(classes, T)
    pool, new = query_words(specs, classes)
    assert new == ['clutter', 'low vegetation', 'bus', 'truck', 'grass', 'bicycle'], new
    words = [w for c in classes for w in pool[c]] + new
    wi = {w: i for i, w in enumerate(words)}
    assert len(options(specs['car'])) == 7 * 2 and len(options(specs['road'])) == 1

    # a world where "car" fires only on cars, "bus" on buses (also labelled car), "bicycle" on bicycles that the
    # "car" word wrongly fires on (labelled road), and "low vegetation" is a weak query
    def tile():
        g = rng.integers(1, 5, (24, 24)).astype(np.int32)        # 1 bg, 2 car, 3 veg, 4 road
        kind = rng.integers(0, 3, (24, 24))                        # car sub-type: 0 car, 1 bus; road: 2 = bicycle
        Lw = (rng.random((len(words), 24, 24)) * 0.25).astype(np.float32)
        Lw[wi['background']][g == 1] += 0.5
        Lw[wi['clutter']][g == 1] += 0.5
        Lw[wi['car']][(g == 2) & (kind == 0)] += 0.6
        Lw[wi['bus']][(g == 2) & (kind == 1)] += 0.6
        Lw[wi['truck']][(g == 2) & (kind == 2)] += 0.6
        Lw[wi['vegetation']][g == 3] += 0.6
        Lw[wi['low vegetation']][g == 3] += 0.1
        Lw[wi['grass']][g == 3] += 0.3
        Lw[wi['road']][g == 4] += 0.5
        bic = (g == 4) & (kind == 2)
        Lw[wi['car']][bic] += 0.7
        Lw[wi['bicycle']][bic] += 0.95
        return np.clip(Lw, 0, 1), g
    ev = [str(i) for i in range(12)]
    cal = [str(i) for i in range(12, 40)]
    D = {t: tile() for t in ev + cal}
    cal_sets = {k: cal[:k] for k in BUDGETS}
    keys = [str(int(t) // 3) for t in ev]
    r = score_all(ev, cal_sets, D.__getitem__, D.__getitem__, wi, specs, classes, bg, real, tau, keys,
                  log=lambda *x: None)
    assert r['gate_max'], 'G-max must hold'
    assert not r.get('stopped'), r.get('stopped')
    A = r['arms']
    assert A['D']['land'] > A['P_A']['land'] + 2, (A['D'], A['P_A'])           # OR recovers bus and truck
    assert A['D_only']['land'] > A['N']['land'] + 2                             # and beats the weak name
    assert A['Dn']['land'] > A['D']['land'], (A['Dn'], A['D'])                  # the veto removes bicycles
    assert A['O']['land'] >= max(A['D']['land'], A['Dn']['land']) - 0.5          # coordinate ascent near the best
    assert abs(r['O_search_land'] - A['O']['land']) < 0.5, (r['O_search_land'], A['O'])  # direct rule ~ exact path
    v, loss = verdicts(dict(r, real=real, classes=classes))
    assert v['M1'] and v['M2'] and v['M5'], v
    print('  synthetic: P_A %.2f N %.2f D_only %.2f D %.2f Dn %.2f O %.2f; P_C25 %.2f D_C25 %.2f'
          % tuple(A[k]['land'] for k in ('P_A', 'N', 'D_only', 'D', 'Dn', 'O', 'P_C_25', 'D_C_25')))
    # a null world: the added terms carry nothing -> no false gain, ceiling gate stops
    def null():
        Lw, g = tile()
        for w in new:
            if w not in ('clutter', 'low vegetation'):
                Lw[wi[w]] = 0.0
        Lw[wi['car']][g == 2] += 0.6
        return np.clip(Lw, 0, 1), g
    Dz = {t: null() for t in ev + cal}
    rz = score_all(ev, cal_sets, Dz.__getitem__, Dz.__getitem__, wi, specs, classes, bg, real, tau, keys,
                   log=lambda *x: None)
    assert rz['gate_max'] and rz.get('stopped') == 'ceiling', (rz.get('stopped'), rz.get('ceiling'))
    print('  null world: ceiling O − P_A %+.2f -> stopped at the ceiling gate' % rz['ceiling']['value'])
    print('self-test passed: term order, G-max identity, OR / veto arms, O search, levers, ceiling stop')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sp = ap.add_subparsers(dest='cmd')
    p = sp.add_parser('prepare')
    p.add_argument('--out', required=True)
    p = sp.add_parser('score')
    p.add_argument('--dir', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('smoke-check')
    p.add_argument('--dir', required=True)
    p = sp.add_parser('card')
    p.add_argument('--file', required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    dict(prepare=cmd_prepare, score=cmd_score, card=cmd_card, **{'smoke-check': cmd_smoke_check})[a.cmd](a)


if __name__ == '__main__':
    main()
