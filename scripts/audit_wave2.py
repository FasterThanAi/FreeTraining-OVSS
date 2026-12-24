"""
Score audit wave 2 (prereg/predict_audit_wave2.md).

  halves    split a dataset's evaluation tiles into scene halves H1/H2 (sorted scene ids,
            alternating) and write symlink image folders for the prototype banks
  cpr       one dataset: CPR-SAM3 label caches against the SegEarth-OV3 score cache under the
            fair-eval draws (rungs A and C of the baseline; CPR-pub, CPR-cal, transduction)
  scorecard all datasets: gates, predictions R1-R4, K0-K4 and H, from the JSONs written by `cpr`
            and by `eqcal compare` for RSCLIP

Numpy only; the equal-calibration rungs come from tools/eqcal (verified identical to fair_eval.py,
results/eqcal/check.md). Every interval is a paired delete-one-scene jackknife t interval, per draw,
combined with the mean-of-SEs rule of `eqcal compare` (conservative).

    python scripts/audit_wave2.py cpr --dataset potsdam --base ~/outputs/potsdam_full/cache --tau 0.1 \
        --split-scene-re '^(\\d+_\\d+)_' --stats-scene-re '^(\\d+_\\d+)_' --grid-stride 2 \
        --cpr ~/outputs/cpr/potsdam_all --cpr-h1 ~/outputs/cpr/potsdam_bH1 --cpr-h2 ~/outputs/cpr/potsdam_bH2 \
        --halves results/audit_wave2/potsdam_halves.json --json results/audit_wave2/potsdam_cpr.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'eqcal'))
from eqcal import core, stats                          # noqa: E402
from eqcal.protocol import draw_split, digest, run     # noqa: E402
from eqcal.tiles import TileSet                        # noqa: E402

SURVIVE = 0.5          # prereg §2: a lead survives if Delta >= +0.5 land cover and the interval excludes 0


def scene_ids(names, scene_re=None, scene_block=0, scene_map=None):
    if scene_map:       # prereg/predict_calibration_draws.md: JSON {"map": {stem: scene}}
        M = json.loads(Path(scene_map).expanduser().read_text())['map']
        miss = [n for n in names if n not in M]
        if miss:
            raise SystemExit(f'scene map has no scene for {len(miss)} tiles, e.g. {miss[0]!r}; fatal')
        keys = [M[n] for n in names]
    elif scene_re:
        rx = re.compile(scene_re)
        keys = []
        for n in names:
            m = rx.search(n)
            if not m:
                raise SystemExit(f'scene rule {scene_re!r} matches nothing in {n!r}; fatal')
            keys.append(m.group(1))
    elif scene_block:
        keys = [str(int(re.sub(r'\D', '', n)) // scene_block) for n in names]
    else:
        keys = list(names)
    u = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.array([u[k] for k in keys]), keys


# ---------------------------------------------------------------- halves
def cmd_halves(a):
    names = sorted(Path(p).stem for p in Path(a.img_dir).expanduser().iterdir() if p.is_file())
    if a.names_file:
        keep = set(Path(a.names_file).read_text().split())
        names = [n for n in names if n in keep]
    _, keys = scene_ids(names, a.scene_re, a.scene_block)
    sc = sorted(set(keys))
    h1s = set(sc[0::2])
    H1 = [n for n, k in zip(names, keys) if k in h1s]
    H2 = [n for n, k in zip(names, keys) if k not in h1s]
    out = Path(a.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rule=dict(scene_re=a.scene_re, scene_block=a.scene_block),
                                   scenes_H1=sorted(h1s), scenes_H2=sorted(set(sc) - h1s), H1=H1, H2=H2), indent=1))
    src = {Path(p).stem: Path(p) for p in Path(a.img_dir).expanduser().iterdir() if p.is_file()}
    for h, lst in (('H1', H1), ('H2', H2)):
        d = Path(a.link_root).expanduser() / h
        d.mkdir(parents=True, exist_ok=True)
        for n in lst:
            t = d / src[n].name
            if not t.exists():
                os.symlink(src[n].resolve(), t)
    print(f'HALVES | {len(sc)} scenes -> H1 {len(h1s)} scenes / {len(H1)} tiles, '
          f'H2 {len(sc) - len(h1s)} scenes / {len(H2)} tiles | {out}')


# ---------------------------------------------------------------- one dataset
class CprCache:
    def __init__(self, d):
        self.dir = Path(d).expanduser()
        self.meta = json.loads((self.dir / '_meta.json').read_text())
        self.files = {p.stem: p for p in self.dir.glob('*.npz')}
        self.fam = self.meta['families']

    def load(self, n, k=1):
        z = np.load(self.files[n])
        return z['maps'][:, ::k, ::k], z['gt'][::k, ::k].astype(np.int32)


def tile_conf(maps, gt, nc, ncol):
    """Per-family confusion (F, nc, ncol) of one tile; gt in the 1-indexed convention."""
    m = gt > 0
    g = gt[m] - 1
    out = np.zeros((maps.shape[0], nc, ncol), np.int64)
    for f in range(maps.shape[0]):
        p = maps[f][m].astype(np.int64)
        if p.size and p.max() >= ncol:
            raise SystemExit(f'label {p.max()} outside the {ncol} prediction columns; fatal')
        np.add.at(out[f], (g, p), 1)
    return out


def paired(Pa, Pb, sid, land):
    e, s, G = stats.jackknife_pair(Pa, Pb, sid, land)
    return e, s, G


def combine(rows):
    """rows: per-draw (est, se, G) -> mean est, interval from the mean SE (conservative)."""
    e = float(np.mean([r[0] for r in rows]))
    s = float(np.mean([r[1] for r in rows]))
    G = min(r[2] for r in rows)
    lo, hi = stats.interval(e, s, G)
    return dict(d=e, ci=[lo, hi], draws=[r[0] for r in rows], scenes=G,
                survives=bool(e >= SURVIVE and lo > 0), resolved=bool(lo > 0 or hi < 0))


def cmd_cpr(a):
    base = TileSet(a.base)
    basecal = TileSet(a.base_cal) if a.base_cal else None
    log = (lambda *x: None) if a.quiet else print
    res, arr = run(base, basecal, tau=a.tau, calib=a.calib, seeds=a.seeds, scene_re=a.split_scene_re,
                   scene_block=a.split_scene_block, stratify_re=a.split_stratify_re,
                   grid_stride=a.grid_stride, subsample=a.subsample, log=log)
    nc, bg = base.nc, base.bg
    ncol = max(nc, bg + 1)
    land, full = stats.land_of(bg), stats.full_of(bg)
    real = [i for i in range(nc) if i != bg]
    ev = [str(x) for x in arr['tiles']]
    CA, CC, inev = arr['CA'], arr['CC'], arr['inev']
    sid, _ = scene_ids(ev, a.stats_scene_re, a.stats_scene_block)

    cpr = CprCache(a.cpr)
    if len(cpr.meta['classes']) != nc or int(cpr.meta['bg_idx']) != bg:
        raise SystemExit(f'CPR classes / bg {cpr.meta["classes"]}/{cpr.meta["bg_idx"]} differ from the '
                         f'baseline {base.classes}/{bg}; fatal')
    if [c.lower() for c in cpr.meta['classes']] != [c.lower() for c in base.classes]:
        print(f'  note: class NAMES differ (same count and catch-all): CPR {cpr.meta["classes"]} vs '
              f'baseline {base.classes}; ground truth identity (G3-C) is what is checked')
    if a.grid_stride % cpr.meta['grid']:
        raise SystemExit('grid stride is not a multiple of the CPR cache grid; fatal')
    kc = a.grid_stride // cpr.meta['grid']
    kb = a.grid_stride // base.stride
    fam = cpr.fam
    pub = fam.index(cpr.meta['published'])
    missing = [n for n in ev if n not in cpr.files]
    if missing:
        raise SystemExit(f'{len(missing)} evaluation tiles have no CPR cache (e.g. {missing[:3]}); fatal')

    # pass over evaluation tiles: per-family confusions, ground-truth identity, official vs rung A
    CF = np.zeros((len(ev), len(fam), nc, ncol), np.int64)
    gt_bad, agree, lab = 0, 0, 0
    eA = core.edges_of(np.full(nc, res['tau']))
    for i, n in enumerate(ev):
        maps, gt = cpr.load(n, kc)
        S, G, gtb = base.load(n, kb)
        if gt.shape != gtb.shape or not np.array_equal(gt, gtb):
            gt_bad += 1
            continue
        CF[i] = tile_conf(maps, gt, nc, ncol)
        p1 = S.argmax(1)
        dA = core.decide(p1, S[np.arange(len(p1)), p1], eA, bg)
        off = maps[0][gt > 0]
        agree += int((off == dA).sum())
        lab += len(dA)
    if gt_bad:
        raise SystemExit(f'G3-C FAILED: ground truth differs on {gt_bad} tiles; fatal')
    off_full = full(CF[:, 0].sum(0))
    gates = dict(G3C=True,
                 G0C_agree=agree / max(lab, 1),
                 G0C_official_full=off_full, G0C_baseA_full=res['full_A_all_tiles'],
                 G0C=bool(agree / max(lab, 1) >= 0.995 and abs(off_full - res['full_A_all_tiles']) <= 0.05),
                 G1C=cpr.meta['g1_mismatch_px'] == 0,
                 G2C_pub_full_all=full(CF[:, pub].sum(0)))

    # draws (recomputed exactly as eqcal/fair_eval draw them, checked against the run's digests)
    same = basecal is None
    cal_names = (basecal or base).names
    cprcal = CprCache(a.cpr_cal) if a.cpr_cal else cpr
    out_draws = []
    rows = {k: [] for k in ('pub_A', 'pub_C', 'cal_A', 'cal_C', 'cal_pub', 'baseC_A')}
    for k, s in enumerate(a.seeds):
        cal, evk, how = draw_split(cal_names, base.names, same, a.calib, s, a.split_scene_re,
                                   a.split_scene_block, a.split_stratify_re)
        if digest(cal) != res['seeds'][k]['cal_digest'] or digest(evk) != res['seeds'][k]['ev_digest']:
            raise SystemExit('recomputed draw differs from the eqcal run; fatal')
        miss = [n for n in cal if n not in cprcal.files]
        if miss:
            raise SystemExit(f'{len(miss)} calibration tiles lack a CPR cache in {cprcal.dir}; fatal')
        Hc = np.zeros((len(fam), nc, ncol), np.int64)
        for n in cal:
            maps, gt = cprcal.load(n, a.grid_stride // cprcal.meta['grid'])
            Hc += tile_conf(maps, gt, nc, ncol)
        cal_score = [land(Hc[f]) for f in range(len(fam))]
        best = int(np.nanargmax(cal_score[1:])) + 1        # the eight output families, not `official`
        m = inev[k]
        P_pub, P_cal = CF[m, pub], CF[m, best]
        rows['pub_A'].append(paired(P_pub, CA[m], sid[m], land))
        rows['pub_C'].append(paired(P_pub, CC[k, m], sid[m], land))
        rows['cal_A'].append(paired(P_cal, CA[m], sid[m], land))
        rows['cal_C'].append(paired(P_cal, CC[k, m], sid[m], land))
        rows['cal_pub'].append(paired(P_cal, P_pub, sid[m], land))
        rows['baseC_A'].append(paired(CC[k, m], CA[m], sid[m], land))
        out_draws.append(dict(seed=s, how=how, n_cal=len(cal), n_ev=int(m.sum()), chosen=fam[best],
                              cal_land=dict(zip(fam, cal_score)),
                              land=dict(baseA=land(CA[m].sum(0)), baseC=land(CC[k, m].sum(0)),
                                        pub=land(P_pub.sum(0)), cal=land(P_cal.sum(0))),
                              full=dict(baseA=full(CA[m].sum(0)), baseC=full(CC[k, m].sum(0)),
                                        pub=full(P_pub.sum(0)), cal=full(P_cal.sum(0))),
                              iou=dict(baseA=core.per_class_iou(CA[m].sum(0)).tolist(),
                                       baseC=core.per_class_iou(CC[k, m].sum(0)).tolist(),
                                       pub=core.per_class_iou(P_pub.sum(0)).tolist(),
                                       cal=core.per_class_iou(P_cal.sum(0)).tolist())))
    pairs = {k: combine(v) for k, v in rows.items()}

    # transduction: each tile with the bank of its own half against the bank of the other half
    trans = None
    if a.cpr_h1 and a.cpr_h2 and a.halves:
        hv = json.loads(Path(a.halves).read_text())
        h1, h2 = CprCache(a.cpr_h1), CprCache(a.cpr_h2)
        half = {n: 1 for n in hv['H1']} | {n: 2 for n in hv['H2']}
        own = np.zeros((len(ev), nc, ncol), np.int64)
        other = np.zeros_like(own)
        for i, n in enumerate(ev):
            if n not in half:
                raise SystemExit(f'tile {n} is in neither half; fatal')
            mo, go = (h1 if half[n] == 1 else h2).load(n, a.grid_stride // h1.meta['grid'])
            mx, gx = (h2 if half[n] == 1 else h1).load(n, a.grid_stride // h1.meta['grid'])
            own[i] = tile_conf(mo[[pub]], go, nc, ncol)[0]
            other[i] = tile_conf(mx[[pub]], gx, nc, ncol)[0]
        e, s, G = paired(own, other, sid, land)
        lo, hi = stats.interval(e, s, G)
        trans = dict(d=e, ci=[lo, hi], scenes=G, trans_land=land(own.sum(0)), disj_land=land(other.sum(0)),
                     trans_full=full(own.sum(0)), disj_full=full(other.sum(0)),
                     iou_trans=core.per_class_iou(own.sum(0)).tolist(),
                     iou_disj=core.per_class_iou(other.sum(0)).tolist(),
                     banks=dict(H1=h1.meta['bank_sha256'], H2=h2.meta['bank_sha256']))

    out = dict(dataset=a.dataset, classes=base.classes, bg=bg, real=real, tau=res['tau'],
               n_ev=len(ev), scene_rule=dict(re=a.stats_scene_re, block=a.stats_scene_block),
               published=cpr.meta['published'], families=fam, gates=gates, draws=out_draws,
               pairs=pairs, transduction=trans, base_run=dict(seeds=res['seeds'],
               land_A_all=res['land_A_all_tiles'], full_A_all=res['full_A_all_tiles']),
               cpr_meta={k: cpr.meta[k] for k in ('cpr_commit', 'upstream_commit', 'bank', 'bank_sha256',
                                                  'sec_per_tile', 'metrics')})
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    Path(a.json).with_suffix('.md').write_text(card_cpr(out))
    p = pairs
    print(f"CPR | {a.dataset} | G0-C agree {gates['G0C_agree']:.4f}, official {off_full:.2f} vs A "
          f"{res['full_A_all_tiles']:.2f} | G1-C {gates['G1C']} | CPR-pub full (all) {gates['G2C_pub_full_all']:.2f}")
    print(f"CPR | {a.dataset} | land: pub-A {p['pub_A']['d']:+.2f} | pub-C {p['pub_C']['d']:+.2f} "
          f"[{p['pub_C']['ci'][0]:+.2f}, {p['pub_C']['ci'][1]:+.2f}] | cal-C {p['cal_C']['d']:+.2f} "
          f"[{p['cal_C']['ci'][0]:+.2f}, {p['cal_C']['ci'][1]:+.2f}] | cal-pub {p['cal_pub']['d']:+.2f}"
          + (f" | trans-disj {trans['d']:+.2f} [{trans['ci'][0]:+.2f}, {trans['ci'][1]:+.2f}]" if trans else ''))


def f2(x):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.2f}'


def card_cpr(o):
    g, p = o['gates'], o['pairs']
    L = [f"# CPR-SAM3 vs SegEarth-OV3 — {o['dataset']} (prereg/predict_audit_wave2.md)\n",
         f"{o['n_ev']} evaluation tiles; published family `{o['published']}`; land cover = catch-all excluded.\n",
         '## Gates', '',
         f"- G0-C: CPR's `official` map agrees with SegEarth-OV3 rung A on {100 * g['G0C_agree']:.3f}% of "
         f"labelled grid px; full mIoU {g['G0C_official_full']:.2f} vs {g['G0C_baseA_full']:.2f} → "
         f"{'✅' if g['G0C'] else '⛔'}",
         f"- G1-C: final prediction = stored family map → {'✅' if g['G1C'] else '⛔'}",
         f"- G2-C: CPR-pub full mIoU, all tiles: **{g['G2C_pub_full_all']:.2f}**",
         '- G3-C: ground truth identical on every tile ✅', '',
         '## Pairs (land cover, mean of draws, 95% scene interval)', '',
         '| a − b | Δ | interval | per draw | survives (≥ +0.5, CI > 0) |', '|---|---|---|---|---|']
    lab = dict(pub_A='CPR-pub − SegEarth-OV3 A', pub_C='CPR-pub − SegEarth-OV3 C',
               cal_A='CPR-cal − SegEarth-OV3 A', cal_C='CPR-cal − SegEarth-OV3 C',
               cal_pub='CPR-cal − CPR-pub', baseC_A='SegEarth-OV3 C − A (both levers)')
    for k, r in p.items():
        L.append(f"| {lab[k]} | {r['d']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                 f"{', '.join(f'{x:+.2f}' for x in r['draws'])} | {'✅' if r['survives'] else '—'} |")
    L += ['', '## Per draw', '', '| seed | family chosen on calibration | base A | base C | CPR-pub | CPR-cal | (full: A / C / pub / cal) |',
          '|---|---|---|---|---|---|---|']
    for d in o['draws']:
        L.append(f"| {d['seed']} | `{d['chosen']}` | {d['land']['baseA']:.2f} | {d['land']['baseC']:.2f} | "
                 f"{d['land']['pub']:.2f} | {d['land']['cal']:.2f} | {d['full']['baseA']:.2f} / "
                 f"{d['full']['baseC']:.2f} / {d['full']['pub']:.2f} / {d['full']['cal']:.2f} |")
    L += ['', '## Per class IoU (draw 0)', '', '| class | base A | base C | CPR-pub | CPR-cal |', '|---|---|---|---|---|']
    d0 = o['draws'][0]['iou']
    for i, c in enumerate(o['classes']):
        L.append(f"| {c}{' *(catch-all)*' if i == o['bg'] else ''} | {f2(d0['baseA'][i])} | {f2(d0['baseC'][i])} | "
                 f"{f2(d0['pub'][i])} | {f2(d0['cal'][i])} |")
    t = o['transduction']
    if t:
        L += ['', '## Transduction (published family, all tiles)', '',
              f"own-half bank {t['trans_land']:.2f} vs other-half bank {t['disj_land']:.2f} land cover: "
              f"**{t['d']:+.2f}** [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] over {t['scenes']} scenes "
              f"(full {t['trans_full']:.2f} vs {t['disj_full']:.2f})."]
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- RSCLIP: two eqcal runs, scene unit
def cmd_pair(a):
    """a - b from two `eqcal report` runs on identical tiles and draws, with the scene unit of the
    pre-registration (eqcal's own interval uses its split rule's unit, which is the tile where a
    separate calibration split is used, e.g. Vaihingen)."""
    runs = []
    for stem in (a.a, a.b):
        p = Path(stem).expanduser()
        runs.append((json.loads(p.with_suffix('.json').read_text()), np.load(p.with_suffix('.npz'))))
    (ra, A), (rb, B) = runs
    if ra['tiles'] != rb['tiles'] or ra['bg'] != rb['bg'] or len(ra['classes']) != len(rb['classes']):
        raise SystemExit('the two runs differ in tiles or label set; fatal')
    for x, y in zip(ra['seeds'], rb['seeds']):
        if (x['cal_digest'], x['ev_digest'], x['gt_digest']) != (y['cal_digest'], y['ev_digest'], y['gt_digest']):
            raise SystemExit('the two runs differ in draws or ground truth; fatal')
    land = stats.land_of(ra['bg'])
    sid, _ = scene_ids(list(ra['tiles']), a.stats_scene_re, a.stats_scene_block, a.stats_scene_map)
    rowsA, rowsC = [], []
    for k in range(A['CC'].shape[0]):
        m = A['inev'][k]
        rowsA.append(paired(A['CA'][m], B['CA'][m], sid[m], land))
        rowsC.append(paired(A['CC'][k, m], B['CC'][k, m], sid[m], land))
    eA, sA, GA = paired(A['CA'], B['CA'], sid, land)
    loA, hiA = stats.interval(eA, sA, GA)
    cC = combine(rowsC)
    out = dict(a=ra['name'], b=rb['name'], dataset=ra['dataset'], A=eA, A_ci=[loA, hiA], A_draws=combine(rowsA),
               C=cC['d'], C_ci=cC['ci'], C_draws=cC['draws'], scenes=GA,
               a_land_A_all=ra['land_A_all_tiles'], b_land_A_all=rb['land_A_all_tiles'],
               a_full_A_all=ra['full_A_all_tiles'], b_full_A_all=rb['full_A_all_tiles'],
               a_lever1=float(np.mean([s['B_land'] - s['A_land'] for s in ra['seeds']])),
               b_lever1=float(np.mean([s['B_land'] - s['A_land'] for s in rb['seeds']])),
               a_C=float(np.mean([s['C_land'] for s in ra['seeds']])),
               b_C=float(np.mean([s['C_land'] for s in rb['seeds']])))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    print(f"PAIR | {out['dataset']} | {out['a']} - {out['b']} | A {eA:+.2f} [{loA:+.2f}, {hiA:+.2f}] | "
          f"C {cC['d']:+.2f} [{cC['ci'][0]:+.2f}, {cC['ci'][1]:+.2f}] | {GA} scenes")


# ---------------------------------------------------------------- arm E (amendment A1)
GE_TOL = 0.10          # |land(official) - land(P_A)| per draw


def equal_core(ds, units, cpr, k, boot, land_fn, full_fn, curve):
    """Arm E on one dataset. units: equal-label units (ev tiles, real, draw, A = per-tile confusions incl. P_A and
    FS_<n>); cpr: CprCache of the published bank on the evaluation split; k: CPR grid step to Stage B's grid.
    boot(ds, units, terms, metric) -> dict(est, lo, hi, per_draw). Adds A['CPR'], A['OFF'] to the units."""
    pub = cpr.fam.index(cpr.meta['published'])
    gate = []
    for u in units:
        PA = np.asarray(u['A']['P_A'])
        nc, ncol = PA.shape[1], PA.shape[2]
        if len(cpr.meta['classes']) != nc or int(cpr.meta['bg_idx']) != int(u['bg']):
            raise SystemExit(f'{ds}: CPR classes/bg {cpr.meta["classes"]}/{cpr.meta["bg_idx"]} differ from the '
                             f'equal-label units ({nc} classes, bg {u["bg"]}); fatal')
        CP = np.zeros((len(u['ev']), nc, ncol), np.int64)
        OF = np.zeros_like(CP)
        bad = []
        for i, n in enumerate(u['ev']):
            if n not in cpr.files:
                raise SystemExit(f'{ds}: evaluation tile {n} has no CPR cache; fatal')
            maps, gt = cpr.load(n, k)
            c = tile_conf(maps[[0, pub]], gt, nc, ncol)
            OF[i], CP[i] = c
            if not np.array_equal(c[0].sum(1), PA[i].sum(1)):      # same labelled pixels, class by class
                bad.append(n)
        u['A']['CPR'], u['A']['OFF'] = CP, OF
        lo_, lp = float(land_fn(OF.sum(0), u)), float(land_fn(PA.sum(0), u))
        gate.append(dict(draw=u['draw'], tiles_differ=len(bad), first_differ=bad[:3], land_official=lo_,
                         land_PA=lp, diff=lo_ - lp, ok=bool(not bad and abs(lo_ - lp) <= GE_TOL)))
    ok = all(g['ok'] for g in gate)
    o = dict(dataset=ds, published=cpr.meta['published'], gate=gate, gate_ok=ok, n_ev=[len(u['ev']) for u in units])
    if not ok:
        return o
    clean = lambda r: None if r is None else {x: r[x] for x in ('est', 'lo', 'hi', 'per_draw')}  # noqa: E731
    o['land'] = {key: float(np.mean([land_fn(np.asarray(u['A'][key]).sum(0), u) for u in units]))
                 for key in ['P_A', 'CPR', 'OFF'] + [f'FS_{n}' for n in curve if all(f'FS_{n}' in u['A'] for u in units)]}
    o['full'] = {key: float(np.mean([full_fn(np.asarray(u['A'][key]).sum(0), u) for u in units])) for key in o['land']}
    o['pairs'] = {'CPR-P_A': clean(boot(ds, units, [(1, 'CPR'), (-1, 'P_A')], land_fn)),
                  'CPR-P_A_full': clean(boot(ds, units, [(1, 'CPR'), (-1, 'P_A')], full_fn))}
    for n in curve:
        if all(f'FS_{n}' in u['A'] for u in units):
            o['pairs'][f'FS{n}-CPR'] = clean(boot(ds, units, [(1, f'FS_{n}'), (-1, 'CPR')], land_fn))
            o['pairs'][f'FS{n}-CPR_full'] = clean(boot(ds, units, [(1, f'FS_{n}'), (-1, 'CPR')], full_fn))
    above = [n for n in curve if f'FS{n}-CPR' in o['pairs'] and o['pairs'][f'FS{n}-CPR']['lo'] > 0]
    o['price'] = min(above) if above else None
    o['budgets'] = [n for n in curve if f'FS{n}-CPR' in o['pairs']]
    u0 = units[0]
    o['iou_draw0'] = {key: core.per_class_iou(np.asarray(u0['A'][key]).sum(0)).tolist()
                      for key in ('P_A', 'CPR', 'FS_25') if key in u0['A']}
    return o


def cmd_equal(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import label_curve as lc
    import revision_cpu as rc
    res = {}
    for ds in a.datasets:
        cpr = CprCache(a.cpr_tpl.format(ds=ds))
        if a.grid_stride % cpr.meta['grid']:
            raise SystemExit('grid stride is not a multiple of the CPR cache grid; fatal')
        units = lc.units_curve(Path(a.lc_dir).expanduser(), ds)
        o = equal_core(ds, units, cpr, a.grid_stride // cpr.meta['grid'], rc.boot_terms, rc.M_LAND, rc.M_FULL,
                       lc.CURVE)
        c0 = json.loads(str(np.load(lc.PCD / f'C_{ds}_d0_n25.npz', allow_pickle=True)['meta']))
        o['classes'], o['bg'] = c0['classes'], c0['bg']
        res[ds] = o
        g = ', '.join(f"d{x['draw']} {x['diff']:+.3f}/{x['tiles_differ']}" for x in o['gate'])
        print(f"G-E | {ds} | land(official) - land(P_A) / tiles differing: {g} | {'ok' if o['gate_ok'] else 'FAIL'}")
        if o['gate_ok']:
            p = o['pairs']
            print(f"E | {ds} | CPR-pub {o['land']['CPR']:.2f}, P_A {o['land']['P_A']:.2f} | " + ' | '.join(
                f"FS{n}-CPR {p[f'FS{n}-CPR']['est']:+.2f} [{p[f'FS{n}-CPR']['lo']:+.2f}, {p[f'FS{n}-CPR']['hi']:+.2f}]"
                for n in o['budgets']) + f" | price {o['price']}")
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- OpenEarthMap, rung A only (amendment A1)
def oem_A(z, tau, bg, g):
    """Rung A from a top-1/top-2 cache (conf, pred at full resolution): below tau to the catch-all."""
    pred = z['pred'][::g, ::g].astype(np.int64)
    return np.where(z['conf'][::g, ::g] < tau, bg, pred)


def cmd_oem(a):
    old = Path(a.old_cache).expanduser()
    cpr = CprCache(a.cpr)
    names = sorted(cpr.files)
    oldn = sorted(p.stem for p in old.glob('*.npz'))
    if names != oldn:
        raise SystemExit(f'tile sets differ: CPR {len(names)}, old cache {len(oldn)}; fatal')
    z0 = np.load(old / f'{names[0]}.npz')
    classes = [str(c) for c in z0['classes']]
    nc = len(classes)
    bg = classes.index(a.catch_all)
    if len(cpr.meta['classes']) != nc or int(cpr.meta['bg_idx']) != bg:
        raise SystemExit(f'CPR classes/bg {cpr.meta["classes"]}/{cpr.meta["bg_idx"]} vs {classes}/{bg}; fatal')
    land, full = stats.land_of(bg), stats.full_of(bg)
    g, k = a.grid_stride, a.grid_stride // cpr.meta['grid']
    pub = cpr.fam.index(cpr.meta['published'])
    CA = np.zeros((len(names), nc, nc), np.int64)
    CF = np.zeros((len(names), len(cpr.fam), nc, nc), np.int64)
    CAfull = np.zeros((nc, nc), np.int64)
    agree = lab = gt_bad = 0
    for i, n in enumerate(names):
        z = np.load(old / f'{n}.npz')
        gt = z['gt'].astype(np.int64)
        Af = oem_A(z, a.tau, bg, 1)
        m = gt > 0
        np.add.at(CAfull, (gt[m] - 1, Af[m]), 1)
        maps, gtc = cpr.load(n, k)
        gg = gt[::g, ::g]
        if gg.shape != gtc.shape or not np.array_equal(gg, gtc):
            gt_bad += 1
            continue
        A = Af[::g, ::g]
        CA[i] = tile_conf(A[None], gg, nc, nc)[0]
        CF[i] = tile_conf(maps, gg, nc, nc)
        mm = gg > 0
        agree += int((maps[0][mm] == A[mm]).sum())
        lab += int(mm.sum())
    if gt_bad:
        raise SystemExit(f'G3-C FAILED: ground truth differs on {gt_bad} tiles; fatal')
    a_full_res = full(CAfull)
    if a.expect_full is not None and abs(a_full_res - a.expect_full) > 0.01:
        raise SystemExit(f'A-REPRO FAILED: rung A from the old cache gives full mIoU {a_full_res:.2f}, the record '
                         f'is {a.expect_full:.2f}; fatal')
    sid, _ = scene_ids(names, a.split_scene_re)
    off_full, A_full = full(CF[:, 0].sum(0)), full(CA.sum(0))
    gates = dict(A_repro_full_res=a_full_res, G0C_agree=agree / max(lab, 1), G0C_official_full=off_full,
                 G0C_baseA_full=A_full, G0C=bool(agree / max(lab, 1) >= 0.995 and abs(off_full - A_full) <= 0.05),
                 G1C=cpr.meta['g1_mismatch_px'] == 0, G2C_pub_full_all=full(CF[:, pub].sum(0)), G3C=True)
    e, s, G = paired(CF[:, pub], CA, sid, land)
    lo, hi = stats.interval(e, s, G)
    allp = dict(d=e, ci=[lo, hi], scenes=G)
    rows = {kk: [] for kk in ('pub_A', 'cal_A', 'cal_pub')}
    draws = []
    for s_ in a.seeds:
        cal, evk, how = draw_split(names, names, True, a.calib, s_, a.split_scene_re)
        ci = [names.index(n) for n in cal]
        ei = np.array([names.index(n) for n in evk])
        sc = [land(CF[ci, f].sum(0)) for f in range(len(cpr.fam))]
        best = int(np.nanargmax(sc[1:])) + 1
        rows['pub_A'].append(paired(CF[ei, pub], CA[ei], sid[ei], land))
        rows['cal_A'].append(paired(CF[ei, best], CA[ei], sid[ei], land))
        rows['cal_pub'].append(paired(CF[ei, best], CF[ei, pub], sid[ei], land))
        draws.append(dict(seed=s_, how=how, n_cal=len(cal), n_ev=len(evk), chosen=cpr.fam[best],
                          land=dict(A=land(CA[ei].sum(0)), pub=land(CF[ei, pub].sum(0)), cal=land(CF[ei, best].sum(0))),
                          full=dict(A=full(CA[ei].sum(0)), pub=full(CF[ei, pub].sum(0)), cal=full(CF[ei, best].sum(0)))))
    pairs = {kk: combine(v) for kk, v in rows.items()}
    trans = None
    if a.cpr_h1 and a.cpr_h2 and a.halves:
        hv = json.loads(Path(a.halves).read_text())
        h1, h2 = CprCache(a.cpr_h1), CprCache(a.cpr_h2)
        half = {n: 1 for n in hv['H1']} | {n: 2 for n in hv['H2']}
        own = np.zeros((len(names), nc, nc), np.int64)
        other = np.zeros_like(own)
        for i, n in enumerate(names):
            mo, go = (h1 if half[n] == 1 else h2).load(n, k)
            mx, gx = (h2 if half[n] == 1 else h1).load(n, k)
            own[i] = tile_conf(mo[[pub]], go, nc, nc)[0]
            other[i] = tile_conf(mx[[pub]], gx, nc, nc)[0]
        e, s, G = paired(own, other, sid, land)
        lo, hi = stats.interval(e, s, G)
        trans = dict(d=e, ci=[lo, hi], scenes=G, trans_land=land(own.sum(0)), disj_land=land(other.sum(0)))
    out = dict(dataset='openearthmap', classes=classes, bg=bg, n_tiles=len(names), published=cpr.meta['published'],
               gates=gates, all_tiles_pub_A=allp, land_all=dict(A=land(CA.sum(0)), pub=land(CF[:, pub].sum(0))),
               full_all=dict(A=A_full, pub=full(CF[:, pub].sum(0))), draws=draws, pairs=pairs, transduction=trans,
               iou_all=dict(A=core.per_class_iou(CA.sum(0)).tolist(), pub=core.per_class_iou(CF[:, pub].sum(0)).tolist()))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    print(f"OEM | A from old cache {a_full_res:.2f} full (record {a.expect_full}) | G0-C agree {gates['G0C_agree']:.4f}, "
          f"official {off_full:.2f} vs A {A_full:.2f} | CPR-pub full (all) {gates['G2C_pub_full_all']:.2f}")
    # allp['ci'], not lo/hi: the transduction block above reuses those names (21 Nov: the log line printed the
    # transduction interval next to the all-tiles estimate; JSON and scorecard were right)
    print(f"OEM | land: pub-A all tiles {allp['d']:+.2f} [{allp['ci'][0]:+.2f}, {allp['ci'][1]:+.2f}] | draws: pub-A {pairs['pub_A']['d']:+.2f}, "
          f"cal-A {pairs['cal_A']['d']:+.2f}, cal-pub {pairs['cal_pub']['d']:+.2f}"
          + (f" | trans-disj {trans['d']:+.2f}" if trans else ''))


# ---------------------------------------------------------------- scorecard
PRIMARY_CPR = ('vaihingen', 'potsdam', 'loveda')
PRIMARY_R = ('loveda', 'potsdam', 'vaihingen')


def cmd_scorecard(a):
    R = Path(a.dir)
    cpr = {d: json.loads((R / f'{d}_cpr.json').read_text()) for d in PRIMARY_CPR + ('openearthmap',)
           if (R / f'{d}_cpr.json').is_file()}
    rs = {}
    for d in PRIMARY_R + ('uavid', 'dlrsd'):
        f = R / f'rsclip_{d}_pair.json'
        if f.is_file():
            rs[d] = json.loads(f.read_text())
    vocab = R / 'rsclip_loveda_vocab_pair.json'
    vocab = json.loads(vocab.read_text()) if vocab.is_file() else None
    L = ['# Audit wave 2 — scorecard (prereg/predict_audit_wave2.md)\n']
    sv = lambda p: bool(p['C'] >= SURVIVE and p['C_ci'][0] > 0)        # noqa: E731
    L += ['## RSCLIP − SegEarth-OV (land cover)', '',
          '| dataset | A (all tiles) | 95% | C (equal calibration) | 95% | survives | lever 1, RSCLIP / SegEarth-OV |',
          '|---|---|---|---|---|---|---|']
    r1 = r2 = r4 = 0
    nprim = 0
    for d, p in rs.items():
        L.append(f"| {d} | {p['A']:+.2f} | [{p['A_ci'][0]:+.2f}, {p['A_ci'][1]:+.2f}] | {p['C']:+.2f} | "
                 f"[{p['C_ci'][0]:+.2f}, {p['C_ci'][1]:+.2f}] | {'✅' if sv(p) else '—'} | "
                 f"{f2(p['a_lever1'])} / {f2(p['b_lever1'])} |")
        if d in PRIMARY_R:
            nprim += 1
            r1 += not sv(p)
            r2 += abs(p['A']) <= 1.5
            r4 += abs(p['a_lever1'] - p['b_lever1']) <= 1.0
    r3 = vocab['A'] if vocab else None
    L += ['', '## CPR-SAM3 − SegEarth-OV3 (land cover)', '',
          '| dataset | G0-C | CPR-pub full (all) | pub − A | pub − C | cal − C | 95% (cal − C) | survives | cal − pub | trans − disj |',
          '|---|---|---|---|---|---|---|---|---|---|']
    k0 = k1 = k2 = k3 = k4 = 0
    for d, o in cpr.items():
        p, t = o['pairs'], o['transduction']
        L.append(f"| {d} | {'✅' if o['gates']['G0C'] else '⛔'} | {o['gates']['G2C_pub_full_all']:.2f} | "
                 f"{p['pub_A']['d']:+.2f} | {p['pub_C']['d']:+.2f} | {p['cal_C']['d']:+.2f} | "
                 f"[{p['cal_C']['ci'][0]:+.2f}, {p['cal_C']['ci'][1]:+.2f}] | {'✅' if p['cal_C']['survives'] else '—'} | "
                 f"{p['cal_pub']['d']:+.2f} | {('%+.2f' % t['d']) if t else 'n/a'} |")
        if d in PRIMARY_CPR:
            k0 += p['pub_A']['d'] >= 1.0
            k1 += not p['cal_C']['survives']
            k2 += not p['pub_C']['survives']
            k3 += p['cal_pub']['d'] <= 0.3
            k4 += t is not None and abs(t['d']) < 0.5
    nc = sum(d in PRIMARY_CPR for d in cpr)
    surv = sum(sv(rs[d]) for d in PRIMARY_R if d in rs) + \
        sum(cpr[d]['pairs']['cal_C']['survives'] for d in PRIMARY_CPR if d in cpr)
    npairs = nprim + nc
    yn = lambda ok, n=3: ('✅' if ok else '⛔') if n >= 3 else (            # noqa: E731
        '✅ (already decided)' if ok else f'⏳ {n} of 3 datasets scored')
    L += ['', '## Predictions', '', '| | prediction | measured | |', '|---|---|---|---|',
          f'| R1 ⭐ | RSCLIP lead does not survive C on ≥ 2 of 3 | {r1} of {nprim} | {yn(r1 >= 2, 3 if r1 >= 2 else nprim)} |',
          f'| R2 | \\|A\\| ≤ 1.5 on all 3 | {r2} of {nprim} | {yn(r2 == nprim == 3, nprim)} |',
          f"| R3 | LoveDA RSCLIP − RSCLIP-ovvocab at A ≥ +0.3 | {f2(r3)} | {yn(r3 is not None and r3 >= 0.3)} |",
          f'| R4 | lever-1 gains within ±1.0 on each | {r4} of {nprim} | {yn(r4 == nprim == 3, nprim)} |',
          f'| K0 | CPR-pub − A ≥ +1.0 on ≥ 2 of 3 | {k0} of {nc} | {yn(k0 >= 2, 3 if k0 >= 2 else nc)} |',
          f'| K1 ⭐ | CPR-cal − C does not survive on ≥ 2 of 3 | {k1} of {nc} | {yn(k1 >= 2, 3 if k1 >= 2 else nc)} |',
          f'| K2 | CPR-pub − C does not survive on ≥ 2 of 3 | {k2} of {nc} | {yn(k2 >= 2, 3 if k2 >= 2 else nc)} |',
          f'| K3 | CPR-cal − CPR-pub ≤ +0.3 on ≥ 2 of 3 | {k3} of {nc} | {yn(k3 >= 2, 3 if k3 >= 2 else nc)} |',
          f'| K4 | \\|trans − disj\\| < 0.5 on ≥ 2 of 3 | {k4} of {nc} | {yn(k4 >= 2, 3 if k4 >= 2 else nc)} |',
          f'| H ⭐ | ≤ 2 of 6 primary pairs keep a surviving lead | {surv} of {npairs} | '
          f'{yn(surv <= 2) if npairs == 6 else "⚠️ only " + str(npairs) + " pairs scored"} |']
    eq = R / 'equal.json'
    if eq.is_file():
        E = json.loads(eq.read_text())
        okE = {d: o for d, o in E.items() if o.get('gate_ok')}
        L += ['', '## Arm E (amendment A1): CPR-SAM3 against the equal-label fused model, Stage B tiles', '',
              'Land cover, mean of three draws, 95% draw-paired scene bootstrap interval (the equal-label paper\'s).', '',
              '| dataset | G-E | P_A | CPR-pub | CPR-pub − P_A | FS(5) − CPR-pub | FS(25) − CPR-pub | price (tiles) |',
              '|---|---|---|---|---|---|---|---|']
        cell = lambda r: 'n/a' if r is None else f"{r['est']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"  # noqa: E731
        for d, o in E.items():
            if not o.get('gate_ok'):
                L.append(f"| {d} | ⛔ | | | | | | |")
                continue
            p = o['pairs']
            L.append(f"| {d} | ✅ | {o['land']['P_A']:.2f} | {o['land']['CPR']:.2f} | {cell(p['CPR-P_A'])} | "
                     f"{cell(p.get('FS5-CPR'))} | {cell(p.get('FS25-CPR'))} | "
                     f"{o['price'] if o['price'] is not None else '> ' + str(max(o['budgets']))} |")
        L += ['', 'Every budget (land cover, FS(n) − CPR-pub):', '']
        for d, o in okE.items():
            L.append(f"- {d}: " + '; '.join(f"n = {n}: {cell(o['pairs'][f'FS{n}-CPR'])}" for n in o['budgets']))
        e1 = sum(o['pairs'].get('FS25-CPR') is not None and o['pairs']['FS25-CPR']['lo'] > 0 for o in okE.values())
        e2 = sum(o['pairs'].get('FS5-CPR') is not None and o['pairs']['FS5-CPR']['lo'] > 0 for o in okE.values())
        ne = len(okE)
        L += ['', '| | prediction | measured | |', '|---|---|---|---|',
              f'| E1 ⭐ | FS(25) − CPR-pub > 0, interval above 0, on ≥ 2 of 3 | {e1} of {ne} | '
              f'{yn(e1 >= 2, 3 if e1 >= 2 else ne)} |',
              f'| E2 | FS(5) − CPR-pub > 0, interval above 0, on ≥ 2 of 3 | {e2} of {ne} | '
              f'{yn(e2 >= 2, 3 if e2 >= 2 else ne)} |',
              f"| E3 | price of CPR-SAM3 in labelled tiles (descriptive) | "
              + ', '.join(f"{d} {o['price']}" for d, o in okE.items()) + ' | — |']
    oem = R / 'openearthmap_cprA.json'
    if oem.is_file():
        o = json.loads(oem.read_text())
        g, p = o['gates'], o['pairs']
        L += ['', '## OpenEarthMap (secondary, rung A only; amendment A1)', '',
              f"- rung A from the top-2 cache reproduces the record: full mIoU {g['A_repro_full_res']:.2f}",
              f"- G0-C: official vs A agree on {100 * g['G0C_agree']:.3f}% of labelled px, full {g['G0C_official_full']:.2f} "
              f"vs {g['G0C_baseA_full']:.2f} → {'✅' if g['G0C'] else '⛔'}; G1-C {'✅' if g['G1C'] else '⛔'}; "
              f"G2-C CPR-pub full (all tiles) **{g['G2C_pub_full_all']:.2f}** (manuscript 47.23)",
              f"- CPR-pub − A, all {o['n_tiles']} tiles, land cover: {o['all_tiles_pub_A']['d']:+.2f} "
              f"[{o['all_tiles_pub_A']['ci'][0]:+.2f}, {o['all_tiles_pub_A']['ci'][1]:+.2f}] over "
              f"{o['all_tiles_pub_A']['scenes']} regions",
              f"- draws: CPR-pub − A {p['pub_A']['d']:+.2f}, CPR-cal − A {p['cal_A']['d']:+.2f}, CPR-cal − CPR-pub "
              f"{p['cal_pub']['d']:+.2f}; families chosen: {', '.join(d['chosen'] for d in o['draws'])}"]
        if o['transduction']:
            t = o['transduction']
            L.append(f"- transduction: own-half − other-half bank {t['d']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}]")
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    h = sp.add_parser('halves')
    h.add_argument('--img-dir', required=True)
    h.add_argument('--names-file', default=None)
    h.add_argument('--scene-re', default=None)
    h.add_argument('--scene-block', type=int, default=0)
    h.add_argument('--json', required=True)
    h.add_argument('--link-root', required=True)
    c = sp.add_parser('cpr')
    c.add_argument('--dataset', required=True)
    c.add_argument('--base', required=True, help='SegEarth-OV3 --cache-full cache (evaluation tiles)')
    c.add_argument('--base-cal', default=None, help='SegEarth-OV3 cache of separate calibration tiles')
    c.add_argument('--tau', type=float, required=True)
    c.add_argument('--calib', type=int, default=200)
    c.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    c.add_argument('--split-scene-re', default=None)
    c.add_argument('--split-scene-block', type=int, default=0)
    c.add_argument('--split-stratify-re', default=None)
    c.add_argument('--stats-scene-re', default=None)
    c.add_argument('--stats-scene-block', type=int, default=0)
    c.add_argument('--grid-stride', type=int, default=2)
    c.add_argument('--subsample', type=int, default=40000, help='px per calibration tile for the scale '
                   'search (fair_eval default; the recorded runs used it)')
    c.add_argument('--cpr', required=True, help='CPR cache, published bank, evaluation tiles')
    c.add_argument('--cpr-cal', default=None, help='CPR cache of separate calibration tiles')
    c.add_argument('--cpr-h1', default=None)
    c.add_argument('--cpr-h2', default=None)
    c.add_argument('--halves', default=None)
    c.add_argument('--json', required=True)
    c.add_argument('--quiet', action='store_true')
    q = sp.add_parser('pair')
    q.add_argument('--a', required=True, help='eqcal report stem of the challenger')
    q.add_argument('--b', required=True, help='eqcal report stem of the base')
    q.add_argument('--stats-scene-re', default=None)
    q.add_argument('--stats-scene-block', type=int, default=0)
    q.add_argument('--stats-scene-map', default=None, help='JSON {"map": {stem: scene}}')
    q.add_argument('--json', required=True)
    s = sp.add_parser('scorecard')
    s.add_argument('--dir', default='results/audit_wave2')
    s.add_argument('--md', default='results/audit_wave2/SCORECARD.md')
    e = sp.add_parser('equal')
    e.add_argument('--datasets', nargs='+', default=list(PRIMARY_CPR))
    e.add_argument('--cpr-tpl', default=str(Path('~/outputs/wave2/cpr_{ds}_all_val').expanduser()))
    e.add_argument('--lc-dir', default='~/fable_outputs/label_curve')
    e.add_argument('--grid-stride', type=int, default=2)
    e.add_argument('--json', default='results/audit_wave2/equal.json')
    o = sp.add_parser('oem')
    o.add_argument('--old-cache', default='~/outputs/oem_tau0.1/cache')
    o.add_argument('--cpr', required=True)
    o.add_argument('--tau', type=float, default=0.1)
    o.add_argument('--catch-all', default='background')
    o.add_argument('--expect-full', type=float, default=None, help='recorded full mIoU of rung A (44.16)')
    o.add_argument('--grid-stride', type=int, default=2)
    o.add_argument('--calib', type=int, default=200)
    o.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    o.add_argument('--split-scene-re', default=r'^(.*)_\d+$')
    o.add_argument('--cpr-h1', default=None)
    o.add_argument('--cpr-h2', default=None)
    o.add_argument('--halves', default=None)
    o.add_argument('--json', default='results/audit_wave2/openearthmap_cprA.json')
    a = ap.parse_args()
    {'halves': cmd_halves, 'cpr': cmd_cpr, 'pair': cmd_pair, 'scorecard': cmd_scorecard,
     'equal': cmd_equal, 'oem': cmd_oem}[a.cmd](a)


if __name__ == '__main__':
    main()
