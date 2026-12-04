#!/usr/bin/env python
"""OpenEarthMap as a sixth dataset of the equal-label comparison at 25 tiles (prereg/predict_oem_equal.md, O1-O5).

The recorded stage scripts run unchanged in code, inside this process, after three things:
  1. the dataset is added to the in-process dataset list and its scene rule (region name) to Stage B's table;
  2. Stage B trains only the n25 unit: one line `if tag not in KEEP: continue` after its unit loop header, so n25
     keeps its unit index (and seed) as on the five datasets;
  3. the student loop pads a crop smaller than its crop size (mixed tile sizes); with every tile >= the crop it is the
     recorded loop bit for bit (G-pad).
Record folders are not written: Stage B, Stage C and FT outputs go to ~/fable_outputs/oem/{promptb,promptc,sam3ft}.

    python scripts/oem_equal.py selftest
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/oem_equal.py stage prompt_stageb train --dataset openearthmap ...
    python scripts/oem_equal.py card --md results/oem_equal/SCORECARD.md --json results/oem_equal/oem_equal.json
"""
import argparse
import inspect
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DS = 'openearthmap'
SCENE_RE = r'^(.+)_\d+$'
OUT = Path('~/fable_outputs/oem').expanduser()
PBD, PCD, FTD = OUT / 'promptb', OUT / 'promptc', OUT / 'sam3ft'
KEEP = {'n25'}
N = 25
ARMS = ['P_A', 'P_C', 'L_B', 'SS', 'FS', 'FT', 'FTS']
MIN_REGIONS = 20

# ---- substitution texts (each must occur exactly once in the recorded source)
SB_OLD = "        for ui, (n, tag) in enumerate(units):\n"
SB_NEW = SB_OLD + "            if tag not in KEEP:   # oem_equal.py: only n25 (prereg/predict_oem_equal.md)\n" \
                  "                continue\n"
ST_OLD = "                x, y = x[r0:r0 + cs, c0:c0 + cs], y[r0:r0 + cs, c0:c0 + cs]\n"
ST_NEW = ST_OLD + "                x, y = _oem_pad(x, y, args.crop)   # oem_equal.py: mixed tile sizes\n"


def _oem_pad(x, y, crop):
    """Pad a (cs, cs, 3) image crop with zeros (the normalised mean) and its label with IGNORE up to crop x crop.
    A crop already of the crop size is returned as the same objects (the recorded path)."""
    from student_distill import IGNORE
    cs = y.shape[0]
    if cs >= crop:
        return x, y
    p = crop - cs
    return (np.pad(x, ((0, p), (0, p), (0, 0)), constant_values=0),
            np.pad(y, ((0, p), (0, p)), constant_values=IGNORE))


def substitute(fn, old, new, extra):
    """Re-define module function `fn` with `old` replaced by `new` (exactly once) in its module's globals."""
    src = textwrap.dedent(inspect.getsource(fn))
    n = src.count(old)
    if n != 1:
        raise SystemExit('⛔ G-sub′: substitution in %s.%s applies %d times (must be 1)' % (fn.__module__, fn.__name__, n))
    mod = sys.modules[fn.__module__]
    for k, v in extra.items():
        setattr(mod, k, v)
    ns = {}
    exec(compile(src.replace(old, new), inspect.getsourcefile(fn), 'exec'), mod.__dict__, ns)
    setattr(mod, fn.__name__, ns[fn.__name__])
    return ns[fn.__name__]


def register():
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as ft
    if DS not in pc.DATASETS:
        pc.DATASETS.append(DS)
    sb.SCENE[DS] = dict(scene_re=SCENE_RE)
    ft.PBD, ft.PCD = PBD, PCD
    return pc, sb, ft


_INSTALLED = {}


def install():
    """Registration and both substitutions; idempotent."""
    if _INSTALLED:
        return _INSTALLED
    pc, sb, ft = register()
    import student_distill as sd
    _INSTALLED['orig_train'] = sb.cmd_train
    _INSTALLED['orig_student'] = sd.train_student
    _INSTALLED['train'] = substitute(sb.cmd_train, SB_OLD, SB_NEW, dict(KEEP=KEEP))
    _INSTALLED['student'] = substitute(sd.train_student, ST_OLD, ST_NEW, dict(_oem_pad=_oem_pad))
    return _INSTALLED


def regions(tiles):
    import prompt_stageb as sb
    return sb.scene_keys(DS, list(tiles))


def cmd_stage(a, rest):
    install()
    import importlib
    mod = importlib.import_module(a.module)
    if not hasattr(mod, 'main'):
        raise SystemExit('⛔ %s has no main()' % a.module)
    if '--dataset' in rest and rest[rest.index('--dataset') + 1] != DS:
        raise SystemExit('⛔ oem_equal.py runs only --dataset %s' % DS)
    sys.argv = [a.module + '.py'] + rest
    mod.main()


# ============================================================================ scorecard
def load(d_ft=FTD, d_pc=PCD, d_pb=PBD):
    import sam3_finetune as ft
    draws = []
    for k in ft.DRAWS:
        fs = dict(FT=Path(d_ft) / ('F_%s_d%d_n25.npz' % (DS, k)), FTS=Path(d_ft) / ('FTS_%s_d%d_n%d.npz' % (DS, k, N)),
                  C=Path(d_pc) / ('C_%s_d%d_n%d.npz' % (DS, k, N)), L=Path(d_pb) / ('L_%s_d%d_n25.npz' % (DS, k)))
        if not all(f.is_file() for f in fs.values()):
            return None
        z = {n: dict(np.load(f)) for n, f in fs.items()}
        evs = [list(z[n]['ev']) for n in z]
        if any(e != evs[0] for e in evs):
            raise SystemExit('⛔ draw %d: evaluation tiles differ between FT, FTS, Stage C and Stage B' % k)
        meta = json.loads(str(z['FTS']['meta']))
        draws.append(dict(pub=dict(ev=z['C']['ev']), meta=meta, FT=z['FT']['FT_B'], FTS=z['FTS']['FTS'],
                          FS=z['C']['FS'], SS=z['C']['SS'], P_C=z['C']['P_C'], P_A=z['C']['P_A'], L_B=z['L']['L_B']))
    return draws


def card(dr):
    import prompt_stageb as sb
    real = dr[0]['meta']['real']
    allc = list(range(dr[0]['meta']['nc']))
    A = lambda k: (lambda u: u[k])  # noqa: E731
    D = lambda a_, b_, cls=real: sb.diff_ci(DS, dr, A(a_), A(b_), cls)  # noqa: E731
    nreg = [len(set(regions(u['pub']['ev']))) for u in dr]
    r = dict(FT_PC=D('FT', 'P_C'), FTS_FS=D('FTS', 'FS'), FT_FS=D('FT', 'FS'), FS_PC=D('FS', 'P_C'),
             FTS_FT=D('FTS', 'FT'), full_FT_PC=D('FT', 'P_C', allc), full_FTS_FS=D('FTS', 'FS', allc),
             land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in dr])) for k in ARMS},
             full={k: float(np.mean([sb.land_of(u[k].sum(0), allc) for u in dr])) for k in ARMS},
             regions=nreg, n_ev=[len(u['pub']['ev']) for u in dr], alphas=[u['meta']['alpha']['FTS'] for u in dr],
             rep=[u['meta']['rep'] for u in dr])
    f = lambda k: '%+.2f [%+.2f, %+.2f]' % tuple(r[k])  # noqa: E731
    ok = lambda k: r[k][1] > 0  # noqa: E731
    P = [('O1', '⭐', 'the fine-tune beats the tuned decision rule: FT − P_C > 0 with interval > 0', f('FT_PC'), ok('FT_PC')),
         ('O2', '', 'the fine-tuned and fused arm beats the frozen fused model: FTS − FS > 0 with interval > 0',
          f('FTS_FS'), ok('FTS_FS')),
         ('O3', '', 'the fine-tune beats the frozen fused model: FT − FS > 0 with interval > 0', f('FT_FS'), ok('FT_FS')),
         ('O4', '', 'the frozen fused model beats the tuned decision rule: FS − P_C > 0 with interval > 0', f('FS_PC'),
          ok('FS_PC')),
         ('O5', '', 'the network adds to the fine-tune: FTS − FT > 0 with interval > 0', f('FTS_FT'), ok('FTS_FT'))]
    return r, P


def cmd_card(a):
    import sam3_finetune as ft
    install()
    dr = load()
    if dr is None:
        raise SystemExit('⛔ units missing under %s' % OUT)
    r, P = card(dr)
    g_scene = min(r['regions']) >= MIN_REGIONS
    L = ['# OpenEarthMap as a sixth dataset at 25 tiles: scorecard', '',
         'Generated by `scripts/oem_equal.py card` from `prereg/predict_oem_equal.md`. n = 25, land-cover mIoU (the eight '
         'classes; `background` excluded), mean of three draws, 95%% region-bootstrap intervals (draw-paired, %d '
         'resamples). Arms: P_A published, P_C scale + thresholds, L_B learned words (Stage B), SS network alone, FS '
         'published fused with the network (Stage C), FT fine-tune, FTS fine-tuned halves fused with the network.'
         % sb_boot(), '',
         'G-scene: %s regions in the evaluation tiles of draws 0-2 (bar ≥ %d): %s. Evaluation tiles per draw: %s.'
         % (' / '.join(map(str, r['regions'])), MIN_REGIONS, '✅' if g_scene else '⛔ (intervals are tile-level in '
            'effect; reported as such)', ' / '.join(map(str, r['n_ev']))), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, ft.mark(o)) for k, st, p, m, o in P]
    L += ['', '| arm | ' + ' | '.join(ARMS) + ' |', '|---' * (len(ARMS) + 1) + '|',
          '| land-cover | ' + ' | '.join('%.2f' % r['land'][k] for k in ARMS) + ' |',
          '| full | ' + ' | '.join('%.2f' % r['full'][k] for k in ARMS) + ' |', '',
          'Full mIoU differences: FT − P_C %+.2f [%+.2f, %+.2f]; FTS − FS %+.2f [%+.2f, %+.2f].'
          % (tuple(r['full_FT_PC']) + tuple(r['full_FTS_FS'])),
          'Fusion α per draw (FTS): %s. G-rep′ (fused published at Stage C\'s α vs Stage C): %s.'
          % (' / '.join(str(x) for x in r['alphas']), '; '.join('%.2f / %.2f' % tuple(x) for x in r['rep']))]
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=r, g_scene=g_scene, predictions=[
            dict(id=k, star=s_, prediction=p, measured=m, ok=o) for k, s_, p, m, o in P]), indent=1))


def sb_boot():
    import prompt_stageb as sb
    return sb.B_BOOT


# ============================================================================ self-test
def selftest(_a):
    import tempfile
    from types import SimpleNamespace
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    import torch
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as ft
    import student_distill as sd
    old_pbd, old_pcd = ft.PBD, ft.PCD
    n_before = len(pc.DATASETS)
    I = install()
    install()
    check(pc.DATASETS.count(DS) == 1 and len(pc.DATASETS) == n_before + 1 and sb.DATASETS is pc.DATASETS
          and ft.DATASETS is pc.DATASETS, 'registration: the dataset is added once to the shared list')
    check(ft.PBD == PBD and ft.PCD == PCD and PBD != old_pbd and PCD != old_pcd,
          'record folders are not used: Stage B / Stage C outputs under %s' % OUT)
    names = ['aachen_11', 'buenos_aires_3', 'kujawsko-pomorskie_17', 'san_tome_2', 'tyrolw_40']
    check(regions(names) == ['aachen', 'buenos_aires', 'kujawsko-pomorskie', 'san_tome', 'tyrolw'],
          'scene rule: region = name without the tile number (%s)' % regions(names))
    vd = Path('~/data/openearthmap/images/val').expanduser()
    if vd.is_dir():
        st = sorted(p.stem for p in vd.glob('*.tif'))
        rg = regions(st)
        check(len(st) == 384 and len(set(rg)) == 75, 'scene rule on the 384 validation tiles: %d regions' % len(set(rg)))
    else:
        print('  (validation tiles not on this machine: scene rule checked on names only)')
    # G-sub′: each substitution once; the substituted functions are the ones the modules call
    check(sb.cmd_train is I['train'] and sd.train_student is I['student'], 'substituted functions installed')
    src_t = inspect.getsource(I['orig_train'])
    check(src_t.count(SB_OLD) == 1 and inspect.getsource(I['orig_student']).count(ST_OLD) == 1,
          'G-sub′: the unit-loop header and the crop line each occur once in the recorded source')
    check(getattr(sb, 'KEEP') == {'n25'} and 'n25' in ['n%d' % n for n in sb.BUDGETS] and sb.BUDGETS == [5, 25, 50, 100, 200],
          'Stage B budgets untouched (n25 keeps unit index %d, so its seed)' % sb.BUDGETS.index(25))
    for bad in ('nothing like this\n',):
        try:
            substitute(I['orig_train'], bad, bad, {})
            check(False, 'a substitution that does not apply stops')
        except SystemExit:
            check(True, 'a substitution that does not apply stops')
    # G-pad: the padding helper
    x = np.ones((10, 10, 3), np.float32)
    y = np.full((10, 10), 3, np.uint8)
    xp, yp = _oem_pad(x, y, 16)
    check(xp.shape == (16, 16, 3) and yp.shape == (16, 16) and (yp[10:, :] == sd.IGNORE).all()
          and (yp[:, 10:] == sd.IGNORE).all() and (yp[:10, :10] == 3).all() and (xp[10:] == 0).all()
          and (xp[:10, :10] == 1).all(), 'padding: image zeros, label ignored, content unchanged')
    x2, y2 = _oem_pad(x, y, 10)
    check(x2 is x and y2 is y, 'a full-size crop is returned unchanged (same objects)')
    # G-pad: substituted loop == recorded loop bit for bit on tiles >= crop; mixed sizes run only with the substitution
    from PIL import Image
    rng = np.random.default_rng(0)
    args = SimpleNamespace(arch='tiny', iters=20, batch=3, crop=32, lr=3e-3, accum=1, student_weights=None,
                           no_pretrained=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def mk(i, h, w):
            im = rng.uniform(0, 255, (h, w, 3)).astype(np.uint8)
            Image.fromarray(im).save(tmp / ('t%d.png' % i))
            g = np.where(im[..., 0] > 127, 1, 0).astype(np.uint8)
            return (tmp / ('t%d.png' % i), (lambda g_: lambda: g_)(g))
        same = [mk(i, 40, 40) for i in range(4)]
        mixed = same + [mk(9, 20, 24)]
        m_old = I['orig_student'](same, 2, args, 7, torch, lambda *x: None)
        m_new = sd.train_student(same, 2, args, 7, torch, lambda *x: None)
        eq = all(torch.equal(p, q) for p, q in zip(m_old.state_dict().values(), m_new.state_dict().values()))
        check(eq, 'G-pad: tiles >= crop: substituted loop gives the recorded weights bit for bit')
        try:
            I['orig_student'](mixed, 2, SimpleNamespace(**{**vars(args), 'iters': 6}), 7, torch, lambda *x: None)
            check(False, 'the recorded loop cannot stack mixed sizes (the reason for the substitution)')
        except (ValueError, RuntimeError):
            check(True, 'the recorded loop cannot stack mixed sizes (the reason for the substitution)')
        m_mix = sd.train_student(mixed, 2, SimpleNamespace(**{**vars(args), 'iters': 6}), 7, torch, lambda *x: None)
        check(m_mix is not None, 'the substituted loop trains on mixed sizes')
        # scorecard on fake units
        def conf(bias, n=12):
            C = rng.integers(50, 100, (n, 3, 3)).astype(np.int64)
            for c in range(3):
                C[:, c, c] += 200 + bias
            return C
        ev = np.array(['reg%d_%d' % (i % 25, i) for i in range(50)])
        d_ft, d_pc, d_pb = tmp / 'ft', tmp / 'pc', tmp / 'pb'
        for d_ in (d_ft, d_pc, d_pb):
            d_.mkdir()
        for k in ft.DRAWS:
            meta = json.dumps(dict(real=[0, 1], nc=3, alpha=dict(FTS=0.5), rep=[50.0, 50.1]))
            np.savez(d_ft / ('F_%s_d%d_n25.npz' % (DS, k)), ev=ev, FT_B=conf(100, 50), meta='{}')
            np.savez(d_ft / ('FTS_%s_d%d_n25.npz' % (DS, k)), ev=ev, FTS=conf(200, 50), meta=meta)
            np.savez(d_pc / ('C_%s_d%d_n25.npz' % (DS, k)), ev=ev, FS=conf(60, 50), SS=conf(30, 50), P_C=conf(10, 50),
                     P_A=conf(0, 50), meta='{}')
            np.savez(d_pb / ('L_%s_d%d_n25.npz' % (DS, k)), ev=ev, L_B=conf(20, 50), L_A=conf(0, 50), meta='{}')
        dr = load(d_ft, d_pc, d_pb)
        r, P = card(dr)
        check(r['land']['FTS'] > r['land']['FT'] > r['land']['FS'] > r['land']['L_B'] > r['land']['P_C'] > r['land']['P_A'],
              'card: arms read from the right files and keys')
        check([o for *_, o in P] == [True] * 5 and r['regions'] == [25, 25, 25], 'card: O1-O5 pass on a built-in '
              'ordering; 25 regions counted')
        np.savez(d_pb / ('L_%s_d1_n25.npz' % DS), ev=ev[::-1], L_B=conf(20, 50), L_A=conf(0, 50), meta='{}')
        try:
            load(d_ft, d_pc, d_pb)
            check(False, 'evaluation-tile mismatch stops')
        except SystemExit:
            check(True, 'evaluation-tile mismatch stops')
        np.savez(d_pb / ('L_%s_d1_n25.npz' % DS), ev=ev, L_B=conf(20, 50), L_A=conf(0, 50), meta='{}')
        (d_ft / ('F_%s_d2_n25.npz' % DS)).unlink()
        check(load(d_ft, d_pc, d_pb) is None, 'a missing unit: no card')
    print('OEM-EQUAL-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == 'stage':
        mods = ['prompt_stageb', 'prompt_stagec', 'sam3_finetune', 'sam3ft_fuse']
        if sys.argv[2] not in mods:
            raise SystemExit('⛔ stage module must be one of %s' % mods)
        cmd_stage(argparse.Namespace(module=sys.argv[2]), sys.argv[3:])
        return
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('card')
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_card(a)


if __name__ == '__main__':
    main()
