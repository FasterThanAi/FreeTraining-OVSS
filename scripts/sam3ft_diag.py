"""Descriptive checks of fine-tuned SAM 3 (not predictions of prereg/predict_sam3_finetune.md; labelled descriptive
wherever they are quoted).

  clean   LoveDA: FS - FT and FT - P_C on evaluation tiles that touch no labelled tile (revision_cpu R1's masks), the
          same check R1 made for the fused model.
  fuse    amendment A1, n = 25: FTS - FT split into FTS - FTh (the network, given the fine-tuned halves) and FTh - FT
          (two half-trained copies averaged vs one copy on all 25 tiles), land-cover and full, per draw and per class.

    python scripts/sam3ft_diag.py selftest
    python scripts/sam3ft_diag.py clean --dir ~/fable_outputs/sam3ft --json results/sam3ft/diag_clean.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_stageb as sb      # noqa: E402
import sam3_finetune as ft      # noqa: E402


def masked(draws, masks):
    """Restrict every per-tile array of each draw to its mask (and the tile list with it)."""
    out = []
    for u, m in zip(draws, masks):
        v = {}
        for k, x in u.items():
            if isinstance(x, np.ndarray) and x.ndim == 3 and len(x) == len(m):
                v[k] = x[m]
        v['pub'] = dict(ev=np.asarray(u['pub']['ev'])[m])
        out.append(v)
    return out


def cmd_clean(a):
    import revision_cpu as rc
    lay = rc.layout()
    blocks = json.loads(rc.BLOCKS.read_text())['map']
    res = {}
    for n in (25, 200):
        draws, masks = [], []
        for d in ft.DRAWS:
            f = Path(a.dir).expanduser() / ('F_loveda_d%d_n%d.npz' % (d, n))
            c = ft.PCD / ('C_loveda_d%d_n%d.npz' % (d, n))
            if not (f.is_file() and c.is_file()):
                break
            zf, zc = np.load(f), np.load(c)
            if list(zf['ev']) != list(zc['ev']):
                raise SystemExit('⛔ evaluation tiles differ (draw %d n %d)' % (d, n))
            meta = json.loads(str(zf['meta']))
            m1, _ = rc.clean_masks(list(zf['ev']), meta['cal'], lay, blocks)
            draws.append(dict(pub=dict(ev=zf['ev']), FT=zf['FT_B'], FS=zc['FS'], P_C=zc['P_C'], SS=zc['SS']))
            masks.append(m1)
            real = meta['real']
        if len(draws) < len(ft.DRAWS):
            continue
        A = lambda k: (lambda u: u[k])  # noqa: E731
        cl = masked(draws, masks)
        res[str(n)] = dict(n_clean=[int(m.sum()) for m in masks], n_all=[len(m) for m in masks],
                           all=dict(FS_FT=sb.diff_ci('loveda', draws, A('FS'), A('FT'), real),
                                    FT_PC=sb.diff_ci('loveda', draws, A('FT'), A('P_C'), real),
                                    FT_SS=sb.diff_ci('loveda', draws, A('FT'), A('SS'), real)),
                           clean=dict(FS_FT=sb.diff_ci('loveda', cl, A('FS'), A('FT'), real),
                                      FT_PC=sb.diff_ci('loveda', cl, A('FT'), A('P_C'), real),
                                      FT_SS=sb.diff_ci('loveda', cl, A('FT'), A('SS'), real)))
        r = res[str(n)]
        print('LoveDA n = %d (descriptive): clean tiles %s of %s' % (n, r['n_clean'], r['n_all']))
        for k in ('FS_FT', 'FT_PC', 'FT_SS'):
            print('  %s: all %+.2f [%+.2f, %+.2f]; clean %+.2f [%+.2f, %+.2f]' % ((k,) + tuple(r['all'][k]) +
                                                                               tuple(r['clean'][k])))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def decompose(dr, ds):
    """FTS - FT = (FTS - FTh) + (FTh - FT): the network's share given the halves, and halves vs one full copy."""
    real = dr[0]['meta']['real']
    allc = list(range(dr[0]['meta']['nc']))
    A = lambda k: (lambda u: u[k])  # noqa: E731
    out = {}
    for tag, cls in (('land', real), ('full', allc)):
        out[tag] = {k: sb.diff_ci(ds, dr, A(a_), A(b_), cls)
                    for k, (a_, b_) in dict(FTS_FT=('FTS', 'FT'), FTS_FTh=('FTS', 'FTh'), FTh_FT=('FTh', 'FT'),
                                            FTS_SS=('FTS', 'SS')).items()}
    out['per_draw'] = {k: [sb.land_of(u[k].sum(0), real) for u in dr] for k in ('FT', 'FTh', 'FTS', 'FSr', 'FS', 'SS')}
    out['alphas'] = [u['meta']['alpha']['FTS'] for u in dr]
    out['per_class_FTS_FT'] = sb.per_class(dr, A('FTS'), A('FT'))
    out['per_class_FTS_FTh'] = sb.per_class(dr, A('FTS'), A('FTh'))
    out['real'] = real
    return out


def cmd_fuse(a):
    import sam3ft_fuse as fu
    res = {}
    for ds in ft.DATASETS:
        dr = fu.load_fuse(a.dir, ds)
        if dr is None:
            continue
        r = res[ds] = decompose(dr, ds)
        print('%s (descriptive), alpha %s' % (ds, r['alphas']))
        for tag in ('land', 'full'):
            print('  %-4s ' % tag + '; '.join('%s %+.2f [%+.2f, %+.2f]' % ((k,) + tuple(v)) for k, v in r[tag].items()))
        print('  per draw FT %s | FTh %s | FTS %s' % tuple(' '.join('%.2f' % x for x in r['per_draw'][k])
                                                          for k in ('FT', 'FTh', 'FTS')))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def selftest(_a):
    u = dict(pub=dict(ev=np.array(['a', 'b', 'c'])), FT=np.arange(3 * 2 * 3).reshape(3, 2, 3), x=np.zeros(3))
    v = masked([u], [np.array([True, False, True])])[0]
    ok = list(v['pub']['ev']) == ['a', 'c'] and v['FT'].shape == (2, 2, 3) and np.array_equal(v['FT'][1], u['FT'][2]) \
        and 'x' not in v
    print('SAM3FT-DIAG-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('clean')
    p.add_argument('--dir', required=True)
    p.add_argument('--json')
    p = sp.add_parser('fuse')
    p.add_argument('--dir', required=True)
    p.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    {'clean': cmd_clean, 'fuse': cmd_fuse}[a.cmd](a)


if __name__ == '__main__':
    main()
