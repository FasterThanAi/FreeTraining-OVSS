#!/usr/bin/env python
"""Descriptive (not pre-registered): part G3 (LoveDA regions) split by LoveDA's own domain. Each labelled region turned
out to be entirely rural or entirely urban; this splits each draw's evaluation tiles into those of the labelled
domain and those of the other domain, and recomputes the arms' gains over zero labels on each part (pooled confusion
per draw, then the mean of three draws). No interval: the parts are not a pre-registered unit.

  python scripts/region_domain.py --out ~/fable_outputs/label_curve --loveda ~/data/loveda \
      --json results/label_curve/region_domain.json
  python scripts/region_domain.py selftest
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REAL = list(range(1, 7))                      # LoveDA: 0 = background (catch-all)
ARMS = ('P_A', 'P_C', 'SS', 'FS')


def land(C):
    import prompt_stageb as sb
    return sb.land_of(C, REAL)


def split(z, rural, pool_rural):
    same = np.array([(str(e) in rural) == pool_rural for e in z['ev']])
    out = {}
    for name, m in (('same', same), ('other', ~same)):
        L = {k: land(z[k][m].sum(0)) for k in ARMS}
        out[name] = dict(n=int(m.sum()), tuned=L['P_C'] - L['P_A'], network=L['SS'] - L['P_A'],
                         fused=L['FS'] - L['P_A'], fused_tuned=L['FS'] - L['P_C'])
    return out


def selftest():
    C = np.zeros((7, 7), np.int64)
    np.fill_diagonal(C, 10)
    Cb = C.copy()
    Cb[1, 2] = 10
    z = dict(ev=np.array(['1', '2']), P_A=np.stack([C, Cb]), P_C=np.stack([C, C]), SS=np.stack([Cb, Cb]),
             FS=np.stack([C, C]))
    r = split(z, {'1'}, True)
    assert r['same']['n'] == 1 and r['other']['n'] == 1
    assert abs(r['same']['tuned']) < 1e-9 and r['other']['tuned'] > 0, r
    assert r['same']['network'] < 0
    print('REGION-DOMAIN-SELFTEST PASS')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        return selftest()
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--loveda', required=True, help='LoveDA release with Val/Rural and Val/Urban')
    p.add_argument('--json', required=True)
    a = p.parse_args()
    d_out = Path(a.out).expanduser()
    rural = {f.split('.')[0] for f in os.listdir(Path(a.loveda).expanduser() / 'Val/Rural/images_png')}
    rec = {'draws': {}, 'mean': {}}
    for n in (25, 200):
        acc = {}
        for d in range(3):
            j = json.loads((d_out / ('levR_loveda_d%d.json' % d)).read_text())
            pool_rural = [str(t) in rural for t in j['cal']]
            if len(set(pool_rural)) != 1:
                raise SystemExit('region %d mixes rural and urban tiles' % j['region'])
            z = np.load(d_out / ('R_loveda_d%d_n%d.npz' % (d, n)))
            r = split(z, rural, pool_rural[0])
            rec['draws']['%d|%d' % (n, d)] = dict(region=j['region'], pool='rural' if pool_rural[0] else 'urban', **r)
            for part, v in r.items():
                for k, x in v.items():
                    acc.setdefault(part, {}).setdefault(k, []).append(x)
            print('n%d draw %d (%s pool): ' % (n, d, rec['draws']['%d|%d' % (n, d)]['pool']) + ' | '.join(
                '%s (%d tiles): fused - tuned %+.2f, network %+.2f' % (k, v['n'], v['fused_tuned'], v['network'])
                for k, v in r.items()))
        rec['mean'][str(n)] = {part: {k: float(np.mean(x)) for k, x in v.items()} for part, v in acc.items()}
    rec['note'] = 'descriptive, not pre-registered; gains over zero labels, land-cover mIoU, mean of three draws'
    Path(a.json).write_text(json.dumps(rec, indent=1))
    for n, v in rec['mean'].items():
        print('n%s mean: same domain fused - tuned %+.2f, other domain %+.2f' % (n, v['same']['fused_tuned'],
                                                                                v['other']['fused_tuned']))


if __name__ == '__main__':
    main()
