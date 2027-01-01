#!/usr/bin/env python
"""Build the research release of the equal-label paper as one folder and one zip (local; publishes nothing). Contents: benchmark/ (splits, per-tile
confusions, standalone scorer), run settings, pre-registrations with their commit dates, scorecards, code. No image, label map, weight or score map.
    python scripts/make_release.py --version 1.0.0 [--out ~/fable_outputs/release]        (CPU, segov3)"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
BM = ROOT / 'benchmark'
sys.path.insert(0, str(BM))
import bench_score as bs  # noqa: E402
import evaluate as E      # noqa: E402
import held_card as hc    # noqa: E402

KEEP = ('unit', 'seed', 'steps', 'tau', 'w', 'alpha', 'alphas', 'params', 'n', 'cal', 'tiles', 'lora', 'lr', 'arm', 'base', 'rates', 'U')


def git(*a):
    return subprocess.run(('git', '-C', str(ROOT)) + a, check=True, capture_output=True, text=True).stdout


def export_unlabelled():
    """Draw 0, three choices of never-labelled classes, three training runs: per-tile confusions, and the gate against results/held/held.json."""
    d, rec = BM / 'unlabelled', json.loads((ROOT / 'results/held/held.json').read_text())['per']
    d.mkdir(exist_ok=True)
    for ds in hc.DATASETS:
        for p in hc.PARTS:
            for arm in hc.ADAPT:
                Z = [np.load(hc.path_of(arm, p, o, ds)) for o in hc.OFFSETS]
                ev = [str(t) for t in Z[0]['ev']]
                if ev != E.split(ds)['draws'][0]['ev300'] or any(not np.array_equal(z['P'], Z[0]['P']) or [str(t) for t in z['ev']] != ev for z in Z):
                    raise SystemExit('unlabelled runs differ in tiles or zero-label counts: %s %d %s' % (ds, p, arm))
                np.savez_compressed(d / ('%s_p%d_%s.npz' % (ds, p, arm)), ev=np.array(ev), U=np.array(rec[ds][str(p)]['U']), zero=Z[0]['P'].astype(np.int32),
                                    zero_published=Z[0]['PA'].astype(np.int32), adapted=np.stack([z['X'] for z in Z]).astype(np.int32),
                                    deferral=np.stack([z['DX'] for z in Z]).astype(np.int32))
    T = E.unlabelled()
    for ds in hc.DATASETS:
        for p in hc.PARTS:
            for k, r in (('FT/adapted', 'FT_P_U'), ('LR/adapted', 'LR_P_U'), ('FT/deferral', 'DFT_P_U'), ('LR/deferral', 'DLR_P_U')):
                if abs(T['%s/p%d/%s' % (ds, p, k)] - rec[ds][str(p)][r][0]) > 0.005:
                    raise SystemExit('unlabelled export differs from held.json: %s %d %s' % (ds, p, k))
    (BM / 'UNLABELLED.json').write_text(json.dumps(T, indent=0, sort_keys=True))


def settings():
    """Fitted thresholds, scales, fusion weights, seeds and step counts that the runs recorded about themselves."""
    def pick(m):
        o = {k: m[k] for k in KEEP if k in m}
        i = m.get('info') or {}
        if isinstance(i, dict):
            o.update({k: i[k] for k in ('steps', 'lora', 'n_trained') if k in i})
        return o
    R = {}
    for ds in bs.DATASETS:
        bs.setup(ds)
        for b in bs.BUDGETS:
            fo = bs.folders(ds, b)
            tab = bs.ARMS if b == 'n25' else {k: (f, pat.format(b=b, bn=b[1:]), key) for k, (f, pat, key) in bs.ARMS_B.items()}
            for d in range(3):
                for arm, (fd, pat, _) in tab.items():
                    f = Path(fo[fd]) / (pat % (ds, d))
                    if f.is_file():
                        with np.load(f) as z:
                            if 'meta' in z.files:
                                R.setdefault(f.name if ds != bs.OEM else 'openearthmap/' + fd + '/' + f.name, dict(uses=[], **pick(json.loads(str(z['meta'])))))['uses'].append(arm)
    return R


def prereg_index(names):
    L = ['# Pre-registrations', '', 'Each file was committed before its run; later commits are dated amendments or results notes inside the file. Commit ids refer to the project '
         'repository.', '', '| file | first commit | date | last change | commits |', '|---|---|---|---|---|']
    for n in names:
        h = [x.split(' ') for x in git('log', '--follow', '--format=%h %cI', '--', 'prereg/' + n).splitlines()]
        L.append('| %s | %s | %s | %s | %d |' % (n, h[-1][0], h[-1][1][:16], h[0][1][:16], len(h)))
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', required=True)
    p.add_argument('--out', default='~/fable_outputs/release')
    a = p.parse_args()
    export_unlabelled()
    (BM / 'RUN_SETTINGS.json').write_text(json.dumps(settings(), indent=0, sort_keys=True))
    name = 'equal-label-benchmark-' + a.version
    top = Path(a.out).expanduser() / name
    if top.exists():
        raise SystemExit('exists: %s (choose a new version or move it)' % top)
    shutil.copytree(BM, top, ignore=shutil.ignore_patterns('__pycache__'))
    sup = (ROOT / 'paper_equal/supplement.tex').read_text().replace('\\_', '_')
    pre = sorted(set(re.findall(r'predict_\w+\.md', sup)))
    for n in pre:
        (top / 'prereg').mkdir(exist_ok=True)
        shutil.copy(ROOT / 'prereg' / n, top / 'prereg' / n)
    (top / 'prereg/INDEX.md').write_text(prereg_index(pre))
    tracked = git('ls-files').splitlines()
    mac = '\n'.join((HERE / ('make_%s_macros.py' % s)).read_text() for s in ('equal', 'revision', 'ft', 'tgrs', 'clip', 'oem', 'memory', 'round'))
    dirs = {x for x in re.findall(r'\b([a-z][\w]+)/', mac) if (ROOT / 'results' / x).is_dir()}
    for f in tracked:
        q = Path(f)
        code = (q.parts[0] == 'scripts' and q.suffix in ('.py', '.sh')) or q.parts[0] in ('configs', 'reference')
        res = q.parts[0] == 'results' and len(q.parts) > 2 and q.parts[1] in dirs and q.suffix in ('.md', '.json') and (ROOT / f).stat().st_size < 2e6
        if code or res:
            (top / ('code' if code else '.') / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, top / ('code' if code else '.') / f)
    (top / 'VERSION').write_text('%s\nbuilt from commit %s\n' % (a.version, git('rev-parse', 'HEAD').strip()))
    bad = [str(f.relative_to(top)) for f in top.rglob('*') if f.is_file() and f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.pt', '.pth', '.pdf', '.zip')]
    sec = [str(f.relative_to(top)) for f in top.rglob('*') if f.is_file() and f.suffix in ('.py', '.sh', '.md', '.json', '.txt')
           and re.search(r'[\w.]+@gmail|ghp_\w{20}|\bhf_[A-Za-z]{30,}|sk-ant-\w{10}', f.read_text(errors='ignore'))]
    if bad or sec:
        shutil.rmtree(top)
        raise SystemExit('not releasable: %s %s' % (bad[:10], sec[:10]))
    fs = sorted(f for f in top.rglob('*') if f.is_file())
    (top / 'CHECKSUMS.sha256').write_text(''.join('%s  %s\n' % (hashlib.sha256(f.read_bytes()).hexdigest(), f.relative_to(top)) for f in fs))
    z = shutil.make_archive(str(top), 'zip', top.parent, name)
    print('RELEASE %s: %d files, %.1f MB, zip %.1f MB; %d pre-registrations; results of %s' % (
        top, len(fs), sum(f.stat().st_size for f in fs) / 2 ** 20, Path(z).stat().st_size / 2 ** 20, len(pre), ' '.join(sorted(dirs))))


if __name__ == '__main__':
    main()
