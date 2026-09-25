"""Synthetic checks for cache_word_scores.py + vocab_calibrate.py. CPU, seconds.

    python scripts/test_vocab_calibrate.py

1. compose() == the segmentor's synonym collapse (one-hot query map, .max(1)).
2. The published-vocabulary gate reproduces a direct per-pixel computation;
   fast_fit_tau == tau_cv.fit exactly.
3. On a synthetic cache where one class's PUBLISHED word is uninformative and
   an alternative pool word is informative, the search picks the informative
   word in every fold and V - B > 0; the control R does worse.
4. On a NULL cache (the alternative words are pure noise) the search still
   gains, by ARITY alone -- and control R+ (strict) must flag it.
5. The deploy mode writes configs that parse, carry the chosen words, and
   vectors of the right length.
"""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cache_word_scores import word_list, vocab_index, confusion_tile, miou_of  # noqa: E402
from cache_word_scores import compose as compose_cache                         # noqa: E402
from vocab_calibrate import compose, subsets, fast_fit_tau                     # noqa: E402
from tau_cv import fit as slow_fit                                            # noqa: E402

CLASSES = ['background', 'a', 'b', 'c']
POOL = {'background': ['bg', 'other'], 'a': ['a1', 'a2'], 'b': ['b1', 'b2', 'b3', 'b4', 'b5'],
        'c': ['c1', 'c2']}
PUB = {'background': ['bg'], 'a': ['a1'], 'b': ['b1'], 'c': ['c1']}


def make_cache(d, informative, T=60, S=32, seed=0):
    """b's published word b1 is weak; b3-b5 are always pure noise. informative: b2
    is strong. null: b2 is pure noise too."""
    rng = np.random.default_rng(seed)
    words, owner = word_list(POOL, CLASSES)
    nc, Wn = len(CLASSES), len(words)
    pos = {w: i for i, w in enumerate(words)}
    refs = {'published': vocab_index(PUB, CLASSES, words)}
    d.mkdir(parents=True, exist_ok=True)
    for t in range(T):
        gt = rng.integers(1, nc + 1, (S, S)).astype(np.uint8)
        gt[0, :4] = 0                                          # some no-data
        L = rng.uniform(0, 0.35, (Wn, S, S)).astype(np.float32)
        for c in range(nc):
            m = gt == c + 1
            for w in POOL[CLASSES[c]]:
                if w in ('b3', 'b4', 'b5') or (not informative and w == 'b2'):
                    continue                   # pure noise on every pixel
                strong = {'bg': .7, 'other': .3, 'a1': .8, 'a2': .5, 'b1': .38,
                          'b2': .85, 'c1': .75, 'c2': .6}[w]
                L[pos[w]][m] = np.clip(strong + rng.normal(0, .12, m.sum()), 0, 1)
        gates = {n: confusion_tile(compose_cache(L, v), gt, 0.5, 0, nc) for n, v in refs.items()}
        np.savez_compressed(d / f't{t:03d}.npz', words=L.astype(np.float16), gt=gt,
                            **{f'gate_{n}': c for n, c in gates.items()})
    pool_file = d / 'pool.json'
    pool_file.write_text(json.dumps(dict(classes=CLASSES, bg=0, tau=0.5, pool=POOL,
                                         reference_vocabularies={'published': PUB})))
    (d / '_gates.json').write_text('{}')
    (d / '_meta.json').write_text(json.dumps(dict(
        pool_file=str(pool_file), classes=CLASSES, bg=0, tau=0.5, words=words,
        owner=owner, stride=1)))
    return words


def run(args):
    r = subprocess.run([sys.executable, str(HERE / 'vocab_calibrate.py')] + args,
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit('vocab_calibrate.py failed')
    return r.stdout


def main():
    # 1. compose == one-hot collapse
    rng = np.random.default_rng(1)
    X = rng.random((500, 9)).astype(np.float32)
    vocab = [(0,), (2, 3), (4, 5, 6), (7, 8)]
    qidx = np.array([0, -1, 1, 1, 2, 2, 2, 3, 3])              # word 1 unused
    ref = np.stack([np.where((qidx == c)[None], X, -np.inf).max(1) for c in range(4)], 1)
    assert np.array_equal(compose(X, vocab), ref)
    assert np.array_equal(compose_cache(X.T, [list(v) for v in vocab]).T, ref)
    assert len(subsets([3, 4, 5])) == 7 and len(subsets(range(6))) == 63
    print('1. compose == the segmentor collapse                  ok')

    # 2. gate = direct per-pixel rule
    S = rng.random((4, 16, 16))
    gt = rng.integers(0, 5, (16, 16))
    C = confusion_tile(S, gt, 0.5, 0, 4)
    p = S.argmax(0)
    p[S.max(0) < 0.5] = 0
    m = gt > 0
    D = np.zeros((4, 4), int)
    np.add.at(D, (gt[m] - 1, p[m]), 1)
    assert np.array_equal(C, D) and np.isfinite(miou_of(C))
    print('2. gate confusion == direct rule                     ok')

    # 2b. the vectorised tau fit == tau_cv.fit, bit for bit
    for trial in range(40):
        nc = int(rng.integers(3, 8))
        bgi = int(rng.integers(0, nc)) if trial % 3 else nc     # sink case too
        H = rng.integers(0, int(rng.integers(2, 3000)), (nc, nc, 200))
        H = H * (rng.random((nc, nc, 200)) < rng.random())
        if trial % 5 == 0:
            H[rng.integers(0, nc)] = 0
        assert np.array_equal(slow_fit(H, bgi, 200, rounds=3, objective='real'),
                              fast_fit_tau(H, bgi, 200, rounds=3)), trial
    print('2b. fast_fit_tau == tau_cv.fit on 40 random histograms ok')

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 3. informative alternative -> found
        words = make_cache(td / 'inf', True)
        out = run(['--cache', str(td / 'inf'), '--subsample', '400', '--controls', '20',
                   '--json', str(td / 'inf.json'), '--md', str(td / 'inf.md')])
        j = json.loads((td / 'inf.json').read_text())
        picks = [f['V'][2] for f in j['folds']]
        assert all('b2' in p for p in picks), picks
        assert j['summary']['V-B']['mean'] > 1.0, j['summary']['V-B']
        # toy: only `b` has a real choice, so a random same-size draw lands on
        # b2 ~1/5 of the time and ties V -- the strict p95 rule is for LoveDA's
        # seven 5-6 word pools. Here: nothing random BEATS V, and on average
        # random subsets are far below it.
        for c in j['control']:
            for key in ('draws', 'draws_plus'):
                assert c['V'] >= max(c[key]) - 1e-9 and c['V'] - np.mean(c[key]) > 5, (key, c)
        assert j['gates_ok'], out
        print(f'3. informative word found in 5/5 folds, V − B '
              f'{j["summary"]["V-B"]["mean"]:+.2f}                ok')

        # 4. null -> no gated gain
        make_cache(td / 'null', False, seed=3)
        run(['--cache', str(td / 'null'), '--subsample', '400', '--controls', '20',
             '--json', str(td / 'null.json')])
        jn = json.loads((td / 'null.json').read_text())
        vb = jn['summary']['V-B']
        # ⭐ Pure-noise words STILL give a gated V - B: a max over more channels
        # wins argmax ties (PROMPT_ENSEMBLE_RESULTS §3, the arity effect), and a
        # refitted tau does not remove it. The gain is real arithmetic and means
        # nothing about the words -- which is what control R must catch.
        # R alone can be beaten by published+noise (its draws lose b1's signal);
        # R+ keeps b1 and changes the same number of words, so V is exchangeable
        # with its draws and beats p95 at most by chance.
        assert sum(jn['V5plus_beats']) <= 1, jn['V5plus_beats']
        print(f'4. null cache: V − B {vb["mean"]:+.2f} from pure-noise words (arity);'
              f' R {sum(jn["V5_beats"])}/5, R+ {sum(jn["V5plus_beats"])}/5 -- R+ catches it   ok')

        # 5. deploy writes parseable configs
        stems = sorted(f.stem for f in (td / 'inf').glob('t*.npz'))
        dj = td / 'dep.json'
        dj.write_text(json.dumps(dict(cal_stems=stems[:20])))
        cfgd = td / 'cfg'
        cfgd.mkdir()
        run(['--cache', str(td / 'inf'), '--subsample', '400', '--deploy-json', str(dj),
             '--cfg-dir', str(cfgd), '--split-out', str(td / 'split.txt'),
             '--json', str(td / 'dep_out.json')])
        cls = (cfgd / 'cls_loveda_vocabcal.txt').read_text().splitlines()
        assert len(cls) == 4 and 'b2' in cls[2].split(','), cls
        for r in ['B', 'C', 'V', 'VC']:
            src = (cfgd / f'cfg_loveda_vocabcal_{r}.py').read_text()
            tree = ast.parse(src)
            ns = {}
            exec(compile(tree, 'cfg', 'exec'), ns)
            assert len(ns['model']['prob_thd']) == 4
            assert ('class_scale' in ns['model']) == (r in ('C', 'VC'))
            assert ('classname_path' in ns['model']) == (r in ('V', 'VC'))
        held = (td / 'split.txt').read_text().split()
        assert len(held) == 40 and not set(held) & set(stems[:20])
        print('5. deploy configs parse, vectors length 4, split disjoint ok')
    print('\nALL PASS')


if __name__ == '__main__':
    main()
