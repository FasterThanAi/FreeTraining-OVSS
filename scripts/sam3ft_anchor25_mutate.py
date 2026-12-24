"""Mutation check for scripts/sam3ft_anchor25.py: each injected bug must make its self-test fail.
    python scripts/sam3ft_anchor25_mutate.py <empty scratch dir>"""
import shutil, subprocess, sys, pathlib
src = pathlib.Path(__file__).resolve().parent
base = pathlib.Path(sys.argv[1])
M = [
 ('FT trains with nothing ignored', "return ft.train_ft(G, tiles, img_dir, raw_gt, spec, seed=seed, ignore=U, skip=skip", "return ft.train_ft(G, tiles, img_dir, raw_gt, spec, seed=seed, ignore=[], skip=skip"),
 ('N trained as plain FT (no negatives)', "return neg.train_ft_neg(G, tiles, img_dir, raw_gt,", "return ft.train_ft(G, tiles, img_dir, raw_gt,"),
 ('A anchors no pixel', "lambda s: an.anc_gt(raw_gt(s), U)", "lambda s: an.anc_gt(raw_gt(s), [])"),
 ('G-room losing sign flipped', "res[d]['mean']['P']['U'] < LOSE]", "res[d]['mean']['P']['U'] > LOSE]"),
 ('Q1 floor instead of ceil', "math.ceil(0.75 * len(L))", "math.floor(0.75 * len(L))"),
 ('Q5 sign compare inverted', "sum(q5[d] == s200[d] for d in DATASETS) >= 4", "sum(q5[d] != s200[d] for d in DATASETS) >= 4"),
 ('kept off by one', "/ gain if gain > 0 else None", "/ (gain + 1) if gain > 0 else None"),
 ('B for Potsdam is scope, not deferral', "B_KEY = dict(CSf='CSf', D='DFT', E='E')", "B_KEY = dict(CSf='CSf', D='SFT', E='E')"),
 ('G-unit ignores tile order', "list(cn) == list(rec_meta['cal'])", "sorted(cn) == sorted(rec_meta['cal'])"),
 ('Q4 drops SA - P >= 0', "all(x >= Q4_FT and y >= 0 for", "all(x >= Q4_FT and y >= -100 for"),
]
res = []
for name, old, new in M:
    d = base / 'w'
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(src, d, ignore=shutil.ignore_patterns('__pycache__'))
    f = d / 'sam3ft_anchor25.py'
    s = f.read_text()
    assert s.count(old) == 1, name
    f.write_text(s.replace(old, new))
    r = subprocess.run([sys.executable, str(f), 'selftest'], capture_output=True, text=True, cwd=str(base))
    last = (r.stdout.strip().splitlines() or [''])[-1]
    caught = 'PASS' not in last
    fails = [l.strip() for l in r.stdout.splitlines() if '⛔' in l]
    res.append(caught)
    print('%-40s %s  %s' % (name, 'CAUGHT' if caught else 'MISSED', fails[:1] or last[-80:]))
print('MUTATION', '%d of %d caught' % (sum(res), len(res)))
