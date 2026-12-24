#!/usr/bin/env python3
"""Check that every decimal number in the Part II chapters appears in the files the chapter names as its sources.

Each chapter lists its sources on lines `% SOURCES: path, path, ...` (paths relative to the repo root; a directory
means every text file in it). A number counts as found if its digits (sign stripped, e.g. "12.34") occur in any
source. Integers are not checked (too many incidental ones: counts, years, tile budgets).

  python3 report_full/check_numbers.py            # all chapters in part2/
  python3 report_full/check_numbers.py p04        # chapters whose name contains p04
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NUM = re.compile(r'(?<![\w.])(\d+\.\d+)(?![\w.]*\d)')
TEXT_EXT = ('.md', '.json', '.txt', '.tex', '.csv', '.py', '.log')


def read_sources(paths):
    out = []
    for p in paths:
        full = os.path.join(ROOT, p)
        if os.path.isdir(full):
            for dp, _, fs in os.walk(full):
                for f in fs:
                    if f.endswith(TEXT_EXT):
                        out.append(open(os.path.join(dp, f), errors='ignore').read())
        elif os.path.exists(full):
            out.append(open(full, errors='ignore').read())
        else:
            print(f'  ! missing source {p}')
    return '\n'.join(out)


def check(path):
    src, body = [], []
    for line in open(path):
        m = re.match(r'\s*%\s*SOURCES:\s*(.*)', line)
        if m:
            src += [s.strip() for s in m.group(1).split(',') if s.strip()]
        elif not line.lstrip().startswith('%'):
            body.append(line.split('%')[0] if '\\%' not in line else line)
    if not src:
        print(f'{os.path.basename(path)}: no SOURCES line')
        return 1
    text = read_sources(src)
    # JSON floats carry full precision: add their 1- and 2-decimal roundings so rounded numbers are found
    extra = set()
    for f in re.findall(r'-?\d+\.\d{3,}', text):
        v = float(f)
        for d in (1, 2):
            extra.add(f'{abs(v):.{d}f}')
            extra.add(f'{abs(v) * 100:.{d}f}')
    missing = []
    for n in sorted(set(NUM.findall(''.join(body))), key=float):
        if n not in text and n not in extra:
            missing.append(n)
    tag = 'OK' if not missing else f'{len(missing)} not found'
    print(f'{os.path.basename(path)}: {tag}' + ('' if not missing else ': ' + ' '.join(missing)))
    return len(missing)


if __name__ == '__main__':
    key = sys.argv[1] if len(sys.argv) > 1 else ''
    files = sorted(f for f in os.listdir(os.path.join(HERE, 'part2')) if f.endswith('.tex') and key in f)
    bad = sum(check(os.path.join(HERE, 'part2', f)) for f in files)
    print('ALL NUMBERS FOUND' if not bad else f'{bad} numbers not found in their sources')
    sys.exit(1 if bad else 0)
