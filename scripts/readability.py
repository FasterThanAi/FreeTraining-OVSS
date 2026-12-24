#!/usr/bin/env python
"""Readability numbers of a compiled paper, per section: words, words per sentence, share of sentences over 35 words, and
numbers per 100 words in running text (tables, figures, references excluded as far as text extraction allows).
  python scripts/readability.py paper_equal/main.tex
"""
import re
import sys


def clean(t):
    t = re.sub(r'(?<!\\)%.*', '', t)
    t = t[t.index('\\begin{abstract}'):t.index('\\bibliographystyle')]
    for env in ('table\\*?', 'figure\\*?', 'equation', 'IEEEkeywords', 'tikzpicture'):
        t = re.sub(r'\\begin\{%s\}.*?\\end\{%s\}' % (env, env), ' ', t, flags=re.S)
    return t


def prose(t, macros):
    t = re.sub(r'\\(cite|label|ref|eqref|input)\{[^}]*\}', ' ', t)
    t = re.sub(r'\\\((.*?)\\\)', ' x ', t, flags=re.S)
    t = re.sub(r'\\([A-Za-z]+)(\{\})?', lambda m: ' ' + macros.get(m.group(1), '') + ' ' if m.group(1) in macros else ' ', t)
    return re.sub(r'\s+', ' ', re.sub(r'[{}~\\]', ' ', t))


def stats(p):
    s = [x for x in re.split(r'(?<=[.!?:;])\s+(?=[A-Z(])', p) if len(x.split()) > 2]
    w = [len(re.findall(r"[A-Za-z][A-Za-z'-]*", x)) for x in s]
    n = len(re.findall(r'(?<![A-Za-z])[+-]?\d[\d.,]*', p))
    words = sum(w)
    return words, words / max(len(w), 1), 100 * sum(x > 35 for x in w) / max(len(w), 1), 100 * n / max(words, 1)


def main(f):
    t = open(f).read()
    d = f.rsplit('/', 1)[0] if '/' in f else '.'
    macros = {}
    import os
    for inp in re.findall(r'\\input\{([^}]*)\}', t):
        g = os.path.join(d, inp + ('' if inp.endswith('.tex') else '.tex'))
        if os.path.isfile(g):
            for k, v in re.findall(r'\\(?:re)?newcommand\{\\([A-Za-z]+)\}\{(.*)\}', open(g).read()):
                macros[k] = re.sub(r'\\\(-\\\)|\\\(|\\\)', '-', v)
    c = clean(t)
    parts = re.split(r'\\section\{', c)
    print('%-52s %6s %8s %8s %9s' % ('section', 'words', 'w/sent', '>35 w %', 'num/100w'))
    for i, p in enumerate(parts):
        name = 'Abstract' if i == 0 else p[:p.index('}')][:50]
        print('%-52s %6d %8.1f %8.0f %9.1f' % ((name,) + stats(prose(p, macros))))
    print('%-52s %6d %8.1f %8.0f %9.1f' % (('TOTAL',) + stats(prose(c, macros))))


if __name__ == '__main__':
    main(sys.argv[1])
