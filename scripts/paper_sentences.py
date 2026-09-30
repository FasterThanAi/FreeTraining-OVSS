"""Sentence-length report for paper/main.tex. CPU, no LaTeX needed.

    python scripts/paper_sentences.py [--max 45] [--tex paper/main.tex]

Strips comments, tables, figures and equations, then splits the body into sentences and
prints every one longer than --max words. Counts are approximate: a heading can merge with
the sentence after it, so read each hit before splitting it.
"""
import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--tex', default=str(Path(__file__).resolve().parent.parent / 'paper' / 'main.tex'))
ap.add_argument('--max', type=int, default=45)
args = ap.parse_args()

t = Path(args.tex).read_text()
t = t[t.index('\\begin{abstract}'):]
t = re.sub(r'(?<!\\)%.*$', '', t, flags=re.M)
t = re.sub(r'\\begin\{(table\*?|figure\*?|tabular|equation\*?|align\*?)\}.*?\\end\{\1\}', '', t, flags=re.S)
t = re.sub(r'\\(section|subsection|subsubsection|paragraph)\*?\{[^}]*\}', '.\n', t)   # headings end a sentence
t = re.sub(r'\\(label|cite[pt]?|begin|end)\{[^}]*\}', '', t)             # names, not words
t = re.sub(r'\\(ref|eqref|autoref)\{[^}]*\}', 'X', t)
t = re.sub(r'\\item\b', '.\n', t)                                         # a list item ends a sentence
t = re.sub(r'\$[^$]*\$', 'X', t)                                            # inline math is one token
t = re.sub(r'\\(emph|best|textbf|texttt)\{', '{', t)
t = t.replace('\\%', ' percent')
t = re.sub(r'\\[a-zA-Z]+\{\}', 'X', t)
t = re.sub(r'\\[a-zA-Z]+', '', t)
t = re.sub(r'[{}$~]', ' ', t)
sents = [s for s in re.split(r'(?<=[.!?:;])\s*\n\s*\n|(?<=[.!?])\s+(?=[A-Za-z(])', t)
         if len(s.split()) > 1]
L = [(len(s.split()), ' '.join(s.split())) for s in sents]
long = sorted((x for x in L if x[0] > args.max), reverse=True)
print(f'sentences {len(L)}   mean words {sum(n for n, _ in L) / len(L):.1f}   '
      f'>{args.max} words: {len(long)}   >60: {sum(n > 60 for n, _ in L)}')
for n, s in long:
    print(f'{n:3d} | {s[:200]}')
