# Short (4-page) version of the equal-label paper

- Source: `main.tex`, condensed from `../paper_equal/main.tex` (29 Nov 2026). Same claim, same numbers.
- Every number comes from the same generated macro files as the long paper (paths in the header of `main.tex`);
  the two tables are the generated `\ftLadderRows` and `\ftHeadRows`. Do not type a number inline.
- Build: `latexmk -pdf main.tex` (4 pages: 3 of text, references on the 4th).
- Owed before submission:
  - swap the IEEEtran conference placeholder for the venue's own template, and check its page and reference rules
    against the official call (the deadline found so far is from listing sites, not the official page);
  - add the scope and negatives results (runs queued) if they change the "price" paragraph;
  - one figure (the label curve) if space allows after the template swap.
