# paper_equal: the equal-label paper

`main.tex` asks one question: what should n labelled tiles of the target dataset be spent on when SAM 3 is frozen?
`supplement.tex` holds the tables and checks the main text summarises. `RESPONSE.md` answers the external reviews.

- Every measured number is a macro. `numbers_equal.tex` is generated:
  `python scripts/make_equal_macros.py` (self-test: `--check`); `numbers_revision.tex` likewise by
  `python scripts/make_revision_macros.py` (self-test: `--check`). Numbers quoted from other papers are in
  `numbers_cited.tex`, each with the page it was read from. Older macros come from `../paper/numbers.tex`,
  `../paper_context/numbers.tex` and `../paper_audit/numbers_*.tex`.
- Figures 1, 3 and 4 are drawn in the source (TikZ, pgfplots); figure 2 is `docs/fig13_threshold_law.pdf`;
  supplement figure S2 is `fig_qual.png` (`scripts/make_qual_fig.py`).
- Build: the two documents reference each other through `xr-hyper` (main → supplement tables, supplement → main
  sections with prefix `M-`), so compile both, twice: `latexmk -pdf supplement.tex main.tex; latexmk -pdf -g
  supplement.tex main.tex`. `IEEEtran.cls` and `IEEEtran.bst` must be on the TeX path (they are not committed).

Owed before submission:
- (done 22 Nov) the revision GPU queue (G1, G2, G3, V, D, T10) and CPR-SAM3 are in the paper and supplement;
- main text to 9 pages plus references (11 now; every result is in, so the cut can be made: the authors choose what
  moves to the supplement);
- the author list: the end-semester report names Priyanshu Kumar with guide Shounak Chakraborty only; the paper still
  lists four authors (the authors' decision);
- (done 22 Nov) FoMA's full text read (CVF open access, CVPRW 2024 L3D-IVU, pp. 2771--2780): CAT-Seg (CLIP ViT-G/14)
  fused with a GFSS learner by per-class weighted probability voting on OpenEarthMap; Related Work says so;
- ConInfer's DOI from its IEEE Xplore page;
- the repository link for the paper (anonymised mirror or public release): the authors' decision.
