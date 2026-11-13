# paper_equal: the equal-label paper

`main.tex` asks one question: what should n labelled tiles of the target dataset be spent on when SAM 3 is frozen?

- Every measured number is a macro. `numbers_equal.tex` is generated:
  `python scripts/make_equal_macros.py` (self-test: `--check`). Numbers quoted from other papers are in
  `numbers_cited.tex`, each with the page it was read from. Older macros come from `../paper/numbers.tex`,
  `../paper_context/numbers.tex` and `../paper_audit/numbers_*.tex`.
- Figures 1, 3 and 4 are drawn in the source (TikZ, pgfplots); figure 2 is `docs/fig13_threshold_law.pdf`.
- Build: `latexmk -pdf main.tex`. `IEEEtran.cls` and `IEEEtran.bst` must be on the TeX path (they are not committed).

Owed before submission: a qualitative figure (maps come from the fusion-extension run), the
25-tile fused arm on a CLIP pipeline and the fused model on unlabelled classes (both in `prereg/predict_fusion_ext.md`, running 14 Nov), and the full text
of FoMA (cited from its abstract only).
