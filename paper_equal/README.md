# paper_equal: the equal-label paper

`main.tex` asks one question: what should n labelled tiles of the target dataset be spent on when SAM 3 is frozen?
`supplement.tex` holds the tables and checks the main text summarises. `RESPONSE.md` answers the external reviews.

- Every measured number is a macro. `numbers_equal.tex` is generated:
  `python scripts/make_equal_macros.py` (self-test: `--check`); `numbers_revision.tex` likewise by
  `python scripts/make_revision_macros.py` (self-test: `--check`). Numbers quoted from other papers are in
  `numbers_cited.tex`, each with the page it was read from. Older macros come from `../paper/numbers.tex`,
  `../paper_context/numbers.tex` and `../paper_audit/numbers_*.tex`.
- Figures 1-3 are drawn in the source (TikZ, pgfplots); the threshold-condition figure
  (`docs/fig13_threshold_law.pdf`) is supplement Fig. S-law (moved 23 Nov); supplement figure `fig_qual.png` comes
  from `scripts/make_qual_fig.py`.
- Build: the two documents reference each other through `xr-hyper` (main → supplement tables, supplement → main
  sections with prefix `M-`), so compile both, twice: `latexmk -pdf supplement.tex main.tex; latexmk -pdf -g
  supplement.tex main.tex`. `IEEEtran.cls` and `IEEEtran.bst` must be on the TeX path (they are not committed).

Owed before submission:
- (done 22 Nov) the revision GPU queue (G1, G2, G3, V, D, T10) and CPR-SAM3 are in the paper and supplement;
- (done 23 Nov) main text to 9 pages plus references: the threshold condition, tile selection / points and the five
  label-free routes moved in full to supplement S14-S16, the main text keeps one summary paragraph each (`7e1bf21`);
- (running 23 Nov) fine-tuned SAM 3 at equal labels (`prereg/predict_sam3_finetune.md`, F1-F9): when scored, it
  enters Table II, Fig. 3, a Sec. VI paragraph, the recommendations and a supplement section; about half a page has
  to be found (Sec. IX can fold into the recommendations);
- the author list: the end-semester report names Priyanshu Kumar with guide Shounak Chakraborty only; the paper still
  lists four authors (the authors' decision);
- (done 22 Nov) FoMA's full text read (CVF open access, CVPRW 2024 L3D-IVU, pp. 2771--2780): CAT-Seg (CLIP ViT-G/14)
  fused with a GFSS learner by per-class weighted probability voting on OpenEarthMap; Related Work says so;
- (with the fine-tuning results) cite Blushtein-Livnon et al., arXiv 2512.15564 (read in full 23 Nov): lightweight
  fine-tuning of SAM 3 (text encoder + mask decoder; vision encoder and DETR encoder-decoder frozen; lr 1e-5, 25
  epochs, batch 2) for single binary targets (buildings, solar panels, dead trees, sinkholes) on their own datasets,
  100/200/300 objects; most gain from zero-shot to 100 objects, diminishing after. "Fine-tuning SAM 3 with few labels
  helps" is therefore not ours; the equal-label comparison against the frozen uses and the unlabelled-class cost are;
- ConInfer's DOI from its IEEE Xplore page;
- the repository link for the paper (anonymised mirror or public release): the authors' decision.
