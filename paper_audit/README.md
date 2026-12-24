# paper_audit — the merged paper

`paper_tgrs/` (calibration, audit, student) and `paper_context/` (context, batch, spillover, LoveDA
layout) merged into one evaluation paper, 22 Oct 2026: *What the Leaderboard Does Not Report: A
Pre-Registered Audit of Training-Free Open-Vocabulary Segmentation in Remote Sensing*.

**Reframed 1 Nov 2026 around the price list:** *A Dozen Labelled Tiles: Pricing Method Progress and Unreported
Choices in Training-Free Open-Vocabulary Remote-Sensing Segmentation*. Figure 1 is the price list
(`../docs/fig_price_list.pdf`, `scripts/fig_price_list.py`); Sec. IV defines the label value of a step and prices
published steps (`LABEL_VALUE_RESULTS.md`) and three unreported choices (`PRICE_LIST_RESULTS.md`); the choice
sections that follow are the evidence behind each price.

Structure: the unit and the prices, then one section per unreported protocol choice (numbering below is the
pre-reframing one; each now sits one section later).

| Sec. | choice | came from |
|---|---|---|
| IV (new) | the price of a method step, and of three free choices | `LABEL_VALUE_RESULTS.md`, `PRICE_LIST_RESULTS.md` |
| IV | the threshold and its label budget (levers, law, equal-calibration ranking, challengers, label-free bound, student) | `paper_tgrs` + realistic-eval outcomes |
| V | the vocabulary and the label space (prompt rule, catch-all mechanism, metric artefact) | `paper_tgrs` |
| VI | the crop (context, controls, four pipelines, scale, LoveDA, spillover hazard) | `paper_context` |
| VII | the batch (ConInfer) | `paper_context` |
| VIII | the statistical unit (design effects, unresolved steps, regions, certificates) | `RESOLVABILITY_RESULTS.md`, `GEO_RESULTS.md`, `CERTIFIED_MAPS_RESULTS.md` |

## Numbers

No number is typed in `main.tex`. Three files are read, in this order:

1. `../paper/numbers.tex`
2. `../paper_context/numbers.tex` (its `\vaiPub` and `\vaiTiles` equal paper/'s and are released first)
3. `numbers_audit.tex` — the numbers only this paper uses, each with its source file
4. `numbers_price.tex` — **generated** by `python scripts/make_price_macros.py` from `results/label_value/`,
   `results/price_list/` and `results/audit_wave2/`. Re-run it after any of those changes; never edit it by hand.
5. `numbers_stat.tex` — **generated** by `python scripts/stat_checks.py` (Monte Carlo error of the price intervals,
   Holm-adjusted families, prices per dataset in tiles / pixels / area). Re-run it after `results/calib_draws/` changes.

## Supplementary (`supplementary.tex`, 2 Nov 2026)

Replaces `paper_tgrs/supplementary.tex`, which was the supplement of the old method paper. Sections: dataset
preparation; LoveDA's id blocks are not spatial (`prereg/predict_loveda_blocks.md`); pre-registration index with
the commit that first added each file; the price of every step at every n and per draw; equal calibration for every
recorded method; the statistical unit for every step; GSD per level and GID per class; the eqcal check; directions
that closed. **Every table is generated** into `supp_tables.tex` by `python scripts/make_supp_tables.py`. Re-run it
after any result changes. The main paper cites it as `\supp{S-...}`.

## Build

```bash
cd paper_audit
export TEXINPUTS=.:../paper_equal//: BSTINPUTS=.:../paper_equal//:   # IEEEtran.cls/.bst live there (not committed)
pdflatex main && bibtex main && pdflatex main && pdflatex main
python ../scripts/make_supp_tables.py && pdflatex supplementary && pdflatex supplementary
```

Needs `IEEEtran.cls` / `IEEEtran.bst` on the TeX path. Figures come from `../docs/`.
State on 1 Nov: 14 pages, 0 errors, 0 undefined references, 0 overfull boxes.

## Open before submission (updated 6 Nov 2026)

- ⏳ **R5, logit adjustment** (`prereg/predict_audit_finish.md` part A): `bash scripts/run_audit_finish.sh` on the
  workstation, then a baseline row and one paragraph in Sec. V (threshold), numbers via a generated macro file.
- ⏳ **R6, cost table** (part B): `scripts/cost_table.py` on Potsdam and Vaihingen (GPU), then a cost table in the
  crop section, with the calibration fit's CPU seconds from part A.
- ✅ Writing pass, 6 Nov: abstract cut to under 250 words (IEEE limit); "lever"/"rung" replaced by plain names;
  catch-all defined at first use; a paragraph for users with few or no target labels (Recommendations); the
  scale stated as part of the instrument with its failed pre-registered rule (Sec. V).
- ⏳ Venue and page limit: 20 pages now; the venue decides what moves to the supplementary.
- ⚠️ The ten genre / spatial-validation bib entries were checked at abstract level only; verify authors, venues
  and pages. ConInfer's CVPR Findings DOI is still not verified (IEEE Xplore page needed).
