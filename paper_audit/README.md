# paper_audit — the merged paper

`paper_tgrs/` (calibration, audit, student) and `paper_context/` (context, batch, spillover, LoveDA
layout) merged into one evaluation paper, 22 Oct 2026: *What the Leaderboard Does Not Report: A
Pre-Registered Audit of Training-Free Open-Vocabulary Segmentation in Remote Sensing*.

Structure: one section per unreported protocol choice.

| Sec. | choice | came from |
|---|---|---|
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

## Build

```bash
cd paper_audit
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Needs `IEEEtran.cls` / `IEEEtran.bst` on the TeX path. Figures come from `../docs/`.
State on 22 Oct: 11 pages, 0 errors, 0 undefined references, 0 overfull boxes.

## Open before submission

- `refs.bib` merges the two papers' bibliographies (18 shared keys, identical). Ten entries were added
  for the evaluation genre and spatial validation (Oliver 2018, Musgrave 2020, Gulrajani 2021, TTAB,
  Silva-Rodríguez 2024, StatA, Bouthillier 2021, Kattenborn 2022, Ploton 2020, Roberts 2017); they were
  checked at abstract level only. Verify authors, venues and pages.
- The supplementary is still `../paper_tgrs/supplementary.tex`; `\supp{...}` cites its printed section
  numbers. It has no context material yet.
- The report's pre-submission checks (`reports/Novel direction for RS OVSS paper.md`, last section).
- Length and venue: the draft is ~10k words; the venue sets what moves to the supplementary.
