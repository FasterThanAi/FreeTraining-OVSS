# paper_context — "What the Tile Leaves Out"

Draft of the context paper: the value of a tile's real neighbourhood (`CONTEXT_PADDING_RESULTS.md`),
the spillover hazard (`SPILLOVER_RESULTS.md` §1–6) and the CLIP contrast (`SPILLOVER_RESULTS.md` §7).

- `numbers.tex` holds every number, each with its source section. Never type a figure in `main.tex`.
- `refs.bib` is self-contained (shared entries copied from `paper/refs.bib`, new ones below them).
- Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (IEEEtran class).
- Open `\todo`s: the author block, and the descriptive inner/border table of the CLIP contrast
  (`results/spill/potsdam_clip.md`, "Descriptive, NOT pre-registered").
