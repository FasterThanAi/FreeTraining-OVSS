# paper_context — "What the Tile Leaves Out"

Draft of the context paper (rewritten 21 Oct 2026): the value of a tile's real neighbourhood for SAM 3
(`CONTEXT_PADDING_RESULTS.md`), four pipelines on two datasets (`SPILLOVER_RESULTS.md` §8–9), context vs
scale for the CLIP pipelines (§10–11), and the spillover hazard with its two signatures (§1–9).

- `numbers.tex` holds every number, each with its source section. Never type a figure in `main.tex`.
- `refs.bib` is self-contained (shared entries copied from `paper/refs.bib`, new ones below them).
- Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (IEEEtran class; if it is not
  installed, point `TEXINPUTS`/`BSTINPUTS` at a copy). 7 pages, 0 undefined references, 0 overfull boxes.
- Open `\todo`: the author block.
