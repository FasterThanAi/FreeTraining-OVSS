# IEEE TGRS version

Two documents, both in this folder, sharing `paper/numbers.tex` and `paper/refs.bib`
(a number is still typed in exactly one place):

| file | what | length |
|---|---|---|
| `main.tex` | the journal paper, IEEEtran `journal`, restructured 7 Oct 2026 around the label budget (calibrate · audit · label-free bound · student and break-even) | ~11 pages incl. references *(estimate; not yet built with IEEEtran)* |
| `supplementary.tex` | the complete extended analysis: every section, table and figure cut from the main text, plus the former `paper/supplementary.tex` appendices | 37 pages |

Nothing was deleted to reach the page limit; it was **moved** to the supplementary. The main
text cites it by printed section number with `\supp{S7.7}`. Those numbers come from
`supplementary.aux` (`grep newlabel supplementary.aux`): re-check them if the supplementary
is restructured.

- Build in place (needs `IEEEtran.cls` / `IEEEtran.bst`, from TeX Live's `texlive-publishers`):
  `cd paper_tgrs && for f in main supplementary; do pdflatex $f && bibtex $f && pdflatex $f && pdflatex $f; done`
- Overleaf: `bash scripts/make_overleaf_bundle.sh --tgrs` gives `~/Desktop/overleaf_tgrs.zip`.

**Length.** TGRS charges $230/page (GRSS members $200) beyond **10 printed pages** for papers
submitted after 1 Jan 2026. ⚠️ The 7 Oct restructure added three sections (audit, label-free bound, student) and moved
the intervention table, the method figure and the pixel-accuracy table and maps to the
supplementary. It is likely over 10 pages in IEEEtran; a length pass is still due.

`paper/main.tex` stays the long reference version. Edits to results go into `paper/numbers.tex`.
