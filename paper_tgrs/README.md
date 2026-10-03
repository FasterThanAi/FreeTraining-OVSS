# IEEE TGRS version

`main.tex` is a copy of `paper/main.tex` in the IEEE journal class (`IEEEtran`, `journal`).
Numbers and references are shared, not copied: `\input{../paper/numbers}` and
`\bibliography{../paper/refs}`. A number is still typed in exactly one place.

- Build in place (needs `IEEEtran.cls`, which is in TeX Live's `texlive-publishers`):
  `cd paper_tgrs && pdflatex main && bibtex main && pdflatex main && pdflatex main`
- Overleaf: `bash scripts/make_overleaf_bundle.sh --tgrs` gives `~/Desktop/overleaf_tgrs.zip`.

**Length.** TGRS charges $230/page (GRSS members $200) beyond **10 printed pages** for papers
submitted after 1 Jan 2026. The first compile is **25 pages**, so material must MOVE to
`paper/supplementary.tex`, not be deleted.

`paper/main.tex` stays the long reference version. Edits to results go into `paper/numbers.tex`.
