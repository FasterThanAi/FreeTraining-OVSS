# Explainer — how the per-class threshold and scale work

`explainer.pdf` is written for the project guide: the idea, every equation derived, both fitting
algorithms, a worked example by hand, and a chapter per dataset (LoveDA, Potsdam, UAVid with both
vocabularies, DLRSD).

It does not touch `paper/` (owned by `main`, see `GIT_WORKFLOW.md` Part 5).

| file | what |
|---|---|
| `explainer.tex` | the document |
| `make_figures.py` | draws every figure; `concept_*` are synthetic ILLUSTRATIONS, `<dataset>_*` are real data |
| `generated.tex` | numbers written by `make_figures.py` from `results/explainer/*.npz` — do not edit |
| `figures/` | the drawn figures |

## Rebuild

```bash
# 1. on the workstation (CPU only, read-only on the caches)
bash scripts/run_explainer_export.sh      # -> results/explainer/*.npz, *.json
# 2. anywhere with numpy, matplotlib and LaTeX
python explainer/make_figures.py
cd explainer && pdflatex explainer && pdflatex explainer
```

Until step 1 has been run, each dataset chapter shows a "waiting for workstation data" box in
place of its exported figures and tables; everything else is complete.
