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

## `student_teacher.pdf` — the teacher–student explainer (8 Oct 2026)

For the guide: the problem, both levers with their maths, why every label-free route closed (26
attempts, three routes, measured reasons), the audit, the student and the fused rule, the break-even
budget, the SegFormer-B2 and `eval.py` results, encoder choices, and an assessment of novelty,
title and naming. Real data only: figures 2 and 4 are recomputed from `results/explainer/*.npz`
(the script refuses to plot if the recomputed baseline differs from the record); every other plot
draws a measured table quoted with its source file. Figure 15 is an animation (Adobe Acrobat Reader).

```bash
python explainer/make_student_figures.py          # figures/st_*.pdf, frames/, student_generated.tex
cd explainer && pdflatex student_teacher && pdflatex student_teacher
```

Real-tile animation (workstation; then rebuild the PDF and it animates a real held-out tile):

```bash
python scripts/fig_workflow_tiles.py --pred-json ~/outputs/student_segformer/potsdam_grp/e2e_pred_s0.json \
    --cache ~/outputs/potsdam_full/cache \
    --tau 0.1 --auto 3 --scan 80 --out explainer/real_frames
```

## `learned_prompts.pdf` — learned concept prompts, Stages A and B (8 Nov 2026)

What Stage B (`prereg/predict_prompt_stageb.md`) tests and how, Stage A's results, how to follow the run on the
workstation, what each outcome means, why it is few-label (not label-free), and what could be new if it succeeds.
Rebuild: `cd explainer && latexmk -pdf learned_prompts.tex`. Numbers are copied from `results/prompt/SCORECARD.md`;
it holds no Stage B result.

## `label_free_record.pdf` — every label-free attempt (8 Nov 2026)

The 26 label-free attempts from August to November, each with its margin against SegEarth-OV3 or its bar, the
measured reason it failed or won, why the decision-side ones fail, and the open label-free routes. Numbers are copied
from the named `*_RESULTS.md` files and scorecards. Rebuild: `cd explainer && latexmk -pdf label_free_record.tex`.
