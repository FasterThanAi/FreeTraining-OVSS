# CV4EO @ WACV 2027 submission

**Title:** Equal Calibration, Same Leaderboard? A Realistic Evaluation of Training-Free
Open-Vocabulary Segmentation in Remote Sensing. Deadline **16 Oct 2026, 23:59 AoE**.

    python make_tables.py          # every table, number and the figure, from ../results/fair
    pdflatex main && bibtex main && pdflatex main && pdflatex main

No number in `main.tex` is typed by hand except the residual-check, threshold and vocabulary
figures in Sec. 6 (from `prereg/predict_residual_check.md`, `CLAUDE.md`, `VOCABULARY_RESULTS.md`).
`make_tables.py` asserts that every run passed its gate and that each dataset has one ground truth.

## Before upload
1. Swap `\usepackage[review]{cvpr}` for the official WACV 2027 kit (`\usepackage[review]{wacv}`);
   the CVPR kit is a stand-in with the same layout. Re-check the page count (now 6 of 8).
2. Confirm on the workshop CFP: page limit, double-blind, archival (proceedings) vs non-archival,
   and the OpenReview submission link. Fill `\paperID`.
3. Keep it anonymous: no repository link, no names, no institution.
4. Get the guide's approval; decide who presents in person (Orlando, 4-5 Jan 2027).
