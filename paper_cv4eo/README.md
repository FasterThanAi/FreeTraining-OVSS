# CV4EO @ WACV 2027 submission

**Title:** Calibrate Before You Compare: Training-Free Open-Vocabulary Segmentation in Remote
Sensing Under Equal Supervision. Method name: **SALT** (SAM 3 And a Little Training). Deadline **16 Oct 2026, 23:59 AoE**.

    python make_tables.py          # every table, number and the figure, from ../results/fair
    pdflatex main && bibtex main && pdflatex main && pdflatex main

Review copy (anonymous): `main.pdf`. Camera-ready preview with names: `main_camera.pdf`
(`pdflatex -jobname=main_camera "\def\camera{}\input{main}"`). SALT numbers come from
`student_data.py`, transcribed once from STUDENT_RESULTS.md / prereg with sources noted.
No number in `main.tex` is typed by hand except the residual-check, threshold and vocabulary
figures in Sec. 6 (from `prereg/predict_residual_check.md`, `CLAUDE.md`, `VOCABULARY_RESULTS.md`).
`make_tables.py` asserts that every run passed its gate and that each dataset has one ground truth.

## Before upload
1. Swap `\usepackage[review]{cvpr}` for the official WACV 2027 kit (`\usepackage[review]{wacv}`);
   the CVPR kit is a stand-in with the same layout. Re-check the page count (body ends on page 6; 7 pages with references).
2. Confirm on the workshop CFP: page limit, double-blind, archival (proceedings) vs non-archival,
   and the OpenReview submission link. Fill `\paperID`.
3. Keep it anonymous: no repository link, no names, no institution.
4. Get the guide's approval; decide who presents in person (Orlando, 4-5 Jan 2027).
