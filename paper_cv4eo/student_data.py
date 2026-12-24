"""Recorded SALT (SAM 3 + student fusion) results used by make_tables.py.

These come from scripts/student_distill.py runs whose per-tile outputs live on the workstation, not
in results/fair, so they are transcribed here ONCE, each with its source. Land-cover mIoU throughout.
"""

# 3 calibration draws x 2 seeds, SegFormer-B2 student, 200 labelled tiles, scene-disjoint labels
# (DLRSD: stratified by scene category). Same split code as fair_eval.py, so C here is the rung C of
# Table 2 up to the seed average. Source: prereg/predict_adaptive_fusion.md, "Land cover by rung,
# 6-run means"; FS - C sd from STUDENT_RESULTS.md "Three questions answered".
MAIN = {
    #            A      C      SS     FS     sd(FS-C)
    'potsdam':   (65.98, 72.17, 79.20, 81.02, 0.35),
    'vaihingen': (71.63, 74.06, 79.62, 81.44, 0.40),
    'loveda':    (47.68, 49.90, 60.84, 61.68, 0.83),
    'dlrsd':     (37.90, 43.81, 68.53, 68.01, 1.68),
}
# UAVid: one draw (200 real train frames, 20 flights) x 2 seeds, evaluated on all 70 val frames,
# corrected vocabulary ('low vegetation'). Source: STUDENT_RESULTS.md, UAVid section.
UAVID = (None, 64.89, 66.58, 69.09, None)

# Verified end to end by eval.py, SegFormer-B2 seed 0, FULL mIoU (A, C, SALT).
# Source: STUDENT_RESULTS.md "Verified end to end by eval.py".
E2E = {'potsdam': (57.88, 62.30, 69.61), 'vaihingen': (60.76, 62.36, 72.49), 'loveda': (47.58, 48.73, 60.60)}

# Label-budget curve, ResNet-18 student, 2 seeds, Delta land cover vs calibrated SAM 3 (rung C) at the
# SAME budget N. (student alone, SALT). Sources: STUDENT_RESULTS.md break-even, DLRSD and UAVid tables.
BUDGET_N = [25, 50, 100, 200]
BUDGET = {
    'potsdam':   ([+0.59, -0.35, +3.05, +6.09], [+6.25, +6.10, +7.83, +8.84]),
    'vaihingen': ([-2.35, -0.98, +1.81, +4.26], [+2.89, +4.51, +5.66, +7.00]),
    'loveda':    ([-21.28, -10.50, -6.31, +9.17], [+0.00, +3.60, +3.59, +10.89]),
    'dlrsd':     ([-8.63, +5.26, +15.50, +20.01], [+0.00, +7.81, +12.66, +21.53]),
    'uavid':     ([-7.49, -5.44, -4.46, -3.89], [+0.71, +1.20, +2.44, +2.33]),
}

# LoveDA discard (real-class pixels sent to the catch-all), 1469 held-out tiles, and recovery
# precision. Source: STUDENT_RESULTS.md "LoveDA -- how much is still discarded" / "Three questions".
LOVEDA_DISCARD = dict(A=29.23, C=21.12, FS=13.52, rec_FS=18.72, rec_FS_ok=90.3, rec_C=8.50, rec_C_ok=71.9)
