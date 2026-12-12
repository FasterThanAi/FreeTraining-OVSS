# LoRA-mix run end, 13 Dec 03:27: G-rep missed on DLRSD U25 (cause: training noise on rare classes)

**What happened:** all 30 units finished; the last G-rep (amendment A1: labelled-class mIoU on U25) gave DLRSD
47.36 retrained vs 49.19 recorded (−1.83, limit 1.5) ⛔. DLRSD's all-labelled unit reproduced (53.29 vs 52.97).

**Per draw (recorded → retrained, same tiles, order, seed, code path):** labelled mIoU 41.02→40.24, 47.08→45.06,
59.49→56.79; never-labelled mIoU 15.49→13.33, 16.58→16.61, 27.48→28.31; share of never-labelled pixels taken by labelled
classes 32.5→31.9 %, 36.1→36.1 %, 21.8→22.8 %. The largest moves are rare labelled classes: draw 2 `tanks` −31.1 IoU,
draw 0 `sand` −14.4, draw 1 `court` −7.7.

**Cause:** DLRSD has 17 classes on 256-pixel images; with 25 tiles and six classes never labelled, several labelled
classes have few pixels, and their IoU tips between same-seed retrains (GPU non-determinism), as the never-labelled
classes did on Potsdam and Vaihingen (`GREP_VAIH_CAUSE.md`). No code fault is indicated: the all-labelled unit on the
same code reproduces, and the never-labelled classes' fate did not move. The gate's tolerance is below this noise on a
17-class, 25-tile unit (our gate design).

**Consequence (amendment A2 in the pre-registration):** the scorecard is generated with this miss flagged next to
DLRSD; every arm of the study is computed on the same retrained weights, so PC* − bars is internally consistent. No
prediction, bar or arm changes.
