# eqcal against the recorded fair_eval runs (2026-10-28)

| recorded run | result |
|---|---|
| dlrsd_SegEarth-OV3.json | EQCAL-RECORDED PASS |
| loveda_SegEarth-OV3.json | EQCAL-RECORDED FAIL; tool = fair_eval today: yes | fair_eval today = recorded: NO |
| potsdam_SegEarth-OV3.json | EQCAL-RECORDED FAIL; tool = fair_eval today: yes | fair_eval today = recorded: NO |
| uavid_SegEarth-OV3.json | EQCAL-RECORDED PASS |
| vaihingen_SegEarth-OV3.json | EQCAL-RECORDED PASS |
| loveda_ConInfer.json | EQCAL-RECORDED PASS |
| potsdam_ConInfer.json | EQCAL-RECORDED PASS |
| loveda_ProC-SAM3.json | EQCAL-RECORDED FAIL; tool = fair_eval today: yes | fair_eval today = recorded: NO |
| potsdam_ProC-SAM3.json | EQCAL-RECORDED FAIL; tool = fair_eval today: yes | fair_eval today = recorded: NO |

## Reading (added 28 Oct)

- On **all 9** runs eqcal reproduces the recorded calibration draws, ground truth, per-class IoU at rungs A, B
  and C, and the fitted thresholds and scales (tolerance 1e-6).
- The 4 FAIL rows differ **only in the rung-C pixel-recovery counts**, on 6 of 12 draws, by 1 to 34 pixels out of
  millions (at most 0.0003%). On those 4 runs the project's own `scripts/fair_eval.py`, re-run today on the same
  caches with the recorded options, differs from its 18 Oct record in exactly the same way, and **eqcal equals
  today's fair_eval.py exactly** (`tool = fair_eval today: yes`). So the tool is faithful; the recorded counts
  are not reproducible to the pixel by the paper's own script either.
- Cause, a hypothesis and NOT tested: argmax ties under the per-class scale. The scores are float16, so classes
  tie exactly; the scale vector is renormalised with log/exp, and a last-digit difference in w (a different
  numpy build or environment from the one that wrote the records) flips a few ties at rung C only.
- The recovery counts are not quoted in the paper.
