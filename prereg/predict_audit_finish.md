# Pre-registration: the two measurements the audit paper still owes (review v6, R5 and R6)

**Written 6 Nov 2026, before `scripts/logit_adjust.py` or `scripts/cost_table.py` has run on any real cache.**
The commit hash is the timestamp. Both are measurements for `paper_audit/`; neither changes a recorded number.

## Part A — post-hoc logit adjustment against the per-class scale (R5, CPU)

**Why.** Review v6, rule 4: every per-class score adjustment must be compared against prior-based post-hoc logit
adjustment (Menon et al., ICLR 2021). The equal-calibration instrument's second parameter set is a multiplicative
class-wise scale before the argmax, `argmax_c w_c s_c`. Since `argmax_c w_c s_c = argmax_c (log s_c + log w_c)`, it is
an additive per-class bias in log-score space; logit adjustment fixes those biases to `−t·log π_c` from the class prior.
So logit adjustment is a one-parameter path through the same family, and the question is how much of the scale's
gain the class prior already explains.

**Arms** (every one refits the per-class threshold on the same calibration tiles; only the argmax rule differs):

| arm | argmax rule | free parameters besides τ_c |
|---|---|---|
| B | `argmax s_c` | 0 |
| C | `argmax w_c s_c`, w searched as recorded (11 log-spaced values in [0.40, 2.50]) | N |
| LA1 | `argmax s_c / π_c` (Menon's post-hoc rule, t = 1) | 0 |
| LAt | `argmax s_c / π_c^t`, t ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2} chosen on the calibration tiles | 1 |
| LAp | as LAt, with π from the published argmax on the calibration tiles (no labels in the prior) | 1 (descriptive) |

π_c is the class's share of labelled calibration pixels, add-one smoothed. t = 0 gives B's argmax, so LAt can only
match or beat B on the calibration tiles; held out, it can lose.

**Data.** The recorded equal-calibration runs (`results/fair/<dataset>_<method>.json`, three draws of 200 tiles,
seeds 0–2). Every setting is read from the record.
- **Primary:** SegEarth-OV3 on LoveDA, Potsdam, Vaihingen, UAVid, DLRSD.
- **Secondary** (run where the full cache is still on disk): ProC-SAM3 (LoveDA, Potsdam), ConInfer at batch 8
  (LoveDA, Potsdam), SegEarth-OV (LoveDA, Potsdam).

**Metric:** land-cover mIoU (catch-all excluded, the fit objective), mean of three draws; full mIoU reported beside it.

**Gate G1.** A, B and C recomputed by `logit_adjust.py` must reproduce the record within 0.02 on every draw, in both
metrics; otherwise the run stops and the cell is not reported. The self-test (`--selftest`) passes before any real run.

**Predictions (SegEarth-OV3, five datasets):**

| | prediction | bar |
|---|---|---|
| ⭐ **LA1** | the free scale is not prior correction: C − LAt ≥ +0.5 on ≥ 3 of 5 datasets, with C ahead of LAt in all three draws of each | ≥ 3 of 5 |
| LA2 | LAt adds little over thresholds alone: LAt − B < +0.5 on ≥ 4 of 5 | ≥ 4 of 5 |
| LA3 | LoveDA is where the prior explains most: (LAt − B) / (C − B) is largest on LoveDA | LoveDA first |
| LA4 | Menon's fixed t = 1 over-promotes rare classes: LA1 − B < 0 on ≥ 3 of 5 | ≥ 3 of 5 |

**Reasons.** The fitted scales do not follow class frequency on the datasets where the scale pays most:
- Potsdam demotes the rare `car` (w 0.38) and promotes `tree` (2.82);
- UAVid separates two large green classes (`tree` 2.58, `vegetation` 0.39);
- a prior cannot do either.

On LoveDA the fit demotes the largest class (the catch-all, 0.41) and promotes `water` (2.83), which is closer to
what a prior does. UAVid's `human` is 0.19% of pixels, so π⁻¹ promotes it hundreds of times.

**Branches:**

| outcome | what the paper says |
|---|---|
| LA1 ✅ | Logit adjustment is reported as a baseline row. The per-class scale's gain is mostly not class-prior correction, so the instrument keeps it, and the prices and verdicts are unchanged. |
| LA1 ⛔ | The scale is largely prior correction, so a one-parameter rule buys most of it. The paper says so, and lists the equal-calibration verdicts that would need re-checking with logit adjustment as the second parameter set, under a new pre-registration. No verdict is changed in this run. |
| LA2 ⛔ | Logit adjustment is a cheaper partial substitute for the scale, and is reported as such. |

## Part B — cost of the context window (R6, GPU)

**Why.** Review v6, rule 5: every input-side change needs a cost table (s/tile, GPU memory, forward passes). The
paper's input-side change is the context window (Sec. "The crop"); the other choices are protocol settings, not
added computation.

**Measurement.** `scripts/cost_table.py` with the unmodified SegEarth-OV3 segmentor (segov3 env):
- 60 tiles per dataset, fixed seed, 3 warm-up tiles untimed;
- arms a and c alternate tile by tile;
- inference time measured with CUDA synchronisation, image I/O excluded;
- peak allocated GPU memory per arm.

Datasets: Potsdam and Vaihingen (the window's two main benchmarks). Recorded alongside: image-encoder passes per tile
(the segmentor calls `set_image` once per input), prompt passes (one per query word), GPU name and power limit.

The calibration fit's CPU time per draw (lever 1 and lever 2) comes from Part A's run.

**Expectation, not a gated prediction.** SAM 3 resizes every input to 1008², so both arms cost one encoder pass. The
segmentor's output maps are at the input size, so arm c's post-processing runs on 4× the pixels. I expect a c / a
time ratio between 1.0 and 1.5 and a peak-memory ratio below 1.5. Whatever is measured goes into the table. Nothing
is gated on it, because the table is a report and not a test.

No setting, arm, grid or bar is changed after either run, and a failed prediction is reported as failed.

## Run (workstation)

```bash
cd ~/FreeTraining-OVSS && git pull
python scripts/logit_adjust.py --selftest
nohup bash scripts/run_audit_finish.sh > ~/logs/audit_finish.log 2>&1 &     # Part A, CPU; secondary cells if caches exist
# Part B, GPU (segov3):
conda activate segov3 && cd ~/SegEarth-OV-3
python ~/FreeTraining-OVSS/scripts/cost_table.py --config configs/cfg_potsdam.py   --json ~/FreeTraining-OVSS/results/cost/potsdam_sam3.json
python ~/FreeTraining-OVSS/scripts/cost_table.py --config configs/cfg_vaihingen.py --json ~/FreeTraining-OVSS/results/cost/vaihingen_sam3.json
cd ~/FreeTraining-OVSS && git add results/logit_adjust results/cost && git commit -m "Audit finish: logit adjustment and cost results" && git push
```
