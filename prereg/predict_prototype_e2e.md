# Pre-registration: the prototype head, end to end through eval.py

**Committed 30 Sep 2026, before any calibration-tile cache, fit or eval.py run for this
experiment exists.**

- Code: `reference/segearthov3_segmentor.py` (`proto_argmax`, `proto_path`, `proto_alpha`) and
  `scripts/proto_deploy.py`.
- Tests: `scripts/test_proto_e2e.py`. The segmentor's decision equals the cache arithmetic on
  100.00% of pixels at α = 0, 16 and 32.

## Why

The prototype head is +1.87 ± 0.84 (Potsdam) and +1.51 ± 0.45 (Vaihingen) over both levers. That
is **cache arithmetic on a 20 000 px/tile subsample.** Every headline in this project is verified
through the unmodified `eval.py` before it is quoted (WEEK3 §9c), and this one has not been.

## Protocol: one labelled split per dataset, and nothing is fitted on the scored tiles

| | Potsdam | Vaihingen |
|---|---|---|
| **labelled split** (prototypes, α, τ, w) | the **200** calibration tiles | the **344** train tiles |
| **scored tiles** | the **300** held-out tiles of all earlier runs | the **300** val tiles of all earlier runs |
| published τ | 0.1 | 0.1 |

- **Prototypes:** as before, from the 1500 sampled pixels per calibration tile.
- **α, τ and w:** fitted on the same calibration tiles by exactly one `proto_head.analyse` fold
  body (α by real-class mIoU after the τ refit, then lever 2, then τ), on the paired 20 000
  px/tile subsample.
- **The whole labelled budget is the calibration split.** Unlike the 5-fold runs, no second pool
  of ~240 tiles is used.

**Three `eval.py` runs per dataset, all on the scored tiles** (`ann_file` = the split file):

| rung | what runs |
|---|---|
| **A** | the published config |
| **C** | both levers (`class_scale`, `prob_thd` vector) |
| **C′** | prototype head + both levers (`proto_path`, `proto_alpha`) |

Each is first **predicted** from the cached scores (all cached pixels at stride 2) by
`proto_deploy.py`, and the prediction is committed in its report **before** `eval.py` runs.

## Predictions

| | prediction | prior |
|---|---|---|
| **E0** (instrument) | `eval.py` matches the cached prediction within **0.30 mIoU** on every rung (A, C, C′), on both datasets. Earlier chains agreed to 0.01–0.23. | 85% |
| **E1** ⭐ | **measured C′ − C ≥ +1.0** on **both** datasets | Potsdam 55%, Vaihingen 55%, both about 35% |
| **E2** | `grass` is one of the two real classes with the largest measured C′ − C IoU gain, on both datasets | 60% |
| **E3** | measured catch-all-excluded C′ − C > 0 on both datasets | 70% |

**Why E1's prior is modest:**
- This is a **single fit** on a different pool from the 5-fold runs: 200 tiles against ~240 on
  Potsdam, and the train split against val folds on Vaihingen.
- The 5-fold sd was 0.84 on Potsdam.

## Closure

- **If E0 fails,** the pipeline and the cache disagree. That is a **bug to find**, not a result:
  no gain is quoted until the gap is explained and E0 passes.
- **If E0 passes and E1 fails,** the measured `eval.py` numbers are what the paper reports. The
  5-fold cache results stay in as the development record.
- ⛔ **No refit on the scored tiles, no change of α or the grids, no other tile set after the
  numbers are seen.**
- **If E1 holds on both,** the prototype head enters the paper as a verified two-dataset result:
  **few-shot calibrated**, citing Tip-Adapter for the fusion, with the ablation file's finding
  that the prototypes need only 10–25 labelled tiles.
