# Pre-registration: the fused student, verified end to end by eval.py

**Written 7 Oct 2026, before any end-to-end run.** Every student number so far
(`STUDENT_RESULTS.md`) is cache arithmetic. The project's rule (WEEK3 §9c) is that a result is a
prediction until the unmodified evaluator reproduces it.

## What is run

- Student: **SegFormer-B2**, the seed-0 cross-fitted pair (SUPa, SUPb) already trained by
  `run_student_segformer.sh`. **No retraining**: the checkpoints are reloaded and the output
  directories' input stamps must match.
- `student_distill.py --seeds 0 --deploy-cfg-dir` refits seed 0's levers and fusion on the same
  200 tiles, and writes three configs plus the held-out split:
  - **A**: published τ;
  - **C**: both levers;
  - **FS**: both levers + fused student.

  Each config carries the cache's predicted per-class IoU for that rung.
- `reference/segearthov3_segmentor.py` gains a `student=` option, None by default.
  - The fusion arithmetic lives in `scripts/student_fuse.py`, tested against the cache path in
    `scripts/test_student_fuse.py`.
  - The workstation copy is backed up before it is replaced.
- `eval.py` on each config: Potsdam (1728 held-out tiles), Vaihingen (398), LoveDA (1469).

## Predictions

| | prediction | bar |
|---|---|---|
| **E1** gate | rung A reproduces its cache prediction | full mIoU within **0.10**, every class within 0.30 |
| **E2** | rung C reproduces | full within **0.15**, every class within 0.30 |
| **E3** ⭐ | rung FS reproduces | full within **0.25**, every class within **0.50** |
| **E4** | the fused student beats both levers in the pipeline | eval.py land cover FS − C > 0 on **3 of 3**, within 0.5 of the cache's seed-0 Δ |

The bars are looser for FS because the student runs in bfloat16 on the GPU, and the argmax is
taken on float32 scores against a cache fitted on float16.

## Branches

- **E1 fails.** The segmentor patch changed the default path. **Stop**; nothing else is read.
- **E1 and E2 pass, E3 fails.** The student path in the segmentor does not reproduce the cache.
  Diagnose it; do **not** report any fused number as verified.
- **All pass.** The fused numbers become verified results, reported per class beside both levers
  and the published baseline. ⚠️ They are a **single seed** and a **single 200-tile draw**; the
  two-seed cache means stay the headline, as for every other verified chain.

## Outcome (8 Oct 2026) — ✅ E1–E4 hold on all three datasets

`eval.py`, unmodified evaluator, seed-0 deployment, against the cache prediction for the same seed:

| dataset (held-out tiles) | rung | eval.py full | predicted | Δ | land cover | worst class Δ |
|---|---|---|---|---|---|---|
| Potsdam (1728) | A | 57.88 | 57.89 | −0.02 | 66.00 | 0.07 |
| | C | 62.30 | 62.32 | −0.03 | 71.92 | 0.09 |
| | **FS** | **69.61** | 69.60 | +0.01 | **81.11** | 0.05 |
| Vaihingen (398, all of val) | A | 60.76 | 60.75 | +0.01 | 71.64 | 0.06 |
| | C | 62.36 | 62.35 | +0.01 | 73.73 | 0.06 |
| | **FS** | **72.49** | 72.48 | +0.02 | **81.74** | 0.10 |
| LoveDA (1469) | A | 47.58 | 47.58 | +0.01 | 47.88 | 0.04 |
| | C | 48.73 | 48.75 | −0.01 | 50.07 | 0.08 |
| | **FS** | **60.60** | 60.60 | −0.00 | **61.43** | 0.01 |

- **E1–E3 ✅.** Every rung is within 0.03 mIoU of its prediction and every class within 0.10.
  - The patched segmentor's default path is unchanged (A).
  - Its student path reproduces the cache exactly (FS).
- **E4 ✅.** FS − C in land cover is +9.19 / +8.01 / +11.36, matching the cache's seed-0 deltas.
- ⭐ **The tenth, eleventh and twelfth verified chains in the project.**
- ⭐ **Vaihingen's held-out set is the whole val split.** So its A row (60.76) *is* the published-table
  reproduction (60.8), and 60.76 → 72.49 is a like-for-like comparison with the base paper's number.
- ⚠️ **Vaihingen's full-mIoU gain leans on `clutter` (+20.72 IoU).** Quote land cover beside it:
  +8.01 over both levers, +10.10 over the published τ.
- ⚠️ **Single seed, single 200-tile draw.** The two-seed cache means stay the headline; these are
  the verification.
