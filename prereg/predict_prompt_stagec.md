# Pre-registration: Stage C, learned concept prompts against a trained student, at equal labels on the same tiles

**Written 9 Nov 2026, before `scripts/prompt_stagec.py students` or `score` has touched a GPU.** The commit hash is the
timestamp.

The CPU self-test passes (`prompt_stagec.py selftest`):
- **Cross-fitting halves:** disjoint, cover the n tiles, deterministic, different per draw (n = 5 splits 2 + 3).
  Student seeds are distinct.
- **Per-pixel L_B decision:** equals the histogram path exactly (G-pix logic), with a catch-all and with a sink.
- **Fusion fit:**
  - it picks α > 0 for an informative student;
  - it keeps α = 0 for an uninformative one (ties keep the simpler rule);
  - its α = 0 option is exactly the levers refitted on the same pixels.
- **One evaluation tile:**
  - P_C equals Stage B's rule;
  - FS = LFS when the scores agree;
  - a perfect student is right everywhere;
  - every arm counts every labelled pixel;
  - the oracle is at least as right as either input.
- **Grid alignment:** student logits on the cache grid, subsampled by k, align with `load_tile(k)`, including odd sizes.
- **Student training:** `student_distill.train_student` (unchanged), run on images on disk, is deterministic for a
  seed and learns.
- **Ceiling (H0) and scorer:** both turn synthetic units into the expected verdicts, branches and per-class table.

## 1. Why

Stage B scored B1 ✅ B2 ✅ B3 ✅ B4 ✅ X ⛔ (`822da2c`, `results/promptb/SCORECARD.md`). Learned prompts beat both
levers at 25 labelled tiles on 3 of 5 datasets, and do not harm classes that were never labelled. The branch is Stage C.

**What a reviewer asks first:** "with the same 25 labelled tiles, why not train a small segmentation network?"
Our own records make this pressing:
- A SegFormer-B2 student trained on 200 tiles beats calibrated SAM 3 by +5.9 to +10.8 land-cover
  (`STUDENT_RESULTS.md`).
- Fusing it with SAM 3 is better still.
- At 25 tiles, on other tiles and splits with a ResNet-18:
  - student fusion gives Potsdam +6.25, Vaihingen +2.89, LoveDA +0.00 over both levers;
  - learned prompts gave −1.51 / +1.94 / +1.25 in Stage B.

Stage C runs both on **the same tiles**, Stage B's own:
- the three recorded draws;
- the same nested subsets;
- the same EV300;
- the same learned residuals.

It asks:
1. **C1.** Do learned prompts beat a student trained on the same 25 tiles?
2. **C2.** Do learned prompts still add once the student is fused?

**Closed results that bear on it** (CLAUDE.md rule):

| prediction | closed results that predict its failure | what is different here |
|---|---|---|
| C1 (prompts > student at 25) | Potsdam only: the ResNet-18 student alone is +0.59 over both levers at 25 tiles, while prompts are −1.51 there. The SegFormer-B2 student is stronger than the ResNet (+1.0 to +1.7 at 200) and has never been run at 25. | Elsewhere the records point the other way: at 25 tiles the student alone is −2.35 on Vaihingen, −21.28 on LoveDA, −7.49 on UAVid and −8.63 on DLRSD. No two closed results predict failure. |
| C2 (prompts add to fusion at 25) | (a) Evidence-side additions are absorbed once the decision is refitted: TTA +0.42 → +0.06, self-exemplars +2.12 → −0.40. (b) Prompts and the student repair the same classes: Potsdam tree, Vaihingen grass. Two closed results predict failure. | (a) Stage B showed learned prompts are **not** absorbed by the scale lever, which absorbed TTA and self-exemplars: L_B − P_C > 0 with interval > 0 on 3 of 5 at 25 and at 200. (b) Fusion keeps SAM 3's scores as an input, so better scores can still win the argmax. At 25 tiles the recorded fusion fell back to α = 0 on LoveDA and DLRSD, so there the student has little to absorb. **H0 (§5) checks the room with hindsight before the full run is paid for.** |
| C3 (prompts add to fusion at 200) | DLRSD: fusion falls below the student alone from 100 tiles; a single α cannot exploit SAM 3 when the student is strong. SAM 3's share of the fused rule shrinks as the student grows (FS − SS +0.81 to +2.06 with SegFormer-B2). | Nothing material; C3 is not starred and no branch depends on it except the claim's scope. |

## 2. The method (fixed now)

Everything is per dataset, recorded draw d ∈ {0, 1, 2} and budget n ∈ {5, 25, 200}. All arms are scored on Stage B's
EV300 of that draw (UAVid: all 70 frames).

**Labelled tiles:** Stage B's nested calibration subset of size n, checked against Stage B's files (gate G-sub).

**The student** is the recorded SegFormer-B2 recipe from `student_distill.py`, imported unchanged:
- ImageNet MiT-B2 encoder;
- 2000 iterations, batch 8 (4 × 2 accumulation on out-of-memory), 512² crops;
- AdamW at 6e-5, decoder 10×, warm-up then poly decay;
- random rotation and flip;
- cross-entropy on labelled pixels only;
- flip-averaged prediction at temperature 2.

Images and labels sit on the cache grid; UAVid is resized to its stride-4 grid, as recorded. Per (d, n), three
students are trained:
- **a** on half a of the n tiles (the first n // 2 of a seeded permutation, seed [0, d, n, 13]);
- **b** on the other half;
- **f** on all n tiles.

Seeds are 100·d + 10·(index of n) + {a 0, b 1, f 2}.

**The fusion rule** is `student_distill.py`'s rule, unchanged, applied twice, identically:
- the score is pred = argmax_c [log s_c + log w_c + α · log p̄_c], and the pixel is kept if s_pred ≥ τ_pred
  (else catch-all / sink);
- p̄ is the average of students a and b;
- on calibration pixels, each tile's student log-probabilities come from the student that did **not** see that tile
  (cross-fitting);
- α ∈ {0, 0.25, 0.5, 1, 2, 4};
- for every α, w and τ are refitted (`fit_rule`) on the same 10,000 labelled pixels per calibration tile (seed
  [0, d, n, 17]);
- the α with the best calibration land-cover objective is kept. The search starts at α = 0 and moves only on a strict
  improvement.

The two arms differ only in which SAM 3 scores enter the rule:
- **FS:** s = SAM 3 with the **published** prompts, from the recorded cache;
- **LFS:** s = SAM 3 with Stage B's **learned** prompts for this (d, n). They are computed through the published
  segmentor with the saved residual, exactly as Stage B scored them.

So LFS − FS is what learned prompts add once a student is fused, with everything else identical. α = 0 in either arm
is that arm's scores with both levers refitted on these pixels.

## 3. Arms (scored on EV300 of each draw)

| arm | what | role |
|---|---|---|
| P_A, P_C(n) | published prompts; published τ / both levers (Stage B's arms, recomputed) | gate G-B, reference |
| L_B(n) | learned prompts + refitted τ (Stage B's arm, recomputed through the published pipeline) | gate G-L, **C1**, C4 |
| SS(n) | student f alone (argmax, no threshold) | **C1**, C4 |
| FS(n) | published scores fused with students a + b | **C2**, C3 |
| LFS(n) | learned scores fused with students a + b | **C2**, C3 |
| SSx(n) | students a + b averaged, alone (the recorded protocol's "student alone") | descriptive |
| ORC(n) | ⛔ peeking: a pixel counts as right if L_B or SS is right | descriptive ceiling of any prompts + student combination |

**Statistics** are Stage B's. Each difference is the land-cover (real-class) mIoU difference on the summed confusion
of EV300, averaged over the three draws. The interval is a 95% scene bootstrap: 1000 resamples per draw, paired across
arms, averaged across draws. The scenes are LoveDA's block map, Potsdam images, Vaihingen areas, UAVid flights, and
DLRSD tiles. Full mIoU is reported beside every land-cover number.

## 4. Gates (a failed gate stops the run; nothing is reported from it)

| gate | condition |
|---|---|
| SELF | `prompt_stagec.py selftest` passes on the workstation |
| V0 | each draw reproduces the record's digests (via Stage B's selection) |
| G-sub | the n calibration tiles and EV300 equal Stage B's recorded lists (both its published and learned files) |
| G-B | the recomputed P_A and P_C(n) per-tile confusions equal Stage B's **exactly** |
| G-L | the recomputed L_B(n), through the published pipeline with the saved residual, is within 0.05 land-cover of Stage B's (the share of identical tiles is logged) |
| G-pix | the per-pixel L_B decision used by the oracle equals the histogram path exactly |
| G-cls | the config's classes, catch-all and published τ equal the record's |
| G-gt | every SAM 3 grid and every student grid has the ground truth's shape |

## 5. H0: the ceiling check, first (it decides whether the full run is made)

Before the full run, the runner trains only the students for **draw 0, n = 25** on all five datasets (15 students,
about 4 h) and scores that unit. It then computes, **with hindsight on the evaluation tiles**:

room = max over α of LFS − max over α of FS (land-cover, each α with its own calibration-fitted w and τ).

- **H0 passes** if room ≥ +0.5 on ≥ 3 of 5. The full run proceeds.
- **H0 fails** if not. Even with hindsight, learned prompts add too little to student fusion for C2 to pass. The run
  stops: the result is committed (`results/promptc/CEILING.md`), and C1–C4 are **not** scored (reported as "not run:
  H0 ⛔").

Draw 0 at n = 25 is re-used in the full run. H0 peeks only to decide whether to spend about 33 more GPU hours.

## 6. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **C1** | with 25 labelled tiles, learned prompts + τ beat a SegFormer-B2 student trained on the same 25 | L_B − SS > 0 with its interval > 0 on ≥ 3 of 5 |
| ⭐ **C2** | with 25 labelled tiles, learned prompts add to student fusion | LFS − FS > 0 with its interval > 0 on ≥ 3 of 5 |
| C3 | with 200 tiles they still add | LFS − FS > 0 with its interval > 0 on ≥ 3 of 5 |
| C4 | with 200 tiles the student alone is stronger than learned prompts (the recorded finding, on these tiles) | SS − L_B > 0 on ≥ 3 of 5 |

**Reported, descriptive only:**
- every arm at n = 5;
- FS − P_C, LFS − L_B, SSx − SS;
- the chosen α;
- the peeking oracle;
- full mIoU;
- per-class tables at 25 and 200;
- cost (s per student, peak memory, s per tile, fit time).

**My expectation, stated so it can be wrong:**
- **H0:** passes.
- **C1:** holds on LoveDA, Vaihingen, UAVid and DLRSD, where the recorded students collapse at 25. It fails on
  Potsdam.
- **C2:** a coin flip. It holds where the fused α stays near 0 at 25 (LoveDA, DLRSD), and fails on Potsdam. Vaihingen
  is uncertain.
- **C3:** fails. At 200 the student dominates the fusion, and on DLRSD fusion is already below the student alone.
- **C4:** holds on 4 or 5.

## 7. Branches (fixed now; generated by the scorer)

| outcome | what follows |
|---|---|
| H0 ⛔ | Learned prompts add too little to student fusion, even with hindsight. Stage C stops; learned prompts are reported in the audit as "beats the levers, absorbed by a student". No method paper. |
| C1 ✅ C2 ✅ | With 25 labelled tiles, learned prompts beat a student and add to student fusion. **Method write-up**: few-label learned concept prompts, and prompts + student fusion as the full recipe. A fresh prior-art search comes first. If C3 ⛔, the claim is the few-label regime only. |
| C1 ✅ C2 ⛔ | At 25 tiles, learned prompts beat a student alone but add nothing once a student is fused. The recommended recipe is student fusion with published prompts. Learned prompts go into the audit ("where to spend a small label budget"), not a method paper. |
| C1 ⛔ | A student trained on the same 25 tiles already matches learned prompts. Learned prompts are not a method; the method direction is **CLOSED** (no other parameterisation, schedule or student is tried). |
| C4 | Wording only: whether, at 200 tiles, a student alone is stronger on these tiles too. |

No setting, bar, gate, tile set, student recipe or α grid is changed after the run. A failed prediction is reported as
failed.

## 8. Limits stated now

- **Cross-fitting halves the student's data** inside the fusion (each of a and b sees n/2 tiles; at n = 5, 2 or 3
  tiles). This is the recorded protocol. It is the only honest way to fit α. The student alone (SS) uses all n tiles,
  so C1 is not handicapped.
- **The prompts' τ, and LFS's (α, w, τ), are fitted on tiles the prompts were trained on.** This is in-sample for the
  prompts, as in Stage B. The student's side is cross-fitted.
- **One student recipe** (SegFormer-B2, 2000 iterations) and one fusion rule. A fail bounds these, not every student.
  A pass does not show the recipe is optimal at n = 5.
- **Scene counts:** Potsdam 12, Vaihingen 17, UAVid 7. Their intervals are wide.
- **Training randomness** of the prompts (about ±0.5 at 200 tiles, measured in Stage B) and of the students is not in
  the intervals.

## 9. Run (workstation, GPU)

Expected time: H0 about 4–5 h. Then about 30–35 h for the full run:
- about 120 more students at 12–20 min each;
- scoring about 5 h;
- fusion fits on the CPU, about 3 h.

The run is resumable per student and per unit. It needs about 15 GB of disk for the checkpoints.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && conda activate segov3
python scripts/prompt_stagec.py selftest | tail -n 1                 # PROMPT-STAGEC-SELFTEST PASS
nohup bash scripts/run_prompt_stagec.sh >> ~/logs/promptc.log 2>&1 &
sleep 3; tail -F ~/logs/promptc.log
```
