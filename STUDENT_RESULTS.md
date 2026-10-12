# Idea 3 — a trained student against the calibrated teacher

**7 Oct 2026.** Pre-registered in `prereg/predict_student.md` (`208d1aa`). Script `scripts/student_distill.py`, runner `scripts/run_student.sh`.

## What was run

- **Teacher:** SAM 3 (SegEarth-OV3) with both levers fitted on 200 labelled tiles (arm C).
- **Students:** ResNet-18 + light FPN, 2000 iterations, 2 seeds.
  - **PL** — trained on the teacher's calibrated decisions over every tile. No new labels.
  - **SUP** — trained on the 200 calibration tiles, cross-fitted in halves.
- **Fusion:** at the argmax, `log s + log w + α·log p`, refit on the same 200 tiles, with α = 0 (the teacher) always available.

## Result (land cover, Δ vs C, mean of 2 seeds; every Δ has both seeds the same sign)

| dataset | C | FP *(PL fused)* | FS *(SUP fused)* | PL alone | SUP alone |
|---|---|---|---|---|---|
| Potsdam ⚠️ | 72.73 | +4.30 | +8.76 | +3.91 | +8.71 |
| ⭐ Vaihingen *(area-disjoint)* | 73.73 | **+2.90** | **+7.00** | +0.88 | **+4.26** |
| LoveDA ⚠️ | 50.20 | +1.91 | +10.40 | −2.04 | +9.35 |

Pseudo-labels: coverage / accuracy 96.0% / 83.7% (Potsdam), 96.5% / 87.4% (Vaihingen), 64.1% / 65.8% (LoveDA).

Per-class Δ IoU, fused arms:

| dataset | arm | road | building | low vegetation | tree | car | catch-all |
|---|---|---|---|---|---|---|---|
| Potsdam | FP | +3.16 | +1.73 | +6.29 | +7.52 | +2.79 | −1.05 |
| Potsdam | FS | +6.18 | +3.22 | +12.14 | +15.07 | +7.18 | +0.47 |
| Vaihingen | FP | +3.05 | +0.52 | +5.60 | +1.13 | +4.19 | +2.98 |
| Vaihingen | FS | +7.62 | +2.99 | +14.79 | +6.50 | +3.09 | +18.64 |

LoveDA FP: every real class gains (`barren` +4.39, `forest` +2.04, `water` +1.82, `road` +1.31, `building` +1.02, `agricultural` +0.89); the catch-all loses 0.50.

LoveDA FS: `agricultural` +16.91, `forest` +13.88, `barren` +11.37, `water` +10.93, `road` +6.87, `building` +2.45; catch-all +11.95.

Predictions: D0 ✅, **D1 ✅ 3/3**, **D2 ✅ 3/3**, D3 ⛔ 0/3, D4 ⛔ (Potsdam 64%, Vaihingen 46%), D5 ⛔ 1/3.

## Reading

1. ⭐ **Label-free distillation pays under equal calibration on all three datasets** (+1.91 to +4.30), both seeds each. It is the first evidence-side change in the project to beat both levers. Calibrate-then-distill uses only the 200 tiles the levers already need.
2. ⭐⭐ **The 200 labelled tiles are worth more as training data than as calibration.** A ResNet-18 trained on them alone beats calibrated SAM 3 on all three datasets (+4.26 to +9.35). Fusing the two is best everywhere (+7.00 to +10.40). This contradicts the paper's implicit assumption that a 200-tile budget is best spent calibrating a training-free model.
3. ⚠️ **Not yet quotable for Potsdam and LoveDA.** Their calibration tiles were random crops of the same scenes as the evaluation tiles, which a trained student can exploit. **Vaihingen is clean** (train areas vs val areas) and already shows SUP alone +4.26 and fused +7.00. The scene-disjoint re-run is pre-registered in `prereg/predict_student_groups.md`.
4. The fusion weight is never 0. The fit always keeps the student (α 1–4), so the teacher-only fallback is never chosen.

## ✅ The leak check — it survives scene-disjoint labels (`prereg/predict_student_groups.md`, 5/5 predictions held)

| land cover, Δ vs C | FP | FS | SP | SS | FS − SS |
|---|---|---|---|---|---|
| ⭐ Potsdam, whole source images held out (C 71.94) | **+5.02** | **+8.84** | +4.78 | **+6.09** | +2.75 |
| ⭐ Vaihingen, area-disjoint (C 73.73) | **+2.90** | **+7.00** | +0.88 | **+4.26** | +2.74 |
| ⭐ LoveDA, id blocks held out, proxy (C 50.08) | **+1.45** | **+10.89** | −2.00 | **+9.17** | +1.72 |

- The leak was real but **only for the student alone**: Potsdam SUP alone +8.71 → +6.09. The fused arm did not move (+8.76 → +8.84).
- ⭐⭐ **On three datasets with scene-disjoint labels, 200 labelled tiles train a ResNet-18 that beats calibrated SAM 3 (+4.26 to +9.17), and fusing them beats both.** SAM 3 still adds +1.7 to +2.8 on top of the student.
- ⭐ **Label-free distillation (FP) also survives: +1.45 to +5.02**, with no labels beyond the 200 the levers use.
- ⚠️ LoveDA FP costs the catch-all −25.23 IoU in the grouped run, because the PL student never learns `background`. Read full mIoU before quoting any LoveDA FP number.

## ⭐⭐ The break-even budget (`prereg/predict_student_curve.md`, 4/4 predictions held)

Land cover Δ vs calibrated SAM 3 at the same labelled budget, scene-disjoint, 2 seeds.

| N labelled tiles | Potsdam SUP alone | Potsdam fused | Vaihingen SUP alone | Vaihingen fused | LoveDA SUP alone | LoveDA fused |
|---|---|---|---|---|---|---|
| 25 | +0.59 | +6.25 | −2.35 | +2.89 | −21.28 | +0.00 *(falls back to SAM 3)* |
| 50 | −0.35 | +6.10 | −0.98 | +4.51 | −10.50 | +3.60 |
| 100 | +3.05 | +7.83 | +1.81 | +5.66 | −6.31 | +3.59 |
| 200 | +6.09 | +8.84 | +4.26 | +7.00 | +9.17 | +10.89 |

1. ⭐ **The student alone needs ~50–100 labelled tiles to beat calibrated SAM 3 on Potsdam and Vaihingen, and 100–200 on LoveDA.** Below that, the training-free model is the better use of labels.
2. ⭐⭐ **The fused rule is never below calibrated SAM 3, at any budget, on any dataset.** It wins in 11 of 12 cells and falls back exactly (α = 0) in the 12th. At 25 tiles it is already **+6.25** on Potsdam and **+2.89** on Vaihingen.
3. ⭐ **SAM 3's contribution grows as labels shrink.** FS − SS falls from +5.66 / +5.24 / +21.28 at 25 tiles to +2.75 / +2.74 / +1.72 at 200. The foundation model is most valuable exactly where labels are scarce.
4. ⚠️ **LoveDA is monotone in scenes, not tiles.** 100 tiles from one region (−6.31) lose to the teacher; 200 tiles from two regions win (+9.17). Label budgets in remote sensing should be counted in scenes.
5. ⚠️ SUP students are cross-fitted (each sees N/2 tiles), so the student-alone curve understates a single deployed student.

## A stronger student: SegFormer-B2 (`prereg/predict_student_segformer.md`), 7 Oct

Same scene-disjoint splits, seeds and budget; only the student changes (SegFormer-B2, ImageNet
MiT-B2, the standard SegFormer optimiser recipe). SUP students only. Land cover, Δ vs C.

| dataset | SS ResNet-18 | **SS SegFormer-B2** | FS ResNet-18 | **FS SegFormer-B2** | SAM 3's share (FS − SS): ResNet → SegFormer |
|---|---|---|---|---|---|
| Potsdam (C 71.94) | +6.09 | **+7.12** | +8.84 | **+9.18** | +2.75 → +2.06 |
| LoveDA (C 50.08) | +9.17 | **+10.78** | +10.89 | **+11.59** | +1.72 → +0.81 |
| Vaihingen (C 73.73) | +4.26 | **+5.94** | +7.00 | **+7.80** | +2.74 → +1.86 |

- ⭐ The stronger student is stronger, the fused rule is still best, and SAM 3 still adds something
  on top. Its share shrinks with student strength, as predicted (G3).
- Full mIoU agrees: SS +5.33 / +7.35 / +12.07, FS +7.28 / +9.61 / +12.23 (Potsdam / Vaihingen / LoveDA).
- ✅ **All five pre-registered predictions hold on 3 of 3.** The first Vaihingen run was void (the runner picked the context-padding cache; the C gate caught it) and was re-run with the correct caches.
- ⭐ SAM 3's remaining value sits on the student's weakest classes: Vaihingen `car` +0.66 → +5.41, LoveDA `building` −1.30 → +2.49.

## ✅ Verified end to end by eval.py (`prereg/predict_student_e2e.md`, 8 Oct)

SegFormer-B2, seed 0, the patched segmentor (`student=` option, `scripts/student_fuse.py`). Every
rung is within 0.03 mIoU of its cache prediction, and every class within 0.10.

| dataset | tiles | published τ | + both levers | **+ SegFormer student** | total |
|---|---|---|---|---|---|
| Potsdam, full mIoU | 1728 | 57.88 | 62.30 | **69.61** | **+11.73** |
| Potsdam, land cover | | 66.00 | 71.92 | **81.11** | +15.11 |
| Vaihingen, full mIoU | 398 (all val) | 60.76 | 62.36 | **72.49** | **+11.73** |
| Vaihingen, land cover | | 71.64 | 73.73 | **81.74** | +10.10 |
| LoveDA, full mIoU | 1469 | 47.58 | 48.73 | **60.60** | **+13.02** |
| LoveDA, land cover | | 47.88 | 50.07 | **61.43** | +13.55 |

SegEarth-OV3's published table, over all tiles: Potsdam 57.8, Vaihingen 60.8, LoveDA 47.4.
⚠️ Vaihingen's full gain includes `clutter` +20.72 IoU; quote land cover beside it.

### Prior art (checked 7 Oct, not exhaustive)

Fusing foundation models into few-shot RS segmentation exists:
- FoMA, *Enrich, Distill and Fuse*, CVPRW 2024: [mlanthology](https://mlanthology.org/cvprw/2024/gao2024cvprw-enrich);
- SAM-guided few-shot segmentation: [arXiv 2311.13200](https://arxiv.org/pdf/2311.13200).

**The fusion is not our novelty.** What we did not find is an **equal-budget comparison** between label-tuned training-free OVSS pipelines and a small network trained on the same labels, nor a measured **break-even budget**. Claim that carefully ("we are not aware of"), and cite both.

## DLRSD — a fourth dataset, and the break-even comes EARLY (`prereg/predict_student_dlrsd.md`, 9 Oct)

17 classes, no catch-all, 256² tiles; calibration stratified by scene category (not
scene-disjoint, see the caution). Land cover = full mIoU, Δ vs C at the same N, 2 seeds.

| N | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| C (calibrated SAM 3) | 41.13 | 41.75 | 41.71 | 44.06 | 45.71 |
| SS (student alone) | −8.63 | **+5.26** | +15.50 | +20.01 | +21.42 |
| FS (fused) | +0.00 *(α = 0)* | +7.81 | +12.66 | +21.53 | +22.63 |

- ⛔ **The prediction failed: the student alone beats calibrated SAM 3 from 25–50 tiles**, earlier
  than on any other dataset. Break-even is not set by class count.
- ⛔ **Fusion falls below the student alone** at N = 100 (−2.84) and with SegFormer-B2 at 200
  (SS +25.57, FS +23.18). A single α per dataset cannot say "trust the student here".
- ✅ The fused rule is never below C, and falls back exactly at 25 tiles.
- ✅ Label-free distillation pays here too: FP +5.35 at 200, both seeds.
- Discard (sink): A 6.29% → C 13.49% → FS 4.92% (SegFormer 2.46%). Lever 1 RAISES the discard on
  DLRSD, as recorded in DLRSD_RESULTS §4 (discarding a wrong pixel is free under a sink).

## LoveDA — how much is still discarded (`scripts/run_loveda_discard.sh`, 9 Oct)

Same 1469 held-out tiles, saved checkpoints re-evaluated; both runs reproduce the recorded land
cover exactly (C 50.08, FS +11.59 / +10.89). Real-class pixels sent to `background`:

| rule | SegFormer-B2 run | ResNet-18 run |
|---|---|---|
| A published τ = 0.5 | 29.23% | 29.23% |
| C both levers | 21.12% | 21.12% |
| **FS + student** | **13.52%** (seeds 12.85 / 14.19) | 12.18% |
| FP + pseudo-label student | — | 7.48% |

⭐ **The fused rule more than halves the discard of the published pipeline (29.23% → 13.52%)**
while land cover rises +11.59. ⚠️ A lower discard is not by itself better: FP's 7.48% comes with
the catch-all losing 25 IoU, because its student never learns `background` and pulls true
background pixels into real classes. The recovery precision of FS (how many of the recovered pixels
are right) is not yet measured.

## ✅ Three questions answered (`prereg/predict_student_analysis.md`, 10 Oct, 8 of 9 hold)

- **The student's recoveries are mostly right.** On LoveDA the fused student gives back 18.72% of
  all real-class pixels from the discard, **90.3% correctly (0.11 wrong per right)**, against both
  levers' 8.50% at 71.9%. It newly discards 3.00% (⛔ the pre-registered bar was 2%). Net:
  29.23% → 13.52%. The PL student's lower 7.48% recovers at only 76.2% correct.
- **The result is not one lucky draw.** Three calibration draws × two seeds: FS − C is positive in
  24 of 24 runs; Potsdam **+8.85 ± 0.35**, Vaihingen **+7.38 ± 0.40**, LoveDA **+11.77 ± 0.83**,
  DLRSD **+24.20 ± 1.68**. The student alone beats C in 24 of 24 too.
- **Adaptive fusion has room on two datasets.** A per-tile oracle adds +2.37 on Potsdam and +5.93
  on DLRSD over the best single rule, but nothing on LoveDA (−0.85) and +1.03 on Vaihingen. On DLRSD
  the fused rule is on average below the student alone (−0.52, below in 3 of 6 runs).

## UAVid — a fifth dataset, and the first where a ResNet-18 student does NOT break even (`prereg/predict_adaptive_fusion.md` part 2, 10 Oct)

Calibrate on 200 real train frames (20 flights), evaluate on all 70 val frames (7 other flights).
Corrected vocabulary (`low vegetation`). Land cover, Δ vs C, 2 seeds.

| N frames | student | C | SS (student alone) | FS (fused) | FS − SS | α | discard A → C → FS |
|---|---|---|---|---|---|---|---|
| 25 | ResNet-18 | 65.01 | −7.49 (0/2) | **+0.71** (2/2) | +8.20 | 0.25, 0.5 | 7.74 → 6.64 → 5.22% |
| 50 | ResNet-18 | 65.04 | −5.44 (0/2) | **+1.20** (2/2) | +6.64 | 0.5, 0.5 | 7.74 → 6.61 → 5.57% |
| 100 | ResNet-18 | 64.76 | −4.46 (0/2) | **+2.44** (2/2) | +6.90 | 1, 1 | 7.74 → 6.19 → 3.56% |
| 200 | ResNet-18 | 64.89 | −3.89 (0/2) | **+2.33** (2/2) | +6.23 | 1, 1 | 7.74 → 6.02 → 3.10% |
| 200 | SegFormer-B2 | 64.89 | **+1.69** (2/2) | **+4.20** (2/2) | +2.51 | 2, 2 | 7.74 → 6.02 → 2.97% |

ResNet-18 at 200 also: FP +0.75, SP −7.39. Full mIoU of FS: +0.65 / +1.02 / +2.43 / +2.40 / +4.48 (N = 25, 50, 100, 200, SegFormer).

Per class FS − C (200 frames): ResNet-18 `road` +6.12, `car` +6.20, `low vegetation` +4.90, `tree`
+2.90, `background` +2.80, `building` +1.08, ⛔ **`human` −7.20**; SegFormer-B2 `car` +9.69, `road`
+8.98, `background` +6.12, `low vegetation` +4.85, `tree` +3.56, `building` +1.16, ⛔ **`human` −3.03**.

Adaptive rule (SegFormer-B2, land cover): FS 69.09, FS+ 69.09 (chose fusion), CW 69.07,
⛔ **AG 68.74 (−0.35)**, SS 66.58, tile oracle 68.38.

| | prediction | measured | |
|---|---|---|---|
| U0 | rung A reproduces 60.40 (corrected vocabulary) | 60.40 | ✅ |
| U1 | student alone beats both levers at 200 frames, both seeds | ResNet-18 −3.89 (0/2); SegFormer-B2 +1.69 (2/2) | ⛔ ResNet / ✅ SegFormer |
| U2 | FS > C and FS > SS at 200, both seeds | +2.33 / +4.20, FS − SS +6.23 / +2.51 | ✅ |
| U3 | break-even by 100 frames | SS −4.46 | ⛔ |
| U4 | FS ≥ C − 0.3 at every N | +0.71, +1.20, +2.44, +2.33 | ✅ |

Reading:

1. ⛔ **On UAVid 200 labelled frames are not enough for a ResNet-18 to beat calibrated SAM 3**
   (−3.89), unlike every other dataset (Potsdam +6.09, Vaihingen +4.26, LoveDA +9.17, DLRSD
   +20.01). The likely reason, consistent with LoveDA's "count scenes, not tiles": 200 frames are 20
   flights of 10 consecutive, nearly identical frames, so the student effectively sees 20 scenes.
   The stronger SegFormer-B2 does break even (+1.69).
2. ⭐ **The fused rule beats both levers at every budget, both seeds (+0.71 at 25 frames to +4.20),
   and SAM 3's share is the largest in the project**: FS − SS +6.2 to +8.2 with ResNet-18, against +1.7 to +2.8
   on the other datasets at 200. The teacher matters most where labelled scenes are fewest.
3. ⛔ **`human` gets worse under fusion (−7.20, −3.03).** It is 0.19% of pixels; at the 960×540
   cache grid the student cannot see people, and fusion overrides SAM 3's detections of them. A
   per-class failure to report beside the mean.
4. ⛔ **No per-tile room on UAVid**: the tile oracle (68.38) is below FS (69.09), and AG costs
   0.35. Same picture as LoveDA and Vaihingen. (The pre-registered D1–D5 are scored on the four
   other datasets, still running.)

## ⛔ Adaptive fusion is closed (`prereg/predict_adaptive_fusion.md` part 1, 10 Oct)

One pre-registered rule (AG, agreement-gated, 7 numbers per dataset) against FS, FS+ and
confidence-weighted fusion (CW), 3 draws × 2 seeds, land cover:

| dataset | FS | CW | AG | SS | per-tile ceiling | AG − best rule |
|---|---|---|---|---|---|---|
| Potsdam | 81.02 | 81.05 | 80.88 | 79.20 | +2.36 | −0.18 |
| Vaihingen | 81.44 | 81.47 | 80.89 | 79.62 | +1.07 | −0.58 |
| LoveDA | 61.68 | 61.73 | 59.90 | 60.84 | −0.77 | −1.84 |
| DLRSD | 68.01 | 68.23 | 67.28 | 68.53 | +5.76 | −0.96 |

D1 ⛔, D2 ⛔, D3 ⛔, D4 ✅ (4/4), D5 ⛔ (1/6). The ceiling exists and the rule reaches none of it;
per-pixel confidence weighting adds only +0.03 to +0.22. **FS with one α per dataset stays the
method.** ⛔ On DLRSD the student alone beats FS (68.53 vs 68.01) and the calibration tiles could not
see it (FS+ chose fusion 6/6).

## ⛔ Cross-dataset student — zero LoveDA labels does NOT beat SAM 3 (`prereg/predict_crossdata_student.md`, 12 Oct)

One SegFormer-B2 trained on DLRSD + UAVid + Potsdam + Vaihingen (5127 tiles, labels mapped to
LoveDA's classes), tested on all 1669 LoveDA tiles with no LoveDA label. Land cover, 2 seeds.

| | gsd (resized to 0.3 m) | native |
|---|---|---|
| A — SAM 3 as published | 47.68 | 47.68 |
| SS — student alone | 28.26 | 19.62 |
| FZ — fused, α = 1 fixed in advance | 44.96 (**−2.72**) | 43.42 (−4.26) |
| FO — α picked on LoveDA (ceiling) | 47.68, **α = 0** | 47.68, α = 0 |

- ⛔ **X2 fails, and even the oracle weight is 0 in all four runs**: other datasets' labels add
  nothing to SAM 3 on LoveDA. SAM 3 remains the zero-label choice.
- ⛔ The loss is `agricultural` (47.48 → 27.59): 28.58% of LoveDA, 0.86% of the training pixels,
  all from DLRSD's US crop fields.
- ⭐ `forest` +2.69 and `water` +2.14 under fusion; building and road flat.
- Presence table (`results/crossdata/presence.md`): building, road, forest and background occur in
  all 4 sources; **water, barren and agricultural only in DLRSD**.
- Predictions: X0 ✅ X1 ✅ X2 ⛔ X3 ✅ X4 ✅ X5 ⛔.
