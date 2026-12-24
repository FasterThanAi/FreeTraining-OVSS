# Pre-registration: ConceptBank at equal labels (WP CB of docs/TGRS_PLAN.md)

**Written 17 Dec 2026, before any ConceptBank output exists; the user's instruction 17 Dec.** Final review priority 2:
"the strongest missing direct competitor ... run it as a serious challenger"; do not silently give it extra labels and
do not disable its core mechanism.

## The method as released, and what is fixed now
ConceptBank (Pei et al., arXiv 2602.06333; code `github.com/PGSmall/ConceptBank` pinned at `3c890c7`): frozen SAM 3;
each class's synonym list (`configs/ext_cls/cls_<ds>.txt`, written by the authors) is ranked on ground-truth crops of
the support split and fused into one text query per class with softmax weights; per-class background thresholds are
learned from the same crops (`bg_thr_mode dice`). Settings as released: `cb4ovs_rs.sh` (pad_ratio 0.05, tau_w 0.15,
bg_thr_mode dice) and each dataset's config (crops per class 10 LoveDA, 50 Potsdam and Vaihingen; confidence and
background thresholds as given).

| choice | why | alternative not taken |
|---|---|---|
| datasets LoveDA, Potsdam, Vaihingen | the authors released synonym lists and configs only for these (plus iSAID) | UAVid, DLRSD with our own lists (no longer their method; stated as excluded) |
| run in our `segov3` environment with SegEarth-OV3's SAM 3 package and the same checkpoint | their environment needs mmcv built from source (forbidden here: CUDA mismatch) and there is no disk for it; their imports are the same libraries | their environment (cannot be built) |
| support = exactly the budget's tiles (n5 / n25 / cal200 of each draw), images and labels symlinked into one folder per (dataset, draw, budget) | every use of target labels counts against the budget; no access to the rest of the pool | the whole training split (their paper's setting; used only in the reproduction pilot) |
| fewer eligible crops than the configured number: the builder uses those found (no extra labels); classes with no crop in the support: whatever the released builder does, recorded per class | deterministic and faithful | topping up crops from outside the budget |
| evaluation: their segmentor on each draw's 300 evaluation tiles, scored by `bench_score.py score` | the same scorer, tiles and intervals as every arm | their mmseg metric (other pixels) |
| no unlabelled-image access beyond what the released code does | — | — |

## Reproduction pilot (kept separate; no benchmark setting is chosen from it)
The authors' released v0.2 bank (`cb_sam3_rs.pt`, sha256 prefix f41bdd88097e07accc6c) with their segmentor and
LoveDA config, their `eval.py` on the full LoveDA validation set: **G-repro** = within 1.0 mIoU of their reported 49.4
(paper Table 2). If it fails, the run stops and the cause is found first (our environment, data layout, or the code).

## Gates
Self-test of the wrapper (symlink sets equal the budget's tile lists exactly; class order = split order; prediction
files one per evaluation tile at label resolution); G-repro; G-budget (the support folder's file list equals the
split's n5 / n25 / cal200 list, checked before every build); G-ev (scored tiles = ev300).

## Predictions (land-cover mIoU, mean of three draws, scene-bootstrap intervals; arms from the benchmark records)
| id | | prediction |
|---|---|---|
| B1 | ⭐ | 25 tiles: FT − CB > 0 with interval > 0 on ≥ 2 of 3 |
| B2 | | 25 tiles: CB − P_A > 0 with interval > 0 on ≥ 2 of 3 (ConceptBank helps the published setting) |
| B3 | | 5 tiles: FT − CB > 0 with interval > 0 on ≥ 2 of 3 |
| B4 | | 200 tiles: FTS − CB > 0 with interval > 0 on ≥ 2 of 3 |

**Consequence.** B1 holds: the frozen-versus-adapted conclusion includes ConceptBank on its three datasets. B1 fails:
the recommendation names ConceptBank where it ties or wins (an accuracy–compute trade-off), and the abstract says so.
Every outcome is reported. Wrapper `scripts/cb_equal.py`, runner `scripts/run_cb_equal.sh`, results `results/cb_equal/`.

## Amendment A1 (20 Dec, after the smoke stop, before any prediction map or score)
The first launch stopped at the smoke step on a fault in our wrapper (the built model was not moved to the GPU, so
their registered buffer `bg_thr_per_class` stayed on the CPU; `results/cb_equal/SMOKE_STOP_CAUSE.md`). Fix: move the
model to the device as their own `eval.py` (mmengine Runner) and `app.py` do. The runner now also waits for the
FSS-control runner. Predictions, bars, gates, arms and budget are unchanged.
