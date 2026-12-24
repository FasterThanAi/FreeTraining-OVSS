# Pre-registration: the paper's comparison on a second base model (SegEarth-OV, CLIP ViT-B/16)

**Written 22 Dec 2026, before any adapted CLIP model has scored an evaluation tile.** The commit hash is the timestamp.
User's request 22 Dec ("Start work on second base model completely"). So far only self-tests and timing runs of 12 training
steps have been made, on labelled (pool) tiles; no accuracy was computed.

## 1. Why

The equal-label paper compares uses of a few labelled tiles on one base model, SAM 3 inside SegEarth-OV3, and says so as a
limitation. A reader cannot tell whether "adapt the model, then fuse it with a small network" and "adaptation costs the classes
nobody labelled" are properties of SAM 3 or of few-label adaptation. SegEarth-OV is a different foundation model (CLIP), a
different decoder (a feature upsampler) and a much weaker starting point. The tiles, draws, evaluation tiles and metrics are the
paper's; only the base model changes.

| choice | why | alternative not taken, and its status |
|---|---|---|
| base: SegEarth-OV, CLIP ViT-B/16 + SimFeatUp, its published words, threshold and catch-all per dataset | another foundation model; zero labels, tuned rule and frozen fusion at 25 tiles are already recorded on these tiles, so three arms are gates | Grounding DINO or a DINOv3 text model: not installed, 6 GB of disk left; RSKT-Seg: trained on DLRSD, so one dataset would be lost |
| FT: the whole image encoder, AdamW, layer decay 0.9 per block, weight decay 0.1 (none on biases, norms and other vectors), 250 steps of one tile, the SAM 3 runs' schedule, tile order and seeds, gradient clip 1.0 | the SAM 3 fine-tune's recipe with CLIP's trainable part. CLIP has no decoder, so the image encoder is the model | only the last blocks: a second recipe, untested |
| LoRA: r = 16, scale 1, on the query/key/value and output projections and both MLP layers of all 12 blocks | the paper's LoRA | rank 2 (CLIP-LoRA's): untested |
| LW: one correction per query word plus one shared, on CLIP's 512-d text features | the paper's learned words | – |
| loss: per pixel of every published 224 x 224 window, −log of the softmax probability (published scale 50) of the true class's best word; unlabelled pixels skipped; averaged over the tile | it trains the score the published rule compares; SAM 3's mask loss has no counterpart in CLIP | Dice: not used |
| upsampler and text encoder frozen | the SAM 3 runs freeze the text encoder; the upsampler is a released, class-independent module | – |
| **learning rate: one per arm for all datasets, chosen on pool tiles**: train on draw 0's 25 labelled tiles, score 30 other pool tiles that are in no draw's evaluation set and no draw's 25; best mean land-cover gain over the five datasets; grids FT {3e-6, 1e-5, 3e-5}, LoRA {5e-5, 2e-4, 8e-4}, LW {3e-4, 1e-3, 3e-3}; ONE further rate if the best is at an edge; ties to the smaller | SAM 3's rate came with its release; CLIP has no released recipe for this task, so some choice is unavoidable. 3e-5 is WiSE-FT's end-to-end rate and 2e-4 is CLIP-LoRA's. The paper must say that these 30 tiles per dataset were used once, for all three arms alike | choosing on evaluation tiles (peeking); a rate per dataset (more labels used, and more freedom) |
| the upsampler is applied as one matrix per window (the published module run on the identity) | it is linear in the features and its weights depend on the image only; about 5 times faster | running the published segmentor for every model: about 5 days of GPU. G-pub checks the equality |
| two stages: stage 1 (learning rates; 5 and 25 tiles; + network at 25; classes never labelled; LoveDA region) and stage 2 (200 tiles) | stage 1 answers the main question in under a day; stage 2 needs the user's approval because the total passes a day | – |

The network alone is not retrained as an arm: Stage C's recorded confusions on these tiles are used. Fusion arms at 25 tiles
retrain Stage C's two half networks with their recorded seeds.

## 2. Closed results that bear on this (stated before the run)

1. **K4 (14 Nov):** on CLIP, frozen fusion ≈ the network alone (−0.85 to +1.10; DLRSD −8.09). The CLIP scores add little to a
   network trained on the same tiles. This predicts that C3 may fail and that the network, not the base model, carries C2's arms.
2. **Learned words** at 25 tiles beat the tuned rule on 3 of 5 with SAM 3; they are secondary here.
3. **Never-labelled classes:** adaptation lowered them on 4 of 5 with SAM 3, and deferral repaired most of it. Fine-tuned CLIP
   losing zero-shot accuracy is known (WiSE-FT). Both predict C5.
4. **LoveDA region labels** gave no gain with any use on SAM 3. This predicts C7.
What is different from K4: there the base model was frozen; here it is adapted.

## 3. Gates (hard stops)

- **G-cls:** classes, catch-all, threshold and real-class list equal the CLIP record and SAM 3's record.
- **G-fwd:** the float32 training forward agrees with the published `forward_feature` on ≥ 98 % of pixels (argmax).
- **G-pub:** every kind of adapted model, scored here, agrees with the published segmentor run end to end with the same weights
  on ≥ 98 % of pixels; the published weights then come back bit for bit (**G-restore**).
- **G-rec:** zero labels equal the recorded confusions of the same evaluation tiles: land-cover within 0.10 per draw, and no
  tile with more than 2 % of its labelled pixels moved. **G-tuned:** the tuned rule at 25 within 0.50 of its record.
  **G-fuse:** frozen fusion, with retrained networks, within 1.0 of its record (part K's own limit).
- **G-sub, G-gt, G-grad, G-loss:** same tiles; same grids; a finite nonzero gradient at the first labelled step; the loss falls.
- **Budget:** the runner stops at 23 h.

## 4. Predictions (land-cover mIoU; mean of three draws; 95 % scene-bootstrap interval, draw-paired)

| id | | prediction |
|---|---|---|
| C1 | ⭐ | at 25 tiles FT and LoRA each beat the tuned rule, interval > 0, on ≥ 4 of 5 |
| C2 | ⭐ | at 25 tiles, with the network added, FT (FTS) and LoRA (LRS) each beat frozen fusion (FS), interval > 0, on ≥ 3 of 5 |
| C3 | | at 25 tiles FT and LoRA each beat the network alone, interval > 0, on ≥ 3 of 5 (I give this less than even odds) |
| C4 | | at 5 tiles FT and LoRA each beat the tuned rule, interval > 0, on ≥ 3 of 5 |
| C5 | ⭐ | with a third of the classes never labelled, adaptation lowers their mIoU in ≥ 12 of 15 dataset-partition cells, for FT and for LoRA |
| C6 | | deferral (the unadapted decision where it names a never-labelled class) keeps their mIoU within 1.0 of the unadapted model in ≥ 12 of 15 cells, for FT and for LoRA |
| C7 | | with 25 tiles from one LoveDA region, scored outside it, none of FT, LoRA and learned words beats zero labels with interval > 0 |
| C8 | | (stage 2) at 200 tiles FT and LoRA each beat the tuned rule, interval > 0, on 5 of 5 |

**Consequences, fixed now.**
- C1 and C2 hold: the paper says that its first message (adapt the model; add the network) holds on two base models.
- C1 holds and C2 fails: it says that adapting beats tuning on both, and that on the weak base the network carries the result.
- C1 fails: "adapt the model" is a statement about SAM 3, and the abstract and introduction say so.
- C5 and C6 decide in the same way whether the cost to never-labelled classes and its repair are stated for both models.
- Whatever happens, the full table goes into the paper. No second recipe is tried on these evaluation tiles.
Descriptive only: learned words, scope, full mIoU, per-class tables, FT against LoRA, the fused arms against the network alone.

## 5. Limits stated in advance

One more base model, one recipe per arm, one training seed per draw. The learning rates used 30 extra labelled tiles per
dataset (once). CLIP ViT-B/16 at 448 pixels is far below SAM 3, so levels of the two models are not compared as if equal.

## Amendment A1 (22 Dec 2026, 05:40, after the learning-rate step on pool tiles, before any evaluation tile was scored)

**What happened.** The first choice was FT 1e-5 (inside its grid), LoRA 8e-4 and LW 3e-3 (both at the upper edge), so one further
rate was run for LoRA (3.2e-3) and LW (1e-2). On UAVid LoRA at 3.2e-3 diverged and gate G-loss stopped the runner.
**Cause:** the logic of our gate. G-loss protects a scored unit from a broken training loop. In a rate search a rate that
diverges is a result (the rate is too high), not a fault; the same code trains normally at the grid's three rates on 5 of 5.
**Change:** in the rate search only, a rate whose loss does not fall is logged and scored like any other. For every unit of
section 4 G-loss stays a hard stop. Also, on resuming, the choice uses only rates that every dataset has run.
**It cannot change the choice:** at 3.2e-3 LoRA is at -34.85, -46.19 and -6.35 on the first three datasets, so its mean stays below
that of 8e-4 even with perfect scores on the other two.

## Amendment A2 (22 Dec 2026, after LoveDA draw 0 of stage 1, before any 200-tile unit)

The user approved stage 2 (200 tiles, all five datasets, three draws). It is queued behind stage 1
(`scripts/queue_clip_stage2.sh`, a 2-tile smoke test first, stop at 20 h). Prediction C8, the recipe, the learning rates and the
gates are unchanged. Also since the start: the networks' training tiles are kept in memory (same arrays, read-only; `75491a2`).

## Amendment A3 (22 Dec 2026, 19:15, after draws 0 and 1 except DLRSD draw 1; stage 1 stopped at G-tuned there)

**What happened.** DLRSD draw 1: tuned rule 26.92 against its record 28.54 (limit 0.50). Fusion chose alpha 0, so G-fuse shows the
same numbers. Zero labels 30.79 against 30.78.
**Cause (`scripts/clip_gtuned_diag.py`, `clip_gtuned_diag2.py`, results in `results/clip_base/`):** not the scores and not the code.
The fit on the published segmentor's own scores gives 26.84, with the record's objective (45.15 against 45.16). This draw's 25
tiles hold no pixel of five classes. For `ship` the fit leaves the scale undetermined: 0.41 to 1.82 over 25 refits with score
noise of 0.0003 to 0.001, at objectives 45.06 to 45.18. Land-cover then lies anywhere in 26.80 to 28.52. `ship` (18.53 in the
record, 5.35 now) and its competitor `sea` (64.97, 52.10) carry the miss. The gate asked for a number that the labels do not
determine: gate design.
**Change.** G-tuned and G-fuse stay as they are, except that when a real class has no labelled pixel, a miss of G-tuned is
accepted if the fit's objective on the 25 labelled tiles is within 0.25 of the recorded one; a miss of G-fuse is accepted only if,
in addition, alpha is 0 in both runs (fusion is then the tuned rule itself). G-rec is never excused. A stopped draw's confusions are
now kept for the diagnosis.
**Effect on the predictions.** The references of C1 and C2 on DLRSD would be up to 0.5 lower in the mean than the record. The
scorecard therefore also prints the differences against the RECORDED tuned rule and frozen fusion; if a verdict of C1 or C2
differs between the two, the less favourable one is reported.
