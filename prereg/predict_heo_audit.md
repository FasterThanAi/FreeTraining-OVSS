# Pre-registration: Stage D, textual inversion (Heo & Park) at equal labels

Written 12 Nov 2026, before any scored run. Branch `fable/research`. GPU, about half a day.

## 1. Question

Heo & Park (arXiv 2607.25563, full text read 10 Nov) learn two pseudo-word input tokens per class on a frozen
SegEarth-OV3 from 1 / 5 / 10 support masks, and score at the published threshold. They fit no threshold or scale on
the same labels and train no student on the same shots. This is the closest prior work to our learned prompts and it
uses our model. The audit question: **on the same labelled tiles, what does their method buy next to per-class scale
and thresholds, our output-side learned prompts, and a small trained network fused with SAM 3?**

## 2. Closed results that bear on this

- Stage B: our learned prompts beat scale + thresholds at 25 tiles on 3 of 5 (LoveDA +1.25, Potsdam −1.51,
  Vaihingen +1.94). Predicts textual inversion is near the levers, sign mixed.
- Stage C: the fused student beats the levers at 25 tiles on 5 of 5 (+5.53 / +5.42 / +4.46 on these three datasets).
  Predicts D1.
- Stage B: with 5 tiles the levers hurt (P_B − P_A: LoveDA −2.33, Potsdam −1.42). Predicts D5.
- Their paper: LoveDA 5-shot 42.9 against 47.4 zero-shot. Predicts D3.
Nothing closed predicts that the experiment cannot be run or is uninformative; it is an audit, not a method.

## 3. Design

- **Their code as released** (`github.com/ROKMC1250/FewShot-OVRS-TI`, commit `d542a36`), in its own environment
  (torch 2.10), with its own SegEarth-OV3 clone, its config (`configs/fewshot/ti.yaml`: 300 steps, lr 1e-2, 2 tokens,
  8 symmetries, cross-class negatives) and its registry prompts and instance thresholds. Their files are not edited.
- **Our tiles.** Datasets LoveDA, Potsdam, Vaihingen. The three recorded draws; Stage B's nested labelled subsets
  n = 5 and n = 25; the record's evaluation tiles (all of them). UAVid is excluded (their UAVid is a private tiling
  of their own); DLRSD is not in their registry.
- **Support from our n tiles.** For each class their runner enrols (every class except index 0), the support is
  the tiles among the n that hold the class under their own filter (≥ 50 px, preferring ≥ 1% of the tile), **at most
  5 per class** by a seeded sample. Five is their main setting; ten per class does not fit a 16 GB card (smoke test).
  A class with no such tile stays on its name, as in their runner. Their cross-class negatives use the tiles' full
  labels, as released.
- **One memory-only change, by monkeypatch from our driver:** cached backbone features are kept on the CPU and
  moved to the GPU per training batch (their trainer keeps them all on the GPU; it was written for 48 GB cards).
  No value changes.
- **Scoring.** Their scorer produces the class score volume of each tile (whole tile, one forward, their rule).
  We reduce it to the record's grid and to (truth, prediction, score-bin) histograms and apply the record's scoring
  rule to every arm (catch-all index of the record, published threshold of the record).
- **Arms, all on the same evaluation tiles:**
  - Z_A: their zero-shot pipeline; H_A: their learned tokens, published threshold (their protocol);
  - H_B: learned tokens with per-class thresholds refitted on the same n tiles; Z_B the same for zero-shot;
  - P_A, P_C: the record's SegEarth-OV3, published and with scale + thresholds fitted on the same n tiles
    (parameters from the point-budget run, recomputed per tile for pairing);
  - L_B, SS, FS: learned prompts, student alone, fused student, from the Stage B / C records (means of 3 draws).
- **Comparison is by gain over each pipeline's own zero-label base** (H − Z_A against P − P_A), because their
  scorer encodes the whole tile in one forward and the record's pipeline may not give the identical base. Both
  bases are reported side by side (not a gate: a difference there is itself a finding about the release).
- Intervals: 95% scene bootstrap, paired across arms scored here; Stage B / C arms enter as recorded means.

## 4. Gates (hard stops)

- G-gt: their label loader and the recorded cache give the same labels on every tile used.
- G-shape, G-count: score grid equals label grid; every labelled pixel is counted once.
- G-det: their zero-shot volume is repeatable (max difference ≤ 1e-3).
- G-tok: every class with support has a token; support fit IoU is logged.
- G-A: the record's A recomputed on the evaluation tiles equals the record within 0.005, every draw.
- G-rec: P_C at n = 5 and 25 recomputed here equals Stage C's recorded P_C within 0.02.
- G-tiles: every token run was scored on exactly the draw's evaluation tiles.
- Self-test: the histogram and confusion functions equal `argmax_reorder.hist_at` and `tau_oracle.confusion_at`.

## 5. Predictions (land-cover mIoU; "≥ 2 of 3")

- **D1 ⭐:** at 25 tiles the fused student gains more over its base than textual inversion over its own:
  (FS − P_A) − (H_A − Z_A) ≥ +1.0 on ≥ 2 of 3.
- **D2 ⭐:** at 25 tiles scale + thresholds are not clearly behind textual inversion:
  (P_C − P_A) − (H_A − Z_A) has an interval not wholly below −1.0, on ≥ 2 of 3.
- **D3:** on LoveDA with 5 tiles textual inversion is below zero-shot (interval below 0).
- **D4:** refitting thresholds on the same 25 tiles adds to textual inversion: H_B − H_A interval above 0 on ≥ 2 of 3.
- **D5:** at 5 tiles textual inversion beats scale + thresholds (interval above 0) on ≥ 2 of 3.
- **D6:** input-token inversion and our output-side prompts, both with refitted thresholds, gain the same within
  1.5 at 25 tiles on ≥ 2 of 3.

My expectation: D1 holds; D2 uncertain (I lean to fail on Vaihingen); D3 holds; D4 holds; D5 holds; D6 uncertain.

## 6. Branches

- D1 ✅ D2 ✅: textual inversion is an absorbed step in the equal-label comparison.
- D1 ✅ D2 ⛔: it is the strongest label-only use of a frozen SAM 3 here, below the fused student; reported so.
- D1 ⛔: the claim "the fused student is the best use of 25 tiles" is withdrawn for these datasets.

No second learning rate, step count, token count or support cap is tried after the numbers are seen.

## 7. Limits

Five support tiles per class, not their ten; dense tiles as support where they use one mask per image; three
datasets; one seed of their trainer per cell (their randomness is seeded from the class word); their runner leaves
index 0 on its name (LoveDA `background`, Potsdam and Vaihingen `road`); no cost claim beyond what is logged.

## 8. Commands

```
python scripts/heo_audit.py selftest
nohup bash scripts/run_heo_audit.sh > ~/logs/heo_audit.log 2>&1 &
```

## Amendment A1 (13 Nov 2026, after the runs, before any score was produced)

The scoring stage stopped at gate G-rec (LoveDA, 5 tiles: P_C 45.037 here, 44.637 in Stage C's record) and wrote no
scorecard. Cause, checked before this amendment: Stage B and Stage C scored on **300 evaluation tiles per draw**
(`ev` in `~/outputs/promptb/pub_<dataset>_d<draw>.npz`), a subset of the record's evaluation tiles; §3 above said
"all of them". The fitted scale and thresholds are identical (maximum difference 0.0 on all 18 cells), and the 300
tiles are a subset of the tiles scored here on all 9 draws. No Stage D result had been seen: the scorer exits at the
gate before printing anything.

Change, fixed now:
- **Predictions D1 to D6 and gate G-rec are computed on Stage B's 300 tiles per draw**, so that every arm
  (including L_B, SS, FS from the records) is on the same tiles, as §3 intended. G-rec also checks P_A.
- The arms scored here (Z, H, P) are **also reported on all evaluation tiles** in a second table, with intervals,
  as a descriptive check. No verdict is read from that table.
- G-A stays on all evaluation tiles (it is the record's number). Nothing else changes: no arm, bar or margin.

Consequence for the limits: intervals come from the scenes among 300 tiles, so they are wider than the run could
have given.
