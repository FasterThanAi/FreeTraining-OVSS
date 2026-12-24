# Certified per-class precision — the kill test, scored (⛔ direction A closed)

**17 Oct 2026.** `prereg/predict_certified_maps.md` (`d147962`), code `046eeda`, run on the
workstation with `scripts/run_certify_test.sh`. 6 of 7 caches scored; ⏳ `uavid_sam3` did not
run. ⛔ **Cause: a runner bug, not a gate** — the runner split its config lines on `|`, and UAVid's
exclude regex `_(flipped|shifted)` contains one, so every later field shifted and the script
stopped on bad arguments. Fixed by changing the separator to `;`; no setting, bar or cache
changed. UAVid is a pre-registered cache, so it is rerun (`ONLY=uavid_sam3`) and the scorecard
rescored on all seven; until then the table below is the six-cache version. G1 (synthetic) passed before the run;
every scored cache passed G2 within 0.01 (LoveDA 47.37, Potsdam 57.87, Vaihingen 60.75, DLRSD
37.89, ConInfer LoveDA 37.00, ConInfer Potsdam 47.32).

## 1. The scorecard, all seven caches (α = 0.10, δ = 0.20, ε = 0.10)

UAVid rerun after the separator fix (`ONLY=uavid_sam3`); its G2 passed. Miss rates against each
certificate's own claim. Nominal: PIX ε = 0.10; TILE and SCENE δ+ε = 0.30.

| cache | PIX pooled, scene split | PIX pooled, random split | PIX per-scene | TILE per-tile | SCENE per-scene | median recall PIX | median recall SCENE | SCENE classes rated |
|---|---|---|---|---|---|---|---|---|
| potsdam_sam3 | **0.445** | 0.416 | 0.405 | 0.179 | 0.104 | 0.626 | 0.022 | 5 |
| vaihingen_sam3 | **0.411** | 0.393 | 0.373 | 0.175 | 0.066 | 0.800 | 0.002 | 4 |
| uavid_sam3 | **0.346** | 0.266 | 0.343 | 0.159 | 0.119 | 0.570 | 0.015 | 6 |
| loveda_sam3 | **0.342** | 0.214 | 0.268 | 0.178 | 0.099 | 0.006 | 0.000 | 5 |
| dlrsd_sam3 *(control)* | 0.247 | 0.244 | 0.020 | 0.112 | 0.112 | 0.005 | 0.468 | 17 |
| potsdam_coninfer | 0.133 | 0.120 | 0.186 | 0.143 | 0.019 | 0.395 | 0.000 | 5 |
| loveda_coninfer | 0.083 | 0.076 | 0.072 | 0.053 | 0.002 | 0.000 | 0.000 | 6 |

| | prediction | measured | |
|---|---|---|---|
| **P1** | PIX pooled miss ≥ 0.30 on ≥ 5 of 7 | 4 of 7 | ⛔ |
| **K** | KILL if PIX pooled miss ≤ 0.15 on ≥ 4 of 7 | 2 of 7 | not fired |
| **P2** | PIX misses more on scene than random-tile splits, ≥ 5 of 6 grouped | 6 of 6 | ✅ |
| **P3** | SCENE per-scene miss ≤ 0.30 wherever it rates | 7 of 7 | ✅ |
| **P4** | SCENE median recall ≤ 0.8 × PIX's, ≥ 5 of 7 | 5 of 7 | ✅ |
| **P5** | PIX per-scene miss ≥ 0.40, ≥ 4 of 7 | 1 of 7 | ⛔ |
| **P6** | TILE per-tile miss > 0.30, ≥ 3 of 6 grouped | 0 of 6 | ⛔ |
| **P7** | DLRSD PIX miss below the grouped median | 0.247 vs 0.344 | ✅ |

**Pre-registered branch: neither P1 nor K — partial.** Four predictions hold, three fail, and the
one that would have made this new for remote sensing (P6, scene dependence breaking tile-level
certificates) fails on all six grouped caches, UAVid's near-duplicate flight frames included.

## 2. What the caches say (written on six; UAVid changes none of it)

1. **A pixel-pooled precision certificate is invalid on every SAM 3 cache**: it misses at
   **0.25–0.45** against a nominal 0.10 (2.5–4.5×), even with the charitable two-standard-error
   margin and a bound more conservative than Clopper–Pearson. On the two CLIP caches it sits near
   nominal (0.08, 0.13). ⚠️ Why the backbones differ is **not yet known**; one candidate is that
   CLIP pipelines rarely reach 90% precision, so PIX certifies few classes at extreme thresholds
   (median recall 0.000 on ConInfer-LoveDA). Needs the per-class files.
2. ⛔ **The failure is mostly WITHIN tiles, not across scenes.** Random-tile splits break PIX almost
   as badly (Potsdam 0.416 vs 0.445, Vaihingen 0.393 vs 0.411, DLRSD 0.244 vs 0.247). P2 holds on
   direction in 5 of 5, but the scene increment is small everywhere except LoveDA SAM 3
   (0.214 → 0.342).
3. ⛔ **Tile-level certificates hold under scene shift: P6 failed on all 5 grouped caches**
   (0.05–0.18 against 0.30). Tiles drawn from held-out scenes behave like exchangeable tiles. This
   is the result that weakens the remote-sensing-specific angle most: treating each image as the
   unit, which is standard practice in conformal segmentation, already suffices on these datasets.
4. **Scene-level certificates are valid (P3 ✅) and nearly vacuous at 90% precision**: median
   held-out recall 0.000–0.022 on the grouped caches, because with 11–14 calibration scenes a
   class must miss in none of them. DLRSD's 0.468 is a different object (every image is a
   scene, and an image without the class trivially satisfies the claim), so P4 compares claims of
   different strength there.
5. TILE and SCENE miss well **below** their nominal 0.30, so both are conservative; how much
   recall that conservatism costs is not in the scorecard.

## 3. Reading, stated plainly

The kill condition did not fire, but the outcome that would make this direction new for remote
sensing — **scene dependence breaking the standard image-level certificate** — did not appear
(P6 0 of 5). What survives is (a) pixel-pooling is invalid by 2.5–4.5× on SAM 3, which a reviewer
will call a strawman because careful conformal segmentation already uses images as units, and
(b) honest per-scene guarantees at 90% precision are nearly empty with ≤ 17 scenes. Neither is a
TGRS contribution on its own.

## 3a. ⚠️ The per-class rows correct two readings above

**(1) The CLIP caches are not "near-valid" — they are mostly vacuous.** A certificate whose
threshold keeps less than the 0.1% area floor counts as satisfied, so a class "certified" at a
threshold that keeps nothing contributes a miss rate of 0.000 to the cache mean. On
`loveda_coninfer`, 5 of 6 PIX certificates keep nothing (recall 0.000); the one that keeps
something (`water`, recall 0.517) misses **0.500**. The pre-registered "rated" rule (certified in
≥ 10% of splits) did not require the certificate to keep anything. That is a flaw in my
pre-registration, recorded here; the scorecard above stays as scored.

**Exploratory, not pre-registered** — only classes whose certificate keeps something (median
held-out recall ≥ 0.05):

| cache | PIX classes | PIX miss (scene split) | PIX miss (random split) | TILE classes | TILE miss | TILE median recall |
|---|---|---|---|---|---|---|
| potsdam_sam3 | 5 | **0.445** | 0.416 | 5 | 0.179 | 0.620 |
| vaihingen_sam3 | 4 | **0.463** | 0.453 | 5 | 0.175 | 0.605 |
| dlrsd_sam3 | 7 | **0.326** | 0.320 | 15 | 0.126 | 0.465 |
| loveda_sam3 | 1 | 0.235 | 0.305 | 5 | 0.177 | 0.295 |
| potsdam_coninfer | 4 | 0.166 | 0.150 | 4 | 0.178 | 0.486 |
| loveda_coninfer | 1 | 0.500 | 0.455 | 2 | 0.160 | 0.309 |

Read this way, **every non-vacuous pixel certificate misses above its nominal 0.10 on every cache
(0.17–0.50)**, and the scene split adds almost nothing over a random-tile split. **Tile
certificates hold everywhere and are tight**: realised 0.13–0.18 against δ = 0.20, while keeping
30–62% of each class's held-out pixels.

**(2) The usual lever-1 thresholds are not precision certificates and were never meant to be**:
fitted for IoU, they meet precision ≥ 0.90 on held-out data in 0–34% of splits (pooled miss
0.66–1.00), as the threshold law predicts — the IoU-optimal marginal precision is IoU/(1+IoU) < 0.5.

**Net:** the standard practice (images as the exchangeable unit) is valid and tight on these
datasets, across held-out scenes, on both backbones. Pixel pooling is invalid. Neither is new:
the first is what conformal segmentation already does, the second is the strawman it already
avoids. **Direction A has no remote-sensing-specific novelty on this evidence.**

## 4. Open before any second pre-registration

- ✅ `uavid_sam3` rerun and scored, §1.
- ✅ per-class rows read, §3a.
- ✅ α = 0.20 (descriptive): TILE median recall rises to 0.42–0.85 on SAM 3 caches; nothing changes the reading.
