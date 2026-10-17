# Certified per-class precision — the kill test, scored

**17 Oct 2026.** `prereg/predict_certified_maps.md` (`d147962`), code `046eeda`, run on the
workstation with `scripts/run_certify_test.sh`. 6 of 7 caches scored; ⏳ `uavid_sam3` did not
run. ⛔ **Cause: a runner bug, not a gate** — the runner split its config lines on `|`, and UAVid's
exclude regex `_(flipped|shifted)` contains one, so every later field shifted and the script
stopped on bad arguments. Fixed by changing the separator to `;`; no setting, bar or cache
changed. UAVid is a pre-registered cache, so it is rerun (`ONLY=uavid_sam3`) and the scorecard
rescored on all seven; until then the table below is the six-cache version. G1 (synthetic) passed before the run;
every scored cache passed G2 within 0.01 (LoveDA 47.37, Potsdam 57.87, Vaihingen 60.75, DLRSD
37.89, ConInfer LoveDA 37.00, ConInfer Potsdam 47.32).

## 1. The scorecard (α = 0.10, δ = 0.20, ε = 0.10)

Miss rates against each certificate's own claim. Nominal: PIX ε = 0.10; TILE and SCENE δ+ε = 0.30.

| cache | PIX pooled, scene split | PIX pooled, random split | PIX per-scene | TILE per-tile | SCENE per-scene | median recall PIX | median recall SCENE | SCENE classes rated |
|---|---|---|---|---|---|---|---|---|
| potsdam_sam3 | **0.445** | 0.416 | 0.405 | 0.179 | 0.104 | 0.626 | 0.022 | 5 |
| vaihingen_sam3 | **0.411** | 0.393 | 0.373 | 0.175 | 0.066 | 0.800 | 0.002 | 4 |
| loveda_sam3 | **0.342** | 0.214 | 0.268 | 0.178 | 0.099 | 0.006 | 0.000 | 5 |
| dlrsd_sam3 *(control)* | 0.247 | 0.244 | 0.020 | 0.112 | 0.112 | 0.005 | 0.468 | 17 |
| potsdam_coninfer | 0.133 | 0.120 | 0.186 | 0.143 | 0.019 | 0.395 | 0.000 | 5 |
| loveda_coninfer | 0.083 | 0.076 | 0.072 | 0.053 | 0.002 | 0.000 | 0.000 | 6 |

| | prediction | measured | |
|---|---|---|---|
| **P1** | PIX pooled miss ≥ 0.30 on ≥ 5 of 7 (scaled: 5 of 6) | 3 of 6 | ⛔ |
| **K** | KILL if PIX pooled miss ≤ 0.15 on ≥ 4 of 7 (scaled: 4 of 6) | 2 of 6 | not fired |
| **P2** | PIX misses more on scene than random-tile splits, ≥ 5 of 6 grouped | 5 of 5 | ✅ |
| **P3** | SCENE per-scene miss ≤ 0.30 wherever it rates | 6 of 6 | ✅ |
| **P4** | SCENE median recall ≤ 0.8 × PIX's, ≥ 5 of 7 | 4 of 6 | ⛔ |
| **P5** | PIX per-scene miss ≥ 0.40, ≥ 4 of 7 | 1 of 6 | ⛔ |
| **P6** | TILE per-tile miss > 0.30, ≥ 3 of 6 grouped | 0 of 5 | ⛔ |
| **P7** | DLRSD PIX miss below the grouped median | 0.247 vs 0.342 | ✅ |

**Pre-registered branch: neither P1 nor K — partial. Report per cache; no method paper without a
second pre-registration.** That is what this file does.

## 2. What the six caches say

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

## 4. Open before any second pre-registration

- ⏳ `uavid_sam3`: rerun after the separator fix, then rescore on seven caches.
- ⏳ per-class rows (`results/certify/*_a0.10.md`): TILE recall, rated-class counts on the CLIP
  caches, and the lever-1 comparison rows.
- ⏳ the α = 0.20 runs (descriptive; no bars).
