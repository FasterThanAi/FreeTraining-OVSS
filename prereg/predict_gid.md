# Pre-registration — GID: the published SAM 3 → CLIP reversal on real 4 m satellite imagery

**Committed 1 Nov 2026, before GID is downloaded, before any tile is prepared, and before any cache exists.**
`git log` is the timestamp. Nothing here is edited afterwards; amendments are appended, dated, before the run they
affect. Scoring goes in `GID_RESULTS.md`. Runner `scripts/run_gid.sh`, scorer `scripts/gid_score.py`.

## 0. Why, and what the simulation already says

SegEarth-OV3's own table has one dataset where SAM 3 loses to CLIP: **GID, 42.2 against SegEarth-OV's 46.3**
(`BASELINE_NUMBERS.md`). GID is Gaofen-2 satellite imagery at about 4 m. Nobody has explained the reversal.

`prereg/predict_gsd.md` simulated GID's resolution on LoveDA, Potsdam and Vaihingen. It area-averaged the same scenes
down to 4.8 m and kept the native labels. Its result: **resolution alone does not erode SAM 3's lead once both pipelines
get equal calibration.** LoveDA's gap at rung C went +5.78 → +5.96 from 0.3 to 4.8 m. At the published threshold it
shrank to +2.81, and that was the threshold: SAM 3's lever-1 gain grew +1.28 → +6.15 with GSD. Its G2 failed: "GID's
reversal is not explained by resolution alone."

The simulation isolates resolution and cannot test a real sensor. This pre-registration runs the real dataset. It asks:
**does the published reversal appear on real GID, and does it survive equal calibration?**

⚠️ **There is no reproduction gate, and none is possible.** `cfg_gid.py` points at `configs/cls_gid.txt`, which is
absent upstream (404, checked 1 Nov). Our vocabulary is therefore ours (§1b), and our rung-A numbers are not a
reproduction of 42.2 / 46.3. They are reported beside them as descriptive only.

## 1. Design, fixed now

### 1a. Data — SegEarth-OV3's own converter, exactly

`tools/dataset_converters/gid.py` in SegEarth-OV-3 (read 1 Nov). `scripts/gid_prepare.py` reproduces it:

- **evaluation set = the 30 images named in its `TEST_IMAGES`**, nothing else;
- the 8-bit NirRGB GeoTIFFs, **bands [1, 2, 3]** as their code takes them (NIR, R, G, B order → R, G, B);
- the index masks read unchanged (values 0–5; 0 = `unlabeled`, the GID5Dataset order);
- **1024 × 1024 windows at stride 1024**. The last row and column are shifted back to fit, so they overlap their
  neighbours, as in their protocol. Pixels in the overlap are scored twice, as their 42.2 was. Padding (ignore 255)
  only applies to an image smaller than 1024 and is not expected.

If the SegEarth-OV-3 clone carries `tools/dataset_converters/gid.py`, gate **P0** imports it. P0 checks that its test
list, window coordinates, band extraction and mask reading equal ours on the first test image, pixel for pixel.

If the release ships colour masks rather than index masks (older GID layout, `label_5classes/*.tif`), they are mapped to
indices through GID5Dataset's palette. Unlabeled (0,0,0), built-up (255,0,0), farmland (0,255,0), forest (0,255,255),
meadow (255,255,0), water (0,0,255). Any pixel outside the palette stops the run.

**Calibration tiles come from GID's other images, never the 30 test images.** Take the labelled images not in
`TEST_IMAGES`, sorted by name, and keep every 4th (`[::4]`, about 30 images). They are cut the same way. This is a
separate calibration split, like Vaihingen and UAVid. Calibration and evaluation share no source image, so no scene
leaks.

### 1b. Vocabulary — the dataset's own five class names, plus the project's catch-all word

```
background
built-up
farmland
forest
meadow
water
```

The same rule DLRSD pre-registered (`prereg/predict_dlrsd.md` §1a): the dataset's own class names, verbatim. The
unlabelled catch-all takes `background`, the word LoveDA and UAVid ship for theirs. **No synonyms, no second arm, no
change after seeing a result.** `VOCABULARY_RESULTS.md` showed that no rule picks the best vocabulary, so this one is
fixed by convention, and it is **identical for both pipelines**. That makes the pair cleaner than our Potsdam ConInfer
pair, where 3 of 6 prompt lines differed.

⚠️ **If their unreleased `cls_gid.txt` differs, our rung A can differ from theirs by several points.** One word moved
LoveDA by 4.94 and UAVid by 3.53. That is the reason H1 below is a question with low confidence.

### 1c. Pipelines and settings

| | SegEarth-OV3 (SAM 3) | SegEarth-OV (CLIP ViT-B/16 + SimFeatUp) |
|---|---|---|
| code | `SegEarth-OV-3`, `configs/cfg_gid.py` as released (`confidence_threshold=0.1`, `prob_thd=0.1`) | upstream `likyoo/SegEarth-OV`, `configs/fair/cfg_gid_segearthov.py`, mirroring its own `cfg_openearthmap.py` (448 resize, `prob_thd=0.1`, `reduce_zero_label=False`) |
| catch-all | index 0, the segmentor default `bg_idx` | index 0, `bg_idx=0` |
| cache | `measure_discard_rate.py --cache-full --cache-stride 4` | `coninfer_cache.py --cache-full --cache-stride 4` |

⚠️ **SegEarth-OV publishes no GID config.** The 46.3 in SegEarth-OV3's table was run by SegEarth-OV3's authors with a
setting they did not release. τ = 0.1 is the setting SegEarth-OV ships for the other dataset whose catch-all is index 0
(OEM). For a softmax over six classes it **cannot fire** (top score ≥ 1/6), exactly as on Potsdam (B5). So rung A for
SegEarth-OV is its un-thresholded argmax. That is stated, not hidden (H4).

ConInfer is not run: the published reversal is SegEarth-OV3 against SegEarth-OV.

### 1d. Protocol

`eqcal report` (identical to `fair_eval.py` on 9 recorded runs) on each pipeline:

- rungs A / B / C;
- 3 draws (seeds 0, 1, 2) of 200 calibration tiles from the calibration split;
- objective `real`, so the catch-all is never fitted;
- scale range 0.40–2.50;
- grid stride 4.

`audit_wave2.py pair` then gives SegEarth-OV3 − SegEarth-OV on identical tiles, draws and labels. Its interval is a
jackknife over **the 30 test images** (`--stats-scene-re ^(GF2_PMS\d__L1A\d+-MSS\d)_`). **Land cover** = mIoU over the
five real classes, catch-all excluded. Full mIoU is reported beside it.

## 2. Gates

| | gate | stops the run if |
|---|---|---|
| P0 | our preparation equals SegEarth-OV3's converter (when present) on the first test image | any pixel differs |
| P1 | 30 test images found, 4 bands, masks the same shape, values ⊆ {0..5} (or palette) | otherwise |
| P2 | tile counts equal the window arithmetic (56 per 6800 × 7200 image), images = labels | otherwise |
| P3 | every real class covers ≥ 0.5% of the labelled test pixels | otherwise (a class the split cannot score) |
| G0 | each eqcal rung A on all tiles equals the caching run's own mIoU within 0.05 | otherwise |
| G1 | identical tiles, draws and ground-truth digests across the two pipelines | `pair` refuses |
| D | free disk ≥ `MIN_FREE_GB` (default 25) before preparing and before each cache | otherwise |

## 3. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| **H1** | the published reversal appears at the published setting: SegEarth-OV − SegEarth-OV3, full mIoU at rung A, all tiles, **> 0** | sign | **low** (§1b) |
| ⭐ **H2** | under equal calibration SAM 3 leads: SegEarth-OV3 − SegEarth-OV, land cover at rung C, mean of 3 draws **> 0 and its 30-image interval above 0** | sign + interval | medium (from the simulation) |
| H3 | SAM 3's lever 1 pays more: land-cover B − A, mean of draws, SegEarth-OV3 > SegEarth-OV | sign | low |
| H4 | SegEarth-OV's published τ = 0.1 discards < 1% of labelled test pixels (it cannot fire) | < 1% | high (mechanical) |

H2 rests on the simulation. At 4.8 m SAM 3 kept a +5.96 land-cover lead at rung C on LoveDA, +21.47 on Potsdam and
+33.95 on Vaihingen. H1 rests only on the published number, with our vocabulary in place of theirs.

## 4. Branches, fixed before the run

| outcome | reading |
|---|---|
| H1 ✅ H2 ✅ | ⭐ **The reversal is real at the published setting and disappears under equal calibration.** The leaderboard's one SAM 3 loss is a threshold effect, as the simulation predicted. The strongest result for the paper. |
| H1 ✅ H2 ⛔ (C point estimate ≤ 0) | **The reversal survives equal calibration on real 4 m imagery.** The simulation says resolution alone does not cause it, so the cause is the sensor, region or labels. Report it as the limit of the simulation: SAM 3's lead is not general at satellite GSD. |
| H1 ✅, H2 point estimate > 0 but interval spans 0 | SAM 3 is ahead after calibration but not resolved over 30 images. Report "reversal absorbed, lead not resolved". |
| H1 ⛔ (SAM 3 ahead at A) | **The published reversal does not appear with the dataset's own class names.** Their unreleased vocabulary is a candidate cause, and it cannot be tested (`cls_gid.txt` is not released). H2 is reported as measured. |
| H4 ⛔ | the CLIP threshold does fire; read rung A for SegEarth-OV as thresholded, and say so. |

Whatever the outcome, the paper's GSD paragraph gains one sentence on real GID. **No second vocabulary, threshold,
window or calibration rule is tried after seeing the numbers.**

## 5. Not covered

- No label value (LEV) of the step is pre-registered. If H1 holds, the step SegEarth-OV → SegEarth-OV3 is negative at
  the published setting, and its price is zero by definition.
- One CLIP pipeline and one SAM 3 pipeline. Sensor, region and label scheme stay confounded: GID is one sensor and one
  country.
- The 30-image interval is the scene unit. Tiles inside one 6800 × 7200 image are not independent.
