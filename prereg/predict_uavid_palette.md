# Pre-registration — does the scene-conditioned VOCABULARY generalise past DLRSD?

**Committed 22 Sep 2026, before the UAVid cache is read by `scene_oracle.py`.**

## The question

@SCENE_ADAPTIVE_RESULTS.md closed scene-adaptive *calibration* (DLRSD +1.77, Potsdam −2.03) and
found that what survives is a **scene-conditioned class list** — rung **M**, the global (w, τ)
unchanged with each scene's absent classes suppressed. It is worth **+12.71 on DLRSD** and
**+0.00 on Potsdam**, and the Potsdam zero is structural: all six broad classes occur in every
group, so there is no palette to restrict.

**So the claim is currently one dataset of two, and the open question is whether DLRSD is simply
the only dataset here with a restrictable palette.** If it is, the finding is a scoping statement
(*"this needs a taxonomy fine enough that scenes genuinely exclude classes"*); if a second dataset
shows it, it is a finding.

## Why UAVid is the test, and why it is the LAST cheap one

| dataset | groups available | why it can or cannot answer |
|---|---|---|
| ⭐ **UAVid** | **20 flight sequences** (train) | 7 classes, and `human` is **0.19%** of pixels — plausibly absent from whole flights |
| Potsdam | 14 source images | ⛔ already run: M = **+0.00**, no palette exists |
| LoveDA | urban / rural only | 2 broad groups, 7 broad classes — near-certain that all 7 occur in both |
| OpenEarthMap | none | no scene labels at all |

## Predictions

| | prediction | falsified by |
|---|---|---|
| **UP1** | **M − C > 0**: a palette exists, i.e. at least one class is absent from at least one flight's calibration frames | M − C = +0.00 exactly, as Potsdam |
| **UP2** | M − C lands in **+0.5 to +3.0** — positive but far below DLRSD's +12.71 | anything outside that bracket |
| ⭐ **UP3** | **`human` is the largest single per-class contributor** to M − C, with `car` second | any other class leading |
| **UP4** | **G − M ≤ +1.0**, replicating DLRSD (+1.77) and Potsdam (−2.03): per-scene *fitting* adds little once the palette is known | G − M > +1.0 |
| ⭐ **UP5** | **S is within 1.0 mIoU of G** — the wrong flight's vector costs almost nothing, because 20 sequences of the same city are not 20 different scene *types*. UAVid should resemble **Potsdam** (S − G = −0.26), not DLRSD (**−10.75**) | \|S − G\| > 1.0 |
| **UP6** | the suppression curve is **monotone decreasing** again (×1e-6 > ×0.1 > ×0.3), replicating DLRSD §8 | any soft factor beating hard suppression |

## What each outcome means, decided in advance

- ⭐ **UP1 holds and UP2 holds** → the palette effect is real on a second dataset and its size tracks
  taxonomy granularity (17 fine classes → +12.71; 7 broad classes → a point or two). That is a
  *finding* with a stated mechanism, and it goes in the paper as one.
- ⛔ **UP1 fails (+0.00)** → **DLRSD is the only dataset of five with a restrictable palette.** The
  write-up becomes a DLRSD case study plus an explicit precondition, and scene-adaptive work is
  closed entirely. **This is an acceptable outcome and must not be softened afterwards.**
- ⚠️ **UP1 holds but UP2 fails high (> +3.0)** → treat the run as suspect before celebrating:
  check `--exclude-re` actually dropped the 400 augmented frames, and check that the 5
  calibration frames per flight are not suppressing classes the flight genuinely contains (the
  script prints the wrongly-suppressed pixel share; DLRSD's was 0.45%).
- **UP5 is the interesting one either way.** It separates *"scenes differ in which classes exist"*
  (a vocabulary fact) from *"scenes differ in how the classes should be weighted"* (a calibration
  fact). DLRSD has both; Potsdam has neither; UAVid is predicted to have only the first, weakly.

## Protocol, fixed now

- cache `~/outputs/uavid_train_full/cache`, published **τ = 0.3**, objective `real`
- `--exclude-re '_(flipped|shifted)'` — **mandatory**, or an image and its own mirror sit on
  opposite sides of the split (@UAVID_RESULTS.md trap 3)
- `--group-re '([a-z]+[0-9]*)(?=[-_][0-9]+$)'` — the flight regex already verified on both splits
- `--calib 100` of 200 frames → **5 per flight**, which meets `--min-group-calib 5` exactly, so no
  group falls back to the global vector
- seed 0, default search range 0.40–2.50, same as every other recorded number
