# Pre-registration: does the Potsdam spillover pattern replicate on Vaihingen?

**Committed 18 Oct 2026, BEFORE any Vaihingen frame of this experiment was run.** Code unchanged in
substance from the Potsdam pilot (`scripts/context_spill.py`; added: `--splits`, the Vaihingen
scorecard). Pilot result: `SPILLOVER_RESULTS.md`.

## 0. Why

On Potsdam (`b44802f`) the pre-registered headline P1 failed: 2 of 5 classes, not 3. But the two
classes it caught are large effects:
- **grass** +8.43 pp [+6.45, +10.42], and +10.2 pp of grass painted onto tiles that contain none;
- **building** +3.89 pp [+2.26, +5.52], entirely through the presence gate;
- **tree and car** are clean nulls, even though tree's presence moves most.

That per-class pattern was read off the pilot, so it is a hypothesis. Vaihingen is the best test
available:
- `cls_vaihingen.txt` is byte-identical to `cls_potsdam.txt`;
- the sensor (IRRG, 9 cm) and the city differ;
- the green classes already swap roles there (`VAIHINGEN_RESULTS.md` §4).

## 1. Design — identical to the pilot except the data

- **Config:** `cfg_vaihingen.py` (published: τ 0.1, `bg_idx` 5, `confidence_threshold` 0.4).
- **Splits:** val **and train** (`--splits val,train`). Nothing is fitted, so labels only score, and
  using both splits roughly doubles the interior tiles (33 source images). Train and val areas are
  disjoint; the script refuses repeated tile names.
- **Unchanged:** interior tiles only; 22 per source image (fewer where an area has fewer); seed 0;
  1024 window, 512-stride donor grid, top 10, low 1%, inner margin 128. Donors come from any OTHER
  source image of either split.
- **Interval:** delete-one-source-image jackknife, t interval (df = source images − 1).
- ⚠️ **Power:** Vaihingen areas are ~1900 × 2500 px, so expect ~4–8 interior tiles per area (~150–250
  in all), against Potsdam's 308. The CIs will be wider; grass (+8.4 on Potsdam) should survive it,
  building (+3.9) may not.

## 2. Predictions (bars fixed now; the scorer prints them)

| | prediction | bar | confidence |
|---|---|---|---|
| G | own-presence recombination reproduces the segmentor | ≤ 1e-4 px differ | high |
| ⭐ **V1** | grass AND building spill | both S_k ≥ +0.25 pp with CI > 0 | moderate (building: power) |
| ⭐ **V2** | tree AND car are immune | both point S_k < +0.25 pp | moderate |
| V3 | building goes through the gate | presence part > dense part, presence part > 0 | moderate |
| V4 | grass is non-local | inner-256² CI > 0 | moderate |
| V5 | grass hallucinates | on tiles with no grass, ≥ +1 pp grass-labelled (scored if ≥ 5 such tiles) | moderate |

## 3. Branches

| outcome | reading |
|---|---|
| G ⛔ | nothing is read |
| **V1 ✅ V2 ✅** | the class pattern replicates across sensors. Write it up. Phase 2, each step pre-registered: does the gate only amplify existing off-class evidence (the tree/car immunity), and a CLIP contrast with no global gate |
| V1 ✅ V2 ⛔ | spillover is broader on Vaihingen; report per class; the immunity claim stays Potsdam-only |
| **V1 ⛔** | the Potsdam result does not replicate on both classes. It stays a one-dataset observation; **no phase 2** |

⛔ **Not allowed after seeing data:**
- changing any setting above, the splits, or the bars;
- dropping train or val to rescue a prediction.

## 4. Command

GPU, `segov3`, in `~/SegEarth-OV-3`; ~35 min. Status, report and commit:
`bash scripts/spill_status.sh vaihingen`.

## Amendment A1 — 18 Oct 2026, committed BEFORE any Vaihingen frame was scored

The first launch stopped while choosing surrounds, before any inference:
`class 0: no rich or no poor surround available (rich 10, poor 0) for centre area1`.

- **Cause: a design gap, not an outcome.** Impervious surface (`road`) is in every 1024 ring of every
  other Vaihingen source image, so no window meets the ≤ 1% rule for it (242 candidates from 33 images,
  against ~1400 on Potsdam). No frame was run and no metric was computed.
- **Changed:** when NO window meets `--low`, `L<k>` is drawn at random from the `--top` (10)
  **poorest** windows instead. Where a ≤ 1% window exists the rule and the random draw are unchanged,
  so the Potsdam pilot is reproduced exactly (checked in `test_context_spill.py`).
- Every surround is now chosen before inference, and the run log prints, per class, the mean ring
  share under H and L and how many tiles used the fallback.
- **Unchanged:** everything else in §1–§3, including the bars. `road` is not scored in V1–V5. If the
  fallback fires for grass, building, tree or car, that class's H/L contrast is weaker than on
  Potsdam; the log line says so, and the bars still apply.
