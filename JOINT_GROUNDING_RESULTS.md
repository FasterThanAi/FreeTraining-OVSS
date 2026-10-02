# Joint (competitive) grounding — ⛔ CLOSED on its kill line

**2 Oct 2026.** Pre-registered in `prereg/predict_joint_grounding.md`. Idea: give SAM 3's fusion
encoder every class's tokens at once and read, per pixel, which class's words the pixel attends
to (`pi_c`), then fuse `log s_c + log pi_c` with no labels.

## Potsdam, 2016 tiles — the kill line fails

| | pre-registered | measured | |
|---|---|---|---|
| G0 baseline reproduced | 57.87 ± 0.10 | **57.87** | ✅ |
| J1 grass/tree AUC, attention vs scores | > 0.872 | **0.561** | ⛔ near chance |
| **J2 kill line** A+head-mean − A | ≥ +1.0 | **+0.32** | ⛔ |
| J3 shuffled control below A | < 0 | **−0.95** | ✅ |
| J4 on top of the levers, C+head-mean − C | ≥ +0.5 | **+0.08** | ⛔ |
| J5 attention alone | below A | **6.06** mIoU | ✅ |

- Road pixels attend MORE to the `building` and `tree` tokens than to `road`: AUC **0.416** and
  **0.422**, i.e. inverted.
- **SAM 3's image→text attention is not a "which class" map.** The concept is carried in WHAT the
  attention mixes into each pixel (the values), and read by the fixed 1×1 semantic conv. Where a
  pixel looks carries almost no class identity. ⚠️ This is a reading of the numbers, not a
  measurement.
- The small +0.32 is real (the shuffled control loses 0.95), and lever 2 absorbs it: only +0.08
  remains on top of C. That makes it the **sixth input absorbed by the per-class scale.**

## LoveDA — not run, and not needed

The kill line requires Potsdam **and** LoveDA. Potsdam failed, so no LoveDA outcome can rescue
it: the best case is the "one dataset only" branch, with no method claim.

The LoveDA run stopped at gate J0 twice:
- bf16: 2.15e-2 against a 2e-2 limit.
- fp32 on the GPU (amendment A1): 2.9e-3 against a 1e-3 limit.

On CPU in fp32 the same check is **1.8e-7**, so the code matches SAM 3. The GPU differences are
numerical, from a shorter prompt sequence (no padding tokens). Both tolerances were **mine and set
without measuring GPU noise first**, which is why the run kept stopping. Recorded as an error in
process, not in the method.

**⛔ CLOSED per the pre-registration.** No other readout, layer, α or token reduction is promoted;
the encoder-layer and end-token rows were no better (+0.21 to +0.27).
