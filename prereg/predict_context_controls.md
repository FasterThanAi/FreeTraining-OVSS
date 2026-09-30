# Pre-registration: is it the CONTEXT, or just the scale? Two control arms

**Written 30 Sep 2026, BEFORE the run.** `git log` is the timestamp. Not edited afterwards.
Follows `prereg/predict_context_padding.md` and `CONTEXT_PADDING_RESULTS.md`.

## Why the first run cannot answer this

Arm c (the real 1024² window) beat the tile by **+4.20** on Potsdam and **+2.79** on Vaihingen
(verified by `eval.py`, 63.58). But arm c changes two things at once: it adds **real
surroundings**, and it shows objects at **half the apparent size** (a 512 tile fills 504 of
SAM 3's 1008 input pixels instead of all 1008).

- Arm b was meant to isolate scale, but mirror padding **damages** the prediction (`road` −10.09):
  mirrored roads and buildings are shapes that do not exist. It is not a neutral control.
- ⛔ **Correction to what I proposed after the first run.** I suggested "shrink the tile 2× and
  scale it back up" as the scale control. That is wrong. Arm c **loses no information**: its tile
  pixels map about 1:1 to SAM 3's input, while today's pipeline *upsamples* 512 → 1008, which adds
  no information. A shrink-and-restore control would test information **loss**, which arm c does
  not have. What differs is apparent object size, and matching that needs something **around** the
  tile.

## Two new arms (same tiles, model, config and τ; tile at the same offset as in arm c)

| arm | what surrounds the tile | isolates |
|---|---|---|
| **f** | one **flat colour** (the source image's mean) | apparent scale, with no structure at all |
| **e** | the window from the same position in a **different source image** (the next one in sorted order that is large enough) | real, realistic-looking imagery, but the **wrong** neighbourhood |

With arms a and c from the first run:

- **c − e** is the value of the **right** neighbourhood;
- **e − f** is the value of any realistic surroundings;
- **f − a** is apparent scale alone.

## Gates

- **G0.** Arms a and c in the same output directory are unchanged (they are not re-run).
- **G1.** Tests pass (`scripts/test_context_pad.py`): arms e and f keep the true tile exactly at
  its offset; e's surroundings come from another image; f's are one colour.

## Predictions

| | prediction | point |
|---|---|---|
| ⭐ **R1** | Potsdam **c − e ≥ +1.0** and c beats e on ≥ 10/14 images: the gain needs the RIGHT neighbourhood | +2.5 |
| **R2** | Potsdam **c − f ≥ +1.0**, c beats f on ≥ 10/14 images | +3.5 |
| **R3** | apparent scale alone is small: Potsdam **f − a within [−1.5, +1.0]** | −0.3 |
| **R4** | Vaihingen replicates the direction: **c − e > 0** and **c − f > 0** | |
| **R5** | the green pair carries the context effect: on Potsdam, `tree` has the largest c − e of any class | |

## Branches, fixed now

| outcome | reading |
|---|---|
| **R1 and R2 hold** | ⭐ **The specific neighbourhood carries the information.** The claim is *context*, and arms e/f are its controls in the paper. |
| **c − e < +0.5, c − f ≥ +1.0** | Any realistic surroundings help; the neighbourhood itself does not matter. A different claim ("SAM 3 needs scene-like surroundings"), which would also apply to LoveDA/DLRSD with **borrowed** surroundings. Separate pre-registration. |
| **c − f < +0.5** | It is apparent scale. The claim becomes "do not upsample small tiles"; report it as a baseline-configuration finding, not a context result. |
| **f − a ≥ +1.5** | Scale alone is a large part of the gain; report the decomposition, do not call arm c a context method. |

⛔ **Not allowed afterwards:** a different fill colour, donor rule, window size or τ.

## Cost and command

GPU: Potsdam ~62 min (2 arms × 2016 tiles), Vaihingen ~12 min. Arms a and c are reused.

    cd ~/SegEarth-OV-3
    python ~/FreeTraining-OVSS/scripts/context_pad.py run --config configs/cfg_potsdam.py \
        --arms e,f --out ~/outputs/ctx_potsdam
    python ~/FreeTraining-OVSS/scripts/context_pad.py run --config configs/cfg_vaihingen.py \
        --arms e,f --out ~/outputs/ctx_vaihingen
