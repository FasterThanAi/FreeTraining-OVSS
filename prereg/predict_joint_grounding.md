# Pre-registration: joint (competitive) grounding inside SAM 3 — kill test

**Written 2 Oct 2026, BEFORE any run on real weights.** `git log` is the timestamp. Not edited
afterwards. Script: `scripts/joint_grounding.py`. Tests: `scripts/test_joint_grounding.py` (all
pass, including a run through the real SAM 3 graph with random weights on CPU, where gate J0 holds
to 1.8e-7).

## The structural lack (read from SAM 3's source, not assumed)

- SAM 3 grounds **one** noun phrase per pass. The fusion encoder (6 layers) cross-attends the 72×72
  image tokens to **that phrase's** tokens. The segmentation head cross-attends once more, and then
  a **fixed, prompt-independent 1×1 conv** (`semantic_seg_head`) reads "is this pixel the prompt?".
- So **no layer of the model ever compares two concepts.** SegEarth-OV3 compares independently
  normalised binary scores at an argmax.
- **This project has measured the consequence on five datasets.**
  - A per-class scale fitted with labels (lever 2) is worth +4.9 to +5.9 mIoU on three of them.
  - Every other SAM 3 input absorbs into lever 2: words, views and boxes (`SELF_EXEMPLAR_RESULTS`).
  - After both levers, wrong-class confusion dominates on 4 of 5 datasets.

## The method (training-free, label-free, one extra pass per tile, any vocabulary size)

Give the fusion encoder the tokens of **every** class at once. Its cross-attention is a softmax over
prompt tokens, so at every pixel the classes **compete for attention mass inside the model**. Read
that competition out:

    pi_c(x) = mean attention on class c's tokens (after its start token)
              ---------------------------------------------------------
              the same quantity summed over all classes

The **primary readout**, fixed now, is the segmentation head's prompt cross-attention (`head`),
`mean` reduction, averaged over its 8 heads. It is fused with the published per-class scores:

    pred = argmax_c [ log(w_c s_c) + α log pi_c(x) ],   kept iff s_pred ≥ τ_pred,   α = 1

- `mean` is chosen because it removes phrase-length bias (`sum` favours longer phrases; tested).
- All other readouts are printed and are **not** a selection: `enc` (the mean over the 6 encoder
  layers), and the `sum` and `eot` reductions.

### Positioning, so novelty is stated before results exist

| work | relation |
|---|---|
| CoCo-SAM3 (2604.19648) | Cross-class comparability, training-free, using **intermediate Perception-Encoder features outside** the fusion encoder. Natural-image benchmarks. |
| EOVSAM (2608.02284) | Single pass, but **trained** (classification optimised directly). |
| ProC-SAM3, ConceptBank | Prompts and prototypes. |
| **this** | The competition is read from **SAM 3's own vision–language attention**, inside the grounding model, with no training and no labels. |

## Gates (a failure stops the run)

- **J0.** Given ONE phrase, the joint path must reproduce SAM 3's standard per-phrase output:
  max |Δ semantic| and |Δ presence| ≤ 2e-2 (bf16), on the first 3 tiles, 2 words each. Checked
  inside `run`.
- **G0.** In `analyze`, arm A must reproduce the cached baseline (Potsdam 57.87 ± 0.10 on the full
  split; LoveDA 47.37 ± 0.10).

## Predictions

| | prediction | point estimate |
|---|---|---|
| **J1** | the primary readout separates the most-confused pair better than SAM 3's scores. Potsdam `grass`/`tree`: AUC(pi) > AUC(scores) | +0.02 |
| **J2** ⭐ *kill line* | `A+head-mean` − A **≥ +1.0** mIoU on **Potsdam AND LoveDA**, both metrics agreeing in sign | +1.5 |
| **J3** | the SHUFFLED control (each class given another's readout) is **below A** on both | negative |
| **J4** | it survives the levers: `C+head-mean` − C **≥ +0.5** on Potsdam's held-out split (`cfg_potsdam_reorder.py`) | +0.8 |
| **J5** | the readout alone (`pi only`, a genuinely single-pass segmenter) is **below A** | −10 or worse |
| **J6** | ≥ 50% of the real-class IoU gain in J2 lands on the confused siblings (`grass`+`tree` on Potsdam; `forest`+`agricultural`+`barren` on LoveDA) | |

## Branches, fixed now

| outcome | what we do |
|---|---|
| J2 fails on both | ⛔ **Closed.** SAM 3's attention carries no usable competition signal. Report the J1 AUC table. No other readout, layer, α or reduction is promoted. |
| J2 holds on one dataset only | Report both; then run the other three datasets (DLRSD, UAVid, Vaihingen) **before** any claim. |
| J2 holds, J3 fails | The gain is a class bias, not per-pixel competition. ⛔ No method claim. |
| J2 holds, J4 fails | Absorbed by lever 2, like the five inputs before it. Report it as a **label-free substitute for lever 2** (the J2 gain against lever 2's gain), which is still a result. |
| J2, J3, J4 hold | DLRSD, UAVid, Vaihingen (and OpenEarthMap); then an `eval.py` end-to-end path, then natural-image benchmarks to claim generality. |

⛔ **Not allowed after seeing a result:** promoting a non-primary readout, changing α, the token
reduction, the layer, or dropping a dataset or class.

## Cost

GPU: one `set_image` and one grounding pass per tile, plus J0 on 3 tiles. About 10–15 min each for
Potsdam (2016 tiles) and LoveDA (1669). The analysis runs on CPU over the existing `--cache-full`
caches.

---

## Amendment A1 — 2 Oct 2026: gate J0 moved to fp32 (after Potsdam, before any LoveDA output)

**What happened.** Gate J0 ran in bf16 against a 2e-2 tolerance I chose without measuring bf16
noise. Potsdam passed at 1.22e-2 (presence 0). LoveDA failed at **2.15e-2** (presence 1.95e-3)
and the run stopped after 3 tiles, so no LoveDA result exists. On CPU in fp32 the same check gives
**1.8e-7**, and the joint path drops the padding tokens, which changes the bf16 reduction order.

**Change.** J0 is a *logic* check, so it now runs in **fp32**, on **every** query word of the first
3 tiles, with tolerance **1e-3**, before any output is written. The bf16 differences are printed
for information. The extraction itself stays in bf16, as the pipeline runs. Potsdam's J0 is re-run
in fp32 too (`--gate-only`), so both datasets pass the same gate.

**Unchanged:** the readout, α, the arms, the kill line and the branches.

**Already recorded on Potsdam, under the original rules:** G0 57.87 ✅ · J1 AUC grass/tree
**0.561** vs scores 0.872 ⛔ · J2 **+0.32** ⛔ (below +1.0) · J3 shuffled **−0.95** ✅ ·
J4 C+head-mean − C **+0.08** ⛔ · J5 readout alone **6.06** mIoU ✅.

---

## Outcome — 2 Oct 2026: ⛔ CLOSED

J2 failed on Potsdam (+0.32 < +1.0) and J4 failed (+0.08), so no LoveDA result can reach a method
claim. LoveDA was stopped at gate J0 by tolerances I set without measuring GPU numerical noise
(fp32 CPU: 1.8e-7). Full record: `JOINT_GROUNDING_RESULTS.md`.
