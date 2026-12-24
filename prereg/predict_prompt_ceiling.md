# Pre-registration: Stage A, is there room for learned concept prompts on frozen SAM 3?

**Written 7 Nov 2026, before `scripts/prompt_ceiling.py run` has touched a GPU.** The commit hash is the timestamp.

The CPU self-test passes (`prompt_ceiling.py selftest`):
- the residual is the identity at zero and never touches padding tokens;
- `fuse` equals the segmentor's per-query rule against a numpy reference;
- training through a stand-in lowers the loss;
- the `forward_text` wrapper is the identity when off.

The **real-SAM 3 test** also passes (`selftest --real`). It ran on SAM 3's own vendored code, with random weights, on CPU, with torch 2.4.1:
- the wrapped pipeline at zero residual is **bit-identical** to the published one;
- a nonzero residual changes it;
- the training copy matches the published per-query score at image size (mean |Δ| 0.0001);
- gradients reach the residual through the fusion encoder, decoder and heads, on real tokens only.

## 1. Why

Our measurements say what SAM 3 lacks on remote-sensing benchmarks is **the text concept**, not the decision rule:
- **Vocabulary is the largest lever we measured.** One word on UAVid is worth more than 200 labelled tiles; LoveDA's
  `barren` synonyms are worth +4.94. No label-free rule picks the word.
- **The decision rule is exhausted.** Levers 3–5 are null. Stage 0 C1 ⛔ shows per-class thresholds take nearly all
  that the scores hold.
- **Neither context nor image features are it.** The neighbourhood is not location-specific (xtile K3 ⛔), and image
  features add +0.10 / +0.02 (MapCtx).
- **2026 work points the same way:**
  - a SAM 3 zero-shot study finds text prompts inject ground-level bias on aerial images;
  - ConceptBank (training-free) and ProC-SAM3 (training-free prompt pool) adapt the prompt side without learning.

No paper found (7 Nov search) **learns** SAM 3's concept prompts for remote sensing. Before building any architecture,
this stage asks the ceiling question the repo's rules require: **with hindsight, how much can learned prompts buy?**
And with the same 200 labelled tiles, do they beat what the levers already buy?

**Closed results that bear on it** (CLAUDE.md rule):
- *Learning from other datasets transfers poorly*: the cross-dataset student, S2 ⛔, the word rule (UAVid +3.53,
  Potsdam −2.71). These apply to cross-dataset transfer, which **Stage A does not test**: it learns in-domain.
- *Reshaping the evidence after the model is null* (levers 3–5). **Different here:** a prompt changes what the model
  computes, through its fusion encoder and decoder. The one evidence-side change that already worked is the
  vocabulary (+4.94, > 200 tiles).
- *Decision-side features are exhausted* (Stage 0 C1). **Different here:** prompts create new evidence; they do not
  re-read the scores.

So no closed result predicts Stage A's failure. One closed result predicts that a later zero-label transfer stage
would struggle; that is why it is not part of Stage A.

## 2. The method (fixed now)

**Where the prompt enters.** SAM 3 encodes each query word into token features: `language_features` (32 × 1 × 256),
with `language_mask` True on padding. They condition the fusion encoder, decoder and segmentation head. The image
backbone never sees them.

**What is learned.** A residual added to those features, on the real (non-padding) tokens only:
- `delta[q]`: one 32 × 256 tensor per query word;
- `shared`: one 256-vector added to every query.

Both are initialised at 0. Every SAM 3 weight is frozen. The decision rule is unchanged.

**Training.**
- Data: the draw's tiles (below), one tile per step; all queries of the tile, one backward each.
- Loss: binary cross-entropy of each query's fused score against its class's mask, at SAM 3's mask resolution, over
  labelled pixels.
  - The fused score is max(0, kept instance masks × score, semantic map) × presence, as the segmentor computes it.
  - The label grid comes from the cache, nearest-resized.
- Optimiser: Adam, learning rate 1e-3, no weight decay, seed 0.
- Epochs: **10 on PEEK, 5 on CAL**.
- Precision: bf16 autocast. The image backbone runs once per step, without gradients. Nothing is cached to disk.

**Scoring.** Never through the training copy. The **published segmentor runs end to end** (mmseg `inference_model`),
with `forward_text` wrapped to add the residual. Same config, threshold, `confidence_threshold`, and UAVid
`max_side` 1008 as the recorded caches. Histograms use the record's grid and the cache's ground truth.

## 3. Tiles (per dataset; the SegEarth-OV3 fair record's seed-0 draw, digests checked)

- **CAL**: the draw's 200 calibration tiles. The train split for Vaihingen and UAVid, as recorded.
- **EV300**: 300 of the draw's evaluation tiles (a seeded permutation; all of them if fewer, i.e. UAVid's 70).
- **PEEK**: the first 150 of EV300.

## 4. Arms

Land-cover (real-class) mIoU; full mIoU beside it. P = published prompts, L = learned prompts.

| arm | prompts | thresholds | scored on |
|---|---|---|---|
| P_O | published | per-class τ fitted on PEEK (hindsight) | PEEK |
| L_O | trained on PEEK | per-class τ refitted on PEEK (hindsight) | PEEK |
| P_A / P_B / P_C | published | published τ / record's τ_b (lever 1) / record's τ_c and scale w (levers 1 + 2), all fitted on CAL | EV300 |
| L_B | trained on CAL | per-class τ refitted on CAL | EV300 |
| L_A | trained on CAL | published τ | EV300 (descriptive) |
| P / L split-half | published / trained on PEEK | τ from PEEK | EV300 minus PEEK (descriptive: does the PEEK fit generalise?) |

## 5. Gates (a failed gate stops the dataset; nothing is reported from it)

| gate | condition |
|---|---|
| SELF | `selftest` and `selftest --real --device cuda` pass on the workstation |
| V0 | the seed-0 draw reproduces the record's digests |
| G-A / G-B / G-C | from the cache, over all seed-0 evaluation tiles: published τ, record τ_b, and record τ_c + w reproduce the record's A, B (within 0.02) and C (within 0.05) |
| G-cls | the config's classes, catch-all and published τ equal the record's |
| G-init | the wrapped pipeline at zero residual, on 5 EV300 tiles, matches the cached scores: argmax agreement ≥ 0.999 of labelled pixels, max \|Δ\| ≤ 0.02 |
| G-surr | the training copy at zero residual matches the cache's argmax at mask resolution on ≥ 0.95 of labelled pixels (3 PEEK tiles) |
| G-grad | on the first step, a finite nonzero gradient reaches `delta` and `shared` |
| G-gt | every scored grid has the cache ground truth's shape |

## 6. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **A1** | room exists for learned prompts | L_O − P_O ≥ +2.0 on ≥ 3 of 5 datasets |
| ⭐ **A2** | with the same 200 labelled tiles, learned prompts beat the levers | L_B − P_B ≥ +1.0 on ≥ 3 of 5, AND L_B − P_C > 0 on ≥ 3 of 5 |

**Reported, descriptive only:**
- L_A − P_A;
- split-half;
- full mIoU;
- the per-class table;
- training-loss curves;
- residual norms;
- cost (s/step, exact s/tile, peak GPU memory).

**My expectation, stated so it can be wrong:**
- A1 holds on UAVid and LoveDA (where vocabulary moved most) and is a coin flip elsewhere.
- A2's first half holds; its second half (beating the scale) is a coin flip, because a fitted vocabulary substituted
  for the scale before.

## 7. Branches (fixed now)

| outcome | what follows |
|---|---|
| A1 ⛔ | Even with hindsight, learned prompts add < 2.0. **Learned concept prompts on frozen SAM 3 are CLOSED**: no other parameterisation, learning rate, loss or epoch count is tried. |
| A1 ✅ A2 ⛔ | The room exists but 200 labelled tiles do not reach it beyond the levers. Reported; Stage B is not built. |
| A1 ✅ A2 ✅ | Stage B under its own pre-registration: label curve 5/25/50/100/200, unseen classes (`shared` only), a cross-domain arm, a student at equal labels, cost. Only then an architecture paper. |

No setting, bar, gate, tile set or epoch count is changed after the run; a failed prediction is reported as failed.

## 8. Limits stated now

- **A ceiling, not a method.** A1 trains and scores on the same tiles.
- **One parameterisation and one schedule.** A fail bounds this residual at this budget, not every possible prompt
  method. The branch closes the direction anyway, to stop tuning after the fact.
- **The training copy is an approximation.** It applies the sigmoid before rather than after the upsample, and uses
  mask resolution. It is only used to train; the published pipeline scores everything.

## 9. Run (workstation, GPU; the smoke stage prints s/step and an ETA, expect ~6–10 h)

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && conda activate segov3
python scripts/prompt_ceiling.py selftest | tail -n 1                 # PROMPT-CEILING-SELFTEST PASS
nohup bash scripts/run_prompt_ceiling.sh > ~/logs/prompt.log 2>&1 &
sleep 3; tail -F ~/logs/prompt.log
```
