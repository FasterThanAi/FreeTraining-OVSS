# Novelty proposal: few-label adaptation of SAM 3 that keeps its open vocabulary

Written 25 Nov 2026 at the user's request ("find novelty work"; the external-style review scored novelty 5/10 because
the paper compares known methods). This is a proposal, not a pre-registration: nothing here is run until
`prereg/predict_<name>.md` is committed. Every number below is copied from a results file named next to it.

## 1. The problem our own results expose

Fine-tuning SAM 3 is the strongest use of a few labels (F1, F3, F4, F7 in `results/sam3ft/SCORECARD.md`), but it
erases the classes nobody labelled. Learned prompts, which change only the labelled class words, keep them.
Phase P3, 200 tiles, a fixed third of the classes never labelled (ignored in training; their τ = published), land-cover
IoU differences against the published model P_U, mean of 3 draws with scene interval (`results/sam3ft/sam3ft.json`):

| | never labelled | FT − P_U, labelled classes | FT − P_U, never labelled | prompts − P_U, never labelled |
|---|---|---|---|---|
| LoveDA | road, forest | +13.47 | −10.48 [−12.29, −8.64] | +1.31 |
| Potsdam | building, car | +17.98 | +0.65 [−0.85, +2.26] | −0.01 |
| Vaihingen | building, car | +6.65 | −18.41 [−21.27, −15.46] | −0.44 |
| UAVid | road, vegetation | +8.71 | −4.89 [−7.60, −2.59] | +3.46 |
| DLRSD | bare soil, chaparral, field, pavement, ship, water | +7.48 | −4.81 [−6.70, −3.01] | +4.00 |

In practice users label the classes they need, then query new words later (the reason to use an open-vocabulary
model at all). Today the choice is: fine-tune (big gain on labelled classes, lose the rest) or prompts (keep the rest,
much smaller gain: F4, FT − L_B +3.45 to +7.99 at 25 tiles).

**Where the lost pixels go** (descriptive, `scripts/sam3ft_unseen_flow.py`, `results/sam3ft/unseen_flow.json`;
pixels of never-labelled classes, three draws pooled, published → fine-tuned):

| | kept | given to a labelled class | discarded |
|---|---|---|---|
| LoveDA | 53.0 → 35.6% | 11.4 → 9.7% | 34.1 → 54.2% |
| Potsdam | 92.2 → 82.3% | 5.7 → 16.3% | 2.0 → 1.4% |
| Vaihingen | 95.4 → 76.6% | 3.6 → 22.9% | 0.8 → 0.4% |
| UAVid | 85.1 → 72.0% | 3.7 → 8.3% | 10.3 → 18.3% |
| DLRSD | 60.6 → 46.8% | 19.0 → 33.1% | 8.8 → 10.4% |

Two routes: on Potsdam, Vaihingen and DLRSD the labelled classes take the pixels (competition at the argmax); on
LoveDA they are discarded. Which query's score moved (the never-labelled class's own score falling, or a labelled
class's rising) is not in the confusion matrices; it needs per-query scores (phase 0 below).

## 2. Proposed method: concept-scoped fine-tuning (working name)

SAM 3 runs its fusion encoder, decoder and heads once per class word, and our fine-tune leaves both encoders frozen.
So the adaptation can be **scoped to the words that were labelled**, at no extra cost:

1. **Scope.** Queries for labelled words use the fine-tuned weights; every other word uses the published weights.
   Guarantee, checkable bit for bit: a never-labelled word's score map is exactly the published one. This removes
   any loss caused by the word's own score drifting.
2. **Anchor.** On pixels the user did not label, a loss keeps the labelled words' fine-tuned scores at the published
   model's scores (only increases penalised, or a soft BCE to the published score), so a labelled class does not start
   firing on regions nobody labelled. This targets the competition route (Potsdam, Vaihingen, DLRSD).
3. **Calibration** as now: τ refitted for labelled classes, published τ for the others.

With every class labelled (the paper's main setting) there are no unlabelled pixels and no unlabelled words, so the
method equals FT there: it cannot lose the main result.

**Arms (equal labels, the same tiles, the U-unit protocol):** published, learned prompts (recorded), FT (recorded),
scope only, anchor only, scope + anchor, weight interpolation between published and fine-tuned weights (a known
baseline, WiSE-FT; to be read before citing), and a peeking bound (the best shift of labelled-class scores chosen with
the never-labelled labels, "calibrated stacking"; to be read before citing). Metrics: labelled, never-labelled and
land-cover mIoU (both metrics), and their harmonic mean (the generalized zero-shot convention; to be read before
citing).

## 3. Is it new?

**Update 25 Nov, after reading the full texts (`docs/PRIOR_ART_SCOPE.md`):** scope is NOT new. DitHub (NeurIPS 2025,
Sec. 4.3) selects class-specific modules by the class names in the query, and FC-CLIP (NeurIPS 2023, Eq. 7, Tab. 8)
mixes the trained and the frozen classifier with one weight for training classes and another for the rest; its
α = 0, β = 1 is scope. ZiRa (NeurIPS 2024) keeps zero-shot ability with an L1 penalty on an added branch's output and
measures it on another dataset (COCO); no class routing. What remains possible: the measurement of the routes, and
the anchor, only if a perfect anchor beats the best known remedy. Phase 0 (`prereg/predict_sam3ft_scope.md`) measures
that before anything is built. The status below is the earlier one, kept as written. **Round 2 (25 Nov, later):
`docs/NOVELTY_ROUND2.md`. No "never done before" task survived the search. It also flags that the never-labelled unit
gave the labelled words no negatives on never-labelled pixels.**

Earlier status (prior-art status, 25 Nov; abstracts only, full texts owed before any claim):

- No paper found that measures what fine-tuning SAM 3 does to never-labelled concepts (searches 25 Nov; SAM 3 papers
  seen: Blushtein-Livnon et al. 2512.15564 (RS, light fine-tuning, prompts), SAM3-I 2512.04585 (frozen base + module),
  POT-SAM3 (prompt tokens only), Xu et al. 2603.25945 (medical; compares tuning strategies, the abstract does not
  measure zero-shot retention)).
- Closest problem: keeping zero-shot ability while adapting an open-vocabulary **detector**: ZiRa (Deng et al.,
  NeurIPS 2024, arXiv 2403.01680; zero-interference loss + reparameterisation) and DitHub (Cappellino et al.,
  NeurIPS 2025, arXiv 2503.09271; a library of adaptation modules "fetched and merged as needed"; the abstract does not
  say whether modules are chosen by class name). **DitHub's full text must be read: if it routes by class name, the
  scope component is theirs and our novelty is the anchor, the segmentation setting and the measurement.**
- The anchor is related to background-shift handling in class-incremental segmentation (MiB, PLOP: pseudo-labels from
  the old model on unlabelled pixels). Here the old model is the zero-shot model and the classes are future words, not
  old ones.
- Likely novelty claim (if the full texts allow it): the measured trade-off for SAM 3 on five remote-sensing datasets,
  its mechanism, and a scoped adaptation that keeps never-labelled words exact and labelled words off unlabelled
  regions, under equal labels.

## 4. Closed results that bear on it (CLAUDE.md rule)

- Stage B (B3 and its reading): unseen-class changes under prompts were argmax competition. Supports the anchor.
- Unseen25 V2/V3 and fusion part U: near-synonyms collapse on UAVid (tree labelled, vegetation not). UAVid's
  never-labelled set contains vegetation: a risk for UAVid, not a prediction of failure overall.
- Specialist panel M3 (routing a class to a specialist loses): different condition. Those specialists were weaker
  than SAM 3 on their class; here the fine-tuned weights are far stronger on the labelled classes (table above,
  FT − P_U on them +6.65 to +17.98).
- Fewer than two closed results predict failure.

## 5. Plan, gates and cost (to be pre-registered; GPU after the current queue)

- **Phase 0, ceiling (~8 GPU-hours, under the one-day limit):** retrain FT on P3's U units (200 tiles, same tiles, seed
  and steps; weights kept), score per query with fine-tuned and published weights. Arms: FT, scope only, and the
  peeking bound. Gates: FT reproduces the recorded F6 within a pre-registered tolerance (GPU retrains drift, T10);
  never-labelled score maps under scope equal the published cache exactly; G-restore. **Stop rule:** if the peeking
  bound cannot recover at least half of FT's never-labelled loss while keeping at least 90% of its labelled gain, on
  at least 3 of the 4 datasets that lose, the method is not built.
- **Phase 1, the method (~8-10 h at 200 tiles, ~4 h at 25):** anchor and scope + anchor; anchor weight fixed in advance
  (1.0), a hindsight sweep on draw 0 only as a bound.
- **Phase 2 (~5 h):** 25 tiles (the paper's headline budget), and labels from one LoveDA region (review rule 9's
  cross-domain arm).
- Total about 20-25 GPU-hours if phase 0 passes.

## 6. Other options considered (ranked lower)

- **Equal annotation effort for fine-tuning**: points spread over many tiles against dense masks on few tiles. Fills
  the "tiles are not effort" weakness; our point budget (P4) found spread beats count for calibration. Prior art on
  point-supervised SAM in remote sensing exists (PointSAM, IEEE TGRS 2025; abstract seen in search only). Lower
  novelty; ~10-15 GPU-hours.
- **Cross-fitted thresholds for few-label fine-tuning**: in-sample τ is optimistic (DLRSD FTE: published τ above
  refitted on 3 of 3 draws, `results/sam3ft/P4_NOTE.md`; C12). A small statistical fix, better folded into the method
  above than sold alone.
- Not proposed, because closed results predict failure: meta-learning across datasets (combiner X1 ⛔, Stage 0 C2 ⛔),
  label-free tile selection (S4-S7 ⛔), label-free calibration (threshold law, Idea 1).
