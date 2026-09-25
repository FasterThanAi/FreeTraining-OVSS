# Pre-registration — does the "opportunity" rule order lever 2's gain across datasets?

**Committed 25 Sep 2026, before the statistic has been computed on any dataset other than the two
it was read off (Potsdam, Vaihingen — `VAIHINGEN_RESULTS.md` §11).** The script that computes it
(`scripts/opportunity_rule.py`) is written *after* this file is pushed; `git log` is the timestamp.

## Why this needs a pre-registration

The rule was read off **two** datasets, and its one free choice — *which class is "starved"* —
was made **by hand** on both. This project has three times read a relation off a few points and
lost it: "the scale gain tracks argmax-lost mass" (withdrawn), "the levers substitute" (refuted
from power), "−0.30 mIoU per 1% of classifier error" (convex, withdrawn). So every choice is fixed
here, mechanically, before any new number is seen.

## ⚠️ What I already know, stated so it cannot be used silently

- The **outcome** on every cell is already known (below). This is therefore a test of whether a
  mechanically computed statistic *orders* known outcomes, not a blind prediction of them.
- I have seen the baseline per-class precision/recall tables for LoveDA (`WEEK1 §5`), UAVid
  (`UAVID §3`), Potsdam and Vaihingen (their results files). I have **not** computed any
  competitor share or competitor false-positive rate on LoveDA, UAVid or DLRSD.
- From those tables the primary rule's starved class is foreseeable on some cells, and I record
  what it will pick **now**: LoveDA `water` (P−R +34.8), UAVid **`human`** (+60.4, not `tree`),
  Potsdam `tree` (+54.7), Vaihingen `grass` (+28.5). DLRSD and UAVid-lowveg: not looked up.

## The cells, and the outcome variable

Six SAM 3 cells, all from `results/explainer/*.npz` (the workstation exports whose SELF-CHECKs
reproduced the recorded deployments):

| cell | outcome = lever-2 gain C − B on the evaluation tiles (from the export) |
|---|---|
| LoveDA | 49.03 − 47.66 = **+1.37** |
| Potsdam | 63.30 − 58.40 = **+4.90** |
| DLRSD | 44.45 − 39.09 = **+5.36** |
| UAVid (published vocabulary) | 63.55 − 57.91 = **+5.64** |
| UAVid (`low vegetation`) | 63.62 − 61.59 = **+2.03** |
| Vaihingen | 63.01 − 62.73 = **+0.28** |

**Outcome ordering (known): UAVid > DLRSD > Potsdam > UAVid-lowveg > LoveDA > Vaihingen.**

⛔ **Out of scope, stated rather than dropped:** ConInfer-LoveDA (−0.10) and ConInfer-Potsdam
(+1.77). Their confusion structure is not in the exports; they are to be added only through the
same script, unchanged, if their histograms are exported later.

⚠️ The predictor is computed on the **calibration** tiles (UAVid/Vaihingen: the train split) and
the outcome on the disjoint **evaluation** tiles, so the two never share a pixel.

## The rule, fixed

All quantities at the **baseline** (w = 1, the published τ), from the `(gt, pred, score-bin)`
histogram of the calibration tiles.

1. **Kept prediction.** A pixel with argmax `p` is *kept as p* if its score ≥ the published τ, or
   if `p` is the catch-all (which has no threshold). Otherwise it is *discarded* — lever 1's mass,
   and **excluded** from every competitor share below.
2. **Starved class (primary, mechanical).** Among the real classes (catch-all excluded), the one
   with the **largest precision − recall gap** at the baseline. Ties → the class with more pixels.
   ⛔ No per-dataset choice.
3. **Competitor share.** For the starved class `c` and each other class `p` (the catch-all
   **included** as a competitor when it wins the argmax): `share(c→p)` = pixels with gt = c kept
   as p, divided by all gt = c pixels.
4. **Competitor error.** `err(p)` = 1 − precision of `p` at the baseline (kept predictions only).
5. **Opportunity (primary): top-1.** `O = 100 · share(c→p*) · err(p*)`, with `p*` the competitor
   holding the largest share.

**Pre-registered secondary variants, reported beside the primary whatever they show:**

- **S — summed:** same starved class, `O_sum = 100 · Σ_p share(c→p) · err(p)`.
- **W — class-free, pixel-weighted:** no starved class at all. `O_W = 100 · Σ_c π_c · Σ_{p≠c}
  share(c→p) · err(p)`, with `π_c` the real class's pixel share. This removes the hand choice
  entirely and is the variant I expect to be most honest.

## Predictions

| | prediction | branch if it fails |
|---|---|---|
| **O1** | primary `O` ranks the six cells like the outcome: Spearman **ρ ≥ 0.80** (exact p over 720 orderings reported) | the primary rule does not generalise; report it |
| **O2** ⭐ | ⛔ **I expect O1 to FAIL, on UAVid**: P−R picks `human` (0.19% of pixels), whose competitors are not where UAVid's gain is (`tree`/`vegetation`, 96%). | if O1 holds anyway, say the prediction was wrong |
| **O3** | variant **W** ranks the cells with **ρ ≥ 0.80** | the class-free statistic does not order lever 2 either |
| **O4** | the **LoveDA check**: whichever variants pass, LoveDA sits in the **bottom half**. `barren` (precision 51.5%) is not starved (P−R ≈ −2.4) and holds little of the starved class, so it cannot inflate LoveDA | if LoveDA ranks in the top half, the rule fails its first stated test case |
| **O5** | UAVid-lowveg ranks **below** UAVid under W — the one-word fix removed most of the argmax competition | if not, W is insensitive to the change it should see |

**Closure.** If O1 and O3 both fail, the opportunity rule is **not** a result and is reported as a
two-point observation that did not extend. ⛔ No third variant is tried afterwards.

⚠️ **Six points.** Even a pass is an ordering on six cells from one backbone, not a law. The
minimum exact two-sided p for ρ = 1.0 at n = 6 is 2/720 = 0.003; ρ = 0.83 is p ≈ 0.06.
