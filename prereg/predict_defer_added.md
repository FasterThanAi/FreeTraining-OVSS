# Pre-registration: never-labelled pixels added by deferral (descriptive)

**Written 19 Dec 2026, before computing; the user's request 19 Dec ("run the N_add diagnostic now").** From the
external note "Which map edits can we trust?" (19 Dec): deferral is `where(P ∈ U, P, scope)`, so its never-labelled
masks contain the frozen ones ({P = u} ⊆ {D = u}) and scope can add pixels. Descriptive only; no prediction, no bar.

For each never-labelled class u of the U25 unit (retrained LoRA cohort, `~/fable_outputs/lora_mix/MX_U25_<ds>_d<k>.npz`,
arms P and DLR, per-tile confusions with truth on rows, labelled pixels on the scoring grid):
- N_add = Σ_i (C^DLR_iu − C^P_iu)   (pixels deferral adds to u)
- T_add = C^DLR_uu − C^P_uu         (of which truly u)
- share = N_add / Σ_i C^DLR_iu      (= the Jaccard distance between the nested frozen and deferral masks)
- precision of the added pixels T_add / N_add, and the IoU change of u.
**Check (hard):** nesting implies every column difference C^DLR_iu − C^P_iu ≥ 0 on every tile; a negative entry
stops the analysis (the nesting assumption or the records would be wrong). Script `scripts/defer_added.py` (self-test);
results `results/defer_added/`.
