# Never-labelled classes across partitions: cause of Q4 ⛔ (21 Dec)

Q4 predicted DFT − FT on the land-cover classes H > 0 with interval > 0 on ≥ 4 of 5 datasets in each partition.
Counts per partition: 5, 4, 3. Not resolved: Potsdam partition 1 (+1.25 [−0.09, +2.84]), Potsdam partition 2
(+0.59 [−1.10, +2.59]), Vaihingen partition 2 (−1.03 [−2.99, +0.88]).

**Code checks (no fault found).** The run logged 162 exact G-init/G-restore lines (agreement 1.00000), 81 G-unit ✅
(the never-labelled set of each unit is the pre-registered partition), 40 LoRA G-hook lines with 0 inert adapters, and
no stop. Q1-Q3 come from the same arrays and pass.

**Cause: a wrong expectation.** Deferral can only add what fine-tuning took from the never-labelled classes. In the
three unresolved cells fine-tuning hardly damaged them: FT − P on U is Potsdam −1.53 (partition 1) and −2.31
(partition 2), Vaihingen +1.52 (partition 2, one held class, `low vegetation` index 2), against −6 to −28 elsewhere.
Across the 15 dataset-partition cells, FT's damage on U and deferral's gain on H have Spearman ρ = −0.94 (from the
card's table). The prediction assumed that fine-tuning damages the held classes in every partition; it does not when
the held-out class is one that the labelled classes do not absorb (descriptive; per-class rows in `SCORECARD.md`).

**Reading.** Q1 ✅ (fine-tuning harms never-labelled classes in 13 of 15 dataset-partition cells with interval < 0),
Q2 ✅ (LoRA harms them more), Q3 ✅ (deferral stays within 1.0 of the published setting on U in 15 of 15). Deferral's
benefit on H is large where fine-tuning does damage and absent where it does not. Draw 0 only, three executions.
