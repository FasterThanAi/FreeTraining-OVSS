# Pair-isolated deferral: cause of Q1 ⛔ and Q3 ⛔ (17 Dec 2026)

**Code check first.** Every gate passed: G-init, G-lambda0, G-restore exact on all 15 unit-draws; G-rep: the
recomputed P, LR, G, SLR and DLR equal the ceiling run's files exactly on 5 of 5 datasets (same weights, same scoring);
G-sup held on every tile (PI keeps every never-labelled decision of the zero-label model; e.g. LoveDA draw 0 8.1 M
pixels, DLRSD draw 0 2.3 M). The DLRSD crash was our code (sink index) and was fixed under clarification C1 before any
DLRSD result. No code fault remains.

**Cause (the rule's room, not the code).** PI differs from deferral only on pixels where the zero-label model does
**not** rank the never-labelled class first, yet ranks it above the class LoRA chose. Those pixels are few, and they
split both ways: PI − DLR on U is +0.47 (LoveDA), +0.11 (UAVid, DLRSD), −0.26 (Potsdam), −0.15 (Vaihingen), with
labelled classes unchanged (|PI − DLR| on Lab ≤ 0.29, Q2 ✅). The searched per-class mixture (PC*) stays above both,
so the room it found is not in the comparison rule PI changes: deferral already takes the never-labelled pixels the
zero-label model wins outright, and the remaining room lies in labelled classes' decisions (as the rule-K cause found).

**Consequence (pre-registered).** Deferral stays the recommended repair; competition isolation is closed for this
project; no second variant is tried on these units.
