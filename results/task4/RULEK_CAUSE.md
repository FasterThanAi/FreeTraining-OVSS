# Rule K, first run (15-16 Dec): never-labelled unit invalid — our code fault (amendment A2)

**Symptom.** On the never-labelled unit (U25) rule K scored as plain LoRA (LoveDA H 40.99 = LR 40.99), far below
deferral (DLR), although the rule gives λ = 0 to every class without a labelled pixel, which makes it at least as
conservative as deferral on those classes.

**Cause (code).** `lora_mix.py` counted each class's pixels from the full ground truth of the 25 tiles. In U25 the
never-labelled classes are *ignored in training* but present in the ground truth, so they had non-zero counts and got
λ = 1. Stored `lam_K` for LoveDA draw 0: all seven classes 1.0 (U = [2, 5]). The rule as pre-registered ("a class with
no labelled pixel in the 25 tiles") was therefore not the rule that ran.

**Not affected.** The all-labelled unit (L25): no class is ignored, so counts and λ are as pre-registered (K2's
result stands). The ceiling arm PC* and every bar (gates G-ceil exact on 30 of 30).

**Fix.** `rule_k(cnt, nc, unlabelled=U)` sets the ignored classes' counts to 0 (and out of the total); a self-test
case reproduces the bug (a class with ground-truth pixels but ignored → must get λ = 0). The faulty U25 files are kept
in `~/fable_outputs/lora_mix/MXK_bug_A2/`, not scored. U25 is rescored on the same saved adapters after the LoRA budget
run (`scripts/run_rulek_a2.sh`). No rule, threshold, prediction or bar changed.

# Rerun under A2 (16 Dec 19:25-22:50): K1 ⛔ K2 ⛔ K3 ⛔ — cause of the failure (no code fault)

**Code check.** The fixed rule now runs as written: LoveDA draw 0 λ_K = [1, 1, 0, 1, 1, 0, 1] with U = [2, 5]; UAVid
[1, 1, 0, 1, 1, 0, 0.5]. G-ceil exact on 30 of 30. K now equals scope on LoRA (SLR) within 0.1-1.1 on every dataset,
which is what the rule implies when rare labelled classes are few.

**Cause (the rule's premise).** Rule K acts only on the classes without labels; the hindsight ceiling acts on
*labelled* classes as well. Ceiling λ* on LoveDA draw 0: [0, 1, 0, 1, 0.5, 0.5, 1] — the labelled catch-all gets
λ = 0 and a labelled class 0.5; UAVid the same pattern. The never-labelled classes lose pixels because the adapted
*labelled* classes claim them (Yan, Sec. 4.2); restoring the never-labelled words' own scores (λ = 0) does not stop
that, so K ≈ scope, far below deferral, which replaces the whole decision on uncertain pixels. M3's direction
(rare classes prefer low λ) was real but the wrong lever: the room is in the labelled classes next to the unlabelled
ones, which no label count identifies. Pre-registered consequence: per-class mixing stays a measured ceiling; no rule
is claimed, and no second rule is tried on these units.
