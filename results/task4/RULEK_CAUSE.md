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
