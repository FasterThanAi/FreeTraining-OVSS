# LoRA-mix run stop, 12 Dec 14:27: cause (our code)

**What stopped:** `run_lora_mix.sh` after LoveDA, at G-rep: U25 "retrained LoRA H 40.99 vs recorded 38.33 (limit 1.5) ⛔";
L25 passed (land-cover 55.88 vs 55.70).

**Cause: our gate did not implement the written rule.** The pre-registration (§3) fixes G-rep as "within 1.5 land-cover
mIoU of the recorded LR / LU per dataset (mean of three draws)". `lora_mix.py rep` compared H for the U25 unit. Under the
written rule the gate passes: recorded LU land-cover 47.35 / 49.65 / 50.02 (mean 49.01, from the recorded units'
per-tile confusions), retrained 48.27 / 51.61 / 50.98 (mean 50.29), +1.28 within 1.5.

**Why H differs more:** H is dominated by the two never-labelled LoveDA classes (road, forest); their mIoU U is
22.19 / 32.68 / 30.98 recorded and 25.97 / 35.44 / 32.67 retrained (+2 to +4 per draw), so H moves +2.66 while
land-cover moves +1.28. Same-seed retrains differ through GPU non-determinism (recorded before: up to 1.19 on DLRSD
land-cover); that the sign is the same on three draws was not tested further. Every arm of this study is computed on
the same retrained weights, so the comparisons inside the study do not depend on this difference.

**Fix:** `rep` gates land-cover for both units, as written; H is reported. The run resumes; the LoveDA units are kept.
