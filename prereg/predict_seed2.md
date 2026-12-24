# Pre-registration: a second training seed for the leading 25-tile arms (draw 0)

**Written 12 Dec 2026, before any run; approved by the user 12 Dec.** Review point 2: intervals cover tiles, scenes
and draws, not training seeds; the LoRA-mix retrains showed that classes nobody labelled can move widely between two
same-seed runs (`results/lora_mix/GREP_VAIH_CAUSE.md`).

| choice | why | alternative not taken |
|---|---|---|
| arms LR (LoRA), FTS (fine-tune halves fused), FTES (deeper halves fused): the three arms that are best or tied at 25 tiles (`results/rank_ci/SUMMARY.md`) | the recommendation rests on them | all six arms: doubles the cost |
| draw 0 only, five datasets; second seed = the recorded seed + 1000 for every SAM 3 training run (tile order, initialisation, dropout); the fused arms' small networks keep their recorded seeds and are trained once per dataset and shared by FTS and FTES (identical seeds, `SAM3FT_STU_SHARE`) | the question is the adapted model's seed; sharing saves about 5 GPU hours | new network seeds too: not the question asked |
| bars: the recorded draw-0 runs of the same arms | – | – |

**Gates:** self-tests; G-init / G-restore exact; G-rep′ of the fused arms (published scores with the retrained
networks at Stage C's α within 1.0, as recorded); G-loss.

| id | | prediction |
|---|---|---|
| S1 | ⭐ | the draw-0 winner among LR, FTS, FTES is the same under both seeds on ≥ 4 of 5 datasets |
| S2 | | descriptive: seed 2 − seed 1 per arm and dataset (land-cover, scene interval), reported whatever happens |

**Consequence.** S1 holds: the ranking is stable to the training seed at draw 0 (stated with S2's sizes). S1 fails:
the paper states that the 25-tile ranking among these arms depends on the training seed, and the recommendation lists
them as equivalent. Files: `scripts/group_b.py`, `scripts/run_group_b.sh`, outputs `~/fable_outputs/seed2/`.
