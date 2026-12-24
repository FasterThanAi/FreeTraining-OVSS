# Pre-registration: does LoRA lead because it reaches the image encoder? (matched-layer control)

**Written 12 Dec 2026, before any run; approved by the user 12 Dec ("I recommend the matched-layer control ... do this
when GPU complete the previous task").** Review point 2 (Codex review, 12 Dec): LoRA differs from the plain fine-tune
(FT) both in placement (adapters inside the 32 ViT blocks of the image encoder) and in form (low rank). This run
separates them.

| choice | why | alternative not taken |
|---|---|---|
| LRA = LoRA exactly as recorded (r 16, α = r, lr 2e-4, same tiles, order, seed, steps, loop) with adapters **only on the modules FT trains after the encoders** (`LORA_PLACE=after`; no trunk adapters) | one change against LR (placement) and one against FT (low rank on the same layers) | LoRA on the trunk only: a second control, not run (cost) |
| 25 tiles, five datasets, three draws, EV300 (UAVid 70), scene bootstrap draw-paired; bars LR and FT from the records | the recommended budget | – |

**Closed results that bear on it.** FTE (top 8 ViT blocks also trained) beat FT on 5 of 5 (encoder adaptation helps),
which predicts P1 holds; Kazakov et al. find LoRA's update concentrated in the vision backbone on LoveDA (61.99 % of its
update energy), which also predicts P1.

**Gates:** self-tests; G-init / G-restore exact; G-hook (all attached adapters fire; trunk adapters = 0 by design);
G-loss; budget (shared runner, 22 h).

| id | | prediction |
|---|---|---|
| P1 | ⭐ | placement carries LoRA's lead: LR − LRA > 0 with interval > 0 on ≥ 3 of 5 |
| P2 | | low rank on the same layers changes little: the interval of LRA − FT contains 0 on ≥ 3 of 5 |

**Consequence.** P1 holds: the paper attributes LoRA's lead to adapting the image encoder (with FTE as a second
witness). P1 fails: the paper says the lead is not explained by placement, and the depth wording is removed.
Files: `scripts/group_b.py` (card, self-test), runner `scripts/run_group_b.sh`, outputs `~/fable_outputs/lora_place/`.

## Clarification C1 (12 Dec 2026, before any LRA result; found at the smoke test)

LoRA adapts linear layers only. The fine-tune's trained set also includes the vision neck's convolutions, which the
recorded LoRA never adapted either; LRA therefore has adapters on every linear layer of the fine-tune's modules after
the encoders and none in the image backbone (trunk or neck). With no backbone adapter, the training loop's check that a
gradient reaches the backbone is switched off in this mode only (`sam3ft_lora.py`, `PLACE_AFTER`); the check that the
transformer adapters receive gradients stays. Predictions and bars are unchanged.

