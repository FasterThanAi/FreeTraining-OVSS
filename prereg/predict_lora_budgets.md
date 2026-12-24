# Pre-registration: LoRA at 5 and 200 labelled tiles

**Written 15 Dec 2026, before any run; approved by the user 15 Dec ("start 4 also").** Review point (Codex, 12 Dec):
the 25-tile recommendation rests on LoRA, which was run at 25 tiles only.

| choice | why | alternative not taken |
|---|---|---|
| LoRA exactly as recorded (r 16, α = r, lr 2e-4, adapters in the 32 ViT blocks and after the encoders) with the recorded fine-tune's tiles, steps and seed at each budget (L5: 250 steps; L200: 1000 steps) | one change against FT at each budget | a learning rate per budget: not tuned (as at 25) |
| five datasets, three draws, EV300, scene bootstrap draw-paired; bars FT(5), FT(200), FTS(200) from the records | the label curve of the paper | 50 and 100 tiles: not run (cost) |

**Closed results that bear on it:** at 25 tiles LR beat FT on 4 of 5 (L1 ⛔); at 5 tiles FT is the best use on 4 of 5
and every frozen use is fragile, and LoRA trains more weights in the encoder on 5 tiles (risk of overfitting); at 200
tiles FTS leads, and halving costs disappear (`FTFTh` at 200 ≈ 0).

| id | | prediction |
|---|---|---|
| C1 | ⭐ | at 200 tiles LoRA keeps its lead over the fine-tune: LR − FT > 0 with interval > 0 on ≥ 3 of 5 |
| C2 | | at 200 tiles the fused fine-tune stays ahead of LoRA: FTS − LR > 0 with interval > 0 on ≥ 3 of 5 |
| C3 | | at 5 tiles LoRA does no worse than the fine-tune: LR − FT ≥ −0.5 on ≥ 3 of 5 |

**Consequence.** The recommendation per budget is updated from these results by the same rule as before (best mean,
resolved vs tied stated). Gates as the LoRA run (G-init, G-hook, G-restore, G-loss). Budget stop 22 h.
Files: `scripts/sam3ft_lora.py` (units L5, L200), card `scripts/task4.py`, runner `scripts/run_task4.sh`,
outputs `~/fable_outputs/lora_budgets/`.
