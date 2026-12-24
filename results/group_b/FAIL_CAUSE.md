# Group B: causes of P2 ⛔ and S1 ⛔ (13 Dec runs)

**Code fault checked first.** Every gate passed: G-init / G-restore exact after every unit; G-hook (55 of 55 adapters
fired, no trunk adapter, by design); G-loss (loss falls on every unit, e.g. LoveDA 0.285 → 0.209); the fused seed-2 arms'
G-rep′ within 0.32 of Stage C. Smoke tests passed for both modes.

## P2 ⛔: LoRA on the fine-tune's layers (LRA) is far below the fine-tune (FT), −2.25 to −7.61 on 5 of 5

**Cause: the prediction compared unequal capacities (our design).** "The same layers" is not the same capacity:
- LRA trains 1.34M adapter weights; FT trains 40.5M parameters of the same modules.
- FT also trains the vision neck's convolutions, which LoRA (linear layers only) cannot adapt (clarification C1).

LRA underfits (LoveDA final training loss 0.209 against about 0.12 for full LoRA), and is below the zero-label model on
LoveDA (46.81 vs 47.72). So LRA − FT measures capacity plus the neck, not "low rank versus full". P2 is reported as
failed; no claim about low rank on matched layers is made.

**P1 is unaffected:** LR and LRA differ only in placement (same rank, α, learning rate, recipe, tiles, seeds), so
LR − LRA (+4.52 to +14.26, 5 of 5) isolates the image-encoder adapters.

## S1 ⛔: the draw-0 winner among LR, FTS, FTES changes with the training seed on 2 of 5 (Potsdam, DLRSD)

**Cause: the arms are closer than the seed noise (the approach, not the code).** On Potsdam the three arms differ by less
than 0.6 at seed 1 (79.23 / 79.26 / 79.76) while a seed change moves FTS by −1.82 and FTES by −1.01; on DLRSD a seed
change moves LoRA by −1.80. A ranking among arms whose gaps are smaller than the seed-to-seed change cannot be stable.
Seed effects reach 1.8 land-cover mIoU on single arms (draw 0).

**Consequence (pre-registered):** the paper lists LoRA, FTS and FTES as equivalent choices at 25 tiles, states the
seed-to-seed size, and keeps the resolved findings (adaptation beats every frozen use; P1: the encoder adapters carry
LoRA's lead over adapters after the encoders).
