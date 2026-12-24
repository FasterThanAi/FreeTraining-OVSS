# LoRA runner stop, 5 Dec 07:27: cause (our code)

**What stopped:** `run_sam3ft_lora.sh` at its last unit, DLRSD U25 (six classes never labelled), draw 0, with CUDA out
of memory in the image encoder's forward pass. Every other unit had finished (L25 on 5 of 5, hindsight learning rates on
5 of 5, U25 on 4 of 5). No result was written for the stopped unit; nothing recorded is affected.

**Reproduced:** the same command with all 25 calibration tiles and 60 steps stops the same way after step 12
(diagnostic in the session scratchpad, not kept).

**Cause, a fault in our training loop (`scripts/sam3_finetune.py:train_ft`):** when a training tile has no labelled
pixel left after the never-labelled classes are set to unlabelled, every query is skipped and no backward pass runs.
The step's graph then stays held until the variables are reassigned, which happens only after the next tile's forward
pass. For one step, two graphs are in memory. The plain fine-tune never hit this because its image encoder is frozen
(no encoder activations kept). LoRA trains adapters inside the encoder, so the held graph includes the encoder's
activations. DLRSD draw 0's first such tile is step 14 (CPU check: 10 such steps in draw 0, 20 in each of draws 1
and 2); the other U25 datasets ignore fewer classes.

**Fix (memory only):** on a step with no labelled pixel, the loop deletes the step's graph references before the next
forward. Nothing computed changes: the self-tests of `sam3_finetune`, `sam3ft_lora` and `sam3ft_anchor25` (whose loop
is checked bit for bit against `train_ft`) pass. On the GPU the 60 steps that failed now run, with a peak of 14.16 GB
allocated (process 14.72 GB of 15.57 GB; the desktop holds about 0.9 GB). The first 12 steps, which come before any
empty tile and so run unchanged code, differ only in the fourth decimal (mean BCE 0.15910 vs 0.15918): run-to-run
GPU noise in bf16 training, recorded before for same-seed retrains.

**Gate design, also ours:** the smoke check allowed a peak of up to 15.5 GB. That ignored the desktop's share of the
card and tested only the L25 path on LoveDA, so it could not catch this. Re-run: the runner skips finished units and
trains DLRSD U25 only.
