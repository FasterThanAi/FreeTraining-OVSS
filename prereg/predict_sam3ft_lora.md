# Pre-registration: low-rank adaptation (LoRA) of SAM 3 at 25 tiles, against the full fine-tune

**Written 4 Dec 2026, before any LoRA code or unit exists.** The commit hash is the timestamp. User's request 4 Dec
("do all fixes from 1 to 7", item 3a; GPU queue approved 4 Dec; `docs/SUBMISSION_PLAN.md` step 2). Runs after FTES
(`prereg/predict_sam3ft_ftes.md`) releases the GPU.

## 1. Why

The equal-label paper adapts SAM 3 by fully training its 40.5M parameters after the encoders (FT), or also the top
8 ViT blocks (FTE). A reviewer will ask for the standard parameter-efficient alternative, LoRA (Hu et al., 2022). It
matters for two claims. First, "adapt the model itself" should not rest on one way of adapting. Second, LoRA is
reported to forget less than full fine-tuning (Biderman et al., "LoRA Learns Less and Forgets Less", TMLR 2024; to
be read before it is cited). That bears directly on the paper's cost to never-labelled classes.

| choice | why | alternative not taken, and its status |
|---|---|---|
| adapter: y = W x + (α/r) B A x, r = 16, α = 16, A Kaiming-uniform (seed 7000 + draw), B = 0; base weights frozen | the common LoRA form; B = 0 makes the untrained model exactly the published one (G-init/G-restore exact) | other ranks: one rank, fixed now (argued); rank sweeps would be a method search on the evaluation tiles |
| attached as forward hooks on nn.Linear modules, so no parameter is renamed and attention modules that read `.weight` directly are not silently skipped; gate G-hook lists every adapted module that fires | wrapping modules renames base weights and breaks `nn.MultiheadAttention.out_proj`, whose weight is read directly | – |
| where: every nn.Linear in the 32 vision-trunk blocks (`attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2`) and every nn.Linear inside FT's trained modules (`transformer`, `segmentation_head`, `dot_prod_scoring`, `geometry_encoder`) whose forward is called in a training step; the text encoder and all convolutions frozen | LoRA's usual place (attention and MLP projections) over the whole image path, so it can adapt what FT cannot reach (the encoder) | LoRA on the text encoder: FT does not train it either (one change less) |
| optimiser: AdamW, lr 2e-4 for all adapter weights, weight decay 0, FT's schedule (`sched`), clip 0.1, 250 steps, FT(25)'s tiles, order and seed | LoRA's usual learning rate is about 10× a full fine-tune's (8e-5 here); everything else as FT, so LR − FT is the adaptation form | – |
| hindsight learning rates on draw 0, all five datasets: ×0.25 and ×4 (5e-5, 8e-4), as FT's hindsight check | a reviewer can ask whether LoRA lost because of its learning rate | more rates: not run |
| units: L25 (all classes labelled, scored as FT: τ refitted on the 25 tiles, EV300) and LU25 (the anchor25 never-labelled unit: FT(25)'s tiles with a fixed third of the classes ignored; scored as anchor25's FT arm: X, SX, DX, E, CSf) | L25 answers "LoRA vs FT"; LU25 answers "does LoRA forget less" on the unit where FT's cost was measured | LoRA at 200 tiles: not run (budget) |
| memory: the trunk is trained through LoRA, so activations of all 32 blocks are kept. If the smoke step runs out of memory or peaks above 15.5 GB, the run stops before any scored unit, and an amendment adds activation checkpointing (same arithmetic) | FTE with 8 blocks peaked at 8.6 GB; 32 blocks are estimated at about 12 GB (argued) | – |

## 2. Closed results that could predict failure

1. **FTE − FT > 0 on 5 of 5** (F7): adapting the encoder helps here, and LoRA adapts all 32 blocks. This predicts LoRA
   could match or beat FT, so L1 might fail.
2. **Learned words (8k parameters per word) lose to FT by large margins at 25 tiles** (`SCORECARD.md`): few-parameter
   adaptation was weaker here. This predicts L1 holds.
3. **Never-labelled classes go to the catch-all on LoveDA and UAVid** (`results/yan_sc/FAIL_CAUSE.md`): the loss is
   partly a threshold effect, which LoRA does not change by construction. This predicts L2 may hold on Vaihingen and
   DLRSD (where pixels go to labelled classes) and not elsewhere.
One closed result points each way on L1. The run answers a reviewer's standard request, so it is run.

## 3. Gates (hard stops)

- **G-self:** `sam3ft_lora.py selftest`. Hook arithmetic equals an explicit (W + (α/r) B A) x on toys; B = 0 gives the
  base output bit for bit; restore returns B to 0; parameter groups hold only adapter weights; the patched training
  loop differs from `train_ft` only in the gradient-gate's module list (the source substitution is checked to apply
  exactly once).
- **G-init / G-restore:** published outputs reproduced exactly with the adapters attached at B = 0, before training
  and after each restore.
- **G-hook:** every attached adapter fires in the first training step; a module that is attached but never called
  stops the run.
- **G-grad:** a finite, nonzero gradient reaches the trunk and transformer adapters on the first labelled step.
- **G-unit / G-sub / G-zero / G-px / G-scope:** as in the FT(25) and anchor25 scripts (tiles, order, seed, published
  decisions, per-pixel route), unchanged code paths.
- **G-loss:** the training loss falls. **Budget:** the runner stops at 22 h.

## 4. Predictions (land-cover mIoU unless stated; mean of three draws; 95 % scene-bootstrap interval, draw-paired)

| id | | prediction |
|---|---|---|
| L1 | ⭐ | with all classes labelled, the full fine-tune beats LoRA: FT − LR > 0 with interval > 0 on ≥ 3 of 5 |
| L2 | | LoRA forgets less: on the never-labelled unit, LU − FT_U25 on never-labelled mIoU (U) > 0 with interval > 0 on ≥ 3 of the 4 datasets where FT_U25 loses (LoveDA, Vaihingen, UAVid, DLRSD) |
| L3 | | LoRA is the better trade-off there: LU − FT_U25 on H > 0 with interval > 0 on ≥ 3 of those 4 |
| L4 | | the learning rate does not decide L1: on draw 0, FT − (the best of LoRA's three rates, chosen with hindsight) has the same sign as FT − LR on ≥ 4 of 5 |

**Consequence, fixed now.** If L1 holds, the paper keeps the full fine-tune and reports LoRA as a measured
alternative. If L1 fails, the recommended single fine-tune becomes the one of FT, FTE and LR with the highest mean on
the most datasets (a tie goes to fewer trained parameters), and the paper says that the fused arms were built on
FT/FTE, not on LoRA. L2 and L3 enter Sec. V-C as measured repairs whichever way they go.

## 5. Files

`scripts/sam3ft_lora.py` (adapters, patched loop, `selftest`, `run-n25` / `run-u25` wrappers around
`sam3_finetune.py train` and `sam3ft_anchor25.py run`, `card`), runner `scripts/run_sam3ft_lora.sh`, log
`~/logs/sam3ft_lora.log`, outputs `~/fable_outputs/sam3ft_lora/` (records are only read), results
`results/sam3ft/SCORECARD_lora.md`, `sam3ft_lora.json`.

## Amendment A0 (4 Dec 2026, before any LoRA run; written with the code)

The adapters are attached once per dataset process, when the model is loaded (`sb.GPU`), before the draw loop. A is
therefore drawn once with seed 7000, not 7000 + draw. It is the same initial A for every draw and unit of a dataset,
and B = 0 as stated. Restore returns B to 0 and A to that initial value, so every unit starts from the same adapters.
No prediction, bar or gate changes.
