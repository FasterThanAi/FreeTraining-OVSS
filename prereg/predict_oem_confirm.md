# Pre-registration: does the paper's advice hold on OpenEarthMap, a dataset it was not drawn from?

**Written 23 Dec 2026, before any run of it (the commit hash is the timestamp).** User's go-ahead 23 Dec ("Shall I start item 1? yes
properly"). The advice under test is the text of Sec. VI of `paper_equal/main.tex` at commit `57366d5`: with about 5 tiles adapt
SAM 3 and do not tune thresholds; with about 25 tiles train LoRA in every block on all the tiles; if classes stay unlabelled, let
the original model decide them (deferral). It was drawn from five datasets and is reported on the same five.

**What was already known here.** On OpenEarthMap at 25 tiles: P_A, P_C, L_B, SS, FS, FT and FTS (O1-O5, 6 Dec). **Never run here:** LoRA
at any budget, any unit with never-labelled classes, any fine-tune at 5 tiles. The tuned rule at 5 tiles (`P_C_5`) was
computed by Stage B on 5 Dec but never printed or read; it stays unread until the scorecard.

## 1. Design and why

| choice | why | alternative not taken, and its status |
|---|---|---|
| the recorded LoRA (r 16, α 16, lr 2e-4, 32 encoder blocks and after), fine-tune, tiles, draws, seeds and steps, through `scripts/oem_equal.py`'s registration | a confirmation must change the dataset only | a rate or rank for this dataset: untested, and would be tuning |
| LoRA and FT with a third of the classes never labelled, all **three** partitions (positions p mod 3) × **three** draws | every class is never labelled once; draws carry their own tiles and seeds | the five datasets' design (draw 0 × three executions): same cost, but one set of tiles |
| deferral exactly as recorded (`DX`: the zero-label model keeps every pixel it gives to a never-labelled class) | it is the advice | another repair: closed (anchor, negatives) |
| 5 tiles (LoRA and FT, three draws) last, and only if time remains | the advice at 5 tiles is weaker and vaguer | 200 tiles: ~2 h per model with evaluation, over the one-day limit; the advice there names two uses and picks none |
| no extra training seeds | 12 more units (~8 h) would pass one day of GPU; the three draws already use three seeds | reported as a limit |
| intervals: regions resampled, draws paired (as O1-O5) | 70-74 regions per draw: the largest number of independent places in the study | tile-level: too narrow |

Classes never labelled: p0 bareland, road, cropland; p1 grass, tree, building; p2 pavement, water.

**Closed results that could predict failure.** (1) Margins on OpenEarthMap are small: FTS − FT +0.36 was not resolved (O5 ⛔).
(2) LoRA did not beat the fine-tune on UAVid. (3) Deferral did not beat the adapted model on H in 3 of 15 cells (Q4 ⛔). (4) The zero-label model
is weak on bareland (13.8 IoU) and road (27.9), so there is less to lose in p0. None predicts the advice to fail as a whole.

## 2. Gates
- **G-old (CPU, first):** the wrapper recomputes O1-O5's estimates from the recorded units to 1e-9.
- Every gate of the unchanged code: G-init, G-restore, G-hook, G-loss, G-unit, G-sub, G-zero (exact), G-scope, G-px, G-gt.
- **G-same:** for each draw and partition, FT and LoRA units have the same tiles, classes and published arms, bit for bit.
- **G-rep:** the never-labelled code path with nothing ignored repeats the recorded FT(25), draw 0, within 2.0 points (limit above the
  1.19 of same-seed noise seen on DLRSD; a limit of 1.0 stopped a correct run on 3 Dec).
- **Memory:** smoke peak ≤ 15.5 GB. **Budget:** stop at 23 h; a block cut by the budget is reported as not run.

## 3. Predictions (land-cover mIoU, 25 tiles unless stated; "resolved" = 95 % region interval above 0)

| id | | prediction |
|---|---|---|
| A1 | ⭐ | LoRA beats the tuned rule: LR − P_C resolved |
| A2 | ⭐ | LoRA beats frozen fusion: LR − FS resolved |
| A3 | | LoRA beats the plain fine-tune: LR − FT resolved |
| A4 | | no recorded use is better than LoRA: for each of P_A, P_C, L_B, SS, FS, FT, FTS the interval of LR − X is not wholly below 0 |
| A5 | ⭐ | forgetting: adapted − zero-label (P) on the never-labelled classes is wholly below 0 in ≥ 2 of 3 partitions, for FT and for LoRA |
| A6 | ⭐ | deferral repairs it: with deferral the never-labelled classes are ≥ P − 1.0 in 6 of 6 cells |
| A7 | ⭐ | the whole advice pays when a third of the classes is unlabelled: LoRA with deferral − zero-label model on all land-cover classes resolved in 3 of 3 partitions, against both P_A and P |
| A8 | | deferral beats plain LoRA on H (harmonic mean of never-labelled and labelled mIoU), resolved in ≥ 2 of 3 partitions |
| A9 | | with 5 tiles, FT and LoRA both beat the tuned rule (resolved) |

**Consequences, fixed now.** A1, A2, A6 and A7 all hold: the paper says that its advice at 25 tiles was fixed first and then held on a sixth
dataset, with every number. A1 or A2 fails: "train LoRA" is limited to the five datasets and the sixth is reported next to it. A3 or A4
fails: the advice names the use that was better here. A5 fails: the forgetting claim is limited by dataset. A6 or A7 fails:
deferral is no longer called safe in general. No further recipe, rank, rate or repair is tried on these tiles.

## 4. Files
`scripts/oem_confirm.py` (`selftest`, `gold`, `run`, `card`), runner `scripts/run_oem_confirm.sh`, log `~/logs/oem_confirm.log`, units
`~/fable_outputs/oem_confirm/`, results `results/oem_confirm/`. Estimate: 27 units of 35-45 min, ~18-19 GPU-hours.

## Amendment A1 (23 Dec, after the memory stop at 18:34; no never-labelled score existed)
Cause and fix in `results/oem_confirm/OOM_CAUSE.md`: a graph held on a step without a labelled pixel (memory only; no computed value changes). Design,
predictions, gates and consequences are unchanged. Already printed in the log when this was written: the land-cover scores of LoRA (A1-A4) and G-rep
(+0.30, passed). Re-launch with the remaining budget: 20 h.

## Amendment A2 (24 Dec, after the stop at 07:05, before any 5-tile model was trained)
The 5-tile units stopped before training: their tile check reads Stage B's learned-words file at 5 tiles, which was never made here (only n25 was trained).
A fault of our setup; the smoke test covered 25 tiles only. The check now reads the 5 tiles from the record of the tuned rule at 5
tiles, the arm A9 compares with. Nothing else changes. All 18 never-labelled units had finished and their per-draw scores were printed in the log; no 5-tile
score existed. Budget left: 7 h of the 23.
