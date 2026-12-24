# Pre-registration: second review round — unlabelled classes at 25 tiles, textual inversion with ten support tiles, ten annotation draws

Written 14 Nov 2026, before any network or token of these parts is trained. Branch `fable/research`. Answers the
second review of the revised draft (points 1, 2 and 4; point 3 is part K of `predict_fusion_ext.md`). Runs in the
same GPU queue as `prereg/predict_revision_gpu.md` (one job on the card at a time: a SegFormer-B2 network peaks at
7.3 GB and the card is already at 100% utilisation under its 70 W cap, so two jobs would not finish sooner).

Scripts: `scripts/unseen25.py` (part V), `scripts/heo_audit.py --k-max 10 --offload` (part T10),
`scripts/label_curve.py --unit draws` (part D). Results `results/unseen25/`, `results/label_curve/`.

## 1. Closed results that bear on this

- V: part U (200 tiles) U1 ✅ on 4 of 5, UAVid ⛔ through a near-synonym pair (tree labelled, vegetation not; 89% of
  tree pixels to vegetation). This predicts V4 (the failure is general for near-synonym pairs). Stage B's unseen unit
  (±1 IoU through argmax competition) predicts V1 holds. For V5 (the gated rule) no closed result applies; it is a
  second rule, named here, on new units (25 tiles; the near-synonym unit). Part U's 200-tile verdict is not revisited
  and no second rule is applied to part U's tiles.
- T10: Heo and Park report better scores with ten support masks than with five; Stage D's LoveDA result matched their
  paper. Predicts that textual inversion gains with ten (T3).
- D: the three recorded draws gave 15 of 15 dataset-draws positive; tile selection S1 (which 25 tiles are labelled
  matters, sd up to 2.43 on DLRSD) predicts larger spread with more draws.

## 2. Part V — classes never labelled at 25 tiles

Same pieces as part U (networks with the unlabelled classes' pixels ignored; the fit never sees them; afterwards
scale 1 and the published threshold), at 25 labelled tiles, three draws, Stage B's 300 evaluation tiles.
- Unit *third*: part U's unit (every third real class from the second).
- Unit *syn* (near-synonym), fixed by a rule computed before any training (`results/unseen25/plan.json`): on the
  labelled pools of the three draws, the zero-label model's confusion; the ordered pair (a, b) of real classes with
  the largest share of a's pixels given to b; b is never labelled, a (the *partner*) is. Result of the rule: LoveDA
  agricultural (partner barren, 20.3%), Potsdam grass (tree, 51.2%), Vaihingen tree (grass, 20.1%), UAVid vegetation
  (tree, 43.4%), DLRSD buildings (mobile home, 87.0%).
- Rules: reference (no network), neutral (part U's primary), plain, and **gated** (new, second rule): an unlabelled
  class keeps a pixel under the neutral rule only where the reference also gives it that class; elsewhere the pixel
  takes the fused decision over the labelled classes.
- Networks: seeds of Stage C at 25 tiles + 2000 (third) / + 3000 (syn).

Predictions (IoU differences against the reference):
- **V1 ⭐** third unit: neutral − reference ≥ −1.0 on the unlabelled classes, on ≥ 4 of 5.
- **V2** third unit: neutral − reference on the labelled classes ≥ +1.0 with interval above 0, on ≥ 4 of 5.
- **V3** third unit: land-cover neutral − reference > 0 with interval above 0, on ≥ 4 of 5.
- **V4 ⭐** syn unit: under the neutral rule the partner loses ≥ 5 IoU, on ≥ 3 of 5.
- **V5 ⭐** syn unit: under the gated rule both the partner and the held class are ≥ −1.0, on ≥ 4 of 5.
- **V6** third unit: gated land-cover ≥ neutral − 0.5, on ≥ 4 of 5.

Expectation: V1 ✅ (UAVid ⛔ again), V2 ✅, V3 ✅, V4 ✅, V5 ✅ narrowly, V6 ✅.
Branches: V1 ⛔ → the paper restricts the open-vocabulary claim at 25 tiles to labelled classes. V5 ✅ → the paper
recommends the gated rule, as a rule chosen after part U's failure and tested on new units; ⛔ → "label near-synonyms
together" stays the only recommendation.

## 3. Part T10 — textual inversion with ten support tiles per class

The authors' trainer keeps every encoded support image (eight dihedral variants each) and the negative pool on the
GPU; with ten support tiles this did not fit 16 GB. `--offload` keeps those encoded features in CPU memory and moves
each step's batch to the GPU where their code concatenates it (`cat_tree`). Values are copied, not changed.
- **Gate G-off:** with `--offload` and five support tiles (draw 0, 25 tiles), the land-cover of textual inversion is
  within 0.5 of the record on each of the three datasets (training is not bit-reproducible on the GPU).
- **Smoke:** ten support tiles, Vaihingen draw 0. If it does not fit even with offloading, part T10 stops and is
  reported as infeasible on this card (no other memory change is tried without an amendment).
- Runs: 25 labelled tiles (at 5 tiles a class has at most five candidates), LoveDA, Potsdam, Vaihingen, three draws,
  support seeds 0, 1, 2; scored on Stage B's 300 tiles. Part G2 (five support tiles, seeds 1 and 2) runs too.

Predictions (gain over its own zero-label score, land-cover):
- **T3** ten support tiles gain more than five (seed 0): TI10 − TI5 > 0 on ≥ 2 of 3.
- **T4 ⭐** fused gain − TI10 gain (three support seeds averaged) has its interval above 0 on ≥ 2 of 3.
- **T5** the margin of T4 is smaller than with five support tiles (R3d) on ≥ 2 of 3.
Expectation: T3 ✅, T4 ✅ (Vaihingen may fail), T5 ✅.
Branches: T4 ⛔ on a dataset → the paper says fusion and textual inversion are not distinguishable there at 25 tiles.

## 4. Part D — ten annotation draws at 25 tiles

Draws 3–9 of the audit's ten calibration draws (`results/calib_draws/*.json`; rebuilt with `fair_eval.draw_split`
and checked against the recorded digests, gate G-draw), with Stage B's rules for the 25-tile subset and the 300
evaluation tiles. Arms: published (P_A), tuned (Stage B's lever fit on these 25 tiles, own 40,000-pixel sample per
tile; gate G-fit: the same fit on the recorded sample reproduces draw 0's record at 200 tiles), network alone and fused
(Stage C's rule, halves and full network, seeds 6000 + …). UAVid's pool is the same 200 training frames in every
draw, so its draws differ in which 25 frames are labelled. Draws 0–2 enter as recorded by Stage C.

Predictions:
- **D1 ⭐** over ten draws, the two-level interval (draws, then scenes) of fused − tuned at 25 is above 0 on ≥ 4 of 5.
- **D2** fused > tuned on ≥ 45 of 50 dataset-draws.
- **D3** the ten-draw mean lies inside the three-draw scene interval on ≥ 4 of 5.
Expectation: D1 ✅, D2 ✅ (a few DLRSD or UAVid draws may be negative), D3 ✅.
Branch: D1 ⛔ → the 25-tile claim names the datasets where it does not hold over ten draws.

## 5. Gates (hard stops)

Self-tests (`UNSEEN25-SELFTEST PASS`, `LABEL-CURVE-SELFTEST PASS`, `HEO-AUDIT-SELFTEST PASS`); G-A and G-pix (part V);
G-off (T10); G-draw and G-fit (D). A failed gate stops its part; the queue continues with the next part, and the
failure is reported.

## 6. Cost and order

Measured training times (part K): 3.2–21.3 min per network. V ≈ 13 h, T10 ≈ 25 h (with gate and smoke), G2 ≈ 9 h,
D ≈ 22 h. Queue after part K: G3, V, T10 (gate, smoke, seeds 0–2), G2, D, then G1 (`predict_revision_gpu.md`).
Total with G1 ≈ 145 h.

## 7. Limits

Part V: one near-synonym class per dataset, chosen by a rule on the zero-label model; one network seed per half.
T10: offloading is a change to where tensors live, verified by the five-support gate, not a run of their code as
released. D: UAVid draws share one labelled pool; draws 3–9 use a fresh pixel sample for the tuned fit.

## Amendment A1 — part T10 re-opened (15 Nov 2026, after gate G-off failed; before any rerun or ten-tile run)

**What happened.** G-off: offloaded five-support textual inversion vs record, land-cover on Stage B's 300 tiles,
draw 0: LoveDA +0.33, Potsdam +0.71, Vaihingen +0.13; Potsdam is over the 0.5 limit, so the part stopped
(`results/label_curve/T10_GATE.md`). The user asked (15 Nov) to re-open T10 and to establish that a failure is not
caused by our code.

**Cause analysis done before this amendment (CPU, logs only).**
- Code: `offload_features()` patches only `TextualTrainer.encode_image` (result `.to('cpu')`) and `cat_tree`
  (concatenation, then `.to('cuda')`). The authors' trainer draws its randomness from `random.Random(0)` and a CPU
  `torch.Generator`, so no random stream depends on the tensor device. bfloat16 values are copied exactly. The
  negative pool (`ti.py`) also goes through `encode_image` and `cat_tree`. Token caches are tagged `_off`, so the
  offloaded run trained afresh.
- Logs: on all three datasets the pre-training support-fit lines (same support tiles, same features, same forward
  pass) are identical between the record and the offloaded run. Every class's final fit differs slightly on all three
  datasets (e.g. Potsdam `car` 0.632 vs 0.684, LoveDA `agricultural` 0.676 vs 0.717). The divergence starts in
  training, as GPU non-determinism in the backward pass would cause.
- Not yet known: how far a plain rerun (no offloading) moves from the record. That is measured first.

**N (noise, new).** Two plain reruns (no `--offload`, same support pick, support seed 0), draw 0, 25 tiles, five
support tiles, LoveDA, Potsdam and Vaihingen, written to separate output folders. ν = the largest |rerun − record|
in land-cover over the six reruns.

**G-off′ (revised gate, replaces G-off for T10).** Offloading passes on a dataset if |offloaded − record| ≤ max(0.5,
ν). The verdict of G-off stays ⛔ in the record; G-off′ is reported beside it.

**T10 runs whatever G-off′ says** (the user's instruction). Ten support tiles, `--offload`, three draws, support
seeds 0, 1, 2, as in §3. T3, T4 ⭐, T5 are scored as written. If G-off′ fails, every T10 verdict is printed with
"offloading not shown equivalent". Descriptive, not a prediction: at draw 0, ten offloaded minus five offloaded (the
same code path).

**If ten support tiles do not fit even with offloading,** the stop is diagnosed (which tensor, which step) before
anything else is changed; any further memory change needs its own amendment.

**Order.** After the revision queue ends (ALL_DONE): textual inversion peaks at 11.2 GB and cannot share the 16 GB
card with the queue's jobs. Runner `scripts/run_t10_reopen.sh`; scoring `scripts/t10_diag.py`.

## Amendment A2 — T10 ten support tiles: steps split into chunks (20 Nov 2026, after the OOM; before any ten-tile result)

**What stopped.** After G-off′ passed (ν 1.66; offloaded − record +0.13 / +0.71 / +0.34), the first ten-tile run
(Vaihingen, support seed 0, draw 0) ran out of GPU memory at the first training step of the first class (19 Nov 08:48):
`torch.OutOfMemoryError` in SAM 3's pixel decoder (`maskformer_segmentation.py`, group norm), 13.58 GiB in use by the
process, 0.91 GiB free on a 15.57 GiB card (1.1 GiB held by the display). No ten-tile result exists.

**Cause (diagnosed before any change, as A1 requires).** Their training step sends every support variant plus the
step's negatives through SAM 3 as one batch with gradients (`_textual.py`, `train_class`: `_ground(cat_tree(bos))`):
5 + 2 = 7 images peaked at 11.2 GB; 10 + 2 = 12 do not fit. Our offloading (A1) moved only the *stored* features to
CPU memory; it never reduced this batch. A1's assumption that offloading makes ten tiles fit was a planning error of
ours, not a code fault; the pre-training support fit on all ten tiles (no gradients) ran.

**Change (memory only).** `scripts/heo_audit.py --chunk C` replaces `TextualTrainer.train_class` by their code with each
step's forward/backward split into chunks of at most C images, gradients summed. Their loss is a sum of per-sample
means (BCE, dice's per-sample mean, presence BCE, negative terms), so each chunk's terms are weighted by its share of
samples and the chunk losses sum to their loss exactly (`chunk_loss`). Random draws (variants, negatives), optimiser,
schedule, EMA, logging and fits are theirs, in their order. CPU self-test (float64, toy model): chunked gradient and
loss equal the one-batch step for k 10/5, negatives 2/0, chunks 1–12 (`HEO-AUDIT-SELFTEST PASS`).
- Ten-tile runs use C = 7, the recorded five-tile batch: no forward pass is larger than one already run.

**Gate G-chunk (GPU, before any ten-tile run; hard stop).** Five support tiles, `--offload --chunk 4` (forces 4 + 3),
draw 0, LoveDA, Potsdam, Vaihingen, in a separate folder: (1) at step 1 of every class the chunked loss is within
0.5% and the gradient within 2% (relative norm) of their one-batch step computed on the same inputs (`HEO_CHUNK_CHECK`);
(2) land-cover |chunked − record| ≤ max(0.5, ν) = 1.66 on 3 of 3. Scored by `scripts/t10_diag.py chunk`.

**Budget.** 27 training cells (3 datasets × 3 draws × 3 support seeds). The runner times the first dataset call
(Vaihingen, seed 0, three draws), projects the total from the recorded five-tile training times, and stops with
ASK_USER if it exceeds 24 GPU-hours (the user's rule). T3, T4 ⭐, T5 and the branches are unchanged.
Runner `scripts/run_t10_chunk.sh`, after the CPR-SAM3 audit.

**Budget approval (20 Nov 2026, before any ten-tile run).** The user approved the ten-tile runs beyond the 24 GPU-hour
rule ("i approve the ten-tile run"; projected ~25–28 h). The runner is relaunched with `MAX_H=30`; a projection above
30 h still stops and asks. Nothing else changes: gate G-chunk still runs first and is a hard stop.

## Amendment A3 — T10: cause of the G-chunk stop, gate G-chunk′ (21 Nov 2026, before any ten-tile run)

**Stop.** G-chunk (A2) stopped the runner on 21 Nov 17:21: step-1 relative gradient difference chunked vs one batch up
to 1.20e-01 (limit 2e-02) on 6 of 16 classes; losses within 7.6e-04 (limit 5e-03); outcome check (2) passed on 3 of 3
(chunked − record −0.17 / +0.38 / +0.23 against 1.66).

**Cause analysis (GPU diagnostic, `HEO_CHUNK_DIAG`, no training; logs `ti_chunk_diag.txt`, `ti_chunk_diag_fp32.txt`).**
Same step-1 inputs, 16 classes. Their step runs SAM 3 under bf16 autocast, and SAM 3's model builder turns TF32 on.
- bf16: the one-batch step repeated differs by ~1e-3, in reversed order by ~1e-3; chunked by up to 1.2e-01.
- True fp32 (no autocast, TF32 off), sub-batch split in two: chunked vs one batch 1.6e-06 to 3.3e-04, losses equal to
  7 digits (repeat floor ~1e-06). The split is exact; the CPU float64 self-test said the same.
- Against the true-fp32 gradient, their own bf16 one-batch step is off by 0.3% to 12%; the chunked bf16 step by
  0.2% to 28% (worst LoveDA `forest`, 2 + 2 split).
- Reading: the difference is bf16/TF32 rounding that depends on batch shape. The A2 limit of 2% was set from a float64
  test and was below the error of their own bf16 step: a gate-design fault of ours, not a code fault.

**Gate G-chunk′ (replaces A2 part 1; fixed now, from the diagnostic, before any ten-tile result exists).**
(1′) true fp32, same inputs: chunked vs one-batch gradient within 1e-3 and loss within 1e-5 (relative) on all 16
classes; (2) unchanged: the chunked five-tile runs within max(0.5, ν) = 1.66 of the record on 3 of 3.
Scored by `scripts/t10_diag.py chunkcause`. Descriptive, reported with T10: bf16 errors against true fp32.

**Limitation stated with T10.** In bf16 a chunked step is not bit-equal to their one-batch step; the ten-tile runs
use C = 7 (12 images → 7 + 5), so their training numerics differ from an (impossible on 16 GB) one-batch run by
rounding of the size their own step already has. Everything else in A2 (C = 7, budget, approval up to 30 h, T3–T5)
is unchanged. Runner `scripts/run_t10_ten.sh`.
