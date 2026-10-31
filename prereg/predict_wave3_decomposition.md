# Pre-registration: wave 3 and the leaderboard decomposition — how much of a training-free OVRSS
# score is the method?

**Written 31 Oct 2026, before any wave-3 cache exists and before any code for it is written.** Committed
first; `git log` is the timestamp. Corrections after a result is seen go in dated amendments at the end.

## 1. The question

Every result so far in this project says that choices papers do not report move remote-sensing OVSS
scores as much as the methods do: the threshold and its label budget (no challenger keeps a land-cover
lead under equal calibration, 7 of 7 pairs scored so far: ProC-SAM3 and ConInfer on two datasets each, RSCLIP on three), the vocabulary (one word: +3.53 UAVid, +0.73 of
RSCLIP's +0.95 on LoveDA), the crop (+4.5 on Potsdam), the statistical unit (DEFF 3–8). Each was shown
separately. This experiment measures them **jointly, on one factorial grid**, so the paper can state one
number: the share of benchmark-score differences explained by the method versus by unreported choices.

Precedent for the genre: Oliver et al. (NeurIPS 2018), Musgrave et al. (ECCV 2020).

## 2. Methods (wave 3 adds four)

Checked 31 Oct 2026: all four are mmseg-1.x segmentors that write per-class softmax scores and apply a
`prob_thd`, so they enter the existing fair-eval / eqcal pipeline unchanged. None ships a
remote-sensing config; each is run with **SegEarth-OV's remote-sensing configs** (448 resize, 224/112
sliding window, its vocabulary, its per-dataset τ), the setting remote-sensing papers use when they
report these methods.

| method | venue | extra models | code |
|---|---|---|---|
| ProxyCLIP | ECCV 2024 | CLIP + a VFM proxy (DINO ViT-B/8 default, via torch.hub) | `mc-lan/ProxyCLIP` |
| ResCLIP | CVPR 2025 | CLIP only | `yvhangyang/ResCLIP` |
| Trident | ICCV 2025 | CLIP + DINO ViT-B/16 + SAM ViT-B | `YuHengsss/Trident` |
| CorrCLIP (v1) | ICCV 2025 | CLIP + DINO + SAM 2 masks | `zdk258/CorrCLIP` |

Commits are pinned at first clone and recorded in the amendment that opens the run. Defaults of each
repo's own base config are kept (its VFM, its attention settings); only the dataset settings and
vocabulary come from SegEarth-OV. ⛔ Excluded: SegEarth-OV-2 (its optical path is SegEarth-OV with a
choice of CLIP weights; included only as an amendment if a diff of its segmentor against SegEarth-OV's
shows a method change), ReAttnCLIP and DR-Seg (no code), ReSeg-CLIP (no configs, its vocabulary would be
ours), CAFe-DINO (trained).

**Rung A is the standardised remote-sensing decision**: argmax, then pixels whose winning score is
below τ go to the dataset's catch-all. ProxyCLIP, ResCLIP and Trident hard-code the discard to class 0;
on LoveDA that is the catch-all, on Potsdam/Vaihingen it is not, so their own `pred_sem_seg` is not the
rung-A decision there. The cache keeps the full score stack and rung A is computed from it. The cache's
rule check is therefore reported per dataset and is expected to fail exactly where class 0 is not the
catch-all — that failure is not a gate.

### Gates
- **W0** each method's rung A on all tiles, against the number remote-sensing papers report for it where
  one exists (ProxyCLIP, CorrCLIP: copied into `configs/fair/published.json` in a separate commit before
  any cache is read). Within ±1.5 = "reproduced"; otherwise reported as our run beside the published value.
- **W1** identical tiles and ground truth to the recorded SegEarth-OV run on every dataset (eqcal refuses
  otherwise).
- **W2** scores in [0, 1] (they are softmax outputs); a method writing `seg_logit` (CorrCLIP) is read
  under that key.

## 3. Wave-3 predictions (the audit question, as in waves 1–2)

Pairs: each wave-3 method against SegEarth-OV, the remote-sensing CLIP method it is compared with.
Datasets: LoveDA, Potsdam, Vaihingen (primary); UAVid, DLRSD (secondary). "Survives" = Δ ≥ +0.5
land cover with the 95% scene-unit interval above 0 (`prereg/predict_audit_wave2.md` §2).

- **T1** at rung A, each wave-3 method is **below** SegEarth-OV on ≥ 2 of 3 primary datasets (they are
  natural-image methods without SimFeatUp or the RS-tuned bias removal).
- **T2 ⭐** across the 4 methods × 3 primary datasets, at most 3 of 12 pairs have a wave-3 method ahead of
  SegEarth-OV with a surviving lead at rung C.
- **T3** the calibration gain C − A of every wave-3 method is ≥ +3.0 land cover on LoveDA (SegEarth-OV's
  own is +6.30; every CLIP method so far gained +6.3 to +9.7).

## 4. The decomposition (the headline)

### Design
Per dataset, a full factorial over:
- **M, method** — the CLIP family on identical tiles: MaskCLIP, SCLIP, GEM, ClearCLIP, NACLIP (SegEarth-OV's
  reimplementations, residual removed, as recorded), SegEarth-OV, RSCLIP, and the four wave-3 methods.
  **M_recent** = methods published 2024 or later: ClearCLIP, NACLIP, SegEarth-OV, ProxyCLIP, ResCLIP,
  Trident, CorrCLIP, RSCLIP.
- **V, vocabulary** — only vocabularies that *published papers already used* for that dataset, so no
  level is ours: LoveDA {SegEarth-OV, RSCLIP (`water,river`), SegEarth-OV3}, Potsdam {SegEarth-OV (=
  ConInfer), SegEarth-OV3}. Class order and catch-all identical across levels; a level that changes the
  label space is not used.
- **K, calibration** — rungs A (published τ), B (+ per-class τ), C (+ per-class scale), 200 tiles, the
  fair-eval draws, seeds 0–2.

Response: land-cover mIoU on each draw's evaluation tiles, mean of the three draws. Datasets: LoveDA and
Potsdam (the only two with ≥ 2 published vocabularies on identical label spaces). Cost: 11 methods × 3
extra vocabulary levels ≈ 33 CLIP caches, ~30–50 GPU hours; every other cell exists or comes from wave 3.

### Statistics (fixed now)
1. **Variance shares**: on the balanced M × V × K grid, sums of squares of each main effect and each
   interaction over the total (exact decomposition, no model fitting). Reported for all methods and for
   M_recent.
2. **Order robustness**: for every pair of M_recent methods, is their land-cover order the same in all
   V × K cells, *and* is the difference at the published cell (V = the dataset's SegEarth-OV vocabulary,
   K = A) resolved at the scene unit? The share of pairs that pass both is the **robust-claim rate**.
3. **Effect atlas** (descriptive): per dataset, the median |Δ| between consecutive M_recent methods at the
   published cell, against the median effect of changing V alone and of changing K alone.

### Predictions
- **D1 ⭐** among M_recent, on both datasets, share(M) < share(V) + share(K) + share(all interactions with M).
  *The method explains less of the score than the unreported choices around it.*
- **D2** share(M × V) + share(M × K) ≥ 10% on both datasets: hidden choices change the method ORDER, not
  only the level.
- **D3 ⭐** the robust-claim rate among M_recent pairs is ≤ 50% on both datasets.
- **D4** over all methods (MaskCLIP included), share(M) is the largest single main effect on both
  datasets — the old/new gap is large; the claim is about recent progress, not the lineage. (D4 failing
  would make D1 stronger and is reported either way.)

### Branches
| outcome | what is written |
|---|---|
| D1 and D3 hold | headline: "among training-free OVRSS methods since 2024, unreported choices explain more of a benchmark score than the method, and most published pairwise orders are not robust to them" |
| D1 holds, D3 fails | the choices move scores more than methods but rarely reorder recent methods: a reporting recommendation, not a ranking critique |
| D1 fails | recent methods differ by more than the hidden choices move them; reported as progress being real, consistent with the CLIP-lineage result (Kendall +0.81–1.00) |

## 5. What is not claimed
- Nothing about methods' natural-image results.
- The crop (context) and the batch are not factors here: only the SAM 3 pipelines and ConInfer have those
  arms, on Potsdam/Vaihingen. They stay as their own sections.
- SAM 3 pipelines are outside M (different backbone generation; the gap to CLIP is resolved everywhere).

## 6. Amendments
(none)
