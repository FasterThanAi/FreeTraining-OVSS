# Pre-registration: pricing a trained open-vocabulary segmenter (RSKT-Seg) against training-free SAM 3

**Written 7 Nov 2026, before RSKT-Seg has run on any of our tiles.** The commit hash is the timestamp. CPU self-tests
pass: `rskt_cache.py selftest` (Python 3.8 syntax, maps, merging, cache round trip through our readers) and
`rskt_price.py selftest` (scorecard logic, V0). `label_value.py`'s own self-test still passes with the new `--steps`
option.

## 1. Why

The audit prices published *training-free* steps in labelled calibration tiles. The 2026 literature also has
*trained* open-vocabulary remote-sensing segmenters:
- RSKT-Seg (AAAI 2026, OVRSISBench);
- GeoSeg-OV (arXiv 2608.10426), whose unseen-class IoU is about 19.6.

They are trained on one remote-sensing benchmark's labels and tested on others. Nobody has compared them with
training-free SAM 3 on the same tiles, the same ground truth and the same calibration draws, or priced the training in
the same unit.

**Question.** On benchmarks it was not trained on, is RSKT-Seg's training on another benchmark worth more than SAM 3
without labels, or than SAM 3 plus a handful of labelled tiles?

**Closed results that bear on it** (CLAUDE.md rule, 7 Nov):
- The SAM 3 backbone gap over the CLIP lineage exceeds 200 tiles everywhere. RSKT-Seg is CLIP-based (ViT-L/14@336),
  with remote-sensing CLIP and DINO guidance.
- Prices hold only for labels from the evaluated distribution (S2 ⛔), and calibration from another region or benchmark
  buys much less (Sec. `sec:bound`). RSKT-Seg's labels come from another benchmark (DLRSD).

Both predict that SAM 3 wins. That is a measurement worth having, not a reason to skip it: the trained model is a
different kind of pipeline that the audit has not priced.

## 2. Setup (fixed now)

**Model.** RSKT-Seg at its published setting.
- Repository: github.com/LiBingyu01/RSKT-Seg; the commit is recorded by `setup_rsktseg.sh`.
- Config `configs/vitl_336_DLRSD.yaml`, released DLRSD ViT-L weights. The README says these were re-trained after the
  originals were lost.
- Options from its `KEY_reproduce.sh` (`USE_ROTATE`, `USE_REMOTE_CLIP`, `USE_REMOTE_DINO` True, `NUM_LAYERS` 5) and its
  `eval.sh` (`SLIDING_WINDOW` False, `POOLING_SIZES` [1,1]).
- Its own test resize (shorter side 640, longer side at most 2560) and its own class-name files.
- It runs through its own `train_net.setup`, `Trainer.build_model`, `Trainer.build_test_loader` and detectron2's
  `inference_on_dataset`. We only add an evaluator that saves its output.
- **Deviations, all install-only, recorded before any run (7 Nov):**
  - detectron2 is built with CPU-only C++ ops, because the system nvcc cannot target torch's CUDA 11.8. The model runs
    on the GPU through PyTorch. G-env stops if this changed its numbers.
  - torch 2.3.0 (CUDA 11.8) comes from PyTorch's pip index, because conda's solver installed a CPU-only build. The
    versions are the README's.
  - The code loads `./pretrained/` (`third_party/clip.py`, the configs), although the README says `./pretrain`. The
    README's DINO Google Drive file is saved as `pretrained/RSIB.pth`, the name the configs load.

**Scores.**
- RSKT-Seg returns per-class sigmoid maps at the original image size. No threshold is published, so its published τ is
  0 (pure argmax).
- Channels are mapped by name onto the SegEarth-OV3 record's classes (`MAPS` in `rskt_cache.py`):
  - LoveDA: `no-data` merges into the catch-all by max, so its wins become catch-all predictions. The other seven map
    one to one.
  - Potsdam, Vaihingen: one to one, in the same order.
  - UAVid: `Moving car` and `Static car` merge into car by max; `Low vegetation` → vegetation; `Background clutter` →
    the catch-all.
- Merging by max leaves RSKT-Seg's argmax decision unchanged (self-test).

**Tiles and labels.**
- The SegEarth-OV3 fair-eval records' tiles for LoveDA, Potsdam, Vaihingen and UAVid, plus the calibration
  (train-split) tiles for Vaihingen and UAVid.
- The same cache stride. The ground truth is copied from the SAM 3 cache.
- DLRSD is **excluded**: it is RSKT-Seg's training set, and our DLRSD tiles overlap it.

**Protocol.**
- `fair_eval.py` with SegEarth-OV3's split rules on the same three draws (digests checked):
  - A: published setting;
  - B: per-class thresholds on 200 labelled tiles;
  - C: thresholds plus the per-class scale.
- `label_value.py --steps 'SegEarth-OV3:RSKT-Seg,RSKT-Seg:SegEarth-OV3'` gives both prices:
  - SAM 3 tiles needed to match RSKT-Seg's published mIoU;
  - RSKT-Seg tiles needed to match SAM 3's.
- Land-cover (real-class) mIoU throughout, full mIoU beside it.

**Seen and unseen classes.** A class is *seen* if its concept, by the strict map fixed for Stage 0
(`stage0_ceiling.CONCEPT`), is one of DLRSD's: building, car, grass, tree, water. Otherwise it is *unseen*: road and
impervious surface, barren, forest, agricultural, UAVid vegetation, human.

## 3. Gates (a failed gate stops; nothing is reported from it)

| gate | condition |
|---|---|
| SELF | both self-tests pass |
| G-env | RSKT-Seg's own model and evaluator on its own OVRSISBench LoveDA test set give mIoU ≥ 31.43 − 3.0 (README value; one-sided, since the weights were re-trained) |
| G-map | its class files list exactly the pre-registered prompts, and the reference caches list the record's classes |
| G-range | every score map lies in [0, 1] |
| G-gt | on every tile, the score grid has the reference ground truth's shape |
| G-stems | the RSKT-Seg cache holds exactly the reference cache's tiles (after UAVid's exclusion) |
| V0 / V1 / V2 | `fair_eval` draws reproduce SegEarth-OV3's digests; `label_value` reproduces both records' A and B, and finds identical tiles and ground truth |

## 4. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **T1** | training-free SAM 3 beats the trained RSKT-Seg at both published settings | SegEarth-OV3 A − RSKT-Seg A > 0 on ≥ 3 of 4 datasets |
| ⭐ **T2** | including on classes RSKT-Seg never trained on | over (dataset, unseen class) cells: mean SAM 3 − RSKT-Seg IoU (A) > 0, and positive on ≥ 2/3 of cells |
| T3 | RSKT-Seg's training shows where it was trained | SAM 3's lead is smaller on seen than on unseen classes |
| T4 | the order survives equal calibration | SegEarth-OV3 C − RSKT-Seg C > 0 on ≥ 3 of 4 |
| T5 | where RSKT-Seg leads, SAM 3 matches it with few labels | LEV(SegEarth-OV3 → RSKT-Seg) ≤ 200 on every dataset where RSKT-Seg leads at A (n/a if none) |

**Reported beside these, descriptive only:**
- LEV(RSKT-Seg → SegEarth-OV3);
- lever 1's gain for RSKT-Seg;
- full mIoU;
- the per-class table;
- G-env's value against the README;
- the share of pixels `no-data` wins on LoveDA;
- cost (s/tile and peak GPU memory, from `*_timing.json`).

**My expectation, stated so it can be wrong:** T1, T2 and T4 hold. T3 is a coin flip. T5 is not applicable.

## 5. Branches (fixed now)

| outcome | what follows |
|---|---|
| T1 ✅ T2 ✅ | Training on another benchmark's labels does not buy what SAM 3 has without them. One paragraph and a price row in the audit paper: the trained step and its price in tiles. |
| T1 ⛔ | RSKT-Seg leads on at least two benchmarks. Its lead is priced in SAM 3 calibration tiles (T5) and enters the price list as a trained step. |
| T1 ✅ T2 ⛔ | SAM 3 leads overall but not on unseen classes; reported with the per-class table. |
| any | The result enters the paper whatever it shows. No other checkpoint, backbone, vocabulary, resize or merge rule is tried after seeing it. |

## 6. Limits stated now

- **One trained method, one checkpoint**, re-trained by its authors after release. GeoSeg-OV is not run; its code was
  not checked.
- Each method uses **its own published vocabulary** (RSKT-Seg's class names, SegEarth-OV3's prompts). The comparison is
  between pipelines as published, as everywhere in the audit.
- Our LoveDA and UAVid tiles are those of the SAM 3 records, not OVRSISBench's test sets. The two numbers are not
  comparable to RSKT-Seg's README table, except through G-env.

## 7. Setup (workstation, once)

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs
bash scripts/setup_rsktseg.sh 2>&1 | tee ~/logs/setup_rsktseg.log      # last line must be RSKT-SETUP OK
```

Then by hand, using the README links:
- the DLRSD ViT-L weights;
- the `pretrained/` files the script lists;
- OVRSISBench's LoveDA test set into `~/RSKT-Seg/datasets/LoveDA/`.

## 8. Run

```bash
cd ~/FreeTraining-OVSS && conda activate segov3
python scripts/rskt_cache.py selftest | tail -n 1                       # RSKT-CACHE-SELFTEST PASS
python scripts/rskt_price.py selftest | tail -n 1                       # RSKT-PRICE-SELFTEST PASS
RSKT_WEIGHTS=/path/to/model_final.pth nohup bash scripts/run_rskt_price.sh > ~/logs/rskt.log 2>&1 &
sleep 3; tail -F ~/logs/rskt.log
```

## Amendment (12 Nov 2026, before any RSKT-Seg score on our tiles)

Setup only; no prediction, bar or gate is changed.
- The released OVRSISBench LoveDA archive ships labels in `masks_png2` with values 0–6 (Background … Agriculture);
  RSKT-Seg's `register_LoveDA.py` reads `masks_png` and lists eight classes with `no-data` first. A first G-env run
  with `masks_png` linked to `masks_png2` gave mIoU 5.01 (gate ≥ 28.43) and stopped: the labels were off by one.
- `datasets/LoveDA/masks_png` is now written from `masks_png2` with every value + 1, so that Background … Agriculture
  land on the loader's ids. G-env decides whether this is right: the run proceeds only if it reaches the gate.
