# Pre-registration: a panel of released specialists added to untuned SAM 3

Written 12 Nov 2026, before any specialist of this panel is run on our tiles (the two checkpoints were downloaded
and their tensor names read; nothing was predicted). GPU, about 2–4 hours, after the RSKT-Seg run.
Script `scripts/specialist_panel.py`, runner `scripts/run_specialist_panel.sh`, results `results/specialist_panel/`.

## 1. Question (the guide's, 11 Nov)

With **no labelled tile**, run a released specialist for each class we can, integrate them with SAM 3 at its published
setting, and resolve conflicts without labels. Does the rule found on the tree model, **a specialist may add its
class but never remove SAM 3's**, hold on classes and models that did not choose it?

## 2. What I have seen

`results/conflict/SCORECARD.md`: for the tree model, add-only gave +0.42 / +8.44 / −0.04 / +3.36 / +0.48 over
published SAM 3 and removed Vaihingen's loss; its pre-registered bar failed (one dataset, not two). Add-only was
picked after seeing that table. Nothing from the models below has been seen.

## 3. Specialists (as released, nothing fine-tuned)

- **Land cover:** `IGNF/FLAIR-INC_rgb_15cl_resnet34-unet` (model card read in full; its paper, arXiv 2211.12979, is
  not read and is not cited as read). French aerial images at 0.2 m, RGB, 15 active classes, licence Etalab 2.0.
  Card: mIoU 59.0 on its own test set; building 78.6, water 84.6, herbaceous 51.9, agricultural 57.7, bare soil 60.6.
  The card warns against other resolutions, sensors and regions.
- **Road:** `Rafael990/unet-roads` (fAIr; card read in full). 0.3 m, roads as 6 m buffers of centre lines; card: IoU
  0.53–0.56 on held-out blocks of its own cities.
- **Tree:** the A1 maps (`restor/tcd-segformer-mit-b5`, 10 cm), unchanged.
- Fixed concept map: building ← FLAIR building; water ← water; field ← agricultural land + plowed land + vineyard;
  grass ← herbaceous vegetation; bare ← bare soil; road ← the road model; tree ← the A1 maps. FLAIR's coniferous +
  deciduous is scored alone as a second tree specialist and is in no panel.
- Each image is resampled to the model's training resolution (FLAIR 0.2 m, road 0.3 m). Vaihingen is infrared-red-
  green and is fed as it is: a stated mismatch. A specialist says "yes" at probability ≥ 0.5.
- Both U-Nets are rebuilt from torchvision with the checkpoints' parameter names and loaded strictly with
  tensors-only loading. Nothing is installed in any environment.

## 4. Rules (zero labels, nothing fitted)

- **P, add-only (primary):** if exactly one specialist says yes, the pixel gets its class. A "no" removes nothing.
  If two specialists say yes for different classes, SAM 3's decision stands.
- Q, quantile: confidences become percentiles among the dataset's unlabelled pixels; the highest-ranked "yes" wins
  against SAM 3's class if its percentile is higher, and always on catch-all pixels. No veto.
- O, override (reference; routing by class): as P, and a specialist's "no" removes its class from SAM 3's argmax.
- Panels: **NEW** = building, water, field, grass, bare soil, road (none chose the rule); ALL = NEW + tree.
- Base A = published SegEarth-OV3. C (200 labelled tiles) is shown for scale. Draw-0 evaluation tiles; land-cover and
  full mIoU; 95% scene bootstrap.

## 5. Closed results that predict failure, and what is different

1. The cross-dataset student (5,127 tiles, symmetric fusion) added nothing on LoveDA. **FLAIR is such a model.**
2. A0: a specialist loses unless it beats SAM 3 on the class; SAM 3's building IoU is 63–92.
3. Scores of different models are not comparable without labels.
Different: the rule is asymmetric (the conflict study found the "yes" reliable and the "no" not), the base is the
published setting, and P compares no scores across models. Result 1 is the reason the kill line demands safety.

## 6. Gates

SELF (both self-tests print PASS) · G-A, G-C within 0.005 of the record · G-grid · G-det · G-map (FLAIR's four
switched-off classes carry < 1% of the probability, else the class order is wrong) · G-tree (tree alone under
add-only reproduces the conflict scorecard within 0.01).

## 7. Predictions (bars fixed now; gains over A)

| | prediction | bar |
|---|---|---|
| M1 ⭐ kill line | NEW panel, add-only: ≥ +2.0 land-cover with interval above 0, and no dataset loses more than 1.0 in land-cover or full | ≥ 2 of 5 gain, 5 of 5 safe |
| M2 | when a new-class specialist says yes against another SAM 3 class, it is right more often than SAM 3 | ≥ 60% of dataset-class cells with ≥ 10,000 such pixels |
| M3 | add-only ≥ override (NEW panel) | ≥ 4 of 5 |
| M4 | ALL panel, add-only: ≥ +2.0 with interval above 0, safe on all | ≥ 3 of 5 |
| M5 | ALL panel, quantile: no dataset loses more than 1.0 | 5 of 5 |
| M6 | ALL panel, add-only ≥ tuned SAM 3 (C) | ≥ 1 of 5 |

**Expectation:** M1 fails, most likely on safety: a land-cover model trained on French images will be confidently
wrong somewhere (LoveDA or UAVid), and building rarely beats SAM 3. M2 fails (below 60%). M3 holds. M4 fails.
M5 is a coin flip. M6 holds (Potsdam, through the tree model).

## 8. Branches

- **M1 ✅:** "specialists add, never veto" is a method candidate. Next: full prior-art reading (routing and
  orchestration, expert fusion, label-free model selection), a second specialist per class, cost table, and the
  label curve against it.
- **M1 ⛔, M2 ✅:** the asymmetry is real but not enough; reported as the conflict study, no method claim.
- **M1 ⛔, M2 ⛔:** the tree result does not carry over. Reported as such; no further rule is tried on these tiles.

## 9. Limits

One land-cover model stands in for five class specialists, so its channels are not independent models. One draw.
Label definitions differ (FLAIR "herbaceous" vs our "grass"; "agricultural land" vs LoveDA "agricultural"). The road
model paints fixed-width roads. Percentiles for Q use the evaluated tiles' pixels (no labels).
