# Pre-registration: cross-tile attention for SAM 3, training-free

**Written 6 Nov 2026, before `scripts/xtile_attn.py run` has touched a GPU.** The commit hash is the timestamp.
The CPU self-test (`xtile_attn.py selftest --sam3-root <SegEarth-OV-3>`, run on the vendored `sam3/` copy) passes:
G-rope 0.0, G0 bit-identical, E1–E5 (duplicated keys leave each block and the whole encoder unchanged, a −1e4 bias
is a no-op, real neighbours change the output, the patched block equals attention computed by hand), band selection
exact, an overlapping edge neighbour keeps only its part outside the tile.

## 1. Why

Measured in this project (`SPILLOVER_RESULTS.md` §12, `CONTEXT_PADDING_RESULTS.md`):

| SAM 3, real-class mIoU | Potsdam | Vaihingen | LoveDA (2048 window) |
|---|---|---|---|
| c − a (real window vs tile alone) | +5.05 | +3.51 | +0.67 n.s. |
| c − f (real neighbourhood vs flat surround, same scale) | +4.44 *(full)* | +3.40 *(full)* | **+2.19** [+0.94, +3.44] |
| f − a (the window's scale cost alone) | −0.23 *(full)* | −0.60 *(full)* | **−1.52** [−2.34, −0.71] |

The neighbourhood carries information on all three datasets, but bringing it in by enlarging the input shrinks the
tile. On LoveDA, whose 1024 tiles already fill SAM 3's 1008 input, the scale cost cancels the content gain, and the
full metric loses 2.26 (the catch-all). The presence swap (`CONTEXT_PADDING_RESULTS.md` §11) showed the gain needs the
dense evidence and the gate to see the same scene, so context must enter the image encoder, not the gate.

**Question.** Can the neighbourhood enter the encoder **without** changing the tile's scale?

## 2. The mechanism (no weights change, no labels, no training)

- The tile is encoded alone, at its published scale (one 1008² input, 72×72 tokens), exactly as published.
- In SAM 3's four **global**-attention ViT blocks (7, 15, 23, 31), the tile's tokens additionally attend to keys and
  values computed **by the same block** from each neighbouring tile's own hidden state at that block (captured when
  the neighbour is encoded alone). The neighbour keys get 2-D RoPE at their true offsets on the map, in token units,
  with the block's own position scaling (1/3).
- Neighbour tokens: those within a **band of 36 tokens** of the tile (half a tile on each side: the same context a 2×
  window gives), outside the tile, without duplicates between neighbours. Up to 8 neighbours.
- The 28 windowed blocks, the presence head, the decoders and the decision rule see only the tile's own tokens.
  Only the tile's pixels are scored.

Implementation: monkeypatch of the global blocks' `attn.forward` (vendored `sam3/` untouched). With no context the
original forward runs, so arm a **is** the published pipeline.

## 3. Arms (every arm scored on the tile's own pixels, published config and threshold)

| arm | what the tile attends to in the global blocks | role |
|---|---|---|
| a | itself only | the published protocol |
| **k** | + its real neighbours, band 36 | ⭐ primary |
| k12 | + its real neighbours, band 12 | secondary: a shorter RoPE range (§6) |
| kf | + flat neighbours (each encoded as a tile of the source image's mean colour), band 36 | control: extra keys, no content |
| ke | + the neighbours of ONE tile from another source image (seeded, one donor per source image, as context_pad's arm e) | control: real content, wrong place |
| c | the real window (Potsdam, Vaihingen: 1024, recomputed here; LoveDA: the recorded 2048 run, merged by tile) | the comparison |

## 4. Data

- **Potsdam**: all 2016 val tiles, 14 source images (context_pad's boxes).
- **Vaihingen**: all 398 val tiles, 17 areas.
- **LoveDA**: the 1,236 val tiles with a full 3×3 val neighbourhood in the reassembled layout
  (`results/context_check/loveda_map.json`, `--eligible-window 2048`), context from val tiles only. Arms c and f are
  read from the recorded run `~/outputs/ctx_loveda_2048` (`prereg/predict_context_loveda.md`).

Metric: **real-class mIoU** (catch-all excluded), full mIoU beside it. Intervals: delete-one-group jackknife, t
interval; groups = source image (Potsdam 14, Vaihingen 17), 4×4-tile layout blocks (LoveDA), as recorded before.

## 5. Gates (a failed gate stops the dataset; nothing is reported from it)

| gate | condition |
|---|---|
| G-rope | our RoPE frequencies on the tile grid equal each global block's stored ones, max \|Δ\| ≤ 1e-4 |
| G-dup | on the first 5 tiles, giving each global block the tile's OWN states at its OWN positions (every key duplicated) leaves ≥ 99.5% of pixel decisions unchanged |
| G-ref | arm a reproduces the record: Potsdam full mIoU 57.87, Vaihingen 60.75 (all tiles), LoveDA real-class equals the recorded run's arm a on the same tiles, each within 0.05 |
| G-c | Potsdam/Vaihingen: our arm c reproduces context_pad's 62.07 / 63.54 within 0.05 |
| G | own-decision-rule recombination disagrees on ≤ 1e-4 of pixels |
| complete | every listed tile scored |

## 6. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **K1** | on LoveDA, where the window loses to resolution, cross-tile attention beats the tile alone | k − a > 0, CI > 0 |
| ⭐ **K2** | the gain is neighbour CONTENT, not extra keys | k − kf > 0, CI > 0, on ≥ 2 of 3 |
| K3 | it is the RIGHT neighbourhood | k − ke > 0, CI > 0, on ≥ 2 of 3 |
| K4 | it also helps where the window already helps | Potsdam AND Vaihingen k − a > 0, CI > 0 |
| K5 | on LoveDA it beats the 2048 window | k − c > 0, CI > 0 |
| K6 | on LoveDA it avoids the window's catch-all loss | full mIoU k − a > c − a (−2.26) |

**My expectation, stated so it can be wrong:** K2 holds on Potsdam (largest content gain); K4 holds but k − a is
well below c − a there (only 4 of 32 blocks see context, and the windowed blocks never do); K1 is a coin flip;
K5 fails. Risks named in advance:
1. **RoPE range.** Global blocks were trained on relative positions up to ~24 scaled units; band 36 asks for up to
   ~36 (1.5×), band 12 up to ~28 (1.15×). If k12 > k, extrapolation is the limit.
2. **Softmax dilution.** Neighbours add ~3× the tile's keys; attention mass moves off the tile's own tokens.
   kf measures this cost directly (kf − a).
3. **Distribution shift.** Block 31's output feeds the necks and heads trained on single-image features.

## 7. Branches (fixed now)

| outcome | what follows |
|---|---|
| K2 ⛔ | Neighbour content does not help beyond extra keys. **Training-free cross-tile attention is CLOSED**: no other band, block set, bias or temperature is tried. The trainable proposals must not assume this mechanism works. |
| K2 ✅ K1 ✅ | A training-free way to give SAM 3 the neighbourhood at native scale. Next, under its own pre-registration: the spillover hazard (misleading neighbours, as `SPILLOVER_RESULTS.md`), then the cost row. |
| K2 ✅ K1 ⛔ | Content enters but does not beat the tile alone on LoveDA. Reported as a mechanism result; the trainable version (a learned cross-tile adapter) is the next pre-registration. |
| any | k12 vs k is reported as the RoPE-range reading; no band is promoted after seeing it. |

Cost (review rule 5): `timing.json` per dataset records CUDA-synchronised s/tile per arm, neighbour-encode time and
peak GPU memory; reported whatever it shows.

## 8. What is not claimed

Attending across images by extending keys/values is not new in itself (cross-frame and shared attention are used in
video and image generation; the specific papers are to be checked before any writing). Lim et al. (IEEE Access 2026)
use cross-window context **inside** one CLIP benchmark image. What would be ours: neighbours from **outside** the
benchmark image (the orthophoto), injected into SAM 3's global blocks at the tile's own scale, with controls (kf, ke)
separating content from extra keys and from wrong context. Never write "first to use context across tiles".

**Amendment A1 (6 Nov, before any GPU run; prior art only, no setting, arm or bar changed).** A literature search
found the mechanism itself already published, training-free, for CLIP **inside one image**:
- GLA-CLIP (CVPR 2026, arXiv 2603.23030) uses a "Key-Value Extension": each sliding-window query attends to keys and
  values across the entire image. It also reports that attention stays locally biased even with extended keys.
- OV-Stitcher (CVPR Findings 2026, arXiv 2604.08110) uses "Stitch Attention", which joins sub-image features inside
  the encoder before attention.

So extending keys and values across windows is **not** a contribution here. What remains untested by them: SAM 3's
presence-gated pipeline; neighbours from **outside** the benchmark image; and the kf/ke controls. A result here is an
empirical finding at most, and the paper must cite both.

No setting, arm, band, gate or bar is changed after the run; a failed prediction is reported as failed.

## 9. Run (workstation)

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs
nohup bash scripts/run_xtile_attn.sh > ~/logs/xtile.log 2>&1 &
sleep 3; tail -F ~/logs/xtile.log
```
