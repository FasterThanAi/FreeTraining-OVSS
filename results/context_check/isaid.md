# iSAID context feasibility

Source: `/home/priyanshu/data/isaid_raw/ValidationData/val/Semantic_masks/images/images` · mmseg grid 896px, overlap 384 (stride 512) · windows [1408, 1792]

**458 source images → 11644 patches** (the converter's grid, replicated).

- source sizes: median 1705×1871, max 6759×13383
- 42 source images fit inside ONE patch (no context exists for them)
- unmapped mask colours: 0 px ✅

| window | patches with ≥ 25% real context in it | of which a full window fits | foreground share in those patches |
|---|---|---|---|
| 1408 | 11304 / 11644 (97.1%) | 10674 | 2.76% |
| 1792 | 11234 / 11644 (96.5%) | 10122 | 2.70% |

Foreground (non-background) share over all patches: **2.98%** (the 97.11% catch-all of `results/isaid/PREDICTION.md` is its complement).

## What is on disk

- converted patches (ann): 0 in `/home/priyanshu/SegEarth-OV-3/data/iSAID/ann_dir/val`
- converted patches (img): 0 in `/home/priyanshu/SegEarth-OV-3/data/iSAID/img_dir/val`
- DOTA val images: not given

## Verdict

⚠️ 97% of the evaluated patches have at least 25% real context inside a 1408 window, read from the source image. ⛔ But no DOTA images are on disk: download the DOTA-v1.0 val images before any run.

⚠️ Overlap: patches overlap by 384 px, so part of every "context" is pixels the benchmark already shows in a neighbouring patch. The context protocol still scores each patch on its own pixels only.
