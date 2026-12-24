# Pre-registration: FSS-SAM3 geometry controls (WP FSS of docs/TGRS_PLAN.md)

**Written 17 Dec 2026, before any control output exists; the user's instruction 17 Dec.** Final review priority 5:
separate the effect of FSS-SAM3's canvas geometry from the effect of the support example; report the actual query
dimensions; "do not predict a small improvement".

## Geometry (from the code, `scripts/fss_sam3.py`)
FSS-SAM3's 1-shot canvas is 1008 × 1008, support on top (1008 × 604), the query resized into the lower 1008 × 404
strip (406,272 px) and mapped back. A LoveDA tile (1024 × 1024 = 1,048,576 px) is squeezed to 39 % of its height and
98 % of its width; Potsdam and Vaihingen tiles (512 × 512 = 262,144 px) and DLRSD (256 × 256) are enlarged in area;
UAVid frames are shrunk. The main text's "40 % of its resolution" is corrected accordingly.

## Arms (25 tiles, the recorded draws and evaluation tiles)
| arm | what | source |
|---|---|---|
| P_A | no support, native resolution (the published pipeline; the patched view without supports reproduces it, gate G-pub) | records |
| FSM | no support, the query alone resized to the canvas's 1008 × 404 strip and back | new, `--mode small`, draws 0-2 |
| FSA | FSS-SAM3 as run (support canvas, box prompt) | records (`~/fable_outputs/fss_sam3`) |
| FSE | every word on a canvas with a black support and no box (geometry of the canvas, no support content) | new, `--mode empty`, draw 0 only (descriptive) |

| choice | why | alternative not taken |
|---|---|---|
| FSM as the resolution control | it isolates the query's resampling with no other change | a taller canvas (does not keep the query size; review) |
| FSE draw 0 only, descriptive | an extra geometry control the review names as non-equivalent to plain inference; cost ~4× FSM | all draws (cost) |
| high-resolution or multi-shot supports | not run (review: only after geometry and memory are verified) | — |

## Gates
Self-test; G-pub before and after (patched view with no support = published); G-zero (published decisions equal the
recorded P_A on every evaluation tile); G-sub (tiles as recorded); smoke on two tiles in each mode.

## Predictions (land-cover; intervals draw-paired scene bootstrap)
| id | | prediction |
|---|---|---|
| F1 | ⭐ | where the canvas shrinks the query (LoveDA, UAVid): FSM − P_A < 0 with interval < 0 on both |
| F2 | | at matched geometry the support helps: FSA − FSM > 0 with interval > 0 on ≥ 3 of 5 |
| F3 | | descriptive: FSE − FSM on draw 0 (canvas context without support content) |

**Consequence.** The paper states the actual query dimensions and splits FSS-SAM3's result into a geometry effect
(FSM − P_A) and a support effect (FSA − FSM); the sentence "its weakness is not evidence against visual support" is
kept or changed by F2. Card `scripts/fss_controls.py`, runner `scripts/run_fss_controls.sh`, results
`results/fss_controls/`.
