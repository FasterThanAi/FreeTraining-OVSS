# Cross-dataset student on LoveDA — zero LoveDA labels

Sources: potsdam (2015 tiles), vaihingen (742 tiles), dlrsd (2100 tiles), uavid (270 tiles); scale `native`, balance `dataset`, segformer-b2, 4000 iterations, seeds [0, 1]. Target: 1669 LoveDA tiles at the published τ 0.5.

| arm | LoveDA labels used | full mIoU | land cover | Δ land cover vs A |
|---|---|---|---|---|
| A — SAM 3 as published | none | 47.37 | 47.68 (seeds 47.68, 47.68) | +0.00 |
| SS — student alone | none | 18.63 | 19.62 (seeds 18.22, 21.02) | -28.06 |
| FZ — SAM 3 + student | none (α = 1.0, fixed in advance) | 43.63 | 43.42 (seeds 42.80, 44.04) | -4.26 |
| FO — SAM 3 + student, oracle α | ⛔ yes — α picked on LoveDA (a ceiling) | 47.37 | 47.68 (seeds 47.68, 47.68) | +0.00 |

Per class IoU (mean over seeds):

| class | in how many sources | A | SS | FZ | FO |
|---|---|---|---|---|---|
| background | 4 | 45.51 | 12.71 | 44.88 | 45.51 |
| building | 4 | 63.80 | 23.02 | 63.70 | 63.80 |
| road | 4 | 53.88 | 20.92 | 53.76 | 53.88 |
| water | 1 | 51.41 | 26.75 | 43.09 | 51.41 |
| barren | 1 | 35.76 | 14.23 | 33.16 | 35.76 |
| forest | 4 | 33.75 | 21.51 | 36.37 | 33.75 |
| agricultural | 1 | 47.48 | 11.29 | 30.41 | 47.48 |

Oracle α per seed: [0.0, 0.0].
Reference, NOT comparable tiles: with 200 LoveDA labels the in-domain SegFormer student scored 60.84 alone and 61.68 fused (land cover, 6-run means, STUDENT_RESULTS).
