# Cross-dataset student on LoveDA — zero LoveDA labels

Sources: potsdam (2015 tiles), vaihingen (742 tiles), dlrsd (2100 tiles), uavid (270 tiles); scale `gsd`, balance `dataset`, segformer-b2, 4000 iterations, seeds [0, 1]. Target: 1669 LoveDA tiles at the published τ 0.5.

| arm | LoveDA labels used | full mIoU | land cover | Δ land cover vs A |
|---|---|---|---|---|
| A — SAM 3 as published | none | 47.37 | 47.68 (seeds 47.68, 47.68) | +0.00 |
| SS — student alone | none | 24.24 | 28.26 (seeds 28.13, 28.39) | -19.42 |
| FZ — SAM 3 + student | none (α = 1.0, fixed in advance) | 45.05 | 44.96 (seeds 44.65, 45.27) | -2.72 |
| FO — SAM 3 + student, oracle α | ⛔ yes — α picked on LoveDA (a ceiling) | 47.37 | 47.68 (seeds 47.68, 47.68) | +0.00 |

Per class IoU (mean over seeds):

| class | in how many sources | A | SS | FZ | FO |
|---|---|---|---|---|---|
| background | 4 | 45.51 | 0.12 | 45.61 | 45.51 |
| building | 4 | 63.80 | 49.35 | 63.61 | 63.80 |
| road | 4 | 53.88 | 26.91 | 53.64 | 53.88 |
| water | 1 | 51.41 | 36.35 | 53.55 | 51.41 |
| barren | 1 | 35.76 | 16.86 | 34.93 | 35.76 |
| forest | 4 | 33.75 | 21.57 | 36.44 | 33.75 |
| agricultural | 1 | 47.48 | 18.50 | 27.59 | 47.48 |

Oracle α per seed: [0.0, 0.0].
Reference, NOT comparable tiles: with 200 LoveDA labels the in-domain SegFormer student scored 60.84 alone and 61.68 fused (land cover, 6-run means, STUDENT_RESULTS).
