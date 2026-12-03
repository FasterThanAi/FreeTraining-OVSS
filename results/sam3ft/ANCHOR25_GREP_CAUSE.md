# Anchor25: the G-rep′ stop on DLRSD (3 Dec 2026)

**What stopped.** `scripts/run_sam3ft_anchor25.sh` (code `73ffab5`) stopped at G-rep′ on 3 Dec 10:17. G-rep′ (amendment A1): this script's training and scoring path with nothing ignored must reproduce the recorded FT(25) land-cover within 1.0, draw 0.

| dataset | this path | recorded FT(25) | Δ | gate |
|---|---|---|---|---|
| LoveDA | 54.02 | 54.35 | −0.32 | ✅ |
| Potsdam | 77.85 | 77.76 | +0.09 | ✅ |
| Vaihingen | 79.14 | 79.60 | −0.46 | ✅ |
| UAVid | 68.44 | 68.49 | −0.05 | ✅ |
| DLRSD | 42.16 | 43.19 | −1.03 | ⛔ |

(Source: `~/logs/sam3ft_anchor25.log`, `~/fable_outputs/sam3ft_anchor25/a25_R_*.txt`.) No FT_U25, N or A unit had run; no score of the experiment exists.

## Code review (before any GPU test)

- Training: arm R calls `sam3_finetune.train_ft` with `ignore=[]`, `skip=[]`, the same tiles in the same order, seed `sb_seed(0, 'n25')`, steps, learning rate and trained blocks as the recorded call (`sam3_finetune.py` line 381; G-unit checks these against the record's metadata). The CPU self-test checks this call equals `train_ft` of the n25 unit bit for bit.
- Scoring: τ refitted on all classes with `pc.fit` on the same 25 tiles (the recorded rule); evaluation decisions checked per pixel against the recorded histogram route (G-px); land-cover by the same `sb.land_of`.
- No difference found by reading.

## Evidence already in the records (read before the GPU tests)

Same-seed retrains of FT on DLRSD, same `train_ft`, by `sam3ft_pixels` (n = 5, 27 Nov; `results/sam3ft/px_log_dlrsd.txt`): land-cover −0.25, −0.78, −1.22 from the record (draws 0, 1, 2), with fitted τ differing by up to 0.2 per class. DLRSD's same-seed rerun spread already reached 1.22, above G-rep′'s 1.0. That evidence existed before launch and was not used to set the tolerance.

## Tests (written and committed before running; `scripts/run_anchor25_repdiag.sh`, ~45 min GPU)

1. **W-probe** (`scripts/anchor25_rep_diag.py`): the recorded FT(25) weights (`W_dlrsd_d0_n25.pt`; reloaded they gave 43.19 = record in `sam3ft_pixels`, G-W) through this script's unchanged R path, training replaced by loading. Reading fixed in advance:
   - within 0.30 of 43.19 → the calibration and scoring path is right;
   - otherwise → a fault in our scoring path; it is found and fixed before anything else.
2. **Same-seed retrain**, arm R, unchanged script, separate folder. Reading fixed in advance:
   - differs from 42.16 → training on the GPU is not deterministic; with test 1 passing, the −1.03 is rerun noise, and the tolerance 1.0 was below DLRSD's measured noise (a gate-design fault);
   - equals 42.16 → training is deterministic now, and the gap to the record is a change between 23 Nov and today; that is investigated before any re-open.

## Results (`~/logs/anchor25_repdiag.log`, 3 Dec 10:25-10:56)

| test | land-cover | vs record 43.19 | reading (fixed in advance) |
|---|---|---|---|
| 1. W-probe: recorded weights, this script's scoring | 43.20 | +0.01 (limit 0.30) | the calibration and scoring path is right |
| 2. same-seed retrain, unchanged script | 43.35 | +0.16 | differs from the first retrain (42.16) by 1.19: training is not deterministic |

**Cause.** No fault in our code. Two runs with the same code and seed differ by 1.19 land-cover on DLRSD, and the record (43.19) lies between them. G-rep′'s tolerance of 1.0 was below DLRSD's same-seed training noise. That is a gate-design fault, and the evidence for it was in the records before launch (`sam3ft_pixels` n = 5: up to 1.22).

**Re-open.** Amendment A2 in `prereg/predict_sam3ft_anchor25.md`: G-rep′ on DLRSD is decided by the W-probe (its file is the gate file, not the passing retrain's). There is a noise statement for the reading, and the budget stop is 18 h for the re-launch.
