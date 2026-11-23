# Amendment A1 (fine-tuned SAM 3 fused with the student, n = 25): reading of the scorecard

Verdicts are in `SCORECARD_fuse.md` (generated): A1-1 ⭐ ✅ (3 of 5), A1-2 ✅ (5 of 5), A1-3 ✅ (3 of 5). Gate G-rep'
passed on 15 of 15 dataset-draws (largest gap 0.32, Vaihingen d1; limit 1.0). This note is descriptive: the split
below was not a pre-registered prediction. Numbers from `diag_fuse.json` (`scripts/sam3ft_diag.py fuse`, CPU).

## What carries FTS − FT

FTS − FT = (FTS − FTh) + (FTh − FT). FTS − FTh is what the network adds to the two fine-tuned halves; FTh − FT is
two copies fine-tuned on half the tiles each (averaged, scale and thresholds fitted on cross-fitted scores) against
one copy fine-tuned on all 25 (τ refitted on its own training tiles). Land-cover, mean of 3 draws, scene intervals:

| dataset | FTS − FT | FTS − FTh (network) | FTh − FT (halves vs full) | α per draw |
|---|---|---|---|---|
| LoveDA | +1.96 [+1.19, +2.74] | +4.78 [+3.97, +5.65] | −2.82 [−3.65, −1.96] | 0.5 / 0.5 / 1.0 |
| Potsdam | +0.01 [−0.68, +0.68] | +2.28 [+1.44, +3.17] | −2.27 [−2.99, −1.57] | 0.5 / 0.5 / 0.25 |
| Vaihingen | +1.26 [+0.78, +1.81] | +1.09 [+0.76, +1.58] | +0.18 [−0.24, +0.58] | 1.0 / 0.25 / 1.0 |
| UAVid | +2.35 [+1.69, +2.74] | +0.44 [+0.16, +0.76] | +1.92 [+1.21, +2.25] | 0.25 / 0.5 / 0.25 |
| DLRSD | +0.26 [−1.30, +1.82] | 0 (α = 0 on 3 of 3) | +0.26 [−1.30, +1.82] | 0 / 0 / 0 |

- The network adds to the fine-tuned halves on 4 of 5 (intervals above 0); on DLRSD the fit never uses it.
- The cost of cross-fitting (each fine-tuned copy sees half the tiles) is 2.3–2.8 on LoveDA and Potsdam. On
  Potsdam it cancels the network's gain exactly; on LoveDA the network more than pays for it.
- **UAVid's A1-1 pass is mostly not the network:** +1.92 of +2.35 comes from FTh − FT. Why two half-trained copies
  beat one full copy there is not measured. Candidate causes (untested): averaging two fine-tuned copies (an
  ensemble), or that FT's thresholds are fitted on the tiles it was trained on while FTh's are fitted on held-out
  (cross-fitted) scores.
- DLRSD: FTh per draw 40.88 / 37.70 / 52.73 against FT 43.19 / 41.42 / 45.90. Fine-tuning on 12–13 DLRSD tiles varies
  by 15 points across draws; the mean difference is not distinguishable from 0.
- So the A1-1 sentence "the student adds to fine-tuned SAM 3" holds as measured (FTS − FT) on LoveDA and Vaihingen;
  on UAVid the gain over FT is real but mostly from the halves, and on Potsdam and DLRSD there is none.

## Full mIoU

FTS − FT, full: LoveDA +2.04, Potsdam **−1.86 [−2.70, −0.84]**, Vaihingen +0.55 n.s., UAVid +2.03, DLRSD +0.26 n.s.
Potsdam's full loss is the catch-all class (clutter −11.20 IoU, FTS − FT); land-cover classes there move −1.21 to
+3.04 (car +3.04). FTS − FS (A1-2) in full mIoU: +4.53 / +0.54 n.s. / +1.96 / +4.91 / +2.11.

## What A1-2 means for the paper

The fused fine-tuned model is above the fused published model (Stage C's FS, the paper's current recommendation at
25 tiles) on 5 of 5 land-cover: +3.92 / +1.07 / +2.19 / +4.42 / +2.11, all intervals above 0. It is also above
fine-tuning alone or equal to it (A1-1 column). At 25 tiles the recommended use of the labels therefore becomes:
fine-tune SAM 3 (everything after its encoders) and fuse it with the cross-fitted student. Costs: 2 fine-tunes of
250 steps plus 2 students per draw; see the run logs for minutes per unit.

Open: only n = 25 was run for FTS (amendment A1 is n = 25 only). Whether the order holds at 5 and 200 is unmeasured.
