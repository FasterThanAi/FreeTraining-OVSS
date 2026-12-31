# Pre-registration: frozen memory as a fourteenth use of the labels (confirmation)

**Written 31 Dec 2026 / 1 Jan 2027, before any score on draws 3-9 with all classes labelled (the commit hash is the timestamp).** User's go-ahead 31 Dec
("strengthen Paper 1 with frozen memory, the unlabelled-class result and the cheaper labels").

**The method (known parts; no claim of a new method).** Every labelled 1/32 x 1/32 patch of a labelled tile is stored with its frozen DINOv3 feature
(ViT-L/16, satellite weights, tile resized to 512 x 512) and the class shares of its labelled pixels. A query patch takes the 20 most similar stored patches
and averages their shares with softmax(cosine / 0.04). The vote is upsampled and added to s / (max s + tau), the zero-label scores of SegEarth-OV3 with the
catch-all raised to tau. Highest sum wins. Nothing is trained; no setting is fitted. Closest work: DINO-KNN (arXiv 2611.28127).

**What was already known.** Another assistant built and scored it on 28-29 Dec in `frozen_memory/` (uncommitted; its plan file cannot be shown to precede its scores).
Its results on draws 0-2 (fusion minus zero-label): 5 tiles LoveDA +4.14, Potsdam +4.22, Vaihingen +3.48, UAVid +2.02 (interval contains 0), DLRSD -3.56;
25 tiles +8.32 / +6.83 / +3.87 / +3.45 (contains 0) / +10.21. With a third of the classes unlabelled it fell below the fine-tune in 15 of 15 cells, and on draws 3-9 it
lost more than one point against the zero-label model in 1,048 of 1,050 cells (all budgets). **Never scored:** draws 3-9 with all classes labelled.

**Why.** The paper says that no use of five tiles helps on LoveDA. The number above contradicts it. A sentence in the paper must not rest on unregistered, unreviewed
code, so the method is rewritten independently (`scripts/frozen_memory.py`; shares only the feature files) and tested on seven draws it was not seen on.

| choice | why | alternative not taken |
|---|---|---|
| k = 20, temperature 0.04, equal weights, as found | a confirmation changes nothing | fitting them on the labelled tiles: fairer to its potential, but a new method |
| draws 3-9 of G1 (own 200-tile pools and 300 evaluation tiles) | recorded zero-label, tuned-rule and frozen-fusion counts exist there at 25 tiles | new tiles: none have cached scores |
| compare with the zero-label model, the tuned rule and frozen fusion only | the fine-tune was not run on draws 3-9 | 35 fine-tunes: about 20 GPU hours |
| UAVid's draws share one 200-tile pool and 70 frames | reported, not hidden | leaving UAVid out |

**Gates.** G-zero: my zero-label decision equals the recorded P_A counts exactly on every tile. G-same: on draws 0-2 my fusion is within 0.1 of the other
implementation. G-sub: labelled and evaluation tiles disjoint; the 25 tiles equal the recorded ones. G-u: a class without labels gets no vote and never gains a pixel.

**Predictions (land-cover mIoU, draws 3-9, mean over draws, 95% interval over scenes with draws paired).**
| id | | prediction |
|---|---|---|
| M1 | * | LoveDA, 5 tiles: fusion beats the zero-label model, interval above 0, and in at least 6 of 7 draws |
| M2 | * | 25 tiles: fusion beats the zero-label model with the interval above 0 on at least 4 of 5 datasets |
| M3 | | 25 tiles: fusion beats the tuned rule on the same tiles with the interval above 0 on at least 4 of 5 (UAVid fails) |
| M4 | | DLRSD, 5 tiles: fusion is below the zero-label model, interval below 0 |
| M5 | * | draw 0, 25 tiles, a third of the classes unlabelled (3 groups): fusion is below the recorded fine-tune on the unlabelled classes in at least 14 of 15 cells (a re-run of a known result with new code), and with deferral it equals the zero-label model exactly |

**Consequences, fixed now.** M1 holds: the sentence "no use of five tiles helps on LoveDA" is corrected everywhere, and the 5-tile advice names this option with its
DLRSD loss. M1 fails: the sentence is limited to "we could not confirm", both numbers are given. M2 fails: frozen memory is reported in the supplement only. M5 holds:
"keeping the weights frozen does not protect unlabelled classes" enters Sec. V-C. In every case the paper says that this use was added after the main study, that it
adds a second foundation model, and that its first three draws were scored before registration. No other k, temperature, weight or encoder is tried.

**Points in place of tiles** is not a new run: the recorded fits of `predict_point_budget.md` are re-scored on the main table's 300 evaluation tiles (descriptive).

Files: `scripts/frozen_memory.py` (`selftest`, `run`, `card`), `results/frozen_memory/`. Minutes of GPU.
