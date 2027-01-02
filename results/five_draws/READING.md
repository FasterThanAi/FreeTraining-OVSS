# SAM 3 adapted with 5 tiles, seven further draws: reading (2 Jan)

The scorecard is generated; this page is the reading. Numbers below come from `five_draws.json` and `cause.json` (`scripts/five_draws_cause.py`).

**Result.** V1, V2, V7 hold; V3, V5, V6 fail; V4 is not tested (`GREP_WORDS_CAUSE.md`). Both adapted models gain on all seven draws on Potsdam, Vaihingen and UAVid, and lose about five points on LoveDA and DLRSD with intervals below 0.
On DLRSD the three recorded draws had shown +1.47 (fine-tune) and +2.27 (LoRA).

**Fault check (own code first).** All gates passed in all 70 trainings. Zero-label counts equal the record on every draw. Draw 1 of DLRSD and of LoveDA retrained through the new code: 32.88 against 32.95 (-0.07) and 49.15 against 48.94 (+0.22). G-rep on Potsdam: +0.44 and +0.29. No fault found.

**Cause (descriptive, read after the scores, not tested).**
- DLRSD: five tiles contain no pixel of 7 to 11 of the 17 classes. On the new draws these classes contribute -5.49 (fine-tune) and -6.36 (LoRA) to the mean change, the labelled ones +0.45 and +1.50. This is the forgetting of unlabelled classes that the paper measures at 25 tiles.
- LoveDA: every class is present, but `barren` has at most 3.7% of the labelled pixels in the four draws where it loses 23 to 34 IoU points. A low share does not always hurt: draws 6 and 9 have 3.6% and 3.0% and lose 6 and 9. Draw 5, the worst, also loses 32 on `agricultural`.
- UAVid has two rare classes in every draw and still gains, so rarity alone does not decide it.

**Open, needs its own pre-registration:** whether deferral on the missing classes removes the DLRSD loss. The adapted weights and score maps were not kept, so this needs new training.
