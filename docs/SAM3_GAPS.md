# Where SAM 3 is weak, and what we have already measured about each gap

Written 13 Nov 2026. Sources and how far each was read:

| source | read |
|---|---|
| SAM 3 paper, arXiv 2511.16719v1 | main text and appendices A to D verbatim; appendix E.3 onward not read |
| SegEarth-OV3, arXiv 2512.08730v2 | abstract to section 4.1 and tables 1 to 4 verbatim; the rest not read |
| Blushtein-Livnon et al., arXiv 2512.15564 (v1, v2) | full HTML text; numbers not checked against the PDF |
| Dabaja and Celik, arXiv 2607.09583 | methods verbatim (12 Nov); results by summary only |

Nothing below from an unread part is used.

## The gaps

| # | gap | what the source says | what we measured |
|---|---|---|---|
| 1 | Fine-grained or out-of-domain concepts | SAM 3 paper, appendix B: weak zero-shot on "fine-grained out-of-domain concepts", worse in niche image domains. | LoveDA `barren` 35.9 IoU, DLRSD `field` 13.2, GID `farmland`; a word change is worth up to +4.94 and no rule picks the word. |
| 2 | One simple noun phrase per query | Paper: text is "constrained to simple noun phrase prompts"; "prompted with a single NP at a time". | Joint query (all class names): fires on 0.0% of LoveDA pixels; closed. |
| 3 | Scores are not calibrated for a dense map | Paper evaluates only predictions above a fixed 0.5 confidence. SegEarth-OV3, section 4.1: the two thresholds "are slightly adjusted for each dataset to achieve roughly optimal performance" (the split is not stated). | Published thresholds 0.1 to 0.5; the threshold law; per-class thresholds +0.75 to +2.37; label-free estimation closed by seven routes. |
| 4 | Classes are queried one at a time and never compete inside the model | Each class word is a separate query; SegEarth-OV3 takes the argmax afterwards. | Per-class scale +1.16 to +5.89; gains on "unseen" classes are mostly argmax competition. |
| 5 | Not trained on overhead images; text is poorly aligned with them | Blushtein-Livnon et al.: pretrained "without overhead imagery"; text-only prompting is worst; "under-segmentation emerges as the dominant error mode". | Gaps are 38.9% of labelled pixels on LoveDA and 16.5% on UAVid; best class right on only 19 to 45% of gap pixels. |
| 6 | Fixed 1008 px input, local attention | Paper, appendix C.2: fixed square input, 336 px windows, global attention in 4 of 32 layers. | A larger real window: Potsdam +4.25, Vaihingen +2.82, label-free; cross-tile attention +1.2 to +1.5; on LoveDA the window's resolution cost cancels the gain. |
| 7 | It adapts fast with a few labels | Paper, table 2: 10 shots give +10.8 (ODinW13) and +21.3 (RF-100VL) box AP. Blushtein-Livnon et al.: dead-tree text IoU 0.0 to 41.0 with 100 objects. | Textual inversion (Stage D): Potsdam +8.24, Vaihingen +4.97, LoveDA −1.58 at 25 tiles; fused student +4.7 to +10.6. |

## What is still open (not measured by us, not found in the papers read)

1. **Adapting SAM 3 itself to overhead images on source datasets and testing on an unseen dataset and unseen
   classes** (gap 5). Dabaja and Celik are reported to name low-rank adaptation as future work (from a search summary; that part of
   their paper is not read); Blushtein-Livnon et al. fine-tune per
   target, not across datasets. The combiner run (`prereg/predict_combiner.md`) is the cheap test of whether source
   labels transfer at all; if it fails, this is predicted to fail too.
2. **Image preprocessing before SAM 3** (gap 6). Measured: flips (+0.42 on LoveDA, absorbed by the scale), a larger
   window (above). Coarser ground resolution was studied as a hidden choice (`prereg/predict_gsd.md`), not as an
   improvement. Not measured: super-resolution, colour or band mapping (Vaihingen is infrared-red-green). A prior-art search is owed before any test.
3. **Class competition inside the model** (gap 4): closed for the attention read-out (+0.32) and the joint prompt.

No search for prior work on items 1 and 2 beyond the papers above has been done; one is owed before either is
pre-registered.
