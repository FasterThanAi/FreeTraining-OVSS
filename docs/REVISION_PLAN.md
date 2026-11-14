# Revision plan for the equal-label paper (external review of the 9-page draft, 14 Nov 2026)

The review (W1–W9 plus three extra suggestions) was checked against the code and records before this plan was
written. Every item gets a response in `paper_equal/RESPONSE.md`. Nothing is dropped: an item we cannot do is
answered with the reason and a limitation sentence.

Rules that apply to every step: pre-registration before any new number; gates first; scorecards generated;
numbers in the paper only from generated macro files; a failed prediction is reported as failed; no `git pull` and
no edit of `scripts/fusion_ext.py` / `scripts/run_fusion_ext*.sh` while part K runs.

## What the check found

| item | finding in our records | status |
|---|---|---|
| W1 split leakage | Potsdam: calibration from 2 of 14 orthophotos, evaluation on the other 12 (group-disjoint). Vaihingen, UAVid: calibration from the train split, evaluation on val (other areas / sequences). DLRSD: each image is its own scene. **LoveDA: id blocks are not spatial (2 Nov check): 36% of evaluation tiles touch a calibration tile, so LoveDA is in effect a random tile split.** | real on LoveDA; unstated elsewhere |
| W2 unlabelled classes | part U (fusion extension, 200 tiles, a third of the classes never labelled): U1 ✅ 4 of 5, UAVid fails (−9.39); plain rule erases them | done, not yet in paper |
| W3 catch-all sentence | the sentence "cannot be raised by sending more pixels to the catch-all" is false (moving a wrong pixel to the catch-all removes a false positive) | paper error |
| W4 statistics | Table II and the all-class table have no intervals; per-tile confusions of every Stage C arm are stored | fixable on CPU |
| W5 textual inversion | 5 support tiles (10 do not fit 16 GB), one seed | wording + more seeds (GPU) |
| W6 annotation effort | not reported | pixels / scenes per budget on CPU; no time data |
| W7 reproducibility | prereg, splits, seeds, scripts are in the repo | statement + supplement checklist |
| W8 one pipeline | part K (CLIP pipeline at 25 tiles) running | in paper when scored |
| W9 22-step audit | the audit is the separate paper | table in the supplement |
| extra: budgets 10/15/50/100 | Stage C has 5/25/200 | GPU |
| extra: full-pool network | fusion fitted out-of-fold, then the network trained on all n tiles at test | GPU (new arm) |
| extra: citations | SAM 3 venue, SegEarth-OV3 authors, M2C venue, few-shot SAM 3 with visual support | read before citing |

## Order of work

**Phase 0 — now, while part K runs (no GPU).**
1. Paper wording: correct the metric paragraph (W3); state the split per dataset, LoveDA as a random tile split
   until R1/G3 say otherwise (W1); narrow the textual-inversion claim to the tested configuration (W5);
   novelty positioning sentence (empirical study, no new method); reproducibility statement (W7).
2. Citations: read and check SAM 3 (ICLR 2026), SegEarth-OV3 author list, M2C (MICCAI 2026); search for few-shot
   SAM 3 work with visual support and read what is cited.
3. Pre-register the CPU analyses (`prereg/predict_revision_cpu.md`), write `scripts/revision_cpu.py` with a CPU
   self-test, run, generate `results/revision_cpu/SCORECARD.md`:
   - R1 LoveDA leakage: every recorded arm re-scored on evaluation tiles that touch no labelled tile
     (8-neighbourhood on the reassembled layout), and on tiles whose spatial block holds no labelled tile.
   - R2 coverage and abstention: share of real-class pixels given a real class, per arm; risk-coverage curve
     for zero-label and tuned SAM 3 (global threshold offset, from the stored histograms); fused vs tuned at
     their coverage.
   - R3 intervals: paired scene intervals for every cell of Table II and the all-class table; a two-level
     bootstrap over draws and scenes for the headline comparisons; sign count over the 15 dataset-draws.
   - R4 annotation effort: labelled pixels, scenes and classes per budget and dataset.
4. Pre-register the GPU runs (`prereg/predict_revision_gpu.md`) and estimate hours. **Ask before starting**: the
   total is above one day.

**Phase 1 — when part K finishes.** Scorecard, CLAUDE.md entry, paper: CLIP pipeline (W8), unlabelled classes
(W2), qualitative figure.

**Phase 2 — GPU, in this order (after approval).**
- G1 label curve 5/10/15/25/50/100/200 for network alone, fused and tuned; the full-pool network arm (FD).
- G3 LoveDA region-disjoint: calibration tiles from one connected region, evaluation on the others.
- G2 textual inversion, two more trainer seeds per cell.

**Phase 3 — paper.** Main text stays at 9 pages of content; everything that does not fit goes to
`paper_equal/supplement.tex`. `paper_equal/RESPONSE.md` answers W1–W9 and the three suggestions point by point,
each with where it is addressed.
