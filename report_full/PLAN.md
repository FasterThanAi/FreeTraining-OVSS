# Full progress report, 10 Oct - 30 Nov 2026 (user's request 30 Nov: "draft all the work in one pdf in details
# with no missing of anything, after the student teacher work ... till this day ... no page limit")

Scope decision: "the student teacher work" = Idea 3 (6-10 Oct, explainer/student_teacher.tex). The report starts after it.

Build: `report_full/main.tex` -> main.pdf. Part I = explainer/progress chapters (10 Oct - 5 Nov, written 5 Nov from
results files), copied into part1/ (appendix split into app_*_part1.tex; closing sections relabelled "on 5 November").
Part II = new chapters in part2/, one per work stream, written from the scorecards.

Number rule: every decimal number in a part2 chapter must appear in one of the files listed on its `% SOURCES:` lines.
`python3 report_full/check_numbers.py` checks this (run before compiling the final PDF).

Part II chapters (status: todo / done):
- [x] p01_review_mapctx.tex   review v6 rules (5 Nov); MapCtx phases 0, 0b, 1 (5-6 Nov)
- [x] p02_auditfinish.tex     logit adjustment vs scale (R5), cost table (R6); amortcal (Idea 1)
- [x] p03_xtile_stage0.tex    cross-tile attention; Stage 0 decision-and-context head
- [x] p04_prompts.tex         Stage A, Stage B, prior art for learned prompts, Stage C, zero target labels
- [x] p05_labels.tex          point budget, tile selection
- [x] p06_specialists.tex     specialist room, tree specialist, conflict rules, specialist panel
- [x] p07_joint.tex           joint-fill ceiling, joint query
- [x] p08_heo_comb_rskt.tex   Stage D (Heo & Park), image-aware combiner, RSKT-Seg
- [x] p09_equal_paper.tex     equal-label paper + external review 14 Nov; fusion ext K, U; revision CPU R1-R4
- [x] p10_revision_gpu.tex    G3 regions, V unseen25, T10 (gate, reopen, ten tiles), G1 (gate, reopen), CPR audit
- [x] p11_finetune.tex        fine-tuned SAM 3 P1, A1 fuse, P2-P6 notes, ensemble, f200, region, pixels
- [x] p12_neverlabelled.tex   scope phase 0, negatives, anchor phase 1 (+ A2 cause)
- [x] p13_spec.tex            novelty round 2, legend swap, concept bank, definition queries
- [x] p14_state.tex           papers now, queue stall incident, errors caught by gates, open items, limitations
- [ ] appendix: pre-registrations Part II, sources Part II, glossary additions
main.tex + preamble.tex compile (preds env via environ). p00_overview is a placeholder: write last.
