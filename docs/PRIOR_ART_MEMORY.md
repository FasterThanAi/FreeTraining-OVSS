# Prior art for map-scale label propagation through SAM 3's tracker memory (read 30 Nov 2026)

Read before `prereg/predict_memory_prop.md`. Full texts downloaded from arXiv (PDF to text); what each does, then what
it means for our design. "Read" here means abstract, method and the sections quoted; not every appendix.

| paper | what it does | frozen? | relation to our test |
|---|---|---|---|
| Tsai, Lin, Wang, *Few-Shot Semantic Segmentation Meets SAM3*, arXiv 2604.05433 | frozen SAM 3; support and query placed on one spatial canvas with exemplar and text prompts. §7: "we investigated a temporal formulation by treating support and query images as a pseudo-video sequence ... this approach failed to produce meaningful results, indicating that SAM3's memory mechanism is optimized for temporal consistency (tracking) rather than semantic correspondence across disjoint images." Also: negative prompts cause over-suppression. | yes | The naive pseudo-video with a **disjoint** support image fails with frozen SAM 3. Our arm D (disjoint anchor) is this condition; our path arm differs only in that consecutive frames overlap (the same ground continues), which is the temporal-consistency regime the memory was built for. |
| Xu et al., *Unlocking the Power of SAM 2 for Few-Shot Segmentation* (FSSAM), arXiv 2505.14100 | Names the problem: SAM 2's memory does **same-object matching**, while few-shot segmentation needs different-object matching ("incompatible"); builds pseudo query memories and trains modules. | backbone frozen, modules trained | Supports the design choice: on an overlapping path the class region in the next frame is literally the same ground, i.e. same-object matching. |
| Cuttano et al., *SANSA*, arXiv 2505.21795 | SAM 2's features are entangled with tracking cues; adds minimal task-specific modules (adapters) to make its semantics explicit for few-shot segmentation; support images as prior frames in memory. | adapted | Mechanism (support in memory) is prior art; it needs training to work across disjoint images. |
| Zou et al., *MESAM*, arXiv 2611.08943 (ACM MM 2026) | SAM 2 for few-shot segmentation; appearance differences between support and query weaken memory matching; builds semantic and visual memories with trained modules. | modules trained | Same conclusion: across disjoint images the raw memory is weak. |
| Wei et al., *ViTA-SAM*, arXiv 2610.25641 | SAM 3 kept frozen; a trained cross-modal alignment module; a visual memory of support features and masks; evaluated on ISIC, Chest X-ray, DeepGlobe, FSS-1000. | SAM 3 frozen, module trained | Closest on SAM 3 + memory + a remote-sensing benchmark (DeepGlobe, one-way episodes); disjoint images, trained module, no spatial path. |
| Borja et al., *SSeg*, arXiv 2510.10163 | Active selection of sparse point labels, then propagation **within an image** using SAM 2 masks plus superpixels (ecology imagery). | SAM 2 used as a mask generator | Label propagation, but within one image; no memory across tiles. |
| *SAM2-ELNet*, arXiv 2503.12404 | Label enhancement network plus SAM 2 for automatic annotation of remote-sensing images (e.g. oil spill). | trained network | Annotation pipeline, not memory propagation across a map. |
| de Carvalho et al., *Remote SAMsing*, arXiv 2605.00256 | Class-agnostic SAM 2 automatic masks over large scenes: multi-pass coverage, contextual padding, merge of segments split by tile borders (incl. a Potsdam mosaic). | frozen, no labels | Tiling and cross-tile consistency, but no labels and no memory. |

**What is prior art:** support masks held in SAM 2 / SAM 3 memory (SANSA, FSSAM, MESAM, ViTA-SAM); the failure of the
naive frozen version across disjoint images (Tsai et al.).

**What we found no paper doing:** propagating dense labels from a few labelled tiles to the rest of a map along a path
of overlapping crops with SAM 3's frozen tracker, and comparing it at equal labels with the other uses of the same tiles.
This is a search result, not a proof; a "first" claim stays out of any paper.
