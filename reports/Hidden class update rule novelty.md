> **Correction (17 Dec 2026, after external review).** Two statements below overreach. (1) Yan's name-similarity
> predictor did **not** hold in our SAM 3 setting (`results/yan_sc/SCORECARD.md`, Y1 ⛔: ρ +0.25, p 0.72), so it must
> not be used to explain our failures or to argue how hidden classes should be chosen. (2) The "peeking per-class
> mixing ceiling" is a coordinate-ascent search (two sweeps): a lower bound on the best per-class mixture, not a
> ceiling on other rule families.

# ProMetaR already owns Direction A's skeleton

**Direction A is not novel as a method. At most it is a narrow new combination, and our own record predicts it will fail.** Its core loop already exists in CLIP prompt learning. ProMetaR (CVPR 2024) splits each batch by class, takes an inner step on one part, and judges that step on the held-out classes. In the same loop it meta-learns an MLP that modulates gradients. MetaPrompt and LoL also split base classes by label into episodes that simulate novel classes ([ProMetaR](https://arxiv.org/html/2404.00851v1); [MetaPrompt](https://arxiv.org/pdf/2212.04196v2); [LoL](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2024/learning_to_learn_better_visual_prompts__c13c12ca.txt)). The controller is also old. Learned per-parameter step sizes against interference (La-MAML, Meta-SGD, Vuorio et al.), learned preconditioners (WarpGrad) and learned gradient transforms for local edits (MEND) cover "per-block magnitudes or gradient components". The failure Direction A targets, never-labelled classes collapsing into labelled near-name neighbours, is Yan's diagnosis (arXiv 2611.11926). Yan builds it from the same "hide half the classes, ignore their pixels" split, and recovers most of the damage with fixed rules. What no paper found does is three things together: hide labelled classes inside the same images of a dense, per-concept-scored segmenter (SAM 3); score the step's damage as hidden-class IoU plus argmax pixel capture; and use that score to train an update controller for classes never labelled at deployment. That combination is the only defensible claim, and only after the reading gaps below are closed. Our own results argue against running it as proposed. Learned rules have failed to transfer four times. Deferral on LoRA already sits within +0.9 to +5.2 H of a peeking per-class ceiling. Rule K showed that the room is in the *labelled* neighbours, which a class-agnostic per-block controller cannot target. The right next step is a zero-training per-block peeking ceiling on the saved LoRA adapters, with a hard go/no-go bar against deferral.

## Every component has a named precedent

The table rates each closest work against Direction A's four parts: (a) episodic split of the labelled classes into update and hidden sets; (b/c) a small adapter step, with damage measured on the hidden set; (d) a learned update controller. Reading depth is given per row. "Full/method" means the method section was read in full text. "Repo read" means a full-text read recorded earlier in `docs/PRIOR_ART_*.md`. "Abstract" means only the abstract or a search snippet was seen.

| work | what it does | (a) | (b/c) | (d) | dense? | reading | closeness |
|---|---|---|---|---|---|---|---|
| **ProMetaR**, CVPR 2024 ([arXiv](https://arxiv.org/abs/2404.00851)) | splits each batch by class into train/validation; inner step Θ̂ = Θ − α(g + σ(MLP_φ[g‖g_reg]) ⊙ g_reg); Θ and φ updated on the held-out-class split, with manifold-mixup task augmentation | yes | yes (CE on held-out classes) | yes (element-wise gradient modulator, on the regulariser gradient only) | no, CLIP classification | **full/method** (pdftotext, Eq. 14-21) | **highest** |
| **MetaPrompt**, arXiv 2212.04196 ([PDF](https://arxiv.org/pdf/2212.04196v2)) | for base-to-new, "randomly split the query and support set based on the class label"; meta-test gradients regularise the prompt after every conventional step | yes | yes | no (fixed) | no | **method read** | high |
| **LoL**, AAAI 2024 ([text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2024/learning_to_learn_better_visual_prompts__c13c12ca.txt)) | CoOp on base classes, then N-way K-shot meta-fine-tuning over base-class subsets | yes | implicit | no | no | **intro + method read** | medium-high |
| **GRAM**, ICCV 2023 / TPAMI 2025 ([arXiv](https://arxiv.org/abs/2303.06571); [DOI](https://doi.org/10.1109/tpami.2025.3604454)) | meta-learns a prompt initialisation and "a lightweight gradient regulating function" | not stated | — | yes | no | abstract | medium; could become a second direct precedent |
| **OGEN**, ICLR 2024 ([HTML](https://arxiv.org/html/2401.15914v2)) | synthesises unknown-class features from names via kNN known classes; the generator is trained on a known/unknown split of the training classes; EMA self-distillation | partly (split protocol under-specified) | no | no | no | **method read** (repo: Sec. 1-4.1) | medium |
| **Promise**, ICLR 2026 ([paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/efea55b42aef36c146592ce077b8734d-Paper-Conference.pdf)) | dual-loop meta-fine-tuning of CLIP; inner and outer loops use disjoint *prompt-template* subsets; per-token learned learning rates | no (templates, not classes) | — | yes (per-token LR) | no | **full text** | medium (controller form) |
| **MetaFSCIL**, CVPR 2022 ([CVF](https://openaccess.thecvf.com/content/CVPR2022/papers/Chi_MetaFSCIL_A_Meta-Learning_Approach_for_Few-Shot_Class_Incremental_Learning_CVPR_2022_paper.pdf)); **LIMIT** ([arXiv](https://arxiv.org/html/2203.17030v1)) | sample pseudo-incremental sessions from base classes and meta-learn how to learn incrementally | yes | yes (retention) | bi-level, not a separate controller | no | snippet | medium |
| **La-MAML**, NeurIPS 2020 ([arXiv](https://arxiv.org/abs/2007.13904)) | meta-learned per-parameter learning rates against interference, with episodic memory | no (past tasks) | yes (memory loss) | **yes** | no | abstract | controller precedent |
| **Vuorio et al.** ([arXiv](https://arxiv.org/abs/1806.06928)); **Meta-SGD** ([arXiv](https://arxiv.org/abs/1707.09835)); **WarpGrad** ([arXiv](https://arxiv.org/abs/1909.00025)); **Vettoruzzo et al.** ([arXiv](https://arxiv.org/abs/2408.03219)) | a network predicts update steps that respect parameter importance; learned per-parameter step sizes; a learned preconditioner; a learned transformer optimiser against forgetting | no | past tasks | **yes** | no | abstract | controller precedent |
| **MEND**, ICLR 2022 ([arXiv](https://arxiv.org/abs/2110.11309)) | small networks transform the fine-tuning gradient (low-rank) so that an edit leaves the model "otherwise intact" | no | locality (unverified) | **yes** | no (LLMs) | abstract | structurally nearest controller |
| **Yan**, arXiv 2611.11926 ([arXiv](https://arxiv.org/abs/2611.11926)) | trains readouts on half the classes with the other half's pixels ignored: absent classes lose about 18 IoU, and 93-96% of their pixels go to near-name neighbours; fixed remedies (early stop, amplitude projection, L2 brake, name-bank KL) recover up to 16 IoU | **yes, as a diagnosis** | yes (IoU, pixel winners) | no (fixed rules) | **yes** | repo full text, 3 Dec (an earlier session read it through a summarising fetch) | **closest in segmentation** |
| **ProGrad**, ICCV 2023 ([arXiv](https://arxiv.org/abs/2205.14865)); **KgCoOp** ([arXiv](https://arxiv.org/abs/2303.13283)) | update only along gradients that do not conflict with the zero-shot KL gradient; anchor the text embeddings to hand prompts | no | no | ProGrad: fixed gradient filter | no | abstract | **the fixed baseline A must beat** |
| **GPM / Adam-NSCL / OGD / PEGP / FPCD** ([GPM](https://arxiv.org/abs/2103.09762); [NSCL](https://arxiv.org/abs/2103.07113); [OGD](https://arxiv.org/abs/1910.07104); [PEGP](https://arxiv.org/abs/2405.13383); [FPCD](https://arxiv.org/abs/2507.19839)) | gradient projection onto subspaces taken from stored past data or features; PEGP extends it to LoRA, adapters and prompts | no | no | fixed projection | no | abstract | fixed baselines |
| **ZiRa** ([arXiv](https://arxiv.org/abs/2403.01680)); **DitHub** ([arXiv](https://arxiv.org/abs/2503.09271)) | open-vocabulary detection: a zero-interference L1 loss with a dual branch; class-wise LoRA selected by the query name | no | no | no | detection | **repo read** | baselines (already run as Ev and scope) |
| **MiB** ([arXiv](https://arxiv.org/abs/2002.00718)); **PLOP** ([arXiv](https://arxiv.org/abs/2011.11390)); SSUL, MicroSeg, CoMFormer | incremental segmentation under background shift: unbiased CE and distillation, POD and pseudo-labels, unknown class, mask proposals | no | no | no | yes | MiB Sec. 1, 3 and PLOP Sec. 3 repo read; others abstract | fixed-rule family |
| **Marginal + exclusion loss** ([arXiv](https://arxiv.org/abs/2007.03868)) | partial-label organ segmentation; exclusion penalises labelled classes overlapping unlabelled-class estimates | no | no | no | yes | abstract | fixed analogue of "do not steal" |
| **Kazakov et al., "How Does SAM-3 Adapt?"** ([arXiv](https://arxiv.org/abs/2611.27142v1)) | LoRA, HiRA and full fine-tuning on SAM 3 including LoveDA; update geometry by SVD; no unlabelled-concept forgetting in the abstract | no | no | analysis only | yes | abstract | context for per-block control |
| **ConOVS**, NeurIPS 2025 ([PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/184cfed554856b4812b19cd0235a0f6a-Paper-Conference.pdf)) | per-dataset decoder experts for OVS, mixed by input likelihood; no held-out-class simulation | no | no | no | yes | HTML ~70% via fetch summary | low |

Two closeness readings follow. **The closest mechanism is ProMetaR.** A reviewer who knows it will call Direction A "ProMetaR for SAM 3". **The closest setting is Yan.** Yan uses the identical hide-the-classes construction on dense readouts and measures exactly the pixel-winner damage, but uses it as a diagnosis and treats it with fixed rules. Direction A sits in the gap between the two papers. That gap is small.

## What remains new is one sentence, and it is conditional

Against what was read, four things are not covered by any single paper. First, the hidden classes share the *same images and pixels* as the update set, so the damage is inter-class competition through threshold and argmax. ProMetaR's held-out classes are separate images under a softmax. Second, the outer signal is hidden-class IoU plus "which class now wins the hidden pixels", not cross-entropy. Third, the controlled object is LoRA on a ViT-plus-detector stack with per-word sigmoid × presence scores. Fourth, the deployment target is classes in the same legend that never receive a label. The searchers found no open-vocabulary or zero-shot segmentation paper that holds out seen classes episodically to learn an update rule. The nearest hits were few-shot-segmentation episodes such as MaskSplit, and evaluation-only seen/unseen splits ([MaskSplit](https://openaccess.thecvf.com/content/WACV2022/papers/Amac_MaskSplit_Self-Supervised_Meta-Learning_for_Few-Shot_Semantic_Segmentation_WACV_2022_paper.pdf)). No SAM-family PEFT paper found measures damage to concepts that share the adapted images but are never prompted. CoSAM/MoDA and RegCL define forgetting over earlier *domains* ([CoSAM](https://arxiv.org/abs/2412.06418); [RegCL](https://arxiv.org/html/2507.12297)).

**Defensible, if the gaps close:** "A held-out-class episodic update controller whose outer objective is pixel-competition damage (hidden-class IoU and argmax capture), applied to few-label LoRA of a concept-promptable segmenter. We test whether protection learned on hidden labelled classes transfers to classes never labelled." Points 1 and 4 above are applications. Point 2 is the only method-level difference from ProMetaR, and it is narrow. A safer contribution is a *measurement*: does damage to hidden labelled classes predict damage to never-labelled ones in SAM 3 fine-tuning? That holds whether or not the controller works.

**Not defensible:**

- "First to use held-out classes to learn how to fine-tune without losing unseen classes": ProMetaR, MetaPrompt, LoL, MetaFSCIL and LIMIT.
- "First learned update controller against interference": La-MAML, Meta-SGD, Vuorio, WarpGrad, MEND, Vettoruzzo.
- "We discover that never-labelled classes collapse into labelled neighbours": Yan.
- "LoRA protects unlabelled classes": our own L2 ⛔ refutes it. LoRA loses never-labelled classes *more* than full fine-tuning: U −10.13 / −16.11 / −30.34 on LoveDA / Vaihingen / UAVid ([LoRA scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_lora.md)). This contradicts the transfer of "LoRA forgets less" ([Biderman et al.](https://arxiv.org/abs/2405.09673)) to this unit.
- Any "first" claim at all, until the gaps in the last section are read.

## Four closed results predict failure; three more shrink the room

The project rule says not to run an experiment that two or more closed results predict will fail, unless the pre-registration names what is different. Direction A meets that condition several times over.

**Learned rules do not transfer between populations in this project.**

- The image-aware combiner, trained on four datasets, lost on all five targets (X1 ⛔ 0 of 5). None of its in-domain gain transferred (X − W −3.11 to −11.31).
- Stage 0 C2 lost when one dataset was left out (LoveDA −2.18, DLRSD −3.22).
- Amortised calibration did no better than the identity null (curve error 0.18-0.22).
- The cross-dataset student is closed.

Direction A's transfer is across *class* populations, from hidden labelled classes to never-labelled ones, inside one dataset. That differs from the cross-dataset transfers that failed, and it is the honest "what is different". But Yan shows that collapse depends on a class's name proximity to the trained vocabulary (AUROC 0.69-0.96) ([Yan](https://arxiv.org/abs/2611.11926)). Randomly hidden labelled classes will therefore not resemble deployment's never-labelled ones unless the episodes are built to match name proximity. The learned-optimiser literature reports the same out-of-regime decay: fine-tuned VeLO drops sharply outside meta-training, a search-snippet claim ([Narrowing the Focus](https://arxiv.org/abs/2408.09310)). ProMetaR itself needed task augmentation against meta-overfitting with full CLIP base sets ([ProMetaR](https://arxiv.org/html/2404.00851v1)). At 25 tiles we have far fewer episodes. LoveDA's U25 unit leaves only five labelled classes to hide from.

**Fixed rules already take most of the room.**

- Anchor + scope at 25 tiles beats plain fine-tuning on H by +3.72 / +5.14 / +13.78 / +6.23 (LoveDA / Vaihingen / UAVid / DLRSD) ([anchor25 scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_anchor25.md)).
- On LoRA, deferral (DLR) reaches H 50.22 / 78.30 / 78.08 / 60.78 / 36.09. A *peeking* per-class mixing ceiling reaches 51.09 / 79.86 / 79.74 / 65.95 / 40.23 ([task 4 scorecard](/home/priyanshu/fable-ovss/results/task4/SCORECARD.md)). So perfect per-class knowledge buys only **+0.87 / +1.56 / +0.90 (over G) / +5.17 / +4.14** over the best fixed bar.
- Phase 0 showed that WiSE-FT pays for retention with adaptation (kept < 0.9 on LoveDA, UAVid, DLRSD) ([scope scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_scope.md)).

**The damage sits where a per-block controller cannot reach.** Rule K's root cause found that never-labelled classes lose pixels because the adapted *labelled* classes claim them. The ceiling's room lies in lowering specific labelled neighbours (λ = 0 for the labelled catch-all, 0.5 for another labelled class), which no label count identifies ([rule K cause](/home/priyanshu/fable-ovss/results/task4/RULEK_CAUSE.md)). A per-block magnitude controller is class-agnostic: shrinking a block shrinks every word's update. It behaves like a learned WiSE-FT, and WiSE-FT is the arm known to give up labelled gain. A gradient-component controller can be class-aware only if it separates per-class gradient contributions. That is a design requirement, not a detail.

**The writing rule is met: at least four closed results predict failure.** The pre-registration would have to name two things. First, the transfer is within-dataset across classes. Second, episodes are matched to deployment's name proximity.

## The decisive cheap test needs no training

The adapters needed already exist. Retrained LoRA weights for both units, all three draws and all five datasets are saved in `~/fable_outputs/lora_mix/W_U25_*` and `W_L25_*`, so stage 0 is rescoring only.

**Stage 0, peeking per-block ceiling (zero training).**

- Group the LoRA adapters into about four block groups: early encoder, late encoder, fusion, and decoder/heads.
- Give each group a scale λ_b ∈ {0, 0.5, 1} and choose it by coordinate ascent on the evaluation tiles, maximising H on U25. This is the per-block analogue of PC*.
- Score on the same weights, gates and draws as the task 4 run.
- Bars: LR, SLR, DLR and G. Add a ProGrad-style fixed control *if* it can be scored without training; otherwise it waits for stage 1.
- **No-go:** stop if the per-block ceiling minus max(DLR, G) on H is below +2.0 with interval above 0 on at least 3 of 5. Also stop if it costs more than 0.3 land-cover on L25.

Given that per-class hindsight beats the bars by under +2 on three datasets, the prediction is no-go. If it fails, the class-agnostic controller is dead before a meta-learner is written. **Combined ceiling:** score the per-block and per-class λ together. If the combination adds nothing over PC*, block control is redundant with class control.

**Stage 1, the transfer gate (still no meta-learner).**

- On the U25 unit, never touch U's labels. Build episodes by hiding labelled classes from L, using adapters retrained with each hidden class ignored.
- Choose λ_b by hindsight on the *hidden labelled* classes' H, then apply that λ_b to the never-labelled U.
- **Go:** it recovers at least half of the stage 0 ceiling's gain over the best bar, on at least 3 of 5. If hindsight on hidden labelled classes does not pick blocks that protect never-labelled ones, no meta-trained controller can learn it.

**Stage 2, the controller (only if stages 0 and 1 pass).** The ⭐ prediction: on H, the controller beats max(DLR, scope + anchor SA, ProGrad-style filter, ProMetaR's own form with CE outer loss), with interval above 0 on at least 3 of 5. It also keeps L25 land-cover within −0.3 of LoRA on at least 4 of 5. Report the label curve, unseen-class mIoU, full and real-class mIoU, and cost (meta-training passes, s/tile, GB).

Beating ProMetaR's CE outer loss is the test of the only novel part, the IoU/pixel-capture damage signal. Without that arm, a pass shows nothing new.

## Reading gaps before any "first" claim

**Read in full or at method level:**

- ProMetaR, method read twice: Eq. 14-21 and the overall procedure.
- MetaPrompt, method.
- LoL, introduction and method from a text copy.
- OGEN, method; Sec. 1-4.1 in the repo; Appendix A not read.
- Promise, full text.
- Yan, full text in the repo record of 3 Dec.
- MiB, Sec. 1 and 3.
- PLOP, Sec. 3.
- ZiRa and DitHub (repo).
- Biderman et al., Sec. 1-4.3.
- ConOVS, about 70% through a fetch summary.

**Abstract or snippet only:** everything else, including GRAM, La-MAML, Meta-SGD, Vuorio, MER, OML, ANML, WarpGrad, MEND, Vettoruzzo, MetaFSCIL, LIMIT, ProGrad, KgCoOp, the projection family, ZSCL, WiSE-FT, LP-FT, SPU, SSUL, MicroSeg, CoMFormer, the marginal/exclusion loss, Kazakov et al., CoSAM, RegCL, MetaReg, PEFT-MetaR and Narrowing the Focus.

**Owed before any novelty sentence:**

- GRAM's method: if its meta-tasks are class splits, it is a second direct precedent.
- Few-shot class-incremental *segmentation* with pseudo-sessions (PIFS and successors), and generalised few-shot segmentation. These are the likeliest home of a closer dense precedent.
- "Meta-learning continual semantic segmentation" and open-vocabulary detection with pseudo-novel episodes.
- SDR and RCIL primary texts; MicroSeg and CoMFormer method sections.
- Kazakov et al. and CoSAM full texts, to check for per-concept damage.
- MEND's locality term, and the exact outer losses of La-MAML and Vuorio.
- MergeTune, GLAD and SAR (seen as titles only).
- OGEN's split protocol.
- 2025-2026 SAM/SAM 3 meta-adaptation, which got only about six queries.

The must-cite list for any write-up is the table above plus WiSE-FT ([arXiv](https://arxiv.org/abs/2109.01903)), LP-FT ([arXiv](https://arxiv.org/abs/2202.10054)), ZSCL ([arXiv](https://arxiv.org/abs/2303.06628)), SPU ([arXiv](https://arxiv.org/abs/2308.12462)) and MER ([arXiv](https://arxiv.org/abs/1810.11910)). Of these, Yan, ProMetaR, MetaPrompt, La-MAML, ProGrad and MiB are non-negotiable.

## Conclusion

Direction A puts a known meta-learning skeleton (ProMetaR's class-split inner/outer loop with a learned gradient modulator) around a known failure (Yan's near-name collapse). Its only new ingredient is the outer objective: pixel-competition damage in a per-concept segmenter. Our own measurements say the lever it pulls is the wrong one. The room above deferral is small even with per-class hindsight. That room lives in specific labelled neighbours, not in block-wise update size. Every learned rule we have tried to move from one population to another has failed. The proposal is still worth one afternoon of GPU rescoring. The saved adapters make a per-block peeking ceiling nearly free, and a no-go there closes the direction honestly, with a root cause, before any meta-learner is written.

If the ceiling surprises us, the publishable unit is narrower than the proposal. It is not "a learned controller protects never-labelled classes". It is "hidden labelled classes do (or do not) predict never-labelled damage under SAM 3 fine-tuning", with ProMetaR's CE objective as the control that isolates whether the IoU/capture signal matters.
