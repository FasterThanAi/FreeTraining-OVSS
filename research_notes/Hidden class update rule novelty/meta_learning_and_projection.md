# Meta-learned update rules and gradient constraints for learning without forgetting (2017-2026): prior art for Direction A

Direction A, restated: during few-label fine-tuning or LoRA adaptation of SAM 3 (one score map per class word, then a threshold and an argmax), the labelled classes are split episodically into an update set and a hidden set. A small adapter step uses update-set labels only. The step's damage to the hidden classes is measured: their IoU, and whether another class now wins their pixels. A lightweight controller (per-block step sizes, or a filter on gradient components) is meta-trained so that steps avoid that damage. One adapted model is deployed. The goal is to protect classes that are never labelled at deployment.

Reading depth. arXiv abstracts were read through the arXiv API for every arXiv paper below. Full method text was extracted and read for ProMetaR, MetaPrompt and Promise. MetaReg was seen through its NeurIPS proceedings page and search snippets of the paper only. Everything else is from the abstract only, and this is marked per item.

## Q1. Meta-learning for continual learning: does any work meta-learn an update rule or controller with simulated held-out classes as the meta-objective?

### Takeaway
Yes, the general form exists. Several works meta-learn a per-parameter step-size controller or an update network so that a step on current data does not raise the loss on other data (past tasks, or a held-out class split). All of them work on sequential tasks with replay or task data, and use classification loss on retained data as the outer objective. None splits the classes of one few-label segmentation problem into update and hidden sets. None scores damage as hidden-class IoU or as argmax pixel capture. None targets classes that have no labels at deployment. The controller itself (learned per-parameter or per-block learning rates trained against interference) is prior art.

### Cited Findings
- **MER (Riemer et al., ICLR 2019, arXiv 1810.11910; abstract only).** Continual learning is framed as a trade-off between transfer and interference, optimised by enforcing gradient alignment across examples. Experience replay is combined with optimisation-based meta-learning to learn parameters "that make interference based on future gradients less likely". MER learns parameters (an initialisation or representation), not a separate controller, and it needs replayed past data. — [arXiv 1810.11910](https://arxiv.org/abs/1810.11910)
- **Meta Continual Learning (Vuorio et al., arXiv 1806.06928, 2018; abstract only).** A second network is trained to "predict parameter update steps that respect the importance of parameters to the previous tasks". The update predictor is meta-trained "to minimize loss on a combination of current and past tasks". This is the closest early analogue of a learned update controller against forgetting. Its outer objective is past-task loss on available data, not hidden classes simulated from the current labels. — [arXiv 1806.06928](https://arxiv.org/abs/1806.06928)
- **OML (Javed & White, NeurIPS 2019, arXiv 1905.12588; abstract only).** Meta-learns a representation, using an objective that "directly minimizes catastrophic interference" under online updates. It yields naturally sparse representations. The update rule itself stays plain SGD. — [arXiv 1905.12588](https://arxiv.org/abs/1905.12588)
- **ANML (Beaulieu et al., ECAI 2020, arXiv 2002.09571; abstract only).** A neuromodulatory network gates the forward pass of the prediction network, and so indirectly controls its selective plasticity. It is meta-learned by differentiating through a sequential learning process, and scales to 600 classes in sequence. — [arXiv 2002.09571](https://arxiv.org/abs/2002.09571)
- **La-MAML (Gupta et al., NeurIPS 2020, arXiv 2007.13904; abstract only).** Online-continual meta-learning with a small episodic memory. It modulates "per-parameter learning rates in our meta-learning update", which it links to hypergradients and meta-descent. Its learned per-parameter learning rates are the closest existing form of Direction A's "per-block update magnitudes". The meta-objective is loss on the memory of past tasks. — [arXiv 2007.13904](https://arxiv.org/abs/2007.13904)
- **WarpGrad (Flennerhag et al., ICLR 2020, arXiv 1909.00025; abstract only).** Meta-learns "an efficiently parameterised preconditioning matrix" in the form of warp layers interleaved with the task learner. It does not backpropagate through the task training process, and it scales to large meta-learning problems; the paper's settings include continual learning. It is a learned gradient preconditioner, the most general form of "learned gradient components". — [arXiv 1909.00025](https://arxiv.org/abs/1909.00025)
- **Meta-learned neuron model (arXiv 2111.02557, 2021; abstract only).** Replaces the standard neuron with one whose inference and update rules are meta-optimised to minimise catastrophic interference. — [arXiv 2111.02557](https://arxiv.org/abs/2111.02557)
- **Learning to Learn without Forgetting using Attention (Vettoruzzo et al., CoLLAs 2024, arXiv 2408.03219; abstract only).** A meta-learned transformer optimiser generates weight updates for the current task "while preventing catastrophic forgetting on previously encountered tasks". It is tested on SplitMNIST, RotatedMNIST and SplitCIFAR-100. — [arXiv 2408.03219](https://arxiv.org/abs/2408.03219)
- **OSAKA / Continual-MAML (Caccia et al., NeurIPS 2020, arXiv 2003.05856; abstract only).** Defines the meta-continual-learning scenario, in which a model is pre-trained to minimise forgetting, and the continual-meta-learning scenario. It shows that both fail when new tasks are out of distribution. — [arXiv 2003.05856](https://arxiv.org/abs/2003.05856)
- **Meta-SGD (Li et al., arXiv 1707.09835, 2017; abstract only).** Learns the initialisation, the update direction and the learning rate (per parameter) in one meta-learning process, for few-shot learning. It is the generic origin of meta-learned per-parameter step sizes. Its objective is fast learning, not retention. — [arXiv 1707.09835](https://arxiv.org/abs/1707.09835)
- **MEND (Mitchell et al., ICLR 2022, arXiv 2110.11309; abstract only).** "Small auxiliary editing networks" learn "to transform the gradient obtained by standard fine-tuning", using a low-rank decomposition of the gradient, so that one input-output pair makes "fast, local edits" while leaving the model "otherwise intact". It is a meta-learned gradient transformer whose purpose is to change one behaviour without damaging the others: structurally the nearest relative of Direction A's controller, in language models. — [arXiv 2110.11309](https://arxiv.org/abs/2110.11309)

### Inferences
- The controller is not new. Learned per-parameter learning rates (Meta-SGD, Vuorio et al., La-MAML), a learned preconditioner (WarpGrad), a learned optimiser network (Vettoruzzo et al.) and a learned gradient transform for local edits (MEND) together cover "per-block update magnitudes or gradient components trained to avoid interference".
- What these works hold out is past tasks with stored data, and future-gradient alignment in MER. None of them meta-trains on classes that are deliberately hidden from the same labelled set in order to stand in for classes that will never be labelled. That proxy (hidden labelled classes as a stand-in for never-labelled ones) is the part of Direction A not found in this family.
- All of this work evaluates classification, often on MNIST- or CIFAR-scale benchmarks. None uses a segmentation-specific damage measure: hidden-class IoU, or which class captures the hidden class's pixels under the argmax.

### Gaps
- Full texts of MER, La-MAML, WarpGrad and Vuorio et al. were not re-read. Their exact outer losses are taken from the abstracts only.
- MEND's locality term, which I recall as a KL divergence on unrelated inputs, is not stated in its abstract and was not verified here.

## Q2. Gradient projection and constraints: does any method protect classes without data from those classes?

### Takeaway
No method found protects a class with no data at all. Every projection method takes its protected subspace from stored data, activations or features of past tasks (GEM, A-GEM, OGD, GPM, Adam-NSCL, TRGP), from a reference or unlabelled dataset (ZSCL, FPCD), or from the frozen model's own predictions (ProGrad, which works within one prompt). This last option is the label-free case. Direction A instead learns from simulated hidden classes how to filter gradients, then hopes this transfers to classes it never sees. That is a different source of protection. The fixed alternative, projecting out the gradient that changes the frozen model's scores for never-labelled class words on the training images, is a ProGrad- or GPM-style baseline that Direction A must beat.

### Cited Findings
- **GEM (Lopez-Paz & Ranzato, NeurIPS 2017, arXiv 1706.08840; abstract only).** An episodic memory of past examples constrains updates so that past-task loss does not rise. — [arXiv 1706.08840](https://arxiv.org/abs/1706.08840)
- **A-GEM (Chaudhry et al., ICLR 2019, arXiv 1812.00420; abstract only).** An averaged, cheaper version of GEM, with an efficiency close to EWC. — [arXiv 1812.00420](https://arxiv.org/abs/1812.00420)
- **OGD (Farajtabar et al., AISTATS 2020, arXiv 1910.07104; abstract only).** Projects new-task gradients "onto a subspace in which the neural network output on previous task does not change". It stores gradient directions, not raw data. — [arXiv 1910.07104](https://arxiv.org/abs/1910.07104)
- **GPM (Saha et al., ICLR 2021, arXiv 2103.09762; abstract only).** Takes gradient steps orthogonal to subspaces found by SVD of past-task activations, and stores the bases as memory. — [arXiv 2103.09762](https://arxiv.org/abs/2103.09762)
- **Adam-NSCL (Wang et al., CVPR 2021, arXiv 2103.07113; abstract only).** Projects Adam's candidate update into the approximate null space of the uncentred feature covariance of previous tasks, per linear layer. — [arXiv 2103.07113](https://arxiv.org/abs/2103.07113)
- **TRGP (Lin et al., ICLR 2022, arXiv 2202.02931; abstract only).** Adds a "trust region" that selects related old tasks layer by layer, plus scaled reuse of frozen weights, while updating orthogonally to the subspaces of old tasks. — [arXiv 2202.02931](https://arxiv.org/abs/2202.02931)
- **PEGP (arXiv 2405.13383, 2024; abstract only).** Recasts Adapter, LoRA, Prefix-tuning and Prompt-tuning as gradient projection and applies orthogonal projection to them. Its abstract names "zero-shot generalization collapse" as a problem the method addresses, and it is evaluated on ViT and CLIP. This is the nearest projection method for adapters and LoRA; its subspace comes from old features. — [arXiv 2405.13383](https://arxiv.org/abs/2405.13383)
- **FPCD (arXiv 2507.19839, 2025; abstract only).** Projects gradients onto layer-adaptive approximate null spaces of earlier tasks' activations (Gram matrices). It adds contrastive distillation to CLIP on a small reference set to keep zero-shot cross-modal relations. On MTIL it reports 65.2% Transfer. — [arXiv 2507.19839](https://arxiv.org/abs/2507.19839)
- **ZSCL (Zheng et al., ICCV 2023, arXiv 2303.06628; abstract only).** Protects CLIP's zero-shot transfer by distilling the current model towards the initial one on an unlabelled reference dataset, and by weight averaging. — [arXiv 2303.06628](https://arxiv.org/abs/2303.06628)
- **ProGrad (Zhu et al., ICCV 2023, arXiv 2205.14865; abstract only).** Prompt tuning can damage "other classes in the VLM vocabulary". ProGrad updates the prompt only along gradients aligned with, or not conflicting with, the gradient of a KL loss to the hand-crafted prompt's predictions. It is a data-free, fixed (not learned) gradient constraint that protects untrained vocabulary. — [arXiv 2205.14865](https://arxiv.org/abs/2205.14865)
- **KgCoOp (Yao et al., CVPR 2023, arXiv 2303.13283; abstract only).** A regulariser that keeps the learned-prompt text embeddings close to hand-crafted ones, so unseen classes are not lost. — [arXiv 2303.13283](https://arxiv.org/abs/2303.13283)

### Inferences
- For never-labelled class words in SAM 3, the frozen model's own scores for those words on the training images are a ready protected signal. The fixed baselines are a ProGrad-style conflict filter and a GPM- or Adam-NSCL-style null-space projection built from those words' query features. In the repo's terms, the anchor (`prereg/predict_sam3ft_anchor.md`) is already a distillation of this kind. Direction A's meta-learned controller has to beat these fixed constraints, and the anchor, at equal labels.
- No projection method found uses a learned subspace or filter whose training signal is hidden labelled classes. That combination is open, as far as these sources show.

### Gaps
- I did not search the 2022-2026 continual semantic segmentation literature on projection (for example, segmentation-specific null-space methods). Another researcher may cover it.
- Variants named in the search result but not read: GNSP (arXiv 2507.19839 is FPCD; GNSP appeared only on an aggregator page), KeepLoRA, AEGIS. They are not cited here.

## Q3. Learned optimisers and meta-learned regularisers: do any target retention of zero-shot ability?

### Takeaway
Meta-learned regularisers exist (MetaReg, 2018, for domain generalisation). Learned optimisers for pretrained models exist (Narrowing the Focus, 2024). The one that targets zero-shot retention is ProMetaR (Q4): it meta-learns a gradient modulation of a regulariser so that prompt tuning keeps CLIP's general knowledge. I found no learned optimiser aimed specifically at keeping zero-shot or unseen-class performance in dense prediction.

### Cited Findings
- **MetaReg (Balaji, Sankaranarayanan & Chellappa, NeurIPS 2018; proceedings page and search snippets only).** Learns a regularisation function by meta-learning across source domains, for domain generalisation. It argues that MAML-style objectives are less suited because no target-domain samples are available. — [NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/647bba344396e7c8170902bcf2e15551-Abstract.html)
- **Narrowing the Focus: Learned Optimizers for Pretrained Models (arXiv 2408.09310; search snippet only).** Learned optimisers for fine-tuning pretrained models. The snippet says fine-tuned VeLO drops sharply outside its meta-training regime. — [arXiv 2408.09310](https://arxiv.org/abs/2408.09310)
- **PEFT-MetaR (IJCV 2025; search snippet only).** Extends meta-learned regularisation to adapters and prompt tuning, and reports gains on seen and unseen tasks. Not read. — [Springer](https://link.springer.com/article/10.1007/s11263-025-02693-z)

### Inferences
- The learned-optimiser literature reports that learned update rules degrade outside their meta-training distribution (Narrowing the Focus snippet). This is a direct risk for Direction A: the controller is meta-trained on hidden labelled classes and deployed on never-labelled ones, which can differ systematically. In the repo, never-labelled classes collapse into labelled neighbours (Yan, arXiv 2611.11926; repo V and U results).

### Gaps
- PEFT-MetaR and Narrowing the Focus were not read beyond snippets. Their objectives are unverified.

## Q4. Meta-learned fine-tuning of vision-language models so that zero-shot or unseen-class performance survives

### Takeaway
This is the closest prior art, and it is close. ProMetaR (CVPR 2024) splits each batch by class into a training and a validation part, takes an inner step on the training classes with a learned (MLP) sigmoid modulation of the regulariser's gradient, and updates the modulator on the validation classes. MetaPrompt (2022) also uses episodes so that a prompt tuned on one class or domain does well on another. Both are CLIP image classification with soft prompts.

What remains new in Direction A, against these:
1. A promptable segmentation model with an adapter or LoRA, not CLIP prompts.
2. The outer objective is damage to the hidden classes: their IoU, plus which class takes their pixels through the threshold and argmax. It is not cross-entropy on validation classes.
3. The protected classes stay unlabelled at deployment. In ProMetaR and MetaPrompt, "new" classes are evaluation-only, so the setting is similar, but the measure and the task are not.
4. A few-label remote-sensing regime with equal-label baselines.

Points 1 and 4 are applications. Point 2 is the only part with a method-level claim, and it is narrow.

### Cited Findings
- **ProMetaR (Park, Ko & Kim, Korea University; arXiv 2404.00851, CVPR 2024 by the paper's arXiv listing; full method read).**
  - "ProMetaR meta-learns both the regularizer and the soft prompts."
  - The regulariser's gradient is modulated as σ(m_φ) ⊙ g_reg, where m_φ comes from an MLP on [g ‖ g_reg].
  - The inner step is Θ̂ = Θ − α(g + M_φ(g_reg; g)). In the outer loop, Θ and φ are updated on an augmented validation set.
  - "We divide the batch into the training and validation set based on the class of the sample."
  - Task augmentation (manifold mixup) makes "virtual tasks" against meta-overfitting.
  - The abstract reports that meta-learning alone improves base classes and hurts new classes, which is why the regulariser and augmentation were added (search summary). — [arXiv 2404.00851](https://arxiv.org/abs/2404.00851)
- **MetaPrompt (Zhao et al., "Learning Domain Invariant Prompt for Vision-Language Models", arXiv 2212.04196; method read).**
  - "A meta-learning-based prompt tuning algorithm that explicitly constrains the task-specific prompt tuned for one domain or class to also achieve good performance in another domain or class."
  - "We utilize gradients on meta-test subtasks to regularize parameters, i.e., prompts."
  - Base-to-new evaluation on 11 datasets, including EuroSAT. — [arXiv 2212.04196](https://arxiv.org/abs/2212.04196)
- **Promise (Liang et al., ICLR 2026; full text read).** A dual-loop meta-finetuning of CLIP token embeddings. The inner and outer loops use disjoint *prompt-template* subsets, not class subsets. It adds learned per-prompt weights and a module that gives each token its own learning rate. It reports base-to-novel gains. The controller form (learned per-token learning rates) is close to Direction A; the held-out unit (templates) is different. — [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/efea55b42aef36c146592ce077b8734d-Paper-Conference.pdf)
- **SAR (arXiv 2502.11969; search snippet only).** Not meta-learning. It uses ChatGPT-4o to produce novel classes related to the base classes, as "potential unseen classes" during prompt tuning. — [arXiv 2502.11969](https://arxiv.org/abs/2502.11969)
- **Open-vocabulary segmentation with episodic pseudo-unseen splits of the labelled classes:** a targeted search found no such paper. The nearest hits were few-shot-segmentation episodic training (MaskSplit) and seen/unseen splits used only for evaluation. — [search hit: MaskSplit, WACV 2022](https://openaccess.thecvf.com/content/WACV2022/papers/Amac_MaskSplit_Self-Supervised_Meta-Learning_for_Few-Shot_Semantic_Segmentation_WACV_2022_paper.pdf)

### Inferences
- "Split the labelled classes, update on one part, meta-learn a gradient modulator so the held-out part is not harmed" is ProMetaR's recipe. A contribution sentence for Direction A cannot claim the episodic class split or the learned gradient modulation. It must cite ProMetaR and MetaPrompt, and La-MAML, Meta-SGD and MEND for the controller.
- The candidate novelty is narrow: a segmentation-specific damage objective (hidden-class IoU and argmax capture after threshold and argmax), measured on a concept-promptable segmenter at a few labels. Its value is empirical and must be shown against these baselines at equal labels and equal compute:
  - ProMetaR's own form, with outer cross-entropy on the hidden classes;
  - ProGrad- or GPM-style fixed constraints;
  - the repo's anchor, scope, WiSE-FT and negatives arms.
- Closed results that predict failure (CLAUDE.md §1 asks for this check; my reading):
  1. Transfer from one class population to another failed repeatedly in this repo: the combiner X, Stage 0 C2, amortcal, and the cross-dataset student.
  2. Never-labelled classes collapse into their labelled neighbours (Yan; repo V and U). Hidden labelled classes may not reproduce this, because they still get gradients through the training images.
  3. The anchor and scope results already give large never-labelled gains with fixed rules (SA − FT on H, +3.7 to +13.8). A learned controller has to add beyond them.

  That is at least two closed results predicting difficulty, so a pre-registration would have to name what is different this time.

### Gaps
- I did not verify that ProMetaR's "new" classes are evaluated with no labels at test time beyond the standard base-to-new protocol (it is the standard protocol, so they should be). I also did not check whether it reports per-class damage.
- No 2025-2026 work applying meta-learned update control to SAM, SAM 3 or open-vocabulary segmentation was found. The search was limited to about 6 web queries, so absence is not proof.
- Not read: "Learning to Learn Better Visual Prompts" (AAAI), MergeTune (arXiv 2601.10497), GLAD (arXiv 2507.13089). They appeared in results as base-to-novel tuning methods.
