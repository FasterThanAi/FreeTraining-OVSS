# Prior art read for the LoRA arm (4 Dec 2026)

**Biderman et al., "LoRA Learns Less and Forgets Less", TMLR, August 2024 (Featured Certification); arXiv 2405.09673
v2.** Read: the abstract page in full, and the HTML full text to about one third (sections 1-4.3). Sections 4.6 and
after were summarised by the reading tool, not read word for word; cite only what is quoted below.

- Authors: D. Biderman, J. Portes, J. J. Gonzalez Ortiz, M. Paul, P. Greengard, C. Jennings, D. King, S. Havens,
  V. Chiley, J. Frankle, C. Blakeney, J. P. Cunningham.
- "in the standard low-rank settings, LoRA substantially underperforms full finetuning." "Nevertheless, LoRA better
  maintains the base model's performance on tasks outside the target domain." (abstract)
- Domains: code and math for LLMs (HumanEval, GSM8K for learning; HellaSwag, ARC-Challenge, WinoGrande for
  forgetting). Ranks 16, 64, 256 with α = 2r; LoRA on all transformer modules.
- "the extent of forgetting is controlled by rank" (Sec. 4.2); for math, "LoRA and full finetuning seem to lie on
  adjacent learning-forgetting tradeoff curves, with full finetuning offering preferable tradeoffs" (Sec. 4.3).
- Full fine-tuning learns perturbations "with ranks 10-100× higher than typical LoRA configurations" (intro).

**Use in our paper:** the motivation of L2/L3 (does LoRA lose fewer never-labelled classes?) and the reading of L1.
Differences to state: language models, not segmentation; our LoRA has one rank (16) and α = r (theirs α = 2r), fixed
before the run (`prereg/predict_sam3ft_lora.md`).

**Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", arXiv 2106.09685 v2 (16 Oct 2021).** Read 6 Dec
(through a fetch tool): abstract page in full; the HTML text (ar5iv, v2) verbatim through Sec. 6. Sec. 7.1 and later
only in summary: do not cite them. Venue not verified from these pages (the arXiv comments field names none), so it is
cited as an arXiv preprint.
- Authors: E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen.
- Sec. 4.1: h = W0 x + ΔW x = W0 x + B A x (Eq. 3); W0 frozen; "We use a random Gaussian initialization for A and zero
  for B, so ΔW = BA is zero at the beginning of training." "We then scale ΔWx by α/r, where α is a constant in r."
  "As a result, we simply set α to the first r we try and do not tune it."
- Sec. 4.2 / 5.1: they adapt only attention weights, "we only apply LoRA to W_q and W_v in most experiments".
- Abstract: "freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer";
  "LoRA performs on-par or better than fine-tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3"; "no
  additional inference latency" (the update can be merged into W0, Sec. 4.1).

**Use in our paper:** the definition of the LoRA arm. Differences to state: language models; our adapters sit on every
linear layer of SAM 3's 32 ViT blocks and of the fusion transformer (183 modules, 10.4M weights), not only W_q, W_v;
α = r (as Hu et al.'s "set α to the first r we try"; Biderman et al. use α = 2r); B = 0 and A random at the start.
