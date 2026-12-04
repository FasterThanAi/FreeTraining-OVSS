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
