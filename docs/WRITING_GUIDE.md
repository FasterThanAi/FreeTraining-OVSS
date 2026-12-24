# How the paper is written (22 Dec 2026)

Sources read: Mensh and Kording, "Ten simple rules for structuring papers" (PLoS Comput. Biol. 13(9), 2017; full text);
Gopen and Swan, "The Science of Scientific Writing" (American Scientist 78, 1990; first half); Lipton, "Heuristics for
Scientific Writing" (2018 blog; most of it); the TGRS information for authors (2023 PDF: single-blind review, charge for
pages beyond 6). Seen as search summaries only: Peyton Jones, "How to write a great research paper"; Martinez and
Mammola 2021 (more jargon in title and abstract, fewer citations; correlational, one field).

| rule | source | how it is applied here |
|---|---|---|
| One central message, repeated; everything else said once | Mensh and Kording 1, 4 | adapt the model; protect the unlabelled classes; label where you map |
| Abstract = context, gap, "here we", results, meaning; no abbreviations | Mensh and Kording 5 | rewritten in that order; at most five numbers |
| Results = declarative statements; subsection titles state the finding | Mensh and Kording 7 | all result headings are sentences |
| Paragraph = question, evidence, answer (last sentence) | Mensh and Kording 3, 7 | every results paragraph |
| Same thing, same word | Mensh and Kording 4 | term list below |
| Important item at the end of the sentence, known item at the start; verb next to its subject | Gopen and Swan | sentence pass |
| Short sentences; no intensifiers; no claim a reader could dispute in isolation | Lipton | target: under 22 words on average, few over 35 |
| Captions of 1-3 lines, conclusion first | Lipton; Mensh and Kording 7 | captions shortened |
| Methods in a table, recipe in the supplement | review v6 (R9: fragmented, jargon) | Table "thirteen uses"; recipes in the supplement |

**Numbers.** Running text gives rounded absolute values with a word for the direction ("gains 8.7 points"), from
`numbers_round.tex` (generated; the generator stops if the sign does not match the word). Two decimals and intervals live
in tables and the supplement. Results text should stay under 6 numbers per 100 words (it had 16).

**Terms.** zero-label model; tuned rule (per-class thresholds and scales); learned words; textual inversion; network (the
small one); frozen fusion (network + frozen SAM 3); fine-tune (after the encoders); deep fine-tune (also the top 8 blocks);
LoRA; "+ network" for a fused arm; unlabelled classes (classes nobody labelled); deferral; points (of land-cover mIoU).

Check: `python scripts/readability.py paper_equal/main.tex`. Nothing removed from the main text is lost: the full text of
the earlier version is in the supplement's sections "Recipes" and "Results in full".
