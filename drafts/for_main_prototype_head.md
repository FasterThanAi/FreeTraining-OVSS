# For main: the prototype head (29–30 Sep). Paste-ready

## Source files

All on `claude/sam3-eccv2026`:

- `PROTO_HEAD_RESULTS.md`, `FEATURE_SCREEN_RESULTS.md`, `results/proto/`
- The prereg chain, in commit order (each file committed before its run):
  - `prereg/predict_feature_separability.md`
  - `predict_prototype_head.md` (v1)
  - `predict_prototype_head_v2.md`
  - `predict_prototype_head_vaihingen.md`
  - `predict_prototype_ablations.md`
  - `predict_prototype_e2e.md`
- Code:
  - `scripts/feature_screen.py`, `proto_head.py`, `proto_ablate.py`, `proto_deploy.py`,
    with tests;
  - `reference/segearthov3_segmentor.py` (`proto_argmax`, `proto_path`, `proto_alpha`: off by
    default, and the published path is unchanged).

## Where to paste

1. Merge the branch.
2. Paste block 1 into `CLAUDE.md`.
3. Paste block 2 into `paper/numbers.tex`.
4. Paste block 3 into the paper, **as a supplementary section**, not as the method.
5. Paste block 4 into `paper/refs.bib`.

**Nothing here edits `paper/` or `CLAUDE.md` on this branch.**

---

## 1. `CLAUDE.md`: insert above the scene-adaptive block

```markdown
### ⛔⭐ THE PROTOTYPE HEAD: real signal, NOT a verified method. @PROTO_HEAD_RESULTS.md, 30 Sep.

**The idea.** SAM 3's prompt-free encoder features (`vision_features`) rank tree against grass
better than its own text head does:
- pair AUC 0.885 against 0.875 from a plain mean prototype;
- DINOv3 adds nothing over them (0.926 = 0.926), so no second model is needed.

**The head.** At the argmax only, add a "looks like" vote:

`pred = argmax_c [log s_c + log w_c + α·cos(f(x), p_c)]`

- `p_c` is the mean feature of class c over labelled tiles.
- The threshold still reads the raw score.
- **This is Tip-Adapter's fusion (Zhang et al. ECCV 2022) moved to dense SAM 3 features. Cite it;
  claim no priority.**

Why it is outside lever 2's family: a per-class scale cannot change the tree-vs-grass pixel
ranking (AUC is scale-invariant), and the vote can.

⛔ **v1 was badly posed.** `s·exp(α(cos−1))` crushed 82–100% of scores into threshold bin 0.
Diagnosed and recorded; v2 was the only re-run.

⭐ **5-fold, from the cache, over both levers:** Potsdam **+1.87 ± 0.84**, Vaihingen
**+1.51 ± 0.45** (5/5 folds each; Vaihingen folds keep whole areas together). Grass/tree gain on
both, including the mirror-image starvation (Potsdam `tree`, Vaihingen `grass`).

⛔⛔ **END TO END, it does NOT verify on both** (`prereg/predict_prototype_e2e.md`):
- One deployment fit per dataset, on 200 / 344 labelled tiles.
- `eval.py` on 300 unseen tiles matches the cache on all 6 rungs, max 0.10.
- **Potsdam C′ − C = +0.14** (real classes −0.07; α fitted 64 against 32 in every fold).
- **Vaihingen +2.39**, but **`clutter` is 72% of it**; real classes +0.81, grass +3.49.
- **E1 fails. The 5-fold numbers are the development record; the measured numbers are what is
  reported.** The likely cause is fit-to-fit instability, which is not measured.

⛔ **NOT label-free.** Prototypes from SAM 3's own confident pixels (93–97% pure) fail on both
datasets:
- Potsdam +1.15, 5/5 folds but misses the gate by 0.07;
- Vaihingen −0.73.

Confident pixels are the easy ones. **Few-shot calibrated, not zero-shot.**

⭐ **Prototypes are cheap:** 10 labelled tiles give +2.47 of +2.80 (Potsdam, head alone), and
25 match the full set (Vaihingen, both levers). ⛔ **α does not transfer across sensors:**
Potsdam's 32 on Vaihingen costs −0.35. ⛔ **On Vaihingen the head alone is +0.05**; it needs
the per-class τ.

⛔ **CLOSED.** No second fusion form, no pseudo-label variant, no refit.
```

---

## 2. `paper/numbers.tex`

```latex
% --- prototype head (PROTO_HEAD_RESULTS.md, 30 Sep) -------------------------
\newcommand{\phAucText}{0.875}      % tree/grass pair AUC, SAM 3 text head, Potsdam
\newcommand{\phAucProto}{0.885}     % same, mean prototype of vision_features
\newcommand{\phCvPot}{+1.87}        % 5-fold C'-C, Potsdam (cache)
\newcommand{\phCvPotSd}{0.84}
\newcommand{\phCvVai}{+1.51}        % 5-fold C'-C, Vaihingen (cache, area-disjoint folds)
\newcommand{\phCvVaiSd}{0.45}
\newcommand{\phEtePot}{+0.14}       % eval.py C'-C, Potsdam, one deployment fit
\newcommand{\phEteVai}{+2.39}       % eval.py C'-C, Vaihingen
\newcommand{\phEteVaiReal}{+0.81}   % same, real classes only
\newcommand{\phEteMaxErr}{0.10}     % max |eval.py - cache| over 6 rungs
\newcommand{\phTenTiles}{+2.47}     % Potsdam head alone, 10 labelled tiles, alpha transferred
\newcommand{\phPseudoPot}{+1.15}    % label-free, Potsdam
\newcommand{\phPseudoVai}{-0.73}    % label-free, Vaihingen
```

---

## 3. Supplementary section (LaTeX)

```latex
\section{A prototype head: signal that does not survive deployment}
\label{sec:proto}

Both levers act on SAM\,3's text-conditioned scores. Any per-class rescaling leaves the ranking of
two classes' pixels unchanged, so neither lever can separate a pair the text head confuses. We
asked whether SAM\,3's prompt-free encoder features could.

On 300 held-out Potsdam tiles, a single mean prototype of \texttt{vision\_features} ranks
\emph{tree} against \emph{grass} at AUC~\phAucProto, above the text head's \phAucText. A DINOv3
satellite backbone adds nothing further, so no second model is needed.

We therefore add a similarity vote at the argmax only,
\[
  \hat{y}(x)=\arg\max_c \big[\log s_c(x)+\log w_c+\alpha\cos(f(x),p_c)\big],
\]
with the threshold reading the raw score as before. This is the fusion of
Tip-Adapter~\cite{zhang2022tipadapter}, and prototypes are the construction of
\cite{snell2017prototypical}; we claim neither. A first form, which multiplied the scores, was
badly posed: it pushed 82--100\% of scores into the lowest threshold bin. We report it and ran
exactly one corrected version.

Pre-registered and five-fold, from the cache, the vote adds \phCvPot$\pm$\phCvPotSd{} mIoU on
Potsdam and \phCvVai$\pm$\phCvVaiSd{} on Vaihingen \emph{on top of both levers}. The gain lands on
the starved green class of each dataset, which are mirror images of each other.

It did not survive deployment. With a single fit and \texttt{eval.py} on 300 unseen tiles, the
pipeline matches the cache to \phEteMaxErr{} mIoU on every rung, yet the gain is \phEtePot{} on
Potsdam. On Vaihingen it is \phEteVai{}, but only \phEteVaiReal{} over the real classes; the rest
is the catch-all.

The ablations locate the cost:
\begin{itemize}
  \item Ten labelled tiles suffice for the prototypes (\phTenTiles{} on Potsdam).
  \item The weight $\alpha$ does not transfer across sensors.
  \item Prototypes built from SAM\,3's own confident pixels, with no labels, give \phPseudoPot{}
        and \phPseudoVai.
\end{itemize}

SAM\,3's encoder therefore holds class information its text head does not use. A few-shot vote
can recover some of it, but in our hands not reliably enough to claim as a method.
```

---

## 4. `paper/refs.bib`

```bibtex
@inproceedings{zhang2022tipadapter,
  title     = {Tip-Adapter: Training-Free Adaption of {CLIP} for Few-Shot Classification},
  author    = {Zhang, Renrui and Zhang, Wei and Fang, Rongyao and Gao, Peng and Li, Kunchang
               and Dai, Jifeng and Qiao, Yu and Li, Hongsheng},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2022}
}
@inproceedings{snell2017prototypical,
  title     = {Prototypical Networks for Few-shot Learning},
  author    = {Snell, Jake and Swersky, Kevin and Zemel, Richard},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2017}
}
```
