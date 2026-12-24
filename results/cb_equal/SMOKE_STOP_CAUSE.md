# ConceptBank runner: smoke stop 20 Dec 05:49 — cause

**Stop:** step 1 smoke (LoveDA d0 n5, 2 tiles), `RuntimeError: indices should be either on cpu or on the same device
as the indexed tensor (cpu)` at their `sam3_ovss.py:279` (`self.bg_thr_per_class[idx]`). No prediction map, no score.

**Cause: our wrapper (code fault).** Their segmentor stores the per-class background thresholds as a registered buffer
(`register_buffer("bg_thr_per_class", ...)`, `sam3_ovss.py:150`), created on the CPU. Both of their entry points move
the built model to the device: `eval.py` runs through mmengine's `Runner.from_cfg` (which moves the model) and `app.py`
calls `model.to(device)`. Our `build_model` built the model with `MODELS.build` and never moved it, so the buffer stayed
on the CPU while `seg_pred` was on the GPU. Both the released RS bank (LoveDA, Potsdam, Vaihingen, iSAID) and our
built LoveDA n5 bank have non-zero per-class thresholds, so every run, including the G-repro pilot, would have stopped.

**Not the cause:** their code, the pinned commit, the bank builder (the n5 bank was built), the design.

**Fix:** `build_model` calls `model.to(torch.device('cuda'))` before `eval()`, as their Runner does. Self-test adds a
static check of this and a check that their re-assignment branch keeps the tensor a buffer. Runner wait now also
covers the FSS-control runner (the old wait checked only the seed runner and GPU memory, so it could have started in a
gap between FSS steps). Nothing else changed; G-repro (49.4 ± 1.0) still decides whether their pipeline runs as
published under our wrapper. Amendment A1 in the pre-registration.
