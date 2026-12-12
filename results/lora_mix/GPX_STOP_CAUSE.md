# LoRA-mix run stop, 12 Dec 10:00: cause (our code)

**What stopped:** `run_lora_mix.sh` on LoveDA, U25 draw 0, after training and every other gate passed (G-init,
G-hook, G-lambda0, G-restore exact), at G-px: the per-pixel decisions of the LoRA arm differed from its histogram route.
No result file had been written.

**Cause:** `lora_mix.mix` returned the stored float16 score rows unchanged. `sam3ft_scope.decide_rows` bins the
confidence as `conf * NB`; with a float16 `conf` that product is computed in float16 and rounds, so some pixels fall in
the neighbouring bin. The histogram route (`argmax_reorder.hist_at`) works in float32. The per-pixel path was also the
one the deferral arm (DLR) uses, so without the gate DLR would have been decided with wrong bins.

**Checked on real tiles (CPU, LoveDA draw 0, 30 evaluation tiles, fitted thresholds):** decisions on float16 rows
disagree with the histogram route on 18 of 30 tiles; with `mix` returning float32, on 0 of 30. The synthetic self-test
had not caught it because its values did not hit a rounding edge; it now includes a float16 score whose bin differs
between float16 and float32 arithmetic.

**Fix:** `mix` casts to float32 (one line); self-test PASS. Relaunched; finished units are skipped (none existed).
