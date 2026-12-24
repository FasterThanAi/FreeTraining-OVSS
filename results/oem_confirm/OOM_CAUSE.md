# Stop of 23 Dec 18:34 (LoRA, partition 1, draw 0, CUDA out of memory): cause, our code

- **Stopped:** the first never-labelled unit, between steps 50 and 100. No score was written. Finished and kept: LoRA at 25 tiles (3 draws), G-rep.
- **Cause.** With grass, tree and building ignored, one training tile of draw 0 has no labelled pixel (steps 8, 32, 55, 80, ...). The loop
  still builds each query's graph, runs no backward for it, and kept it while building the next query's. The fix of 5 Dec released it
  only at the end of the step. No other unit of this study has such a tile (`scripts/oem_oom_diag.py tiles`).
- **Measured** (`scripts/oem_oom_diag.py gpu 12`, peak allocated per step): empty step 8 13.73 GiB, all others ≤ 12.76. After the fix step 8
  is 12.66 and the rest unchanged. Steps 8 and 32 had passed; a later one failed with other programs holding about 1.3 GB.
- **Fix, memory only:** the query's graph is released before the next query. The forward passes, random numbers, loss and updates are the same.
- **Not the cause:** the disk clean-up of the same evening, which began after the stop.
- The smoke test could not see it: it used two tiles, neither empty, on partition 0.
