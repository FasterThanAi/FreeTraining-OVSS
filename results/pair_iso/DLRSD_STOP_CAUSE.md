# Pair-isolated deferral: DLRSD stop (17 Dec 19:02) — cause

`IndexError: index 17 is out of bounds for axis 1 with size 17` in `decide_pi` (traceback in
`~/fable_outputs/lora_mix/runPI_dlrsd.txt`). DLRSD has 17 classes and no catch-all; the segmentor sends sub-threshold
pixels to `bg_idx = 17`, a sink outside the score columns. When LoRA rejected a pixel (a* = 17) the rule read the
zero-label score of column 17. Our code fault: the self-test covered only datasets with a catch-all column.
Gates before the crash passed on DLRSD (G-init, G-lambda0, G-restore exact). Fix: a* = sink has no score, so u* wins iff
it passes its threshold (clarification C1 in the pre-registration); two self-test cases added. LoveDA, Potsdam,
Vaihingen, UAVid completed with G-rep exact and are unaffected (catch-all column present).

## Second stop (17 Dec 19:05), before any GPU work
The DLRSD-only relaunch (`ONLY=dlrsd`) stopped in its smoke step: the smoke always used Potsdam, whose image paths
are set only when Potsdam is selected (`EV[$1]: unbound variable`). Runner fault; the smoke now uses the first
selected dataset. No code path of the rule changed.
