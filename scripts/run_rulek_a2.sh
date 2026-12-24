#!/usr/bin/env bash
# Rule K amendment A2: after the task-4 runner ends, rescore the never-labelled unit (U25) with the fixed rule on the
# saved adapters (no training), via the task-4 runner itself (finished units are skipped; BUDGET_B=0: no further training, the card scores what the budget run finished). Log ~/logs/rulek_a2.log
set -u
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "bash scripts/run_[t]ask4.sh" > /dev/null; do sleep 120; done
echo "task-4 runner ended  $(date)"
mv ~/logs/task4.log ~/logs/task4_r2.log 2>/dev/null
BUDGET_R=8 BUDGET_B=0 bash scripts/run_task4.sh > ~/logs/task4.log 2>&1
echo "RULEK_A2_END  $(date)"; tail -n 3 ~/logs/task4.log
