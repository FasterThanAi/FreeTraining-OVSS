#!/usr/bin/env bash
# Waits for stage 1 of the second base model, then runs stage 2 (200 tiles; user's approval 22 Dec). One GPU job at a time.
# Stage 2 starts only if stage 1 ended with its DONE line; a 2-tile smoke test of the 200-tile path comes first.
#   nohup bash scripts/queue_clip_stage2.sh > ~/logs/clip_queue.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
L1=$HOME/logs/clip_base.log; L2=$HOME/logs/clip_base_stage2.log
stop() { echo "!! $*"; echo "CLIP_QUEUE_STOPPED  $(date)"; exit 1; }
echo "waiting for stage 1  $(date)"
while pgrep -f "run_[c]lip_base.sh" > /dev/null; do sleep 60; done
grep -q "^CLIP_BASE_DONE stage 1" "$L1" || stop "stage 1 did not finish: $(tail -n 2 "$L1" | tr '\n' ' ')"
pgrep -af 'run_.*\.sh' | grep -v queue_clip && stop "another runner is active"
echo "smoke test of the 200-tile path  $(date)"
cd ~/SegEarth-OV || stop "no ~/SegEarth-OV"
O=$HOME/fable_outputs/clip_base
"$HOME/miniforge3/envs/coninfer/bin/python" "$REPO/scripts/clip_adapt.py" draw --dataset uavid --draws 0 --stage 2 --limit 2 --out "$O" \
  --lr-file "$REPO/results/clip_base/dev_lr.json" > "$O/smoke2.txt" 2>&1
grep -q "^SMOKE uavid DONE" "$O/smoke2.txt" || stop "smoke failed: $(tail -n 3 "$O/smoke2.txt")"
cd "$REPO" || stop "no $REPO"
echo "stage 2 starts  $(date)"
STAGE=2 BUDGET_H=20 bash scripts/run_clip_base.sh > "$L2" 2>&1
tail -n 1 "$L2"
echo "CLIP_QUEUE_DONE  $(date)"
