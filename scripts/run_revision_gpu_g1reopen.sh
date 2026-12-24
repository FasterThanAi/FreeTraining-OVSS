#!/usr/bin/env bash
# G1 re-open (prereg/predict_revision_gpu.md amendment A2): waits for the T10 re-open and a free GPU, then resumes
# part G1 of the revision queue with budgets 25 (LoveDA draws 1, 2; trained networks are reused), 200, 5, under
# gate G-rep'. The name contains "run_revision_gpu" on purpose: the CPR-SAM3 runner waits for it (one GPU job).
#   nohup bash scripts/run_revision_gpu_g1reopen.sh >> ~/logs/revision_gpu.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || exit 1
echo "######## G1 re-open (amendment A2): waiting for the T10 re-open  $(date)"
while pgrep -f "run_[t]10_reopen" > /dev/null; do sleep 60; done
i=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do
  [ $((i % 30)) = 0 ] && echo "  GPU memory in use by something else, waiting  $(date)"; i=$((i + 1)); sleep 60; done
echo "  GPU free  $(date)"
grep -q "Amendment A2" prereg/predict_revision_gpu.md || { echo "!! amendment A2 not found"; exit 1; }
STEPS=G1 G1_BUDGETS="25 200 5" bash scripts/run_revision_gpu.sh
echo "G1_REOPEN_DONE  $(date)"
