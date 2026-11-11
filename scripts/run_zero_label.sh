#!/usr/bin/env bash
# Zero target labels (prereg/predict_zero_label.md). GPU, about 4 h. segov3 env, read-only use.
#   0  self-test (CPU, synthetic)
#   1  per dataset: prep (pseudo-labels, CPU) -> train 3 students (GPU) -> score (GPU); gates stop a dataset
#   2  card (generated from the prediction list), commit, pull --rebase, push to fable/research
# Resumable. One GPU job at a time: waits while another runner or GPU process is active.
#   cd ~/fable-ovss && nohup bash scripts/run_zero_label.sh > ~/logs/zero.log 2>&1 &
#   sleep 3; tail -F ~/logs/zero.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/fable_outputs/zero}
RES=$REPO/results/zero_label
BRANCH=fable/research
DATASETS=${DATASETS:-"dlrsd vaihingen uavid potsdam loveda"}
PY=$HOME/miniforge3/envs/segov3/bin/python
F='⚠️|note:|cache meta|⭐'
die() { echo "!! $*" >&2; exit 1; }
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on $BRANCH"
git log -1 --format=%H -- prereg/predict_zero_label.md | grep -q . || die "the pre-registration is not committed"
mkdir -p "$OUT" "$RES"
echo "######## 0 self-test  $(date)"
CUDA_VISIBLE_DEVICES= nice -n 10 $PY scripts/zero_label.py selftest > "$OUT/selftest.txt" 2>&1
tail -n 1 "$OUT/selftest.txt" | grep -q 'ZERO-LABEL-SELFTEST PASS' || { tail -n 40 "$OUT/selftest.txt"; die "self-test failed"; }
echo "  self-test passes"
echo "######## waiting for the GPU  $(date)"
while pgrep -f "run_prompt_stagec.sh|run_rskt_price.sh|run_specialist_tree.sh" > /dev/null || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 60; done
echo "######## 1 run  $(date)"
failed=""
for ds in $DATASETS; do
  if [ -f "$OUT/Z_$ds.npz" ]; then echo "  $ds: done before"; continue; fi
  { nice -n 10 $PY scripts/zero_label.py prep --dataset "$ds" --out "$OUT" 2>&1 | grep -Ev "$F"; [ "${PIPESTATUS[0]}" = 0 ]; } \
    && { $PY scripts/zero_label.py train --dataset "$ds" --out "$OUT" 2>&1 | grep -Ev "$F"; [ "${PIPESTATUS[0]}" = 0 ]; } \
    && { $PY scripts/zero_label.py score --dataset "$ds" --out "$OUT" 2>&1 | grep -Ev "$F"; [ "${PIPESTATUS[0]}" = 0 ]; } \
    || { echo "!! $ds stopped (a gate?)"; failed="$failed $ds"; }
done
[ -z "$failed" ] || echo "!! datasets that stopped:$failed"
echo "######## 2 card, commit, push  $(date)"
nice -n 10 $PY scripts/zero_label.py card --out "$OUT" || die "card failed"
[ -s "$RES/SCORECARD.md" ] || die "card wrote no scorecard"
cp ~/logs/zero.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Zero target labels: results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" \
  && git pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "$BRANCH" && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase origin $BRANCH && git push origin $BRANCH"
[ -z "$failed" ] && echo ALL_DONE || echo "DONE_WITH_STOPPED_DATASETS:$failed"
