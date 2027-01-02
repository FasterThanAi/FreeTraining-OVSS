#!/usr/bin/env bash
# Deferral on the classes that five DLRSD tiles miss (prereg/predict_five_defer.md). GPU, segov3, about 5.3 h; stop at 7 h. Resumes where it stopped.
#   nohup bash scripts/run_five_defer.sh > ~/logs/five_defer.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=$(cd "$(dirname "$0")/.." && pwd); SEG3=~/SegEarth-OV-3; O=$HOME/fable_outputs/five_defer
PY=$HOME/miniforge3/envs/segov3/bin/python; X="$REPO/scripts/five_defer.py"; BUDGET_H=${BUDGET_H:-7}
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|cache meta|catch-all"
die() { echo "!! $*"; echo "DEFER_STOPPED  $(date)"; exit 1; }
cd "$REPO" || die "no repo"
git diff --quiet HEAD -- prereg/predict_five_defer.md scripts/five_defer.py scripts/five_draws.py scripts/sam3_finetune.py scripts/sam3ft_lora.py scripts/sam3ft_scope.py scripts/prompt_stageb.py || die "the plan or the code has uncommitted changes"
mkdir -p "$O"
echo "######## 0 checks  $(date)"
CUDA_VISIBLE_DEVICES= "$PY" "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q "SELFTEST PASS" || { tail -n 20 "$O/selftest.txt"; die "self-test"; }
CUDA_VISIBLE_DEVICES= "$PY" "$X" check 2>&1 | tee "$O/check.txt" | grep -E "G-sub|DONE"; grep -q "CHECK DONE" "$O/check.txt" || die "G-sub / G-pub"
[ "$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)" -ge 4 ] || die "under 4 GB of disk"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
IMG=$("$PY" - 2>/dev/null <<'P'
import os
from mmengine.config import Config
d = Config.fromfile('configs/cfg_dlrsd.py').test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
P
)
[ -d "$IMG" ] || die "image folder: $IMG"
A="--config configs/cfg_dlrsd.py --img-ev $IMG"
echo "######## waiting for GPU jobs above 1 GB  $(date)"
while [ "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)" -gt 0 ]; do sleep 60; done
T0=$(date +%s); left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }
echo "######## 1 smoke  $(date)"
for arm in FT LR; do
  timeout 1500 "$PY" "$X" run --arm $arm $A --draws 3 --limit 2 > "$O/smoke_$arm.txt" 2>&1 || { tail -n 15 "$O/smoke_$arm.txt"; die "smoke $arm"; }
  grep -hE "G-init|G-hook|G-restore|G-pub|smoke ok" "$O/smoke_$arm.txt"
done
echo "######## 2 runs  $(date)"
for arm in FT LR; do
  s=$(left); [ "$s" -gt 600 ] || die "time limit of ${BUDGET_H} h before $arm"
  echo "#### $arm  $(date)"
  timeout "$s" "$PY" "$X" run --arm $arm $A 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/run_$arm.txt" | grep --line-buffered -E "draw [0-9]+:|DONE|⛔|Error"
  tail -n 1 "$O/run_$arm.txt" | grep -q "DEFER $arm DONE" || die "$arm (see $O/run_$arm.txt)"
done
echo "######## 3 scorecard  $(date)"
cd "$REPO" && "$PY" "$X" card 2>&1 | grep -vE "$FILT" | tee "$O/card.txt"; grep -q "CARD DONE" "$O/card.txt" || die "card"
git add results/five_defer && git commit -q -m "Deferral on the classes that five DLRSD tiles miss: runs and scorecard

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" -- results/five_defer && echo "  committed (not pushed)"
echo "DEFER_DONE  $(date)"
