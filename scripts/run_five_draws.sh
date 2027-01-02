#!/usr/bin/env bash
# SAM 3 adapted with 5 tiles on seven further draws (prereg/predict_five_draws.md). GPU, segov3, about 23-24 h (18 h with ARMS="FT LR"); stop at 28 h. Resumes where it stopped.
#   nohup bash scripts/run_five_draws.sh > ~/logs/five_draws.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=$(cd "$(dirname "$0")/.." && pwd); SEG3=~/SegEarth-OV-3; O=$HOME/fable_outputs/five_draws
PY=$HOME/miniforge3/envs/segov3/bin/python; X="$REPO/scripts/five_draws.py"
ARMS=${ARMS:-FT LR LW}; BUDGET_H=${BUDGET_H:-28}
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|cache meta|catch-all"
die() { echo "!! $*"; echo "FIVE_STOPPED  $(date)"; exit 1; }
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 checks  $(date)"
cd "$REPO" || die "no repo"
git diff --quiet HEAD -- prereg/predict_five_draws.md scripts/five_draws.py scripts/sam3_finetune.py scripts/sam3ft_lora.py scripts/prompt_stageb.py scripts/label_curve.py || die "the plan or the code has uncommitted changes"
mkdir -p "$O"
CUDA_VISIBLE_DEVICES= "$PY" "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q "SELFTEST PASS" || { tail -n 20 "$O/selftest.txt"; die "self-test"; }
CUDA_VISIBLE_DEVICES= "$PY" "$X" plan 2>&1 | tee "$O/plan.txt" | grep -E "G-sub|DONE"; grep -q "PLAN DONE" "$O/plan.txt" || die "G-sub"
CUDA_VISIBLE_DEVICES= "$PY" "$X" tuned 2>&1 | tee "$O/tuned.txt" | grep -E "G-zero|DONE"; grep -q "TUNED DONE" "$O/tuned.txt" || die "G-zero / tuned rule"
[ "$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)" -ge 3 ] || die "under 3 GB of disk"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
paths() { "$PY" - "$1" 2>/dev/null <<'P'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
P
}
declare -A EV CAL
for ds in "${!CFG[@]}"; do
  case $ds in
    uavid)     EV[$ds]=$HOME/data/uavid/img_dir/val; CAL[$ds]=$HOME/data/uavid_train_real/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
  [ -d "${EV[$ds]}" ] && [ -d "${CAL[$ds]}" ] || die "image folders of $ds: ${EV[$ds]} ${CAL[$ds]}"
done
args() { echo "--dataset $1 --config configs/${CFG[$1]} --img-ev ${EV[$1]} --img-cal ${CAL[$1]}"; }
[ "${CHECK_ONLY:-0}" = 1 ] && { echo "CHECKS PASS (nothing run on the GPU)"; exit 0; }

echo "######## waiting for GPU jobs above 1 GB  $(date)"
while [ "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)" -gt 0 ]; do sleep 60; done
T0=$(date +%s); left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 1 smoke and G-rep (Potsdam, draw 1 of the paper)  $(date)"
for arm in $ARMS; do
  l="$O/smoke_$arm.txt"
  timeout 1500 "$PY" "$X" train --arm "$arm" $(args potsdam) --draws 3 --limit 2 --out "$O/smoke/$arm" > "$l" 2>&1 || { tail -n 15 "$l"; die "smoke $arm"; }
  grep -q "smoke: s/step" "$l" || { tail -n 15 "$l"; die "smoke $arm"; }
  grep -hE "G-init|G-hook|G-restore|smoke:" "$l"
done
for arm in $ARMS; do
  timeout 5400 "$PY" "$X" train --arm "$arm" $(args potsdam) --draws 0 --out "$O/rep/$arm" > "$O/rep_$arm.txt" 2>&1 || { tail -n 15 "$O/rep_$arm.txt"; die "G-rep run $arm"; }
done
"$PY" "$X" rep --arms "$ARMS" 2>&1 | tee "$O/rep.txt" | grep -E "G-rep|REP"; grep -q "REP PASS" "$O/rep.txt" || die "G-rep"

echo "######## 2 runs: $ARMS  $(date)"
for arm in $ARMS; do for ds in loveda potsdam vaihingen uavid dlrsd; do
  s=$(left); [ "$s" -gt 600 ] || { echo "  time limit of ${BUDGET_H} h reached before $arm $ds: the card marks it as not tested"; break 2; }
  echo "#### $arm $ds  $(date)  ($(( ($(date +%s) - T0) / 60 )) min so far)"
  l="$O/run_${arm}_${ds}.txt"
  timeout "$s" "$PY" "$X" train --arm "$arm" $(args "$ds") 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$l" | grep --line-buffered -E "G-|FT_B|L_B|DONE|⛔"
  tail -n 1 "$l" | grep -q "FIVE $arm $ds DONE" || { [ "$(left)" -le 60 ] && { echo "  time limit reached during $arm $ds"; break 2; }; die "$arm $ds (see $l)"; }
done; done

echo "######## 3 scorecard  $(date)"
cd "$REPO" && "$PY" "$X" card 2>&1 | grep -vE "$FILT" | tee "$O/card.txt"; grep -q "CARD DONE" "$O/card.txt" || die "card"
cp "$O/rep.txt" results/five_draws/G_REP.txt
git add results/five_draws && git commit -q -m "SAM 3 adapted with 5 tiles on seven further draws: runs and scorecard

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" -- results/five_draws && echo "  committed (not pushed)"
echo "FIVE_DONE  $(date)"
