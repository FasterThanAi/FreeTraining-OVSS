#!/usr/bin/env bash
# Where fine-tuned SAM 3's pixels come from (prereg/predict_sam3ft_pixels.md). GPU, segov3, ~4-6 h. Descriptive.
#   0  waits for the fine-tuning phases, the ensemble control, the 200-tile fused fine-tune and the region run;
#      self-test, files, paths, disk
#   1  smoke: first dataset, draw 0, 2 tiles (n25 reload; n5 with 3 steps)
#   2  per dataset: n25 (recorded weights reloaded), then n5 (same-seed retrain); resumable per unit; stop at 12 h
#   3  scorecard, commit, push
#   nohup bash scripts/run_sam3ft_pixels.sh > ~/logs/sam3ft_pixels.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_OUT:-$HOME/fable_outputs/sam3ft}
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-12}
X="$REPO/scripts/sam3ft_pixels.py"
die() { echo "!! $*"; echo "SAM3FT_PIXELS_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_ens|run_[s]am3ft_f200|run_[s]am3ft_region|run_[s]am3ft_fuse|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
git ls-files --error-unmatch prereg/predict_sam3ft_pixels.md > /dev/null 2>&1 || die "pre-registration not committed"
python "$X" selftest > "$O/px_selftest.txt" 2>&1; tail -n 1 "$O/px_selftest.txt" | grep -q 'SAM3FT-PIXELS-SELFTEST PASS' \
  || { cat "$O/px_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  for n in 5 25; do [ -f "$O/F_${ds}_d${d}_n${n}.npz" ] || die "missing recorded unit F_${ds}_d${d}_n${n}"; done
  [ -f "$O/W_${ds}_d${d}_n25.pt" ] || die "missing saved weights W_${ds}_d${d}_n25.pt"
  [ -f "$HOME/outputs/promptb/pub_${ds}_d${d}.npz" ] || die "missing Stage B pub_${ds}_d${d}"
done; done
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 1 ] || die "only ${free} GB free"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
paths() { python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])))
PY
}
declare -A EV CAL
for ds in $ONLY; do
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
done

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke_px"; mkdir -p "$O/smoke_px"
for f in "$O"/F_${first}_d0_n5.npz "$O"/F_${first}_d0_n25.npz "$O"/W_${first}_d0_n25.pt; do ln -s "$f" "$O/smoke_px/"; done
for u in n25 n5; do
  python "$X" run --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
    --out "$O/smoke_px" --units $u --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" | tail -n 8
done
[ "$(grep -c "smoke ok" "$O/smoke_px/px_${first}.txt")" -ge 2 ] || die "smoke failed"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished units are kept"; die "BUDGET"; }
  echo "#### $ds  $(date)  (${el} h so far)"
  python "$X" run --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$O" \
    --units n25,n5 2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" \
    | tee -a "$O/px_run_${ds}.txt"
  tail -n 1 "$O/px_run_${ds}.txt" | grep -q "PIXELS $ds DONE" || die "$ds stopped (see $O/px_run_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_pixels.md" --json "$RES/sam3ft_pixels.json" > "$O/card_px.txt" 2>&1 \
  || { tail -n 20 "$O/card_px.txt"; die "card failed"; }
grep -E "^\| X[0-9]" "$RES/SCORECARD_pixels.md"
for ds in $ONLY; do grep -E "G-|⛔|published discarded" "$O/px_${ds}.txt" > "$RES/px_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/sam3ft_pixels.log" "$RES/sam3ft_pixels_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Where fine-tuned SAM 3's pixels come from (prereg/predict_sam3ft_pixels.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_PIXELS_DONE  $(date)"
