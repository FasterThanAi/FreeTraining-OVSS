#!/usr/bin/env bash
# LoRA of SAM 3 at 25 tiles (prereg/predict_sam3ft_lora.md, L1-L4, A0). GPU, segov3. Queued after FTES.
#   0  self-tests (CPU), recorded files, paths, disk
#   1  smoke: n25 and U25 paths, first dataset, draw 0, 2 tiles, 3 steps; peak memory must stay <= 15.5 GB
#   2  per dataset: L25 (draws 0-2), hindsight rates L25lr025 and L25lr4 (draw 0), the never-labelled unit (draws 0-2)
#   3  scorecard, commit, push. Budget stop at 22 h.
#   nohup bash scripts/run_sam3ft_lora.sh > ~/logs/sam3ft_lora.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
REC=$HOME/fable_outputs/sam3ft
O=${LORA_OUT:-$HOME/fable_outputs/sam3ft_lora}
PCD=$HOME/outputs/promptc
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-22}
X="$REPO/scripts/sam3ft_lora.py"
die() { echo "!! $*"; echo "SAM3FT_LORA_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000"

echo "######## waiting for the FTES runner, then for any compute process  $(date)"
while pgrep -f "run_[s]am3ft_ftes" > /dev/null; do sleep 60; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')" ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 self-tests, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
grep -q "Amendment A0" prereg/predict_sam3ft_lora.md || die "pre-registration or amendment A0 missing"
mkdir -p "$O"
python "$X" selftest > "$O/lora_selftest.txt" 2>&1; tail -n 1 "$O/lora_selftest.txt" | grep -q 'SAM3FT-LORA-SELFTEST PASS' \
  || { cat "$O/lora_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  for f in "$REC/F_${ds}_d${d}_n25.npz" "$REC/F_${ds}_d${d}_E25.npz" "$PCD/C_${ds}_d${d}_n25.npz" \
           "$HOME/fable_outputs/sam3ft_anchor25/Y_FT_${ds}_d${d}.npz"; do [ -f "$f" ] || die "missing $f"; done
done; done
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 3 ] || die "only ${free} GB free"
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
args() { echo "--dataset $1 --config configs/${CFG[$1]} --img-ev ${EV[$1]} --img-cal ${CAL[$1]}"; }

echo "######## 1 smoke (n25 and U25 paths)  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
python "$X" run-n25 $(args "$first") --out "$O/smoke" --units L25 --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILT" | tail -n 12
grep -q "smoke:" "$O/smoke/log_${first}.txt" || die "n25 smoke failed"
pk=$(grep -o "peak [0-9]* MB" "$O/smoke/log_${first}.txt" | tail -n 1 | tr -dc 0-9)
echo "  smoke peak ${pk} MB"
[ -n "$pk" ] && [ "$pk" -le 15872 ] || die "peak ${pk} MB above 15.5 GB: amendment (activation checkpointing) needed"
grep -q "G-hook: .*✅" "$O/smoke/log_${first}.txt" || die "G-hook failed in the smoke"
python "$X" run-u25 $(args "$first") --out "$O/smoke" --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILT" | tail -n 12
grep -q "smoke ok" "$O/smoke/a25_FT_${first}.txt" || die "U25 smoke failed"

echo "######## 2 runs  $(date)"
run() {  # name, done-marker, command...
  local name=$1 mark=$2; shift 2
  local l; l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $name"
  echo "#### $name  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/run_${name}.txt"
  tail -n 1 "$O/run_${name}.txt" | grep -q "$mark" || die "$name stopped or budget reached (see $O/run_${name}.txt)"
}
for ds in $ONLY; do
  run "${ds}_L25"  "TRAIN $ds L25 DONE"            python "$X" run-n25 $(args "$ds") --out "$O" --units L25
  run "${ds}_hind" "TRAIN $ds L25lr025,L25lr4 DONE" python "$X" run-n25 $(args "$ds") --out "$O" --units L25lr025,L25lr4 --draws 0
  run "${ds}_U25"  "ANCHOR25 FT $ds DONE"          python "$X" run-u25 $(args "$ds") --out "$O"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_lora.md" --json "$RES/sam3ft_lora.json" > "$O/card.txt" 2>&1 \
  || { tail -n 20 "$O/card.txt"; die "card failed"; }
grep -E "^\| L[0-9]|^If L1" "$RES/SCORECARD_lora.md"
for ds in $ONLY; do grep -hE "G-|⛔|FT_B|U / Lab / H" "$O/log_${ds}.txt" "$O/a25_FT_${ds}.txt" > "$RES/lora_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/sam3ft_lora.log" "$RES/sam3ft_lora_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "LoRA of SAM 3 at 25 tiles: runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_LORA_DONE  $(date)"
