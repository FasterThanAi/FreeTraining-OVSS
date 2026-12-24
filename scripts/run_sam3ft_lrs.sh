#!/usr/bin/env bash
# LRS: LoRA fused with the network, n = 25 (prereg/predict_sam3ft_lrs.md). GPU, segov3. Queued after the OEM runner.
#   0  self-tests (CPU), recorded LR / FTES / FTS / FTE / FT / Stage C files present, paths, MiT-B2 weights, disk
#   1  smoke: first dataset, draw 0, 2 tiles, 3 steps / 3 iterations (gates G-init, G-sub, G-restore, G-gt)
#   2  per dataset, draws 0-2 (resumable per draw); budget stop at 24 h
#   3  scorecard (scripts/sam3ft_lrs.py card), commit, push
#   nohup bash scripts/run_sam3ft_lrs.sh > ~/logs/sam3ft_lrs.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=$HOME/fable_outputs/sam3ft_lora          # LRS_* written here, beside the LoRA records
FTD=$HOME/fable_outputs/sam3ft             # FT / FTE / FTS / FTES records (read only)
PCD=$HOME/outputs/promptc
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-24}
X="$REPO/scripts/sam3ft_lora.py"
XF="$REPO/scripts/sam3ft_fuse.py"
C="$REPO/scripts/sam3ft_lrs.py"
die() { echo "!! $*"; echo "SAM3FT_LRS_STOPPED  $(date)"; exit 1; }
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for the OEM runner, then for any compute process  $(date)"
while pgrep -f "run_[o]em_equal" > /dev/null; do sleep 60; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')" ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)    # the budget counts GPU time from here, not the queue wait (DECISIONS row 31)

echo "######## 0 self-tests, files, paths, weights, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
[ -f prereg/predict_sam3ft_lrs.md ] || die "pre-registration missing"
mkdir -p "$O"
python "$XF" selftest > "$O/lrs_fuse_selftest.txt" 2>&1; tail -n 1 "$O/lrs_fuse_selftest.txt" | grep -q 'SAM3FT-FUSE-SELFTEST PASS' \
  || { cat "$O/lrs_fuse_selftest.txt"; die "fuse self-test failed"; }
python "$X" selftest > "$O/lrs_lora_selftest.txt" 2>&1; tail -n 1 "$O/lrs_lora_selftest.txt" | grep -q 'SAM3FT-LORA-SELFTEST PASS' \
  || { cat "$O/lrs_lora_selftest.txt"; die "LoRA self-test failed"; }
python "$C" selftest > "$O/lrs_selftest.txt" 2>&1; tail -n 1 "$O/lrs_selftest.txt" | grep -q 'SAM3FT-LRS-SELFTEST PASS' \
  || { cat "$O/lrs_selftest.txt"; die "lrs self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$PCD/C_${ds}_d${d}_n25.npz" ] || die "missing Stage C C_${ds}_d${d}_n25"
  [ -f "$O/F_${ds}_d${d}_L25.npz" ] || die "missing LR F_${ds}_d${d}_L25"
  for f in F_${ds}_d${d}_n25 F_${ds}_d${d}_E25 FTS_${ds}_d${d}_n25 FTES_${ds}_d${d}_n25; do
    [ -f "$FTD/$f.npz" ] || die "missing record $f"; done
done; done
W=${MIT_WEIGHTS:-$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))")} \
  || die "could not fetch the MiT-B2 weights"
[ -f "$W" ] || die "MiT-B2 weights not found at $W"
echo "  MiT-B2 weights: $W"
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
F="--student-weights $W"    # run-fuse adds --unit L25

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke_lrs"; mkdir -p "$O/smoke_lrs"
python "$X" run-fuse --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke_lrs" $F --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" | tail -n 15
grep -q "smoke ok" "$O/smoke_lrs/lrs_${first}.txt" || die "smoke failed"
grep -q "G-hook: .*✅" "$O/smoke_lrs/lrs_${first}.txt" || die "G-hook not logged as passed in the smoke (adapters not trained?)"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $ds"
  echo "#### $ds  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
  timeout "$l" python "$X" run-fuse --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$O" $F \
    2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000" \
    | tee -a "$O/lrs_run_${ds}.txt"
  tail -n 1 "$O/lrs_run_${ds}.txt" | grep -q "LRS $ds DONE" || die "$ds stopped or budget reached (see $O/lrs_run_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$C" card --dir "$O" --ft-dir "$FTD" --md "$RES/SCORECARD_lrs.md" --json "$RES/sam3ft_lrs.json" > "$O/card_lrs.txt" 2>&1 \
  || { tail -n 20 "$O/card_lrs.txt"; die "card failed"; }
grep -E "^\| R[0-9]|^Recommendation" "$RES/SCORECARD_lrs.md"
for ds in $ONLY; do grep -E "G-|fits|FTS |⛔" "$O/lrs_${ds}.txt" > "$RES/lrs_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/sam3ft_lrs.log" "$RES/sam3ft_lrs_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "LRS (LoRA fused with the network, n = 25): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_LRS_DONE  $(date)"
