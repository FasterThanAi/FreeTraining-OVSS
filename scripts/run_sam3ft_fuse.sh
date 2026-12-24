#!/usr/bin/env bash
# Fine-tuned SAM 3 fused with the student, n = 25 (prereg/predict_sam3_finetune.md, amendment A1). GPU, segov3.
#   0  self-test (CPU), Stage C and phase-1 files present, paths, MiT-B2 weights, disk
#   1  smoke: first dataset, draw 0, 2 tiles, 3 steps / 3 iterations (gates G-init, G-sub, G-restore, G-gt)
#   2  per dataset, draws 0-2 (resumable per draw), then scorecard, commit, push
# Then it restarts the phase runner (scripts/run_sam3_finetune.sh), which skips every finished unit.
#   nohup bash scripts/run_sam3ft_fuse.sh > ~/logs/sam3ft_fuse.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_OUT:-$HOME/fable_outputs/sam3ft}
PCD=$HOME/outputs/promptc
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
X="$REPO/scripts/sam3ft_fuse.py"
die() { echo "!! $*"; echo "SAM3FT_FUSE_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, paths, weights, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
grep -q "Amendment A1 — fine-tuned SAM 3 fused with the student" prereg/predict_sam3_finetune.md || die "amendment A1 missing"
python "$X" selftest > "$O/fuse_selftest.txt" 2>&1; tail -n 1 "$O/fuse_selftest.txt" | grep -q 'SAM3FT-FUSE-SELFTEST PASS' \
  || { cat "$O/fuse_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$PCD/C_${ds}_d${d}_n25.npz" ] || die "missing Stage C C_${ds}_d${d}_n25"
  [ -f "$O/F_${ds}_d${d}_n25.npz" ] || die "missing phase-1 F_${ds}_d${d}_n25"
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
F="--student-weights $W"

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke_fuse"; mkdir -p "$O/smoke_fuse"
python "$X" run --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke_fuse" $F --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" | tail -n 15
grep -q "smoke ok" "$O/smoke_fuse/fuse_${first}.txt" || die "smoke failed"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  echo "#### $ds  $(date)"
  python "$X" run --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$O" $F \
    2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000" \
    | tee -a "$O/fuse_run_${ds}.txt"
  tail -n 1 "$O/fuse_run_${ds}.txt" | grep -q "FUSE $ds DONE" || die "$ds stopped (see $O/fuse_run_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_fuse.md" --json "$RES/sam3ft_fuse.json" > "$O/card_fuse.txt" 2>&1 \
  || { tail -n 20 "$O/card_fuse.txt"; die "card failed"; }
grep -E "^\| A1" "$RES/SCORECARD_fuse.md"
for ds in $ONLY; do grep -E "G-|fits|FTS |⛔" "$O/fuse_${ds}.txt" > "$RES/fuse_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/sam3ft_fuse.log" "$RES/sam3ft_fuse_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Fine-tuned SAM 3 fused with the student, n = 25 (amendment A1): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_FUSE_DONE  $(date)"

echo "######## 4 the phase runner resumes (finished units are skipped)  $(date)"
nohup bash "$REPO/scripts/run_sam3_finetune.sh" >> "$HOME/logs/sam3ft.log" 2>&1 &
echo "  restarted run_sam3_finetune.sh (pid $!)"
