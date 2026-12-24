#!/usr/bin/env bash
# What carries the fused fine-tune's gain, n = 25 (prereg/predict_sam3ft_ensemble.md). GPU, segov3, ~6-7 h.
#   0  waits for every other GPU runner (the fine-tuning phases first), self-test, files, paths, disk
#   1  smoke: first dataset, draw 0, 2 tiles, 3 steps (gates G-init, G-sub, G-restore, G-gt; G-W is not applied)
#   2  per dataset, draws 0-2 (resumable per draw), then scorecard, commit, push
#   nohup bash scripts/run_sam3ft_ens.sh > ~/logs/sam3ft_ens.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_OUT:-$HOME/fable_outputs/sam3ft}
PCD=$HOME/outputs/promptc
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
X="$REPO/scripts/sam3ft_ens.py"
die() { echo "!! $*"; echo "SAM3FT_ENS_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_fuse|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
[ -f prereg/predict_sam3ft_ensemble.md ] || die "pre-registration missing"
git ls-files --error-unmatch prereg/predict_sam3ft_ensemble.md > /dev/null 2>&1 || die "pre-registration not committed"
python "$X" selftest > "$O/ens_selftest.txt" 2>&1; tail -n 1 "$O/ens_selftest.txt" | grep -q 'SAM3FT-ENS-SELFTEST PASS' \
  || { cat "$O/ens_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$PCD/C_${ds}_d${d}_n25.npz" ] || die "missing Stage C C_${ds}_d${d}_n25"
  [ -f "$O/F_${ds}_d${d}_n25.npz" ] || die "missing phase-1 F_${ds}_d${d}_n25"
  [ -f "$O/W_${ds}_d${d}_n25.pt" ] || die "missing phase-1 weights W_${ds}_d${d}_n25"
  [ -f "$O/FTS_${ds}_d${d}_n25.npz" ] || die "missing A1 FTS_${ds}_d${d}_n25"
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

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke_ens"; mkdir -p "$O/smoke_ens"
for d in 0 1 2; do ln -sf "$O/F_${first}_d${d}_n25.npz" "$O/W_${first}_d${d}_n25.pt" "$O/FTS_${first}_d${d}_n25.npz" "$O/smoke_ens/"; done
python "$X" run --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke_ens" --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" | tail -n 15
grep -q "smoke ok" "$O/smoke_ens/ens_${first}.txt" || die "smoke failed"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  echo "#### $ds  $(date)"
  python "$X" run --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$O" \
    2>&1 | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" \
    | tee -a "$O/ens_run_${ds}.txt"
  tail -n 1 "$O/ens_run_${ds}.txt" | grep -q "ENS $ds DONE" || die "$ds stopped (see $O/ens_run_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_ens.md" --json "$RES/sam3ft_ens.json" > "$O/card_ens.txt" 2>&1 \
  || { tail -n 20 "$O/card_ens.txt"; die "card failed"; }
grep -E "^\| E[0-9]" "$RES/SCORECARD_ens.md"
for ds in $ONLY; do grep -E "G-|FT1 |⛔" "$O/ens_${ds}.txt" > "$RES/ens_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/sam3ft_ens.log" "$RES/sam3ft_ens_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Fine-tuned SAM 3: what carries the fused fine-tune's gain (ensemble, scale, halves), n = 25: runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_ENS_DONE  $(date)"
