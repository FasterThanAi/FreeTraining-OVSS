#!/usr/bin/env bash
# Fine-tuned SAM 3 with never-labelled pixels as negatives for the labelled words (prereg/predict_sam3ft_neg.md).
# GPU, segov3, ~8.5 h (P3's 15 U units took 8.2 h), budget stop 12 h (ASK_USER).
#   0  waits for every earlier GPU runner (including phase 0); self-test, committed code, P3 files, disk
#   1  smoke: first dataset, draw 0, 2 tiles, 3 steps
#   2  per dataset: P3's U unit retrained with the negatives rule (resumable per draw)
#   3  scorecard, commit, push
#   nohup bash scripts/run_sam3ft_neg.sh > ~/logs/sam3ft_neg.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_NEG_OUT:-$HOME/fable_outputs/sam3ft_neg}
REC=$HOME/fable_outputs/sam3ft
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-12}
X="$REPO/scripts/sam3ft_neg.py"
die() { echo "!! $*"; echo "SAM3FT_NEG_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded"

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_ens|run_[s]am3ft_f200|run_[s]am3ft_region|run_[s]am3ft_pixels|run_[s]am3ft_scope|run_[s]am3ft_fuse|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_sam3ft_neg.md scripts/sam3ft_neg.py scripts/run_sam3ft_neg.sh scripts/sam3_finetune.py; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/sam3ft_neg.py) (sam3ft_neg.py), $(git log -1 --format=%h -- scripts/sam3_finetune.py) (sam3_finetune.py), pre-registration $(git log -1 --format=%h -- prereg/predict_sam3ft_neg.md)"
mkdir -p "$O"
python "$X" selftest > "$O/neg_selftest.txt" 2>&1; tail -n 1 "$O/neg_selftest.txt" | grep -q 'SAM3FT-NEG-SELFTEST PASS' \
  || { cat "$O/neg_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$REC/F_${ds}_d${d}_U.npz" ] || die "missing P3 unit F_${ds}_d${d}_U"
  [ -f "$HOME/outputs/promptb/pub_${ds}_d${d}.npz" ] || die "missing Stage B pub_${ds}_d${d}"
done; done
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free (need 2)"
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
  [ -d "${EV[$ds]}" ] && [ -d "${CAL[$ds]}" ] || die "image folders missing for $ds: ${EV[$ds]} / ${CAL[$ds]}"
done

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
python "$X" train --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke" --units U --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILTER" | tail -n 12
grep -q "smoke: s/step" "$O/smoke/log_${first}.txt" || die "smoke failed"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished draws are kept"; die "BUDGET"; }
  echo "#### $ds  $(date)  (${el} h so far)"
  python "$X" train --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$O" \
    --units U 2>&1 | grep --line-buffered -vE "$FILTER" | grep --line-buffered -vE "step [0-9]+/1000"
  grep -q "TRAIN $ds U DONE" "$O/log_${ds}.txt" || die "$ds stopped (see $O/log_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_neg.md" --json "$RES/sam3ft_neg.json" > "$O/card_neg.txt" 2>&1 \
  || { tail -n 20 "$O/card_neg.txt"; die "card failed"; }
grep -E "^\| N[0-9]" "$RES/SCORECARD_neg.md"
for ds in $ONLY; do grep -E "G-|⛔|FT_B|DONE" "$O/log_${ds}.txt" > "$RES/neg_log_${ds}.txt" 2>/dev/null || true; done
git add "$RES" && git commit -q -m "Never-labelled pixels as negatives (prereg/predict_sam3ft_neg.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_NEG_DONE  $(date)"
