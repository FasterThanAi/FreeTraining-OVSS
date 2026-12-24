#!/usr/bin/env bash
# Never-labelled classes after fine-tuning SAM 3, phase 0: the ceiling (prereg/predict_sam3ft_scope.md). GPU, segov3,
# ~11-12 h, budget stop 20 h (ASK_USER).
#   0  waits for every earlier GPU runner (fine-tuning phases, ensemble, 200-tile fused, region, pixels);
#      self-test, CPU pre-check of the recorded files (G-sub, G-pubτ, G-pub), files, paths, disk, committed code
#   1  smoke: first dataset, draw 0, 2 tiles, 3 steps
#   2  per dataset: P3's U unit retrained, FT and WiSE-FT passes, all arms; resumable per draw; weights kept (bf16)
#   3  scorecard, commit, push
#   nohup bash scripts/run_sam3ft_scope.sh > ~/logs/sam3ft_scope.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_OUT:-$HOME/fable_outputs/sam3ft}
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-20}
X="$REPO/scripts/sam3ft_scope.py"
die() { echo "!! $*"; echo "SAM3FT_SCOPE_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded"

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_ens|run_[s]am3ft_f200|run_[s]am3ft_region|run_[s]am3ft_pixels|run_[s]am3ft_fuse|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, pre-check, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_sam3ft_scope.md scripts/sam3ft_scope.py scripts/run_sam3ft_scope.sh; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/sam3ft_scope.py) (sam3ft_scope.py), pre-registration $(git log -1 --format=%h -- prereg/predict_sam3ft_scope.md)"
mkdir -p "$O"
python "$X" selftest > "$O/scope_selftest.txt" 2>&1; tail -n 1 "$O/scope_selftest.txt" | grep -q 'SAM3FT-SCOPE-SELFTEST PASS' \
  || { cat "$O/scope_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$O/F_${ds}_d${d}_U.npz" ] || die "missing P3 unit F_${ds}_d${d}_U"
  [ -f "$HOME/outputs/promptb/pub_${ds}_d${d}.npz" ] || die "missing Stage B pub_${ds}_d${d}"
done; done
python "$X" precheck --datasets "$(echo $ONLY | tr ' ' ',')" --tiles 3 --rec-dir "$O" > "$O/scope_precheck.txt" 2>&1
grep -E "G-sub|⛔" "$O/scope_precheck.txt" | grep -vE "$FILTER"
tail -n 1 "$O/scope_precheck.txt" | grep -q 'SCOPE-PRECHECK PASS' || die "pre-check failed (see $O/scope_precheck.txt)"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 3 ] || die "only ${free} GB free (need 3: ~1.2 GB of weights plus results)"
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
rm -rf "$O/smoke_scope"; mkdir -p "$O/smoke_scope"
python "$X" run --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke_scope" --rec-dir "$O" --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILTER" | tail -n 12
grep -q "smoke ok" "$O/smoke_scope/scope_${first}.txt" || die "smoke failed"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished draws are kept"; die "BUDGET"; }
  echo "#### $ds  $(date)  (${el} h so far)"
  python "$X" run --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$O" \
    --rec-dir "$O" --save-weights 2>&1 | grep --line-buffered -vE "$FILTER" | tee -a "$O/scope_run_${ds}.txt" \
    | grep --line-buffered -vE "step [0-9]+/1000"
  tail -n 1 "$O/scope_run_${ds}.txt" | grep -q "SCOPE $ds DONE" || die "$ds stopped (see $O/scope_run_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_scope.md" --json "$RES/sam3ft_scope.json" > "$O/card_scope.txt" 2>&1 \
  || { tail -n 20 "$O/card_scope.txt"; die "card failed"; }
grep -E "^\| Z[0-9]|^G-F6" "$RES/SCORECARD_scope.md"
for ds in $ONLY; do grep -E "G-|⛔|U / Lab" "$O/scope_${ds}.txt" > "$RES/scope_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/sam3ft_scope.log" "$RES/sam3ft_scope_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Never-labelled classes after fine-tuning SAM 3, phase 0 (prereg/predict_sam3ft_scope.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_SCOPE_DONE  $(date)"
