#!/usr/bin/env bash
# Never-labelled classes after fine-tuning SAM 3, phase 1: the anchor (prereg/predict_sam3ft_anchor.md). GPU, segov3,
# ~17 h for both arms, budget stop 22 h (ASK_USER). User's approval 30 Nov ("start phase 1").
#   0  waits for any other GPU runner and any compute process; self-test, CPU pre-checks of the recorded files
#      (phase 0's G-sub / G-pubτ / G-pub; phase 0, N and P3 files agree), committed code, paths, disk
#   1  smoke: arm A, first dataset, draw 0, 2 tiles, 3 steps
#   2  arm A on all datasets, then arm Ev; resumable per draw; no weights kept
#   3  scorecard, commit, push
#   nohup bash scripts/run_sam3ft_anchor.sh > ~/logs/sam3ft_anchor.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${ANCHOR_OUT:-$HOME/fable_outputs/sam3ft_anchor}
RECD=$HOME/fable_outputs/sam3ft
NEGD=$HOME/fable_outputs/sam3ft_neg
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
ARMS=${ARMS:-A Ev}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-22}
X="$REPO/scripts/sam3ft_anchor.py"
die() { echo "!! $*"; echo "SAM3FT_ANCHOR_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded"

echo "######## waiting for the GPU  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_(ens|f200|region|pixels|fuse|scope|neg)|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit|run_[d]efinition_queries|run_[l]egend_swap|run_[c]oncept_bank" > /dev/null; do sleep 120; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, pre-checks, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_sam3ft_anchor.md scripts/sam3ft_anchor.py scripts/run_sam3ft_anchor.sh scripts/sam3_finetune.py \
         scripts/sam3ft_scope.py scripts/sam3ft_neg.py; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/sam3ft_anchor.py) (sam3ft_anchor.py), pre-registration $(git log -1 --format=%h -- prereg/predict_sam3ft_anchor.md)"
mkdir -p "$O"
python "$X" selftest > "$O/anchor_selftest.txt" 2>&1; tail -n 1 "$O/anchor_selftest.txt" | grep -q 'SAM3FT-ANCHOR-SELFTEST PASS' \
  || { cat "$O/anchor_selftest.txt"; die "self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$HOME/outputs/promptb/pub_${ds}_d${d}.npz" ] || die "missing Stage B pub_${ds}_d${d}"
done; done
python "$REPO/scripts/sam3ft_scope.py" precheck --datasets "$(echo $ONLY | tr ' ' ',')" --tiles 3 --rec-dir "$RECD" \
  > "$O/anchor_precheck.txt" 2>&1
tail -n 1 "$O/anchor_precheck.txt" | grep -q 'SCOPE-PRECHECK PASS' || { grep -E "⛔" "$O/anchor_precheck.txt"; die "pre-check failed"; }
python "$X" filecheck --datasets "$(echo $ONLY | tr ' ' ',')" --rec-dir "$RECD" --neg-dir "$NEGD" > "$O/anchor_filecheck.txt" 2>&1
tail -n 1 "$O/anchor_filecheck.txt" | grep -q 'ANCHOR-FILECHECK PASS' || { cat "$O/anchor_filecheck.txt"; die "file check failed"; }
echo "  pre-checks pass (G-sub, G-pubτ, G-pub on 3 tiles; phase 0, N and P3 files agree)"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free (need 2)"
echo "  disk: ${free} GB free"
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
python "$X" run --arm A --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke" --rec-dir "$RECD" --neg-dir "$NEGD" --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILTER" | tail -n 14
grep -q "smoke ok" "$O/smoke/anchor_A_${first}.txt" || die "smoke failed"

echo "######## 2 runs  $(date)"
for arm in $ARMS; do for ds in $ONLY; do
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished draws are kept"; die "BUDGET"; }
  echo "#### $arm $ds  $(date)  (${el} h so far)"
  python "$X" run --arm "$arm" --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" \
    --out "$O" --rec-dir "$RECD" --neg-dir "$NEGD" 2>&1 | grep --line-buffered -vE "$FILTER" \
    | tee -a "$O/anchor_run_${arm}_${ds}.txt" | grep --line-buffered -vE "step [0-9]+/1000"
  tail -n 1 "$O/anchor_run_${arm}_${ds}.txt" | grep -q "ANCHOR $arm $ds DONE" || die "$arm $ds stopped (see $O/anchor_run_${arm}_${ds}.txt)"
done; done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --rec-dir "$RECD" --neg-dir "$NEGD" --md "$RES/SCORECARD_anchor.md" --json "$RES/sam3ft_anchor.json" \
  > "$O/card_anchor.txt" 2>&1 || { tail -n 20 "$O/card_anchor.txt"; die "card failed"; }
grep -E "^\| A[0-9]" "$RES/SCORECARD_anchor.md"
for arm in $ARMS; do for ds in $ONLY; do
  grep -E "G-|⛔|U / Lab|teacher" "$O/anchor_${arm}_${ds}.txt" > "$RES/anchor_log_${arm}_${ds}.txt" 2>/dev/null || true
done; done
cp "$HOME/logs/sam3ft_anchor.log" "$RES/sam3ft_anchor_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Never-labelled classes after fine-tuning SAM 3, phase 1, the anchor (prereg/predict_sam3ft_anchor.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_ANCHOR_DONE  $(date)"
