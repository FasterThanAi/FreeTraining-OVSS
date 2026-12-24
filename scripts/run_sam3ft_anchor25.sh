#!/usr/bin/env bash
# Anchor + scope at 25 labelled tiles, phase 2 (prereg/predict_sam3ft_anchor25.md + amendment A1). GPU, segov3,
# ~13-17 h, budget stop 20 h (ASK_USER). User's go-ahead 3 Dec ("yes": write it and launch once the checks pass).
#   0  waits for any other GPU runner and any compute process; self-test, mutation check, file check, committed code
#   1  smoke: FT and A, first dataset, draw 0, 2 tiles, 3 steps
#   2  G-rep' (draw 0, nothing ignored, vs the recorded FT(25)) on all datasets
#   3  FT_U25 on all datasets, then G-room (hard stop: scorecard, commit, push, stop)
#   4  N, then A; resumable per draw; no weights kept
#   5  scorecard, commit, push
#   nohup bash scripts/run_sam3ft_anchor25.sh > ~/logs/sam3ft_anchor25.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${ANCHOR25_OUT:-$HOME/fable_outputs/sam3ft_anchor25}
RECD=$HOME/fable_outputs/sam3ft
RES=$REPO/results/sam3ft
ONLY="loveda potsdam vaihingen uavid dlrsd"
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-20}
X="$REPO/scripts/sam3ft_anchor25.py"
die() { echo "!! $*"; echo "SAM3FT_ANCHOR25_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded|cache meta: bg_idx|no catch-all class"

echo "######## waiting for the GPU  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_(ens|f200|region|pixels|fuse|scope|neg|anchor\.sh)|run_[s]pec_ft|run_[m]emory_prop|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit|run_[d]efinition_queries|run_[l]egend_swap|run_[c]oncept_bank" > /dev/null; do sleep 120; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, mutation check, file check, committed code, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_sam3ft_anchor25.md scripts/sam3ft_anchor25.py scripts/sam3ft_anchor25_mutate.py scripts/run_sam3ft_anchor25.sh \
         scripts/sam3_finetune.py scripts/sam3ft_anchor.py scripts/sam3ft_scope.py scripts/sam3ft_neg.py; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/sam3ft_anchor25.py) (sam3ft_anchor25.py), pre-registration $(git log -1 --format=%h -- prereg/predict_sam3ft_anchor25.md)"
mkdir -p "$O"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'SAM3FT-ANCHOR25-SELFTEST PASS' || { cat "$O/selftest.txt"; die "self-test failed"; }
python "$REPO/scripts/sam3_finetune.py" selftest 2>&1 | tail -n 1 | grep -q 'PASS' || die "sam3_finetune self-test failed"
python "$REPO/scripts/sam3ft_anchor.py" selftest 2>&1 | tail -n 1 | grep -q 'PASS' || die "phase 1 self-test failed"
rm -rf "$O/mut"; mkdir -p "$O/mut"
python "$REPO/scripts/sam3ft_anchor25_mutate.py" "$O/mut" > "$O/mutate.txt" 2>&1; tail -n 1 "$O/mutate.txt" | grep -q 'MUTATION 10 of 10 caught' || { cat "$O/mutate.txt"; die "mutation check failed"; }
rm -rf "$O/mut"
python "$X" filecheck > "$O/filecheck.txt" 2>&1; tail -n 1 "$O/filecheck.txt" | grep -q 'ANCHOR25-FILECHECK PASS' || { grep "⛔" "$O/filecheck.txt"; die "file check failed"; }
echo "  self-tests PASS, mutation check 10 of 10, G-unit 15 of 15 draws"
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
runarm() {  # arm dataset out [extra]
  local arm=$1 ds=$2 out=$3; shift 3
  python "$X" run --arm "$arm" --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" \
    --out "$out" --rec-dir "$RECD" "$@" 2>&1 | grep --line-buffered -vE "$FILTER"
}
budget() {
  local el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished draws are kept"; die "BUDGET"; }
  echo "#### $1  $(date)  (${el} h so far)"
}
card() {
  cd "$REPO" || die "no $REPO"
  python "$X" card --dir "$O" --rec-dir "$RECD" --md "$RES/SCORECARD_anchor25.md" --json "$RES/sam3ft_anchor25.json" \
    > "$O/card.txt" 2>&1 || { tail -n 20 "$O/card.txt"; die "card failed"; }
  grep -E "^\*\*G-room|^\| Q[0-9]" "$RES/SCORECARD_anchor25.md"
  for f in "$O"/a25_*.txt; do grep -E "G-|⛔|U / Lab|teacher" "$f" > "$RES/anchor25_log_$(basename "$f")" 2>/dev/null || true; done
  cp "$HOME/logs/sam3ft_anchor25.log" "$RES/sam3ft_anchor25_log.txt" 2>/dev/null || true
  git add "$RES" && git commit -q -m "Anchor + scope at 25 labelled tiles (prereg/predict_sam3ft_anchor25.md + A1): $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
  git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
  cd "$SEG3" || die "no $SEG3"
}

echo "######## 1 smoke: FT and A, 2 tiles, 3 steps  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
for arm in FT A; do
  runarm "$arm" "$first" "$O/smoke" --draws 0 --limit 2 | grep -vE "step [0-9]+/" | tail -n 8
  grep -q "smoke ok" "$O/smoke/a25_${arm}_${first}.txt" || die "smoke $arm failed"
done

echo "######## 2 G-rep' (draw 0, nothing ignored)  $(date)"
for ds in $ONLY; do
  budget "R $ds"
  runarm R "$ds" "$O" | tee -a "$O/run_R_${ds}.txt" | grep --line-buffered -vE "step [0-9]+/"
  tail -n 1 "$O/run_R_${ds}.txt" | grep -q "ANCHOR25 R $ds DONE" || die "G-rep' $ds stopped (see $O/run_R_${ds}.txt)"
done

echo "######## 3 FT_U25, then G-room  $(date)"
for ds in $ONLY; do
  budget "FT $ds"
  runarm FT "$ds" "$O" | tee -a "$O/run_FT_${ds}.txt" | grep --line-buffered -vE "step [0-9]+/"
  tail -n 1 "$O/run_FT_${ds}.txt" | grep -q "ANCHOR25 FT $ds DONE" || die "FT $ds stopped (see $O/run_FT_${ds}.txt)"
done
python "$X" room --dir "$O" --rec-dir "$RECD" 2>&1 | grep -vE "$FILTER" | tee "$O/room.txt"
if tail -n 1 "$O/room.txt" | grep -q "ANCHOR25-ROOM STOP"; then
  card "G-room stop (FT_U25 scored, N and A not run)"
  echo "SAM3FT_ANCHOR25_ROOM_STOP  $(date)"; exit 0
fi
tail -n 1 "$O/room.txt" | grep -q "ANCHOR25-ROOM PASS" || die "G-room incomplete"

echo "######## 4 N, then A  $(date)"
for arm in N A; do for ds in $ONLY; do
  budget "$arm $ds"
  runarm "$arm" "$ds" "$O" | tee -a "$O/run_${arm}_${ds}.txt" | grep --line-buffered -vE "step [0-9]+/"
  tail -n 1 "$O/run_${arm}_${ds}.txt" | grep -q "ANCHOR25 $arm $ds DONE" || die "$arm $ds stopped (see $O/run_${arm}_${ds}.txt)"
done; done

echo "######## 5 scorecard  $(date)"
card "runs, scorecard"
echo "SAM3FT_ANCHOR25_DONE  $(date)"
