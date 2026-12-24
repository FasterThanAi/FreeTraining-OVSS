#!/usr/bin/env bash
# Does the specification still matter once SAM 3 is fine-tuned? (prereg/predict_spec_ft.md). GPU, segov3, ~19-20 h,
# budget stop 24 h (ASK_USER). User's request 1 Dec.
#   0  waits for any other GPU runner and any compute process; self-test, committed code, disk, segmentor, paths
#   1  vocabularies + derived configs (CPU)
#   2  smoke: UAVid D, draw 0, 2 tiles, 3 steps (G-vocab, G-cls, G-zero, G-restore must pass)
#   3  UAVid 5/25 frames; the six legend-swap cells (25 tiles); the UAVid never-labelled unit (resumable per unit)
#   4  scorecard, commit, push
#   nohup bash scripts/run_spec_ft.sh > ~/logs/spec_ft.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SPECFT_OUT:-$HOME/fable_outputs/spec_ft}
RES=$REPO/results/spec_ft
BUDGET_H=${BUDGET_H:-24}
X="$REPO/scripts/spec_ft.py"
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
die() { echo "!! $*"; echo "SPECFT_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py)

echo "######## waiting for the GPU  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_|run_[m]emory_prop|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[l]egend_swap|run_[c]oncept_bank|run_[d]efinition_queries" > /dev/null; do sleep 120; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, disk, paths  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_spec_ft.md scripts/spec_ft.py scripts/run_spec_ft.sh scripts/sam3_finetune.py scripts/prompt_stageb.py \
         scripts/prompt_ceiling.py scripts/legend_swap.py configs/definition_terms.json; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/spec_ft.py) (spec_ft.py), pre-registration $(git log -1 --format=%h -- prereg/predict_spec_ft.md)"
mkdir -p "$O" "$RES"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'SPECFT-SELFTEST PASS' || { cat "$O/selftest.txt"; die "self-test failed"; }
echo "  self-test PASS"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free (need 2)"
echo "  disk: ${free} GB free"
python "$X" prepare --out "$O" | tail -n 14 || die "prepare failed"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
paths() { python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
PY
}
declare -A EV CAL
for ds in uavid loveda potsdam vaihingen; do
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
  [ -d "${EV[$ds]}" ] && [ -d "${CAL[$ds]}" ] || die "image folders missing for $ds"
done

cellrun() {  # cell units [extra]
  local cell=$1 units=$2; shift 2
  local ds=${cell%%__*}
  python "$X" run --cell "$cell" --units "$units" --out "$O" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" "$@" 2>&1 \
    | grep --line-buffered -vE "$FILTER"
}

echo "######## 2 smoke: uavid D, 2 tiles, 3 steps  $(date)"
rm -rf "$O/smoke"; mkdir -p "$O/smoke"; cp -r "$O/vocab" "$O/smoke/"
python "$X" run --cell uavid --units 25 --arms D --out "$O/smoke" --img-ev "${EV[uavid]}" --img-cal "${CAL[uavid]}" --limit 2 2>&1 \
  | grep --line-buffered -vE "$FILTER" | grep -vE "step [0-9]+/" | tee "$O/smoke_log.txt" | tail -n 14
grep -q "smoke ok" "$O/smoke_log.txt" || die "smoke failed"
grep -q "⛔" "$O/smoke_log.txt" && die "a gate failed in the smoke run"

echo "######## 3 runs  $(date)"
for job in "uavid 5,25" "loveda__vegetation 25" "loveda__built_up_area 25" "potsdam__vegetation 25" "potsdam__built_up_area 25" \
           "vaihingen__vegetation 25" "vaihingen__built_up_area 25" "uavid U"; do
  set -- $job
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished units are kept"; die "BUDGET"; }
  echo "#### $1 units $2  $(date)  (${el} h so far)"
  cellrun "$1" "$2" | tee -a "$O/run_$1.txt" | grep --line-buffered -vE "step [0-9]+/"
  tail -n 1 "$O/run_$1.txt" | grep -q "SPECFT $1 DONE" || die "$1 stopped (see $O/run_$1.txt)"
done

echo "######## 4 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --out "$O" --md "$RES/SCORECARD.md" --json "$RES/spec_ft.json" > "$O/card.txt" 2>&1 \
  || { tail -n 20 "$O/card.txt"; die "card failed"; }
grep -E "^\| F[0-9]" "$RES/SCORECARD.md"
cp "$O"/log_*.txt "$RES/" 2>/dev/null; cp "$HOME/logs/spec_ft.log" "$RES/spec_ft_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Does the specification still matter once SAM 3 is fine-tuned? (prereg/predict_spec_ft.md): run, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SPECFT_DONE  $(date)"
