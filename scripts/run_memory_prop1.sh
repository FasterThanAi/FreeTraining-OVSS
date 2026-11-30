#!/usr/bin/env bash
# Map-scale label propagation, phase 1 (prereg/predict_memory_prop1.md): in-area labels at 5 and 25 tiles, propagation
# alone and on top of the fine-tune. GPU, segov3, ~5 h, budget stop 10 h (ASK_USER). User's go-ahead 1 Dec ("yes start").
#   0  waits for any other GPU runner and any compute process; self-tests, committed code, disk, segmentor, paths
#   1  plans (CPU) for all datasets
#   2  smoke: Potsdam, 4 paths, 2 tiles per region, 3 training steps (every gate must pass)
#   3  per dataset: propagation (tracker), then fine-tunes and scoring (resumable per draw)
#   4  scorecard, commit, push
#   nohup bash scripts/run_memory_prop1.sh > ~/logs/memory_prop1.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${MEMPROP1_OUT:-$HOME/fable_outputs/memory_prop1}
RES=$REPO/results/memory_prop
ONLY=${ONLY:-potsdam vaihingen loveda}
BUDGET_H=${BUDGET_H:-10}
X="$REPO/scripts/memory_prop1.py"
die() { echo "!! $*"; echo "MEMPROP1_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py)
LAYOUT=$REPO/results/context_check/loveda_map.json
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded"

echo "######## waiting for the GPU  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[m]emory_prop\.sh|run_[l]egend_swap|run_[c]oncept_bank|run_[d]efinition_queries" > /dev/null; do sleep 120; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-tests, files, disk, paths  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_memory_prop1.md scripts/memory_prop1.py scripts/run_memory_prop1.sh scripts/memory_prop.py \
         scripts/sam3_finetune.py scripts/sam3ft_scope.py scripts/prompt_stageb.py scripts/prompt_ceiling.py \
         scripts/context_pad.py scripts/context_spill.py; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/memory_prop1.py) (memory_prop1.py), pre-registration $(git log -1 --format=%h -- prereg/predict_memory_prop1.md)"
mkdir -p "$O" "$RES"
for t in memory_prop1 memory_prop; do
  python "$REPO/scripts/$t.py" selftest > "$O/selftest_$t.txt" 2>&1
  tail -n 1 "$O/selftest_$t.txt" | grep -q 'SELFTEST PASS' || { cat "$O/selftest_$t.txt"; die "$t self-test failed"; }
done
echo "  self-tests PASS"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free (need 2)"
echo "  disk: ${free} GB free"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
evdir() { python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
PY
}
declare -A EV
for ds in $ONLY; do EV[$ds]=$(evdir "${CFG[$ds]}"); [ -d "${EV[$ds]}" ] || die "no image folder for $ds"; done

step() {  # cmd dataset out [extra]
  local c=$1 ds=$2 out=$3; shift 3
  local lay=()
  [ "$ds" = loveda ] && lay=(--layout "$LAYOUT")
  python "$X" "$c" --dataset "$ds" --config "configs/${CFG[$ds]}" --out "$out" --img-ev "${EV[$ds]}" "${lay[@]}" "$@" 2>&1 \
    | grep --line-buffered -vE "$FILTER"
}

echo "######## 1 plans  $(date)"
for ds in $ONLY; do
  [ -f "$O/$ds/plan.json" ] || { step plan "$ds" "$O/$ds" | tail -n 6; }
  [ -f "$O/$ds/plan.json" ] || die "plan failed for $ds"
done

echo "######## 2 smoke: potsdam  $(date)"
rm -rf "$O/smoke"; mkdir -p "$O/smoke"; cp "$O/potsdam/plan.json" "$O/smoke/"
step prop potsdam "$O/smoke" --limit 4 | tee "$O/smoke_prop.txt" | tail -n 4
grep -q "MEMPROP1 PROP DONE" "$O/smoke_prop.txt" || die "smoke propagation failed"
step ft potsdam "$O/smoke" --limit 2 | tee "$O/smoke_ft.txt" | grep -vE "step [0-9]+/" | tail -n 12
grep -q "smoke ok" "$O/smoke_ft.txt" || die "smoke fine-tune failed"
grep -q "⛔" "$O/smoke_prop.txt" "$O/smoke_ft.txt" && die "a gate failed in the smoke run"

echo "######## 3 runs  $(date)"
for ds in $ONLY; do
  for c in prop ft; do
    el=$(( ($(date +%s) - T0) / 3600 ))
    [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished draws are kept"; die "BUDGET"; }
    echo "#### $ds $c  $(date)  (${el} h so far)"
    step "$c" "$ds" "$O/$ds" | tee -a "$O/run_${ds}_$c.txt" | grep --line-buffered -vE "step [0-9]+/"
    [ -f "$O/$ds/$c/_done" ] || die "$ds $c stopped (see $O/run_${ds}_$c.txt)"
  done
done

echo "######## 4 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
dirs=$(for ds in $ONLY; do printf '%s=%s,' "$ds" "$O/$ds"; done); dirs=${dirs%,}
python "$X" card --dirs "$dirs" --md "$RES/SCORECARD_phase1.md" --json "$RES/memory_prop1.json" > "$O/card.txt" 2>&1 \
  || { tail -n 20 "$O/card.txt"; die "card failed"; }
grep -E "^\| M[0-9]" "$RES/SCORECARD_phase1.md"
for ds in $ONLY; do grep -hE "G-|⛔|draw [0-9]|DONE" "$O/run_${ds}_prop.txt" "$O/run_${ds}_ft.txt" > "$RES/phase1_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/memory_prop1.log" "$RES/memory_prop1_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Map-scale label propagation, phase 1 (prereg/predict_memory_prop1.md): run, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "MEMPROP1_DONE  $(date)"
