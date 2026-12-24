#!/usr/bin/env bash
# Map-scale label propagation through SAM 3's tracker, phase 0 (prereg/predict_memory_prop.md). GPU, segov3, ~3 h,
# budget stop 8 h (ASK_USER). User's go-ahead 30 Nov ("start with the work go ahead").
#   0  waits for any other GPU runner and any compute process; self-test, committed code, disk, segmentor, paths
#   1  smoke: Potsdam, 2 anchors (gates G-load, G-pub, G-self must print ✅)
#   2  Potsdam, Vaihingen, LoveDA (resumable per anchor)
#   3  scorecard, commit, push
#   nohup bash scripts/run_memory_prop.sh > ~/logs/memory_prop.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${MEMPROP_OUT:-$HOME/fable_outputs/memory_prop}
RES=$REPO/results/memory_prop
ONLY=${ONLY:-potsdam vaihingen loveda}
BUDGET_H=${BUDGET_H:-8}
X="$REPO/scripts/memory_prop.py"
die() { echo "!! $*"; echo "MEMPROP_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py)
LAYOUT=$REPO/results/context_check/loveda_map.json
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded"

echo "######## waiting for the GPU  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[l]egend_swap|run_[c]oncept_bank|run_[d]efinition_queries" > /dev/null; do sleep 120; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, disk, paths  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_memory_prop.md scripts/memory_prop.py scripts/run_memory_prop.sh scripts/context_pad.py \
         scripts/context_spill.py docs/PRIOR_ART_MEMORY.md; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/memory_prop.py) (memory_prop.py), pre-registration $(git log -1 --format=%h -- prereg/predict_memory_prop.md)"
mkdir -p "$O" "$RES"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'MEMPROP-SELFTEST PASS' \
  || { cat "$O/selftest.txt"; die "self-test failed"; }
echo "  self-test PASS"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free (need 2)"
echo "  disk: ${free} GB free"
[ -f "$LAYOUT" ] || die "no LoveDA layout $LAYOUT"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
[ -f weights/sam3/sam3.pt ] || die "no sam3.pt"

run_ds() {  # dataset out-dir [extra args]
  local ds=$1 out=$2; shift 2
  local lay=()
  [ "$ds" = loveda ] && lay=(--layout "$LAYOUT")
  python "$X" run --config "configs/${CFG[$ds]}" --out "$out" "${lay[@]}" "$@" 2>&1 | grep --line-buffered -vE "$FILTER"
}

echo "######## 1 smoke: potsdam, 2 anchors  $(date)"
rm -rf "$O/smoke"
run_ds potsdam "$O/smoke" --limit 2 | tee "$O/smoke_log.txt" | tail -n 12
grep -q "G-load ✅" "$O/smoke_log.txt" && grep -q "MEMPROP RUN DONE" "$O/smoke_log.txt" || die "smoke failed"
grep -q "⛔" "$O/smoke_log.txt" && die "a gate failed in the smoke run"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || { echo "ASK_USER: ${el} GPU-hours used (budget ${BUDGET_H}); finished anchors are kept"; die "BUDGET"; }
  echo "#### $ds  $(date)  (${el} h so far)"
  run_ds "$ds" "$O/$ds" | tee -a "$O/run_${ds}.txt"
  [ -f "$O/$ds/_done" ] || die "$ds stopped (see $O/run_${ds}.txt)"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
dirs=$(for ds in $ONLY; do printf '%s=%s,' "$ds" "$O/$ds"; done); dirs=${dirs%,}
python "$X" card --dirs "$dirs" --md "$RES/SCORECARD.md" --json "$RES/memory_prop.json" > "$O/card.txt" 2>&1 \
  || { tail -n 20 "$O/card.txt"; die "card failed"; }
grep -E "^\| Q[0-9]" "$RES/SCORECARD.md"
for ds in $ONLY; do grep -E "G-|⛔|layout|areas|DONE" "$O/run_${ds}.txt" > "$RES/run_log_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/memory_prop.log" "$RES/memory_prop_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Map-scale label propagation through SAM 3's tracker, phase 0 (prereg/predict_memory_prop.md): run, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "MEMPROP_DONE  $(date)"
