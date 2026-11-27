#!/usr/bin/env bash
# Concept-bank decoding, stage 1: the peeking ceiling (prereg/predict_concept_bank.md).
# GPU ~3 h (two datasets x 500 tiles x ~140 queries), budget stop 8 h (ASK_USER); then CPU scoring ~1 h.
#   0  waits for every earlier GPU runner; self-tests, committed code, disk (>= 8 GB free)
#   1  smoke: LoveDA, 2 tiles; projected GPU time > 8 h stops with ASK_USER
#   2  per dataset: cache every legend word and bank concept on draw 0's 200 calibration + 300 EV300 tiles (resumable)
#   3  per dataset: gates, arms, scorecard (CPU), commit, push
#   nohup bash scripts/run_concept_bank.sh > ~/logs/concept_bank.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${CONCEPT_BANK_OUT:-$HOME/fable_outputs/concept_bank}
RES=$REPO/results/concept_bank
ONLY=${ONLY:-loveda potsdam}
BUDGET_H=${BUDGET_H:-8}
X="$REPO/scripts/concept_ceiling.py"
W="$REPO/scripts/cache_word_scores.py"
die() { echo "!! $*"; echo "CONCEPT_BANK_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=configs/cfg_loveda.py [potsdam]=configs/cfg_potsdam.py)
declare -A IMG=([loveda]=data/LoveDA/img_dir/val [potsdam]=data/Potsdam/img_dir/val)
declare -A ANN=([loveda]=data/LoveDA/ann_dir/val [potsdam]=data/Potsdam/ann_dir/val)
declare -A STRIDE=([loveda]=8 [potsdam]=4)
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded|bg_idx"

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-tests, files, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_concept_bank.md configs/concept_bank.json scripts/concept_ceiling.py scripts/cache_word_scores.py scripts/run_concept_bank.sh; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/concept_ceiling.py) (concept_ceiling.py), bank $(git log -1 --format=%h -- configs/concept_bank.json), pre-registration $(git log -1 --format=%h -- prereg/predict_concept_bank.md)"
mkdir -p "$O" "$RES"
python "$X" --self-test > "$O/selftest.txt" 2>&1; grep -q 'self-test passed' "$O/selftest.txt" || { cat "$O/selftest.txt"; die "concept_ceiling self-test failed"; }
python "$W" --pool x --out x --self-test > "$O/selftest_cache.txt" 2>&1; grep -q 'self-test passed' "$O/selftest_cache.txt" || { cat "$O/selftest_cache.txt"; die "cache self-test failed"; }
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 8 ] || die "ASK_USER: only ${free} GB free (need 8 for the two bank caches)"
for ds in $ONLY; do
  python "$X" prepare --dataset "$ds" --out "$O/$ds" 2>&1 | grep -Ev "$FILTER" || die "prepare $ds failed"
done
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"

echo "######## 1 smoke: LoveDA, 2 tiles  $(date)"
rm -rf "$O/smoke"
t1=$(date +%s)
python "$W" --config "${CFG[loveda]}" --pool "$O/loveda/pool.json" --tiles "$O/loveda/tiles.txt" --img-dir "${IMG[loveda]}" \
  --ann-dir "${ANN[loveda]}" --stride 8 --limit 2 --out "$O/smoke" 2>&1 | grep -Ev "$FILTER" | tee "$O/smoke_log.txt"
[ -f "$O/smoke/_gates.json" ] || die "smoke test wrote no gates"
dt=$(( $(date +%s) - t1 ))
spt=$(grep -Eo '[0-9.]+ s/tile' "$O/smoke_log.txt" | tail -n 1 | grep -Eo '^[0-9.]+')       # excludes model load
[ -n "$spt" ] || die "smoke test printed no s/tile"
proj=$(python -c "print(round($spt * 1000 / 3600 * 1.15 + 0.3, 1))")      # 1000 tiles (LoveDA's s/tile for both), +15%, +loads
echo "  smoke: ${dt} s incl. model load, ${spt} s/tile; projected GPU time ${proj} h (budget ${BUDGET_H} h)"
python -c "import sys; sys.exit(0 if $proj <= $BUDGET_H else 1)" || die "ASK_USER: projected ${proj} h > ${BUDGET_H} h"

echo "######## 2 caches  $(date)"
for ds in $ONLY; do
  echo "  ---- $ds  $(date)"
  python "$W" --config "${CFG[$ds]}" --pool "$O/$ds/pool.json" --tiles "$O/$ds/tiles.txt" --img-dir "${IMG[$ds]}" \
    --ann-dir "${ANN[$ds]}" --stride "${STRIDE[$ds]}" --out "$O/$ds/cache" 2>&1 | grep -Ev "$FILTER"
  n=$(ls "$O/$ds/cache" | grep -c '\.npz$')
  [ "$n" -eq 500 ] || die "$ds cache has $n of 500 tiles"
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || die "ASK_USER: budget ${BUDGET_H} h reached after $ds"
  du -sh "$O/$ds/cache"
done

echo "######## 3 scoring (CPU)  $(date)"
cd "$REPO" || die "no $REPO"
files=()
for ds in $ONLY; do
  python "$X" score --dataset "$ds" --cache "$O/$ds/cache" --out "$RES/$ds.json" 2>&1 | grep -Ev "$FILTER" | tee "$RES/score_log_$ds.txt"
  [ -f "$RES/$ds.json" ] || die "$ds scoring wrote nothing"
  grep -q '"stopped": "gate"' "$RES/$ds.json" && die "GATE FAILED on $ds: root cause before anything is read (see $RES/score_log_$ds.txt)"
  files+=("$RES/$ds.json")
done
python "$X" card --datasets $ONLY --files "${files[@]}" --out "$RES/SCORECARD.md" > /dev/null || die "scorecard failed"
cat "$RES/SCORECARD.md"
git add "$RES" && git commit -q -m "Concept-bank decoding, stage 1 peeking ceiling (prereg/predict_concept_bank.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" || die "commit failed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "CONCEPT_BANK_DONE  $(date)"
