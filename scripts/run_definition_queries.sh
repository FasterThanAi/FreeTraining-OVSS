#!/usr/bin/env bash
# Definition queries, UAVid pilot (prereg/predict_definition_queries.md). GPU ~15-30 min, budget stop 2 h (ASK_USER).
#   0  waits for any GPU compute process; self-tests, committed code, disk (>= 2 GB free)
#   1  smoke: 2 evaluation frames; projected GPU time > 2 h stops with ASK_USER
#   2  cache the 7 published words + 22 new queries on draw 0's 70 evaluation + 200 calibration frames (resumable)
#   3  gates (G-rec, G-max), ceiling first, arms, scorecard (CPU), commit, push
#   nohup bash scripts/run_definition_queries.sh > ~/logs/definition_queries.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${DQ_OUT:-$HOME/fable_outputs/definition_queries/uavid}
RES=$REPO/results/definition_queries
BUDGET_H=${BUDGET_H:-2}
X="$REPO/scripts/definition_queries.py"
W="$REPO/scripts/cache_word_scores.py"
die() { echo "!! $*"; echo "DEFINITION_QUERIES_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded|bg_idx"

echo "######## waiting for the GPU  $(date)"
# wait only while a compute process holds the GPU (desktop graphics hold memory with no compute process; 27-28 Nov stall)
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')" ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-tests, files, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_definition_queries.md configs/definition_terms.json scripts/definition_queries.py scripts/cache_word_scores.py scripts/run_definition_queries.sh; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/definition_queries.py) (definition_queries.py), terms $(git log -1 --format=%h -- configs/definition_terms.json), pre-registration $(git log -1 --format=%h -- prereg/predict_definition_queries.md)"
mkdir -p "$O" "$RES"
python "$X" --self-test > "$O/selftest.txt" 2>&1; grep -q 'self-test passed' "$O/selftest.txt" || { cat "$O/selftest.txt"; die "definition_queries self-test failed"; }
python "$W" --pool x --out x --self-test > "$O/selftest_cache.txt" 2>&1; grep -q 'self-test passed' "$O/selftest_cache.txt" || { cat "$O/selftest_cache.txt"; die "cache self-test failed"; }
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "ASK_USER: only ${free} GB free (pre-registered stop under 2 GB)"
python "$X" prepare --out "$O" 2>&1 | grep -Ev "$FILTER" || die "prepare failed"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
CFG=configs/cfg_uavid.py
declare -A IMG=([ev]=data/UAVid/img_dir/val [cal]=data/UAVid/img_dir/train)
declare -A ANN=([ev]=data/UAVid/ann_dir/val [cal]=data/UAVid/ann_dir/train)

echo "######## 1 smoke: 2 evaluation frames  $(date)"
rm -rf "$O/smoke"
python "$W" --config "$CFG" --max-side 1008 --gt-encoding zero --pool "$O/pool.json" --tiles "$O/tiles_ev.txt" --img-dir "${IMG[ev]}" \
  --ann-dir "${ANN[ev]}" --stride 8 --limit 2 --out "$O/smoke" 2>&1 | grep -Ev "$FILTER" | tee "$O/smoke_log.txt"
[ -f "$O/smoke/_gates.json" ] || die "smoke test wrote no gates"
(cd "$REPO" && python "$X" smoke-check --dir "$O/smoke" 2>&1 | grep -Ev "$FILTER") || die "smoke G-rec failed: root cause first"
grep -q 'smoke G-rec passed' <(cd "$REPO" && python "$X" smoke-check --dir "$O/smoke" 2>&1) || die "smoke G-rec failed: root cause first"
spt=$(grep -Eo '[0-9.]+ s/tile' "$O/smoke_log.txt" | tail -n 1 | grep -Eo '^[0-9.]+')
[ -n "$spt" ] || die "smoke test printed no s/tile"
proj=$(python -c "print(round($spt * 270 / 3600 * 1.15 + 0.1, 2))")      # 270 frames, +15%, +model loads
echo "  smoke: ${spt} s/frame; projected GPU time ${proj} h (budget ${BUDGET_H} h)"
python -c "import sys; sys.exit(0 if $proj <= $BUDGET_H else 1)" || die "ASK_USER: projected ${proj} h > ${BUDGET_H} h"
mb=$(du -sm "$O/smoke" | cut -f1)
need=$(python -c "print(int($mb / 2 * 270 / 1024 + 1))")
echo "  disk: ~${need} GB projected for the two caches, ${free} GB free"
[ $(( free - need )) -ge 2 ] || die "ASK_USER: caches (~${need} GB) would leave under 2 GB free"

echo "######## 2 caches  $(date)"
for sp in ev cal; do
  echo "  ---- $sp  $(date)"
  python "$W" --config "$CFG" --max-side 1008 --gt-encoding zero --pool "$O/pool.json" --tiles "$O/tiles_$sp.txt" --img-dir "${IMG[$sp]}" \
    --ann-dir "${ANN[$sp]}" --stride 8 --out "$O/cache_$sp" 2>&1 | grep -Ev "$FILTER"
  n=$(ls "$O/cache_$sp" | grep -c '\.npz$')
  want=$(wc -l < "$O/tiles_$sp.txt")
  [ "$n" -eq "$want" ] || die "$sp cache has $n of $want frames"
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || die "ASK_USER: budget ${BUDGET_H} h reached after $sp"
  du -sh "$O/cache_$sp"
done

echo "######## 3 scoring (CPU)  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" score --dir "$O" --out "$RES/uavid.json" 2>&1 | grep -Ev "$FILTER" | tee "$RES/score_log_uavid.txt"
[ -f "$RES/uavid.json" ] || die "scoring wrote nothing"
grep -q '"stopped": "G-' "$RES/uavid.json" && die "GATE FAILED: root cause before anything is read (see $RES/score_log_uavid.txt)"
python "$X" card --file "$RES/uavid.json" --out "$RES/SCORECARD.md" > /dev/null || die "scorecard failed"
cat "$RES/SCORECARD.md"
git add "$RES" && git commit -q -m "Definition queries, UAVid pilot (prereg/predict_definition_queries.md): run, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" || die "commit failed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "DEFINITION_QUERIES_DONE  $(date)"
