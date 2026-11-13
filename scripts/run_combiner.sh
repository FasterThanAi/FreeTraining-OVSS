#!/usr/bin/env bash
# Image-aware combiner trained on other datasets (prereg/predict_combiner.md). GPU, about half a day.
#   0  self-test (CPU, synthetic)
#   1  in-domain bound W on five datasets (train, score), then gate H0: stop if the network has no room
#   2  per target dataset: X0, N, X1 (trained on the four other datasets), train and score; gates stop a dataset
#   3  card (generated from the prediction list), commit, pull --rebase, push to fable/research
# Resumable. One GPU job at a time.
#   cd ~/fable-ovss && nohup bash scripts/run_combiner.sh > ~/logs/combiner.log 2>&1 &
#   sleep 3; tail -F ~/logs/combiner.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/fable_outputs/combiner}
RES=$REPO/results/combiner
BRANCH=fable/research
DATASETS=${DATASETS:-"vaihingen uavid dlrsd potsdam loveda"}
PY=$HOME/miniforge3/envs/segov3/bin/python
F='⚠️|note:|cache meta|⭐'
die() { echo "!! $*"; exit 1; }
step() { # step <train|score> <dataset> <model>
  { $PY scripts/combiner.py "$1" --dataset "$2" --model "$3" --out "$OUT" 2>&1 | grep --line-buffered -Ev "$F"; [ "${PIPESTATUS[0]}" = 0 ]; }
}
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on $BRANCH"
git log -1 --format=%H -- prereg/predict_combiner.md | grep -q . || die "the pre-registration is not committed"
mkdir -p "$OUT" "$RES"
echo "######## 0 self-test  $(date)"
CUDA_VISIBLE_DEVICES= nice -n 10 $PY scripts/combiner.py selftest > "$OUT/selftest.txt" 2>&1
tail -n 1 "$OUT/selftest.txt" | grep -q 'COMBINER-SELFTEST PASS' || { tail -n 40 "$OUT/selftest.txt"; die "self-test failed"; }
echo "  self-test passes"
pgrep -f "[r]un_heo_audit.sh|[r]un_joint_query.sh|[r]un_rskt_price.sh|[r]un_prompt_stagec.sh" > /dev/null && die "another GPU runner is active"
echo "######## 1 in-domain bound (W)  $(date)"
for ds in $DATASETS; do
  step train "$ds" W && step score "$ds" W || die "$ds W stopped (a gate?)"
done
$PY scripts/combiner.py h0 --out "$OUT" 2>&1 | grep -Ev "$F"; h0=${PIPESTATUS[0]}
if [ "$h0" = 3 ]; then
  echo "######## H0 fails: the cross-dataset run is not made  $(date)"
elif [ "$h0" != 0 ]; then
  die "h0 could not be computed"
else
  echo "######## 2 cross-dataset combiners (X0, N, X1)  $(date)"
  for ds in $DATASETS; do
    for m in X0 N X1; do
      step train "$ds" "$m" && step score "$ds" "$m" || die "$ds $m stopped (a gate?)"
    done
  done
  echo "######## 3 card  $(date)"
  nice -n 10 $PY scripts/combiner.py card --out "$OUT" 2>&1 | grep -Ev "$F"
  [ -s "$RES/SCORECARD.md" ] || die "card wrote no scorecard"
fi
cp ~/logs/combiner.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Image-aware combiner trained on other datasets: results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "$BRANCH" && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase origin $BRANCH && git push origin $BRANCH"
echo "ALL_DONE $(date)"
