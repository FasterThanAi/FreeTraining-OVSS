#!/usr/bin/env bash
# The label budget in points (prereg/predict_point_budget.md). CPU only, recorded caches; about 2 h.
#   0  self-test (synthetic)
#   1  run: one dataset at a time; gates V0, G-D, G-A/B/C, G-w, G-ev stop a dataset
#   2  score (generated from the prediction list), commit results/pointbudget/, pull --rebase, push to fable/research
# Resumable: a dataset whose output exists is skipped. Reads ~/outputs, writes nothing there.
#   cd ~/fable-ovss && mkdir -p ~/logs && nohup bash scripts/run_point_budget.sh > ~/logs/pointbudget.log 2>&1 &
#   sleep 3; tail -F ~/logs/pointbudget.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/fable_outputs/pointbudget}
RES=$REPO/results/pointbudget
WORKERS=${WORKERS:-8}
DATASETS=${DATASETS:-"vaihingen uavid potsdam dlrsd loveda"}
BRANCH=fable/research
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"          # read-only use: nothing is installed
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on $BRANCH"
git log -1 --format=%H -- prereg/predict_point_budget.md | grep -q . || die "the pre-registration is not committed"
mkdir -p "$OUT" "$RES"
echo "######## 0 self-test  $(date)"
nice -n 10 python scripts/point_budget.py selftest > "$OUT/selftest.txt" 2>&1
tail -n 1 "$OUT/selftest.txt" | grep -q 'POINT-BUDGET-SELFTEST PASS' || { tail -n 40 "$OUT/selftest.txt"; die "self-test failed"; }
grep -E '^  (✅|⛔)' "$OUT/selftest.txt"
echo "######## 1 run  $(date)"
failed=""
for ds in $DATASETS; do
  if [ -f "$OUT/pb_$ds.json" ]; then echo "  $ds: done before"; continue; fi
  nice -n 10 python scripts/point_budget.py run --dataset "$ds" --out "$OUT" --workers "$WORKERS" \
    || { echo "!! $ds stopped (a gate?)"; failed="$failed $ds"; }
done
[ -z "$failed" ] || echo "!! datasets that stopped:$failed"
echo "######## 2 score, commit, push  $(date)"
python scripts/point_budget.py score --dir "$OUT" --md "$RES/SCORECARD.md" --json "$RES/pointbudget.json" \
  || die "score failed"
cp "$OUT"/pb_*.json "$RES/" 2>/dev/null || true
cp ~/logs/pointbudget.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Point budget (direction B, step B0): results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" \
  && git pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "$BRANCH" && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase origin $BRANCH && git push origin $BRANCH"
[ -z "$failed" ] && echo ALL_DONE || echo "DONE_WITH_STOPPED_DATASETS:$failed"
