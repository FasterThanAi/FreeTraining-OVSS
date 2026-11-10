#!/usr/bin/env bash
# Room for a per-class specialist (prereg/predict_specialist_room.md). CPU only, recorded caches; minutes.
#   0  self-test (synthetic)
#   1  run: one dataset at a time; gates V0, G-A, G-C, G-ev, G-ex stop a dataset
#   2  score (generated from the prediction list), commit results/specialist/, pull --rebase, push to fable/research
# Resumable: a dataset whose output exists is skipped. Reads ~/outputs, writes nothing there.
#   cd ~/fable-ovss && mkdir -p ~/logs && nohup bash scripts/run_specialist_room.sh > ~/logs/specialist.log 2>&1 &
#   sleep 3; tail -F ~/logs/specialist.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/fable_outputs/specialist}
RES=$REPO/results/specialist
WORKERS=${WORKERS:-8}
DATASETS=${DATASETS:-"vaihingen uavid potsdam dlrsd loveda"}
BRANCH=fable/research
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"          # read-only use: nothing is installed
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on $BRANCH"
git log -1 --format=%H -- prereg/predict_specialist_room.md | grep -q . || die "the pre-registration is not committed"
mkdir -p "$OUT" "$RES"
echo "######## 0 self-test  $(date)"
nice -n 10 python scripts/specialist_room.py selftest > "$OUT/selftest.txt" 2>&1
tail -n 1 "$OUT/selftest.txt" | grep -q 'SPECIALIST-ROOM-SELFTEST PASS' || { tail -n 40 "$OUT/selftest.txt"; die "self-test failed"; }
grep -E '^  (✅|⛔)' "$OUT/selftest.txt"
echo "######## 1 run  $(date)"
failed=""
for ds in $DATASETS; do
  if [ -f "$OUT/sp_$ds.json" ]; then echo "  $ds: done before"; continue; fi
  nice -n 10 python scripts/specialist_room.py run --dataset "$ds" --out "$OUT" --workers "$WORKERS" \
    || { echo "!! $ds stopped (a gate?)"; failed="$failed $ds"; }
done
[ -z "$failed" ] || echo "!! datasets that stopped:$failed"
echo "######## 2 score, commit, push  $(date)"
python scripts/specialist_room.py score --dir "$OUT" --md "$RES/SCORECARD.md" --json "$RES/specialist.json" \
  || die "score failed"
[ -s "$RES/SCORECARD.md" ] || die "score wrote no scorecard"
cp "$OUT"/sp_*.json "$RES/" 2>/dev/null || true
cp ~/logs/specialist.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Specialist room (direction A, step A0): results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" \
  && git pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "$BRANCH" && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase origin $BRANCH && git push origin $BRANCH"
[ -z "$failed" ] && echo ALL_DONE || echo "DONE_WITH_STOPPED_DATASETS:$failed"
