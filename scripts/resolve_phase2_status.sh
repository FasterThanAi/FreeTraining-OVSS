#!/usr/bin/env bash
# Status of resolvability phase 2, and the commit+push once (and only once) it has finished.
#
#   cd ~/FreeTraining-OVSS && bash scripts/resolve_phase2_status.sh
#
# Safe to run at any time: while the job runs it only reports progress; it commits nothing until
# results/resolve_phase2/SCORECARD.md exists AND the log ends in ALL_DONE.
set -u
cd "$(dirname "$0")/.."
LOG=~/logs/resolve2.log
ALT=~/outputs/resolve_hist
OUT=results/resolve_phase2

[ -f "$LOG" ] || { echo "no $LOG: phase 2 was never launched on this machine"; exit 1; }

running() { pgrep -f "bash .*run_resolve_(phase2|test)\.sh" | grep -vx -e "$$" -e "$PPID" | grep -q .; }
if running; then
  echo "⏳ STILL RUNNING — nothing to commit yet."
  echo "   current stage: $(grep -E '^######## ' "$LOG" | tail -n 1 | sed 's/^######## //')"
  echo "   re-caches finished: $(grep -l ALL_DONE "$ALT"/*.log 2>/dev/null | wc -l)"
  echo "   last line: $(tail -n 1 "$LOG")"
  grep -E '!!|Traceback|Error' "$LOG" | tail -n 5 | sed 's/^/   problem so far: /'
  echo "   run this script again later."
  exit 0
fi

if ! tail -n 3 "$LOG" | grep -q ALL_DONE; then
  echo "⛔ the job is NOT running and did not finish (no ALL_DONE). Last 30 log lines:"
  tail -n 30 "$LOG"
  exit 1
fi
if grep -q '^!! ' "$LOG" && [ ! -f "$OUT/SCORECARD.md" ]; then
  echo "⛔ the job stopped early:"; grep '^!! ' "$LOG"; exit 1
fi
[ -f "$OUT/SCORECARD.md" ] || { echo "⛔ finished but $OUT/SCORECARD.md is missing. Last 30 lines:"; tail -n 30 "$LOG"; exit 1; }

echo "✅ phase 2 finished. Problems reported during the run (empty = none):"
grep -E '^!! |  !! |G4|absent' "$LOG" | sed 's/^/   /'
# re-score with the current scorer (the run's own branch line used the phase-1 rule; fixed in 1 pass)
python scripts/resolve_score.py "$OUT"/{loveda,potsdam,vaihingen,uavid,dlrsd}.json --phase 2 --md "$OUT/SCORECARD.md" \
  >/dev/null || { echo "⛔ re-scoring failed"; exit 1; }
sed -n '/## Branch/,$p' "$OUT/SCORECARD.md"
cp "$LOG" "$OUT/run.log"
git add "$OUT"
git diff --cached --quiet && { echo "already committed; nothing new."; exit 0; }
git commit -q -m "resolve phase 2 results" && echo "committed."
GIT_TERMINAL_PROMPT=0 git push && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed (credentials?). Run:  git push   and enter your GitHub token."
