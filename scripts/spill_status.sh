#!/usr/bin/env bash
# Status of a context-spillover run, and the report + commit + push once (and only once) it has
# finished.
#
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh             # Potsdam pilot
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh vaihingen   # Vaihingen replication
#
# Safe at any time: while the job runs it only reports progress and commits nothing.
set -u
cd "$(dirname "$0")/.."
DS=${1:-potsdam}
case "$DS" in
  potsdam)   SCORE=pilot;     TITLE="Potsdam pilot" ;;
  vaihingen) SCORE=vaihingen; TITLE="Vaihingen replication" ;;
  *) echo "unknown dataset $DS (potsdam | vaihingen)"; exit 1 ;;
esac
LOG=~/logs/spill_$DS.log
RUN=~/outputs/spill_$DS
OUT=results/spill

[ -f "$LOG" ] || { echo "no $LOG: the $DS run was never launched on this machine"; exit 1; }

if pgrep -f "context_spill\.py run .*spill_$DS" >/dev/null; then
  echo "⏳ STILL RUNNING — nothing to commit yet."
  echo "   tiles done: $(ls "$RUN"/tiles 2>/dev/null | wc -l) of $(python -c "import json;print(json.load(open('$RUN/meta.json'))['n_tiles'])" 2>/dev/null || echo '?')"
  echo "   last line: $(tail -n 1 "$LOG")"
  grep -E 'Traceback|Error|⛔' "$LOG" | tail -n 5 | sed 's/^/   problem so far: /'
  echo "   run this script again later."
  exit 0
fi
if ! grep -q '^done. Next' "$LOG"; then
  echo "⛔ the job is NOT running and did not finish. Last 30 log lines:"
  tail -n 30 "$LOG"
  exit 1
fi
mkdir -p "$OUT"
python scripts/context_spill.py report --out "$RUN" --md "$OUT/$DS.md" --json "$OUT/$DS.json" \
  --scorecard "$SCORE" --title "$TITLE" >/dev/null \
  || { echo "⛔ report failed:"; python scripts/context_spill.py report --out "$RUN" --md /dev/null --scorecard "$SCORE"; exit 1; }
echo "✅ $DS run finished."
sed -n '/| | prediction/,$p' "$OUT/$DS.md"
cp "$LOG" "$OUT/${DS}_run_log.txt"          # *.log is gitignored
git add "$OUT"
git diff --cached --quiet && { echo "already committed; nothing new."; exit 0; }
git commit -q -m "context spillover results ($DS)" && echo "committed."
GIT_TERMINAL_PROMPT=0 git push && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed (credentials?). Run:  git push   and enter your GitHub token."
