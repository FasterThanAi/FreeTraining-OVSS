#!/usr/bin/env bash
# Status of a context-spillover run, and the report + commit + push once (and only once) it has
# finished.
#
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh             # Potsdam pilot
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh vaihingen   # Vaihingen replication
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh clip        # SAM 3 vs SegEarth-OV (CLIP)
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh family      # + ConInfer and ProC-SAM3
#
# Safe at any time: while the job runs it only reports progress and commits nothing.
# push; if the remote moved on (Claude pushed code meanwhile), merge it first — the results files are ours
# alone, so the merge is clean — then push again. Never rebase or force.
push_results() {
  GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null && { echo "✅ pushed — tell Claude it is pushed."; return 0; }
  echo "  remote has newer commits: merging them, then pushing again"
  GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit \
    || { echo "⛔ merge failed: run  git status  and paste it to Claude"; return 1; }
  GIT_TERMINAL_PROMPT=0 git push -q && echo "✅ pushed — tell Claude it is pushed." \
    || echo "⛔ push failed (credentials?). Run:  git push   and enter your GitHub token."
}
set -u
cd "$(dirname "$0")/.."
DS=${1:-potsdam}
case "$DS" in
  potsdam)   SCORE=pilot;     TITLE="Potsdam pilot" ;;
  vaihingen) SCORE=vaihingen; TITLE="Vaihingen replication" ;;
  clip)      ;;
  family)    ;;
  *) echo "unknown run $DS (potsdam | vaihingen | clip | family)"; exit 1 ;;
esac
if [ "$DS" = family ]; then       # scripts/run_spill_family.sh
  LOG=~/logs/spill_family.log
  [ -f "$LOG" ] || { echo "no $LOG: run_spill_family.sh was never launched on this machine"; exit 1; }
  if pgrep -f "run_spill_family\.sh" >/dev/null; then
    echo "⏳ STILL RUNNING — nothing to commit yet."
    echo "   stage: $(grep -E '^######## ' "$LOG" | tail -n 1 | sed 's/^######## //')"
    grep -E 'same-model check|SMOKE PASS' "$LOG" | sed 's/^/   /'
    for d in spill_potsdam_coninfer spill_potsdam_procsam3; do
      [ -d ~/outputs/$d/tiles ] && echo "   $d: $(ls ~/outputs/$d/tiles | wc -l) of 154 tiles done"
    done
    echo "   last line: $(tail -n 1 "$LOG")"
    grep -E 'Traceback|Error|⛔|^!! ' "$LOG" | tail -n 5 | sed 's/^/   problem so far: /'
    exit 0
  fi
  if ! tail -n 3 "$LOG" | grep -q ALL_DONE; then
    echo "⛔ the job is NOT running and did not finish. Last 30 log lines:"; tail -n 30 "$LOG"; exit 1
  fi
  echo "✅ four-pipeline comparison finished."
  # re-score from the stored per-tile records (CPU, no GPU) so the report carries the latest descriptive tables
  GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit || echo "⚠️ git pull failed; re-scoring with the code on disk"
  O=~/outputs
  python scripts/context_spill.py family --sam3 "$O/spill_potsdam" "$O/spill_potsdam_ac" \
    --pipe "SegEarth-OV=$O/spill_potsdam_clip" --pipe "ConInfer=$O/spill_potsdam_coninfer" \
    --pipe "ProC-SAM3=$O/spill_potsdam_procsam3" \
    --ref "SAM 3=${S3_REF:-$O/potsdam_full/cache}" --ref "ConInfer=${CIN_REF:-$O/coninfer_potsdam_full/cache}" \
    --ref "ProC-SAM3=${PROC_REF:-$O/procsam3_potsdam/cache}" \
    --md results/spill/potsdam_family.md --json results/spill/potsdam_family.json > /dev/null \
    || { echo "⛔ re-scoring failed"; exit 1; }
  sed -n '/| | prediction/,$p' results/spill/potsdam_family.md
  sed -n '/## What a surround does/,/## Batch dependence/p' results/spill/potsdam_family.md
  cp "$LOG" results/spill/family_run_log.txt
  git add results/spill/potsdam_family.md results/spill/potsdam_family.json results/spill/family_run_log.txt
  git diff --cached --quiet && { echo "already committed; nothing new."; exit 0; }
  git commit -q -m "context gain and spillover: four pipelines (ConInfer, ProC-SAM3 added)" && echo "committed."
  push_results
  exit 0
fi
if [ "$DS" = clip ]; then         # three stages in one runner (scripts/run_spill_clip.sh)
  LOG=~/logs/spill_clip.log
  [ -f "$LOG" ] || { echo "no $LOG: run_spill_clip.sh was never launched on this machine"; exit 1; }
  if pgrep -f "run_spill_clip\.sh" >/dev/null; then
    echo "⏳ STILL RUNNING — nothing to commit yet."
    echo "   stage: $(grep -E '^######## ' "$LOG" | tail -n 1 | sed 's/^######## //')"
    for d in spill_potsdam_ac spill_potsdam_clip; do
      [ -d ~/outputs/$d/tiles ] && echo "   $d: $(ls ~/outputs/$d/tiles | wc -l) tiles done"
    done
    echo "   last line: $(tail -n 1 "$LOG")"
    grep -E 'Traceback|Error|⛔|^!! ' "$LOG" | tail -n 5 | sed 's/^/   problem so far: /'
    exit 0
  fi
  if ! tail -n 3 "$LOG" | grep -q ALL_DONE; then
    echo "⛔ the job is NOT running and did not finish. Last 30 log lines:"; tail -n 30 "$LOG"; exit 1
  fi
  echo "✅ CLIP comparison finished."
  sed -n '/| | prediction/,$p' results/spill/potsdam_clip.md
  cp "$LOG" results/spill/clip_run_log.txt
  git add results/spill/potsdam_clip.md results/spill/potsdam_clip.json results/spill/clip_run_log.txt
  git diff --cached --quiet && { echo "already committed; nothing new."; exit 0; }
  git commit -q -m "context spillover: SAM 3 vs SegEarth-OV (CLIP) results" && echo "committed."
  push_results
  exit 0
fi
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
push_results
