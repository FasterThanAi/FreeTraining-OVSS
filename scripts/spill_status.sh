#!/usr/bin/env bash
# Status of a context-spillover run, and the report + commit + push once (and only once) it has
# finished.
#
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh             # Potsdam pilot
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh vaihingen   # Vaihingen replication
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh clip        # SAM 3 vs SegEarth-OV (CLIP)
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh family [vaihingen]   # + ConInfer and ProC-SAM3
#   cd ~/FreeTraining-OVSS && bash scripts/spill_status.sh rescale [coninfer]   # tile kept at its own scale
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
  rescale)   ;;
  *) echo "unknown run $DS (potsdam | vaihingen | clip | family | rescale)"; exit 1 ;;
esac
if [ "$DS" = rescale ]; then      # scripts/run_{clip,coninfer}_rescale.sh (prereg/predict_{clip,coninfer}_rescale.md)
  case "${2:-segearth-ov}" in
    segearth-ov|clip) P=clip;     NAME=SegEarth-OV; SCORE=segearth-ov ;;
    coninfer)         P=coninfer; NAME=ConInfer;    SCORE=coninfer ;;
    *) echo "unknown rescale pipeline $2 (segearth-ov | coninfer)"; exit 1 ;;
  esac
  LOG=~/logs/${P}_rescale.log
  [ -f "$LOG" ] || { echo "no $LOG: run_${P}_rescale.sh was never launched on this machine"; exit 1; }
  if pgrep -f "run_${P}_rescale\\.sh" >/dev/null; then
    echo "⏳ STILL RUNNING — nothing to commit yet."
    echo "   stage: $(grep -E '^######## ' "$LOG" | tail -n 1 | sed 's/^######## //')"
    grep -E 'resize:|G-a early|SMOKE PASS' "$LOG" | sed 's/^/   /'
    for d in vaihingen:207 potsdam:154; do
      n=${d%%:*}; [ -d ~/outputs/spill_${n}_${P}_rs/tiles ] && \
        echo "   $n: $(ls ~/outputs/spill_${n}_${P}_rs/tiles | wc -l) of ${d##*:} tiles done"
    done
    echo "   last line: $(tail -n 1 "$LOG")"
    grep -E 'Traceback|Error|⛔|^!! ' "$LOG" | tail -n 5 | sed 's/^/   problem so far: /'
    exit 0
  fi
  if ! tail -n 3 "$LOG" | grep -q ALL_DONE; then
    echo "⛔ the job is NOT running and did not finish. Last 30 log lines:"; tail -n 30 "$LOG"; exit 1
  fi
  echo "✅ $NAME rescale run finished."
  GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit || echo "⚠️ git pull failed; re-scoring with the code on disk"
  for n in vaihingen potsdam; do
    python scripts/context_spill.py rescale --new ~/outputs/spill_${n}_${P}_rs --old ~/outputs/spill_${n}_${P} \
      --dataset $n --scorecard $SCORE --md results/spill/${n}_${P}_rescale.md \
      --json results/spill/${n}_${P}_rescale.json > /dev/null \
      || { echo "⛔ re-scoring $n failed"; exit 1; }
    sed -n '/| contrast/,$p' results/spill/${n}_${P}_rescale.md
  done
  cp "$LOG" results/spill/${P}_rescale_run_log.txt
  git add results/spill/{vaihingen,potsdam}_${P}_rescale.{md,json} results/spill/${P}_rescale_run_log.txt
  git diff --cached --quiet && { echo "already committed; nothing new."; exit 0; }
  git commit -q -m "$NAME context at its own scale: Vaihingen and Potsdam" && echo "committed."
  push_results
  exit 0
fi
if [ "$DS" = family ]; then       # scripts/run_spill_family.sh [vaihingen]
  FD=${2:-potsdam}
  case "$FD" in
    potsdam)   LOG=~/logs/spill_family.log; RUNRE='run_spill_family\.sh( potsdam)?$'; THIN=2; NT=154 ;;
    vaihingen) LOG=~/logs/spill_family_vaihingen.log; RUNRE='run_spill_family\.sh vaihingen'; THIN=1; NT=207 ;;
    *) echo "unknown family dataset $FD (potsdam | vaihingen)"; exit 1 ;;
  esac
  [ -f "$LOG" ] || { echo "no $LOG: run_spill_family.sh $FD was never launched on this machine"; exit 1; }
  if pgrep -f "$RUNRE" >/dev/null; then
    echo "⏳ STILL RUNNING — nothing to commit yet."
    echo "   stage: $(grep -E '^######## ' "$LOG" | tail -n 1 | sed 's/^######## //')"
    grep -E 'same-model check|alone agrees|SMOKE PASS|cached [0-9]+ tiles' "$LOG" | sed 's/^/   /'
    for d in spill_${FD}_ac spill_${FD}_clip spill_${FD}_coninfer spill_${FD}_procsam3; do
      [ -d ~/outputs/$d/tiles ] && echo "   $d: $(ls ~/outputs/$d/tiles | wc -l) of $NT tiles done"
    done
    echo "   last line: $(tail -n 1 "$LOG")"
    grep -E 'Traceback|Error|⛔|^!! ' "$LOG" | tail -n 5 | sed 's/^/   problem so far: /'
    exit 0
  fi
  if ! tail -n 3 "$LOG" | grep -q ALL_DONE; then
    echo "⛔ the job is NOT running and did not finish. Last 30 log lines:"; tail -n 30 "$LOG"; exit 1
  fi
  echo "✅ four-pipeline comparison ($FD) finished."
  # re-score from the stored per-tile records (CPU, no GPU) so the report carries the latest descriptive tables
  GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit || echo "⚠️ git pull failed; re-scoring with the code on disk"
  O=~/outputs
  if [ "$FD" = potsdam ]; then
    SREF=${S3_REF:-$O/potsdam_full/cache}; CREF=${CIN_REF:-$O/coninfer_potsdam_full/cache}
    PREF=${PROC_REF:-$O/procsam3_potsdam/cache}; RES=results/spill/potsdam_family; RL=family_run_log.txt
  else
    SREF=${S3_REF:-$O/vaihingen_full/cache}; CREF=${CIN_REF:-$O/coninfer_vaihingen_ref/cache}
    PREF=${PROC_REF:-$O/procsam3_vaihingen_ref/cache}; RES=results/spill/vaihingen_family; RL=family_vaihingen_run_log.txt
  fi
  python scripts/context_spill.py family --sam3 "$O/spill_$FD" "$O/spill_${FD}_ac" \
    --pipe "SegEarth-OV=$O/spill_${FD}_clip" --pipe "ConInfer=$O/spill_${FD}_coninfer" \
    --pipe "ProC-SAM3=$O/spill_${FD}_procsam3" \
    --ref "SAM 3=$SREF" --ref "ConInfer=$CREF" --ref "ProC-SAM3=$PREF" \
    --scorecard "$FD" --dataset "${FD^}" --md "$RES.md" --json "$RES.json" > /dev/null \
    || { echo "⛔ re-scoring failed"; exit 1; }
  sed -n '/| | prediction/,$p' "$RES.md"
  awk '/^## What a surround does/{on=1} /^\| \| prediction/{on=0} on' "$RES.md"
  cp "$LOG" "results/spill/$RL"
  git add "$RES.md" "$RES.json" "results/spill/$RL"
  git diff --cached --quiet && { echo "already committed; nothing new."; exit 0; }
  git commit -q -m "context gain and spillover: four pipelines on $FD" && echo "committed."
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
