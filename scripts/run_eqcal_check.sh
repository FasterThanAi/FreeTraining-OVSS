#!/usr/bin/env bash
# Check the released tool (tools/eqcal) against the paper's recorded equal-calibration numbers:
# re-run it on every recorded cache still on disk and compare with results/fair/*.json.
# CPU only. Writes results/eqcal/check.md, commits and pushes.
#   cd ~/FreeTraining-OVSS && git pull && nohup bash scripts/run_eqcal_check.sh > ~/logs/eqcal_check.log 2>&1 &
# RERUN_FAIR=1 also re-runs scripts/fair_eval.py today on each run not yet passed and compares all three
# (recorded / fair_eval today / eqcal), to tell a tool difference from inputs changed after recording.
set -u -o pipefail
RERUN_FAIR=${RERUN_FAIR:-0}
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=$REPO/results/eqcal
mkdir -p "$OUT" ~/logs
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate segov3; set -u
cd "$REPO" || exit 1
python tools/eqcal/tests/test_against_fair_eval.py | tail -n 1 | grep -q PASS || { echo "!! synthetic equivalence failed"; echo ALL_DONE; exit 1; }
{ echo "# eqcal against the recorded fair_eval runs ($(date +%F))"; echo
  echo "| recorded run | result |"; echo "|---|---|"; } > "$OUT/check.md"
for J in SegEarth-OV3 ConInfer ProC-SAM3; do
  for f in results/fair/*_"$J".json; do
    c=$(python -c "import json;print(json.load(open('$f'))['cache'])")
    cc=$(python -c "import json;print(json.load(open('$f')).get('cal_cache') or '')")
    if [ ! -d "$c" ] || { [ -n "$cc" ] && [ ! -d "$cc" ]; }; then echo "| $(basename "$f") | cache not on disk |" >> "$OUT/check.md"; continue; fi
    echo "######## $f  $(date)"
    log="$OUT/$(basename "$f" .json).log"
    if [ -f "$log" ] && tail -n 1 "$log" | grep -q 'EQCAL-RECORDED PASS'; then
      echo "   already passed"; echo "| $(basename "$f") | EQCAL-RECORDED PASS |" >> "$OUT/check.md"; continue
    fi
    X=(); [ "$RERUN_FAIR" = 1 ] && X=(--rerun-fair)
    (cd tools/eqcal && python tests/check_recorded.py --fair-json "$REPO/$f" "${X[@]}") > "$log" 2>&1
    v=$(tail -n 1 "$log"); t=$(grep -a "EQCAL-THREEWAY" "$log" | sed "s/EQCAL-THREEWAY //"); echo "   $v $t"
    [ -n "$t" ] && v="$v; $t"
    echo "| $(basename "$f") | $v |" >> "$OUT/check.md"
  done
done
cat "$OUT/check.md"
git add "$OUT" && git add -f "$OUT"/*.log && git commit -q -m "eqcal: check against the recorded fair_eval runs" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  (GitHub token) and tell Claude"
echo ALL_DONE
