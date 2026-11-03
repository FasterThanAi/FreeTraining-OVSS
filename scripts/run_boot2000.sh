#!/usr/bin/env bash
# prereg/predict_calibration_draws.md, amendment A3: arm N (five datasets, ten draws, nested) with 2000 resamples.
# CPU only, reads the recorded caches (as run_calibration_draws.sh and run_calib_draws_coninfer.sh), writes
# results/calib_draws_b2000/ only, scores the convergence, commits and pushes. Several hours; PAR jobs at once (default 2,
# each needs ~5x the memory of the 400-resample run).
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_boot2000.sh > ~/logs/boot2000.log 2>&1 &
#   grep -aE "^(LEV|LABEL_VALUE)|!!|DONE|STOPPED|B[123]" ~/logs/boot2000.log
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done (see the !! line above)"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "do not run in segov3 (conda activate coninfer)"
B=${B:-2000}; DR=10; PAR=${PAR:-2}
REPO=$(pwd); RES=$REPO/results/calib_draws_b2000; LOG=~/logs/boot2000; mkdir -p "$RES" "$LOG"
ALT="$HOME/outputs/resolve_hist:$HOME/outputs/resolve_hist_b50"
[ -d ~/outputs/resolve_hist_b50/loveda_ConInfer/cache ] || die "LoveDA ConInfer batch-50 cache missing (re-run scripts/run_calib_draws_coninfer.sh step 1)"
B4=$REPO/results/loveda_blocks/scene_map_block4.json
python scripts/test_label_value.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_label_value.py"
FB=$(mktemp -d)
for ds in loveda potsdam; do
  mkdir -p "$FB/$ds"
  for j in results/fair/${ds}_*.json; do [ "$(basename "$j")" = "${ds}_ConInfer.json" ] || cp "$j" "$FB/$ds/"; done
  python - "results/fair_b50/${ds}_ConInfer-b50.json" "$FB/$ds/${ds}_ConInfer.json" <<'PY' || die "b50 record $ds"
import json, sys
r = json.load(open(sys.argv[1])); r['name'] = 'ConInfer'; r['note'] = 'batch 50 record (results/fair_b50), renamed'
json.dump(r, open(sys.argv[2], 'w'), indent=1)
PY
done
fair() { case $1 in loveda|potsdam) echo "$FB/$1/$1_*.json" ;; *) echo "results/fair/$1_*.json" ;; esac; }
lv() {   # dataset extra-args...
  local ds=$1; shift
  [ -f "$RES/$ds.json" ] && { echo "   $ds exists, skipped"; return; }
  python scripts/label_value.py run --dataset "$ds" --fair-json "$(fair "$ds")" --alt-root "$ALT" --boot "$B" --nested \
      --draws "$DR" "$@" --json "$RES/$ds.json" > "$LOG/$ds.log" 2>&1 \
    || { tail -n 15 "$LOG/$ds.log"; echo "!! $ds failed"; return 1; }
  grep -q "absent:" "$LOG/$ds.log" && grep -a "absent:" "$LOG/$ds.log" | sed "s/^/   [$ds] /"
  grep -aE "^(LEV|LABEL_VALUE)" "$LOG/$ds.log" | sed "s/^/   [$ds] /"
}
JOBS=("lv loveda --scene-map $B4" "lv potsdam --scene-re ^(\d+_\d+)_" "lv vaihingen --scene-re (area\d+)(?=_)"
      "lv uavid --scene-re ([a-z]+[0-9]+)(?=[-_][0-9]+$)" "lv dlrsd")
echo "######## ${#JOBS[@]} datasets, $PAR at a time, $DR draws, $B resamples  $(date)"
for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
  set -f; read -ra J <<< "$j"; set +f
  echo "   start: ${J[1]}  $(date +%H:%M)"
  "${J[@]}" &
done
wait
rm -rf "$FB"
echo; echo "######## score  $(date)"
python scripts/boot_convergence.py --ref results/calib_draws --new "$RES" --md "$RES/SCORECARD.md" || die "scorer failed"
git add "$RES" && git commit -q -m "Arm N at 2000 resamples: convergence check (prereg/predict_calibration_draws.md A3)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
echo DONE
