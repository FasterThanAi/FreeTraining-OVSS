#!/usr/bin/env bash
# prereg/predict_calibration_draws.md: prices with 10 calibration draws and a nested bootstrap (arm N, five datasets,
# ConInfer at batch 50 on LoveDA/Potsdam as in Table II), LoveDA re-drawn over spatial units of the reassembled layout
# (arms S-block, S-comp), and LoveDA resolvability over spatial blocks (arm R). CPU only, no GPU, reads the recorded
# caches (same as run_price_robust.sh), writes results/calib_draws/ only. PAR jobs at once (default 3).
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_calibration_draws.sh > ~/logs/calib_draws.log 2>&1 &
#   grep -aE "^(LEV|LABEL_VALUE|RESOLVE)|bootstrap|!!|⛔|DONE|STOPPED" ~/logs/calib_draws.log
#
# LoveDA in arm N resamples the spatial 4x4 blocks (results/loveda_blocks/scene_map_block4.json), not id blocks,
# because results/loveda_blocks/check.md showed id blocks are not spatial.
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done (see the !! line above)"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "do not run in segov3 (conda activate coninfer)"
B=${B:-400}; DR=${DRAWS:-10}; PAR=${PAR:-3}
REPO=$(pwd); RES=$REPO/results/calib_draws; ALT=~/outputs/resolve_hist; LOG=~/logs/calib_draws; mkdir -p "$RES" "$LOG"
B4=$REPO/results/loveda_blocks/scene_map_block4.json; CP=$REPO/results/loveda_blocks/scene_map_component.json
[ -f "$B4" ] && [ -f "$CP" ] || die "scene maps missing: git pull"
echo "######## self-tests  $(date)"
python scripts/test_label_value.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_label_value.py"
python scripts/test_resolve.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_resolve.py"
echo "   LABEL-VALUE-SELFTEST PASS, G1 PASS"
# ConInfer at its published batch replaces the batch-8 record (as run_b50_followup.sh did for Table II)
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
lv() {   # name dataset extra-args...
  local name=$1 ds=$2; shift 2
  [ -f "$RES/$name.json" ] && { echo "   $name exists, skipped"; return; }
  python scripts/label_value.py run --dataset "$ds" --fair-json "$(fair "$ds")" --alt-root "$ALT" --boot "$B" --nested \
      --draws "$DR" "$@" --json "$RES/$name.json" > "$LOG/$name.log" 2>&1 \
    || { tail -n 15 "$LOG/$name.log"; echo "!! $name failed"; return; }
  grep -aE "^(LEV|LABEL_VALUE)|bootstrap" "$LOG/$name.log" | sed "s/^/   [$name] /"
}
rv() {
  [ -f "$RES/resolve_loveda_block4.json" ] && { echo "   resolve exists, skipped"; return; }
  python scripts/resolve_test.py --dataset loveda --fair-json 'results/fair/loveda_*.json' --scene-map "$B4" \
      --alt-root "$ALT" --json "$RES/resolve_loveda_block4.json" --md "$RES/resolve_loveda_block4.md" \
      > "$LOG/resolve.log" 2>&1 || { tail -n 15 "$LOG/resolve.log"; echo "!! resolve failed"; return; }
  grep -aE "^RESOLVE|absent|G2" "$LOG/resolve.log" | sed 's/^/   [resolve] /'
}
JOBS=(
  "lv loveda loveda --scene-map $B4"
  "lv potsdam potsdam --scene-re ^(\d+_\d+)_"
  "lv vaihingen vaihingen --scene-re (area\d+)(?=_)"
  "lv uavid uavid --scene-re ([a-z]+[0-9]+)(?=[-_][0-9]+$)"
  "lv dlrsd dlrsd"
  "lv loveda_sblock loveda --group-map $B4 --scene-map $B4"
  "lv loveda_scomp loveda --group-map $CP --scene-map $B4"
  "rv"
)
echo "######## $((${#JOBS[@]})) jobs, $PAR at a time, $DR draws, $B resamples  $(date)"
for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
  set -f; read -ra J <<< "$j"; set +f
  echo "   start: ${J[*]:0:2}  $(date +%H:%M)"
  "${J[@]}" &
done
wait
rm -rf "$FB"
echo; echo "######## score  $(date)"
python scripts/calib_draws_score.py --dir "$RES" --ref-resolve results/resolve_phase2/loveda.json \
    --md "$RES/SCORECARD.md" || echo "!! scorer failed"
git add "$RES" && git commit -q -m "Calibration-draw prices and spatial LoveDA: results (prereg/predict_calibration_draws.md)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
nf=$(grep -c '^!!' ~/logs/calib_draws.log 2>/dev/null || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  $nf step(s) failed: see the !! lines"
echo DONE
