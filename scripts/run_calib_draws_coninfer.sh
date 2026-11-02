#!/usr/bin/env bash
# prereg/predict_calibration_draws.md, amendment A2: complete arm N, S-block and S-comp on LoveDA with ConInfer at
# batch 50, whose cache had been deleted before the first run (so those three files priced 4 of LoveDA's 5 steps).
# Same settings as run_calibration_draws.sh; the only new input is a histogram-only re-cache of ConInfer at batch 50.
# GPU ~10 min (one ConInfer pass over LoveDA val), then CPU ~1-2 h. Writes results/calib_draws/loveda{,_sblock,_scomp}.json
# (the 4-step versions stay in git history), re-scores, commits, pushes.
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_calib_draws_coninfer.sh > ~/logs/calib_draws_coninfer.log 2>&1 &
#   tail -f ~/logs/calib_draws_coninfer.log          # ends with DONE (or STOPPED and a !! line)
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done (see the !! line above)"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "do not run in segov3 (conda activate coninfer)"
B=${B:-400}; DR=${DRAWS:-10}; PAR=${PAR:-3}
REPO=$(pwd); RES=$REPO/results/calib_draws; LOG=~/logs/calib_draws_coninfer; mkdir -p "$LOG"
CONINFER=${CONINFER:-~/ConInfer}; CONINFER=${CONINFER/#\~/$HOME}
ALT=~/outputs/resolve_hist_b50            # separate root, so no batch-8 cache can be picked up by mistake
C=$ALT/loveda_ConInfer                    # label_value looks for <alt>/<dataset>_<record name>/cache
B4=$REPO/results/loveda_blocks/scene_map_block4.json; CP=$REPO/results/loveda_blocks/scene_map_component.json
REC=results/fair_b50/loveda_ConInfer-b50.json
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER (set CONINFER=...)"
[ -f "$B4" ] && [ -f "$CP" ] && [ -f "$REC" ] || die "inputs missing: git pull"
CFG=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['cache_meta']['config'])" "$REC")
echo "######## self-tests  $(date)"
python scripts/test_label_value.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_label_value.py"

echo "######## 1  re-cache ConInfer at batch 50, histogram only, grid stride 2 ($CFG)  $(date)"
if ! grep -q ALL_DONE "$LOG/cache.log" 2>/dev/null; then
  run() { (cd "$CONINFER" && python "$REPO/scripts/coninfer_cache.py" --config "$CFG" --hist-only --cache-stride 2 \
             --out "$C/cache" --work-dir "$C/work" "$@" --cfg-options test_dataloader.batch_size=50) > "$LOG/cache.log" 2>&1; }
  rm -rf "${C:?}"; run
  if ! grep -q ALL_DONE "$LOG/cache.log" && grep -qi "out of memory" "$LOG/cache.log"; then
    echo "   CUDA out of memory at batch 50: encoder in chunks of 8 (GMM still over all 50), as in run_b50_trainsplit.sh"
    rm -rf "${C:?}"; CONINFER_CHUNK=8 run --extra-module "$REPO/configs/fair/coninfer_chunk.py"
  fi
  grep -q ALL_DONE "$LOG/cache.log" || { tail -n 12 "$LOG/cache.log"; die "re-cache failed ($LOG/cache.log)"; }
fi
grep -q "cache does NOT describe" "$LOG/cache.log" && die "rule check failed: the cache does not describe the segmentor"
EV=$(grep -aoE "mIoU: [0-9.]+" "$LOG/cache.log" | tail -n 1 | awk '{print $2}')
echo "   eval.py mIoU at batch 50: $EV (recorded 39.79)"
python - "$EV" <<'PY' || die "batch-50 re-cache does not reproduce the recorded 39.79"
import sys; v = float(sys.argv[1]); print('   gate', '✅' if abs(v - 39.79) <= 0.05 else '⛔'); sys.exit(abs(v - 39.79) > 0.05)
PY
rm -rf "${C:?}/work"

echo "######## 2  LoveDA arms N, S-block, S-comp with all five steps  $(date)"
FB=$(mktemp -d); mkdir -p "$FB/loveda"
for j in results/fair/loveda_*.json; do [ "$(basename "$j")" = loveda_ConInfer.json ] || cp "$j" "$FB/loveda/"; done
python - "$REC" "$FB/loveda/loveda_ConInfer.json" <<'PY' || die "b50 record"
import json, sys
r = json.load(open(sys.argv[1])); r['name'] = 'ConInfer'; r['note'] = 'batch 50 record (results/fair_b50), renamed'
json.dump(r, open(sys.argv[2], 'w'), indent=1)
PY
lv() {   # name extra-args...  (exactly run_calibration_draws.sh's settings)
  local name=$1; shift
  python scripts/label_value.py run --dataset loveda --fair-json "$FB/loveda/loveda_*.json" \
      --alt-root "$HOME/outputs/resolve_hist:$ALT" --boot "$B" --nested --draws "$DR" "$@" \
      --json "$LOG/$name.json" > "$LOG/$name.log" 2>&1 || { tail -n 15 "$LOG/$name.log"; echo "!! $name failed"; return 1; }
  grep -q "absent: ConInfer" "$LOG/$name.log" && { echo "!! $name: ConInfer still absent"; return 1; }
  grep -aE "^(LEV|LABEL_VALUE)|bootstrap|V1|gate" "$LOG/$name.log" | sed "s/^/   [$name] /"
}
lv loveda --scene-map "$B4" & P1=$!
lv loveda_sblock --group-map "$B4" --scene-map "$B4" & P2=$!
lv loveda_scomp --group-map "$CP" --scene-map "$B4" & P3=$!
ok=1; for p in $P1 $P2 $P3; do wait $p || ok=0; done
rm -rf "$FB"
[ $ok = 1 ] || die "a LoveDA arm failed (logs in $LOG)"
cp "$LOG"/loveda.json "$LOG"/loveda_sblock.json "$LOG"/loveda_scomp.json "$RES/"

echo; echo "######## 3  score  $(date)"
python scripts/calib_draws_score.py --dir "$RES" --ref-resolve results/resolve_phase2/loveda.json \
    --md "$RES/SCORECARD.md" || die "scorer failed"
git add "$RES" && git commit -q -m "Calibration draws: LoveDA arms completed with ConInfer at batch 50 (prereg A2)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
echo DONE
