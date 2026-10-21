#!/usr/bin/env bash
# prereg/predict_coninfer_rescale.md: ConInfer's flat and real-window arms with the tile kept at its own scale
# (Resize scale_factor 0.875 instead of a fixed 448 x 448), against the recorded family runs, tile by tile.
#
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_coninfer_rescale.sh > ~/logs/coninfer_rescale.log 2>&1 &
#   bash scripts/spill_status.sh rescale coninfer      # progress; scores, commits and pushes when done
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
CONINFER=${CONINFER:-~/ConInfer}
O=~/outputs
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER (set CONINFER=...)"
# the config the recorded family run used (same rule as run_spill_family.sh)
pick() {
  local c=( $(cd "$CONINFER/configs_ConInfer" 2>/dev/null && ls "cfg_$1"*.py 2>/dev/null) )
  [ ${#c[@]} -gt 0 ] || die "no configs_ConInfer/cfg_$1*.py"
  local p=( $(printf '%s\n' "${c[@]}" | grep -- 1gpu) )
  if [ ${#c[@]} -eq 1 ]; then echo "configs_ConInfer/${c[0]}"
  elif [ ${#p[@]} -eq 1 ]; then echo "configs_ConInfer/${p[0]}"
  else die "several configs for $1 (${c[*]})"; fi
}

echo "######## 0 checks before any long step  $(date)"
act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/test_context_spill.py" | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"

for DS in vaihingen potsdam; do
  case "$DS" in   # exactly the recorded runs' tiles: splits and thinning as there
    vaihingen) SPLITS=val,train; THIN=1 ;;
    potsdam)   SPLITS=val;       THIN=2 ;;
  esac
  OLD=$O/spill_${DS}_coninfer; NEW=$O/spill_${DS}_coninfer_rs; RES=results/spill/${DS}_coninfer_rescale
  [ -d "$OLD/tiles" ] || die "the recorded ConInfer run $OLD is missing"
  CFG=${CIN_CFG:-$(pick "$DS")} || exit 1
  echo "######## $DS  config $CFG  $(date)"
  act segov3 || die "no segov3 env"
  cd "$SEG3" || die "no $SEG3"
  read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config "configs/cfg_$DS.py" | tail -n 1)
  [ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the $DS dirs ($IMG / $ANN)"
  act coninfer || die "no coninfer env"
  cd "$CONINFER" || die "no $CONINFER"
  ARGS=(--backend mmseg --config "$CFG" --img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL"
        --splits "$SPLITS" --thin "$THIN" --arms a,f,c --resize-factor auto --out "$NEW")
  python "$REPO/scripts/context_spill.py" run "${ARGS[@]}" --smoke || die "$DS smoke test failed"
  # G-a on the first 3 tiles before the long step: arm a must equal the recorded run's arm a exactly
  python "$REPO/scripts/context_spill.py" run "${ARGS[@]}" --max-tiles 3 || die "$DS early run failed"
  python "$REPO/scripts/context_spill.py" rescale --new "$NEW" --old "$OLD" --dataset "$DS" --check-a \
    || die "$DS: G-a failed on the first tiles"
  python "$REPO/scripts/context_spill.py" run "${ARGS[@]}" || die "$DS run failed"
  cd "$REPO" || die "no $REPO"
  python scripts/context_spill.py rescale --new "$NEW" --old "$OLD" --dataset "$DS" --scorecard coninfer \
    --md "$RES.md" --json "$RES.json" || die "$DS scoring failed"
done
echo ALL_DONE
