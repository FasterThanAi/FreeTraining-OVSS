#!/usr/bin/env bash
# prereg/predict_clip_rescale.md: SegEarth-OV's flat and real-window arms with the tile kept at its own scale
# (Resize scale_factor 0.875 instead of a fixed 448 px), against the recorded runs, tile by tile.
# Vaihingen first (the dataset where c − a was negative), then Potsdam. Every step resumable.
#
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_clip_rescale.sh > ~/logs/clip_rescale.log 2>&1 &
#   bash scripts/spill_status.sh rescale        # progress; scores, commits and pushes when done
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
SEGOV=${SEGOV:-~/SegEarth-OV}
O=~/outputs
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
[ -f "$SEGOV/segearth_segmentor.py" ] || die "SegEarth-OV clone not found at $SEGOV (set SEGOV=...)"

echo "######## 0 checks before any long step  $(date)"
act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/test_context_spill.py" | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"

for DS in vaihingen potsdam; do
  case "$DS" in   # exactly the recorded runs' tiles: splits and thinning as there
    vaihingen) SPLITS=val,train; THIN=1 ;;
    potsdam)   SPLITS=val;       THIN=2 ;;
  esac
  OLD=$O/spill_${DS}_clip; NEW=$O/spill_${DS}_clip_rs; RES=results/spill/${DS}_clip_rescale
  [ -d "$OLD/tiles" ] || die "the recorded SegEarth-OV run $OLD is missing"
  [ -f "$SEGOV/configs/cfg_$DS.py" ] || die "$SEGOV/configs/cfg_$DS.py missing"
  echo "######## $DS  $(date)"
  act segov3 || die "no segov3 env"
  cd "$SEG3" || die "no $SEG3"
  read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config "configs/cfg_$DS.py" | tail -n 1)
  [ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the $DS dirs ($IMG / $ANN)"
  act coninfer || die "no coninfer env"
  cd "$SEGOV" || die "no $SEGOV"
  ARGS=(--backend mmseg --config "configs/cfg_$DS.py" --img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL"
        --splits "$SPLITS" --thin "$THIN" --arms a,f,c --resize-factor auto --out "$NEW")
  python "$REPO/scripts/context_spill.py" run "${ARGS[@]}" --smoke || die "$DS smoke test failed"
  # G-a on the first 3 tiles before hours of GPU: arm a must equal the recorded run's arm a exactly
  python "$REPO/scripts/context_spill.py" run "${ARGS[@]}" --max-tiles 3 || die "$DS early run failed"
  python "$REPO/scripts/context_spill.py" rescale --new "$NEW" --old "$OLD" --dataset "$DS" --check-a \
    || die "$DS: G-a failed on the first tiles"
  python "$REPO/scripts/context_spill.py" run "${ARGS[@]}" || die "$DS run failed"
  cd "$REPO" || die "no $REPO"
  python scripts/context_spill.py rescale --new "$NEW" --old "$OLD" --dataset "$DS" \
    --md "$RES.md" --json "$RES.json" || die "$DS scoring failed"
done
echo ALL_DONE
