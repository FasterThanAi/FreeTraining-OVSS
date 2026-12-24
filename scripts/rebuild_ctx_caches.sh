#!/usr/bin/env bash
# Rebuild the two context-arm caches the price list needs (deleted in the disk cleanup). GPU, ~45 min total.
# Same commands as prereg/predict_context_levers*.md; runs SegEarth-OV3 in segov3 (nothing is installed).
#
#   conda activate segov3
#   nohup bash ~/FreeTraining-OVSS/scripts/rebuild_ctx_caches.sh > ~/logs/rebuild_ctx.log 2>&1 &
#
# Disk: Potsdam windows ~5 GB (deleted after caching unless KEEP_WINDOWS=1) + caches ~6 GB and ~1.2 GB.
set -u -o pipefail
REPO=$HOME/FreeTraining-OVSS; SEG=$HOME/SegEarth-OV-3
KEEP_WINDOWS=${KEEP_WINDOWS:-0}
die() { echo "!! $*"; echo "STOPPED — not done"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] || die "activate segov3 first (it is only used, never changed)"
cd "$SEG" || die "no $SEG"
for ds in potsdam vaihingen; do
  echo; echo "######## $ds  $(date)   free disk: $(df -h ~ | awk 'NR==2{print $4}')"
  out=$HOME/outputs/${ds}_ctx_full
  if [ -d "$out/cache" ] && [ "$(ls "$out/cache" | grep -c npz)" -gt 0 ] && tail -n 5 "$out/run.log" 2>/dev/null | grep -q .; then
    echo "   cache exists: $out/cache ($(ls "$out/cache" | grep -c npz) tiles), skipped"; continue
  fi
  win=$HOME/data/${ds}_ctx_c
  if [ ! -d "$win/img_dir/val" ]; then
    echo "   writing the arm-c windows (labels ignored outside each tile) -> $win"
    python "$REPO/scripts/context_pad.py" materialize --config "configs/cfg_${ds}.py" --arm c \
        --data-out "$win" --cfg-out "configs/cfg_${ds}_ctx_c.py" > "$HOME/logs/materialize_${ds}.log" 2>&1 \
      || { tail -n 12 "$HOME/logs/materialize_${ds}.log"; die "materialize failed for $ds"; }
  fi
  [ -f "configs/cfg_${ds}_ctx_c.py" ] || die "no configs/cfg_${ds}_ctx_c.py"
  echo "   caching (SAM 3, --cache-full --cache-stride 2)  $(date +%H:%M)"
  mkdir -p "$out"
  python "$REPO/scripts/measure_discard_rate.py" --config "configs/cfg_${ds}_ctx_c.py" \
      --img-dir "$win/img_dir/val" --ann-dir "$win/ann_dir/val" --tau 0.1 \
      --cache-full --cache-stride 2 --out "$out" > "$out/run.log" 2>&1 \
    || { tail -n 15 "$out/run.log"; die "caching failed for $ds"; }
  grep -aE "mIoU|discard" "$out/run.log" | tail -n 3
  echo "   $(ls "$out/cache" | grep -c npz) tiles cached"
  [ "$KEEP_WINDOWS" = 1 ] || { rm -rf "${win:?}"; echo "   windows deleted (KEEP_WINDOWS=1 keeps them)"; }
done
echo; echo "Next:  conda activate coninfer && nohup bash ~/FreeTraining-OVSS/scripts/run_price_list.sh > ~/logs/price_list.log 2>&1 &"
echo DONE
