#!/usr/bin/env bash
# Fusion extension, amendment A1: regenerate SegEarth-OV (CLIP) full score maps with the recorded configuration
# (read from each recorded histogram cache's _meta.json), then run part K. Env coninfer for the caches (never segov3).
#   nohup bash scripts/run_fusion_ext_clip.sh > ~/logs/fusion_ext_clip.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEGOV=${SEGOV:-$HOME/SegEarth-OV}
OLD=$HOME/outputs/resolve_hist
NEW=${CLIP_ALT:-$HOME/fable_outputs/clip_full}
die() { echo "!! $*" >&2; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate coninfer || die "no coninfer env"; set -u
pgrep -f "run_[f]usion_ext.sh|run_[c]ombiner.sh|run_[p]rompt_stage" > /dev/null && die "another GPU runner is running"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "SegEarth-OV clone not found at $SEGOV"
cp -n "$REPO/configs/fair/cfg_dlrsd_segearthov.py" "$SEGOV/configs/" 2>/dev/null
cp -n "$REPO/configs/segearth/cls_dlrsd.txt" "$SEGOV/configs/cls_dlrsd.txt" 2>/dev/null
mkdir -p "$NEW"
for name in dlrsd_SegEarth-OV vaihingen_SegEarth-OV vaihingen_SegEarth-OV_train uavid_SegEarth-OV uavid_SegEarth-OV_train loveda_SegEarth-OV; do
  d="$NEW/$name"; log="$d.log"
  if [ -d "$d/cache" ] && grep -q ALL_DONE "$log" 2>/dev/null; then
    new=$(grep -aoE 'mIoU: [0-9.]+' "$log" | tail -n 1); old=$(grep -aoE 'mIoU: [0-9.]+' "$OLD/$name.log" | tail -n 1)
    [ "$new" = "$old" ] || die "G-clip (dataset level): $name gives $new, the record $old"
    echo "  $name: cached before; eval.py $new equals the record"; continue; fi
  echo "######## caching $name  $(date)"
  mapfile -t M < <(python - "$OLD/$name/cache/_meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print(m['config']); print(m['stride']); print(' '.join(m['cfg_options']))
PY
)
  extra=(); case $name in dlrsd*) extra=(--extra-module "$REPO/configs/fair/register_dlrsd.py") ;; esac
  free_gb=$(df -BG --output=avail "$NEW" | tail -1 | tr -dc 0-9); [ "$free_gb" -ge 12 ] || die "less than 12 GB free"
  (cd "$SEGOV" && python "$REPO/scripts/coninfer_cache.py" --config "${M[0]}" --cache-full --cache-stride "${M[1]}" \
      --out "$d/cache" --work-dir "$d/work" "${extra[@]}" --cfg-options ${M[2]}) > "$log" 2>&1
  grep -q ALL_DONE "$log" || { tail -n 15 "$log"; die "$name: caching failed"; }
  echo "  $name: $(ls "$d/cache" | wc -l) files, $(du -sh "$d/cache" | cut -f1), $(grep -aoE 'mIoU: [0-9.]+' "$log" | tail -n 1)"
  new=$(grep -aoE 'mIoU: [0-9.]+' "$log" | tail -n 1); old=$(grep -aoE 'mIoU: [0-9.]+' "$OLD/$name.log" | tail -n 1)
  [ "$new" = "$old" ] || die "G-clip (dataset level): $name gives $new, the record $old"
done
conda deactivate
echo "######## part K  $(date)"
PARTS=K CLIP_ALT="$NEW" bash "$REPO/scripts/run_fusion_ext.sh"
