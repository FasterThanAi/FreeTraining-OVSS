#!/usr/bin/env bash
# Resolvability phase 2 (prereg/predict_resolvability_phase2.md): re-cache every CLIP-family method
# whose fair-eval cache was deleted, as a HISTOGRAM-ONLY cache (~40 KB/tile) on the exact grid,
# config and overrides run_fair_eval.sh used; then re-run the resolvability test on everything.
# GPU. Run in the `coninfer` env (never segov3):
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_resolve_phase2.sh > ~/logs/resolve2.log 2>&1 &
#
# Resumable: a re-cache whose log says ALL_DONE is reused. Nothing recorded is touched or deleted.
set -u
cd "$(dirname "$0")/.."
REPO=$(pwd)
ALT=~/outputs/resolve_hist; mkdir -p "$ALT" ~/logs
SEG3=~/SegEarth-OV-3
SEGOV=${SEGOV:-~/SegEarth-OV}
DATASETS=${DATASETS:-potsdam,vaihingen,uavid,loveda,dlrsd}
die() { echo "!! $*"; echo ALL_DONE; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = "coninfer" ] || die "activate the coninfer env first; never run this in segov3"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "upstream SegEarth-OV clone not found at $SEGOV (set SEGOV=...)"
python scripts/test_resolve.py || die "G1 (synthetic + hist-only equivalence) failed"
cp -n configs/fair/cfg_dlrsd_segearthov.py "$SEGOV/configs/" 2>/dev/null
cp -n configs/segearth/cls_dlrsd.txt "$SEGOV/configs/cls_dlrsd.txt" 2>/dev/null

# ---- copied from run_fair_eval.sh, unchanged, so the re-cache runs the same model on the same tiles
paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])), os.path.abspath(os.path.join(r, d.data_prefix['seg_map_path'])))
PY
); }
declare -A CLIP_CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd_segearthov.py)
declare -A GRID=([loveda]=2 [potsdam]=2 [vaihingen]=2 [uavid]=4 [dlrsd]=2)
clip_overrides() {
  case "$1" in
    SegEarth-OV) echo "" ;;
    vanilla|MaskCLIP|SCLIP|GEM|ClearCLIP|NACLIP) echo "model.model_type=$1 model.feature_up=False model.cls_token_lambda=0" ;;
    vanilla-pub|MaskCLIP-pub|SCLIP-pub|GEM-pub) echo "model.model_type=${1%-pub} model.feature_up=False model.cls_token_lambda=0 model.ignore_residual=False" ;;
    *) return 1 ;;
  esac
}

for ds in ${DATASETS//,/ }; do
  echo; echo "######## $ds  $(date)"
  case $ds in
    loveda)    read IMG ANN < <(paths cfg_loveda.py) ;;
    potsdam)   read IMG ANN < <(paths cfg_potsdam.py) ;;
    vaihingen) read IMG ANN < <(paths cfg_vaihingen.py) ;;
    dlrsd)     read IMG ANN < <(paths cfg_dlrsd.py) ;;
    uavid)     # default: the exact val dirs fair_eval recorded in its own cache metadata
               read IMG0 ANN0 < <(python - <<'PY'
import glob, json
for j in sorted(glob.glob('results/fair/uavid_*.json')):
    o = dict(s.split('=', 1) for s in json.load(open(j)).get('cache_meta', {}).get('cfg_options', []) if '=' in s)
    i, a = o.get('test_dataloader.dataset.data_prefix.img_path'), o.get('test_dataloader.dataset.data_prefix.seg_map_path')
    if i and a: print(i, a); break
PY
)
               IMG=${UAVID_VAL_IMG:-${IMG0:-}}; ANN=${UAVID_VAL_ANN:-${ANN0:-}}
               [ -n "$IMG" ] && [ -n "$ANN" ] || { echo "!! uavid: no val dirs recorded and UAVID_VAL_IMG/ANN unset; skipped"; continue; }
               echo "   uavid val: $IMG | $ANN" ;;
  esac
  for p in "$IMG" "$ANN"; do [ -d "$p" ] || { echo "!! $p missing; $ds skipped"; continue 2; }; done
  for j in results/fair/${ds}_*.json; do
    read m cache < <(python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['name'], d['cache'])" "$j")
    ov=$(clip_overrides "$m") || continue                        # SAM 3 family / ConInfer: never re-cached
    [ -d "${cache/#\~/$HOME}" ] && { echo "   $m: recorded cache still on disk"; continue; }
    d="$ALT/${ds}_${m}"; log="$d.log"
    if [ -d "$d/cache" ] && grep -q ALL_DONE "$log" 2>/dev/null; then echo "   $m: re-cache done"; continue; fi
    extra=(); [ "$ds" = dlrsd ] && extra=(--extra-module "$REPO/configs/fair/register_dlrsd.py")
    echo "   re-caching $m (hist-only, grid ${GRID[$ds]})  $(date +%H:%M)"
    (cd "$SEGOV" && python "$REPO/scripts/coninfer_cache.py" --config "configs/${CLIP_CFG[$ds]}" \
        --hist-only --cache-stride "${GRID[$ds]}" --out "$d/cache" --work-dir "$d/work" "${extra[@]}" \
        --cfg-options test_dataloader.dataset.data_root= test_dataloader.dataset.data_prefix.img_path="$IMG" \
                      test_dataloader.dataset.data_prefix.seg_map_path="$ANN" $ov) > "$log" 2>&1
    grep -q ALL_DONE "$log" || { echo "   !! $m failed: tail $log"; tail -n 5 "$log"; continue; }
    grep -q "cache does NOT describe" "$log" && { echo "   !! $m rule check failed; cache discarded"; rm -rf "${d:?}/cache"; continue; }
    grep -aoE "mIoU: [0-9.]+" "$log" | tail -n 1 | sed "s/^/   $m eval.py /"
  done
  rm -rf "$ALT/${ds}_"*/work
done

echo; echo "######## resolvability on everything  $(date)"
ALT_ROOT="$ALT" PHASE=2 JOBS=${JOBS:-4} bash scripts/run_resolve_test.sh
echo ALL_DONE
