#!/usr/bin/env bash
# GID (Gaofen-2, ~4 m): is SegEarth-OV3's published loss to SegEarth-OV real, and does it survive equal calibration?
# prereg/predict_gid.md (committed before any GID file exists). Workstation, GPU, ~5 h:
# SAM 3 ~50 min and SegEarth-OV (SimFeatUp) ~4 h, over 30 test + ~30 calibration images, ~3360 tiles of 1024².
#
# 1. Download GID's 5-class large-scale classification set yourself (https://x-ytong.github.io/project/GID.html).
#    Needed: the 8-bit NirRGB images (Image__8bit_NirRGB/ or image_NirRGB/) and the labels (Annotation__index/
#    *_5label.png, or the older label_5classes/*_label.tif colour masks). Not needed: the 16-bit or RGB versions.
# 2.   cd ~/FreeTraining-OVSS && git pull
#      GID_ROOT=~/data/GID nohup bash scripts/run_gid.sh > ~/logs/gid.log 2>&1 &
#      tail -n 40 ~/logs/gid.log          # paste it when it prints ALL_DONE
#
# Options: PREP=~/data/gid_prepared (tiles)  OUT=~/outputs/gid (caches)  MIN_FREE_GB=25
#          DELETE_CACHES=1 removes the score caches once the scorecard is committed (eqcal reports stay).
# Envs are only ACTIVATED (segov3 for SAM 3, coninfer for SegEarth-OV); nothing is installed into either.
# Resumable: a finished step (manifest / cache with every tile / report JSON) is skipped.
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
GID_ROOT=${GID_ROOT:-}
PREP=${PREP:-$HOME/data/gid_prepared}; O=${OUT:-$HOME/outputs/gid}
SEG3=${SEG3:-$HOME/SegEarth-OV-3}; SEGOV=${SEGOV:-$HOME/SegEarth-OV}
MIN_FREE_GB=${MIN_FREE_GB:-25}; DELETE_CACHES=${DELETE_CACHES:-0}
RES=$REPO/results/gid; STRIDE=4; TAU=0.1
SCENE='^(GF2_PMS\d__L1A\d+-MSS\d)_'
die() { echo "!! $*" >&2; echo ALL_DONE; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
freegb() { mkdir -p "$1"; df -BG --output=avail "$1" | tail -n 1 | tr -dc 0-9; }
need() { local f; f=$(freegb "$1"); [ "${f:-0}" -ge "$MIN_FREE_GB" ] || die "only ${f} GB free on $1 (MIN_FREE_GB=$MIN_FREE_GB)"
         echo "   disk: $f GB free on $1"; }
ntiles() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['tiles'])" "$PREP/$1/manifest.json"; }
ncached() { ls "$1" 2>/dev/null | grep -c '\.npz$'; }
same_or_copy() {   # src dst: copy if absent, refuse if a different file is already there
  if [ -e "$2" ]; then cmp -s "$1" "$2" || die "$2 exists and differs from $1 (inspect it; never overwritten)"
  else cp "$1" "$2"; echo "   installed $2"; fi; }

[ -n "$GID_ROOT" ] && [ -d "$GID_ROOT" ] || die "set GID_ROOT to the downloaded GID folder (see the header)"
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
mkdir -p "$O" "$RES/runs" ~/logs

echo "######## 0. self-tests and disk  $(date)"
act segov3 || die "no segov3 env"
python "$REPO/scripts/test_gid_prepare.py" | tail -n 1 | grep -q PASS || die "gid_prepare self-test failed"
echo "   GID-PREPARE-SELFTEST PASS"
need "$PREP"; need "$O"

echo "######## 1. prepare tiles (SegEarth-OV3's converter, reproduced; gates P0-P3)  $(date)"
for sp in test train; do
  if [ -f "$PREP/$sp/manifest.json" ]; then echo "   $sp: prepared ($(ntiles $sp) tiles)"; continue; fi
  rm -rf "${PREP:?}/$sp"
  python "$REPO/scripts/gid_prepare.py" --gid-root "$GID_ROOT" --split "$sp" --out "$PREP/$sp" \
    --upstream "$SEG3/tools/dataset_converters/gid.py" > ~/logs/gid_prep_$sp.log 2>&1 \
    || { tail -n 8 ~/logs/gid_prep_$sp.log; rm -rf "${PREP:?}/$sp"; die "preparation of $sp failed"; }
  grep -aE "^(P0|P2|SHARE)|images from" ~/logs/gid_prep_$sp.log | sed 's/^/   /'
done
NT=$(ntiles test); NC=$(ntiles train)

echo "######## 2. install the vocabulary, configs and dataset class (never overwrites a different file)  $(date)"
[ -d "$SEG3/configs" ] && [ -f "$SEG3/custom_datasets.py" ] || die "no SegEarth-OV-3 clone at $SEG3"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "no upstream SegEarth-OV clone at $SEGOV"
same_or_copy "$REPO/configs/segearth/cls_gid.txt" "$SEG3/configs/cls_gid.txt"
same_or_copy "$REPO/configs/segearth/cfg_gid.py" "$SEG3/configs/cfg_gid.py"
same_or_copy "$REPO/configs/segearth/cls_gid.txt" "$SEGOV/configs/cls_gid.txt"
same_or_copy "$REPO/configs/fair/cfg_gid_segearthov.py" "$SEGOV/configs/cfg_gid_segearthov.py"
if grep -q "class GID5Dataset" "$SEG3/custom_datasets.py"; then
  echo "   GID5Dataset already in $SEG3/custom_datasets.py"
else
  cp -n "$SEG3/custom_datasets.py" "$SEG3/custom_datasets.py.orig"
  { echo; cat "$REPO/configs/segearth/gid_dataset.py"; } >> "$SEG3/custom_datasets.py"
  echo "   appended GID5Dataset to $SEG3/custom_datasets.py (backup .orig)"
fi

echo "######## 3. SAM 3 (SegEarth-OV3) caches, segov3  $(date)"
cd "$SEG3" || die "no $SEG3"
# measure_discard_rate.py refuses an --img-dir that does not contain the config's data_root ('data/GID'), so the
# prepared tiles are reached through a link at exactly that path (never replacing a real directory).
mkdir -p data
if [ -L data/GID ]; then ln -sfn "$PREP" data/GID
elif [ -e data/GID ]; then die "$SEG3/data/GID exists and is not a link; inspect it (never replaced)"
else ln -s "$PREP" data/GID; fi
for sp in test train; do
  d=$O/sam3_$sp; n=$([ $sp = test ] && echo "$NT" || echo "$NC")
  if [ -f "$d/discard_summary.md" ] && [ "$(ncached "$d/cache")" -eq "$n" ]; then echo "   $sp: cached"; continue; fi
  need "$O"; rm -rf "${d:?}"; mkdir -p "$d"
  python "$REPO/scripts/measure_discard_rate.py" --config configs/cfg_gid.py --img-dir "data/GID/$sp/images" \
    --ann-dir "data/GID/$sp/labels" --tau $TAU --cache-full --cache-stride $STRIDE --out "$d" > "$d/run.log" 2>&1 \
    || { tail -n 15 "$d/run.log"; die "SAM 3 caching failed on $sp"; }
  [ "$(ncached "$d/cache")" -eq "$n" ] || die "SAM 3 $sp cache holds $(ncached "$d/cache") of $n tiles"
  grep -a "mIoU recomputed" "$d/discard_summary.md" | sed 's/^/   /'
done
S3_MIOU=$(grep -a "mIoU recomputed" "$O/sam3_test/discard_summary.md" | grep -oE '\*\*[0-9.]+\*\*' | tr -d '*')
[ -n "$S3_MIOU" ] || die "could not read the SAM 3 mIoU"

echo "######## 4. SegEarth-OV caches, coninfer  $(date)"
act coninfer || die "no coninfer env"
cd "$SEGOV" || die "no $SEGOV"
for sp in test train; do
  d=$O/clip_$sp; n=$([ $sp = test ] && echo "$NT" || echo "$NC")
  if grep -q ALL_DONE "$d.log" 2>/dev/null && [ "$(ncached "$d/cache")" -eq "$n" ]; then echo "   $sp: cached"; continue; fi
  need "$O"; rm -rf "${d:?}"
  python "$REPO/scripts/coninfer_cache.py" --config configs/cfg_gid_segearthov.py --cache-full --cache-stride $STRIDE \
    --out "$d/cache" --work-dir "$d/work" --extra-module "$REPO/configs/fair/register_gid.py" \
    --cfg-options test_dataloader.dataset.data_root= test_dataloader.dataset.data_prefix.img_path="$PREP/$sp/images" \
                  test_dataloader.dataset.data_prefix.seg_map_path="$PREP/$sp/labels" > "$d.log" 2>&1
  grep -q ALL_DONE "$d.log" && ! grep -q "cache does NOT describe" "$d.log" \
    || { tail -n 15 "$d.log"; die "SegEarth-OV caching failed on $sp"; }
  [ "$(ncached "$d/cache")" -eq "$n" ] || die "SegEarth-OV $sp cache holds $(ncached "$d/cache") of $n tiles"
  grep -aoE "mIoU: [0-9.]+" "$d.log" | tail -n 1 | sed 's/^/   /'
done
CL_MIOU=$(grep -aoE "mIoU: [0-9.]+" "$O/clip_test.log" | tail -n 1 | awk '{print $2}')
[ -n "$CL_MIOU" ] || die "could not read the SegEarth-OV mIoU"

echo "######## 5. equal calibration (eqcal), the pair over 30 images, the scorecard  $(date)"
cd "$REPO" || die "no $REPO"
(cd tools/eqcal && python -m eqcal selftest) | tail -n 1
for m in SegEarth-OV3:sam3 SegEarth-OV:clip; do
  name=${m%%:*}; k=${m##*:}; st=$RES/runs/gid_$name
  [ -f "$st.json" ] && { echo "   $name: report exists"; continue; }
  (cd tools/eqcal && python -m eqcal report --tiles "$O/${k}_test/cache" --cal-tiles "$O/${k}_train/cache" \
     --out "$st" --name "$name" --dataset gid --tau $TAU --grid-stride $STRIDE \
     --vocab "$REPO/configs/segearth/cls_gid.txt" --gsd "about 4 m") > ~/logs/gid_eq_$k.log 2>&1 \
     || { tail -n 8 ~/logs/gid_eq_$k.log; die "eqcal report failed for $name"; }
  grep -a "^EQCAL" ~/logs/gid_eq_$k.log | sed 's/^/   /'
done
python scripts/audit_wave2.py pair --a "$RES/runs/gid_SegEarth-OV3" --b "$RES/runs/gid_SegEarth-OV" \
  --stats-scene-re "$SCENE" --json "$RES/pair_SegEarthOV3_vs_SegEarthOV.json" || die "pair failed"
python scripts/gid_score.py --pair "$RES/pair_SegEarthOV3_vs_SegEarthOV.json" \
  --sam3 "$RES/runs/gid_SegEarth-OV3.json" --clip "$RES/runs/gid_SegEarth-OV.json" \
  --sam3-miou "$S3_MIOU" --clip-miou "$CL_MIOU" --clip-cache "$O/clip_test/cache" \
  --manifest "$PREP/test/manifest.json" --manifest "$PREP/train/manifest.json" --out "$RES/SCORECARD" \
  || die "scorer failed"
cp "$PREP/test/manifest.json" "$RES/manifest_test.json"; cp "$PREP/train/manifest.json" "$RES/manifest_train.json"

echo "######## 6. commit, push  $(date)"
git add "$RES"
git commit -qm "GID scored (prereg/predict_gid.md): published reversal at the published setting and under equal calibration

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" && git push -q || echo "!! push by hand"
if [ "$DELETE_CACHES" = 1 ]; then rm -rf "$O"/sam3_*/cache "$O"/clip_*/cache; echo "   score caches deleted"; fi
echo ALL_DONE
