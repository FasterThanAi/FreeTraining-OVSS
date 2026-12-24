#!/usr/bin/env bash
# UAVid arm of the realistic evaluation (prereg/predict_realistic_eval.md), in one command.
#   cd ~/FreeTraining-OVSS && conda activate coninfer
#   bash scripts/run_uavid_fair.sh            # checks, links the 200 real train frames, launches in background
#   tail -f ~/logs/fair_eval_uavid.log
# Calibration uses the 200 REAL train frames only: the 400 flipped/shifted copies are never cached
# (fair_eval excludes them from the draw anyway, so caching them only cost disk).
# Options: UAVID_ROOT=~/data/uavid   MIN_FREE_GB=5
set -u
cd "$(dirname "$0")/.."
ROOT=${UAVID_ROOT:-$HOME/data/uavid}
REAL=$HOME/data/uavid_train_real
MIN_FREE_GB=${MIN_FREE_GB:-5}
die() { echo "!! $*"; exit 1; }

[ "${CONDA_DEFAULT_ENV:-}" = "coninfer" ] || die "conda activate coninfer first (never segov3)"
pgrep -f "run_fair_eval|coninfer_cache|fair_eval.py" >/dev/null && die "another fair-eval job is running: ps aux | grep fair_eval"

# 1. inputs exist
for d in img_dir/val ann_dir/val img_dir/train ann_dir/train; do
  [ -d "$ROOT/$d" ] || die "$ROOT/$d missing (set UAVID_ROOT=...)"
done
echo "val: $(ls "$ROOT/img_dir/val" | wc -l) images, $(ls "$ROOT/ann_dir/val" | wc -l) labels (expect 70 / 70)"

# 2. leftovers of the failed run (UAVid only; finished results live in results/fair and are untouched)
rm -rf "$HOME"/outputs/fair/uavid_val_* "$HOME"/outputs/fair/uavid_train_*

# 3. the 200 real train frames, as symlinks (no copy)
rm -rf "$REAL"; mkdir -p "$REAL/img" "$REAL/ann"
for s in img ann; do
  for f in "$ROOT/${s}_dir/train"/*; do
    case "$(basename "$f")" in *flipped*|*shifted*) ;; *) ln -s "$f" "$REAL/$s/" ;; esac
  done
done
ni=$(ls "$REAL/img" | wc -l); na=$(ls "$REAL/ann" | wc -l)
echo "real train frames: $ni images, $na labels (expect 200 / 200)"
[ "$ni" = 200 ] && [ "$na" = 200 ] || die "expected 200 real train frames; check the file names in $ROOT/img_dir/train"

# 4. disk
free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
echo "free disk: ${free_gb} GB (need >= $MIN_FREE_GB)"
[ "$free_gb" -ge "$MIN_FREE_GB" ] || die "not enough disk; free space first"

# 5. launch
export UAVID_VAL_IMG=$ROOT/img_dir/val UAVID_VAL_ANN=$ROOT/ann_dir/val
export UAVID_TRN_IMG=$REAL/img UAVID_TRN_ANN=$REAL/ann
mkdir -p ~/logs
DATASETS=uavid \
CLIP_METHODS=${CLIP_METHODS:-vanilla,MaskCLIP,SCLIP,GEM,ClearCLIP,NACLIP,SegEarth-OV,vanilla-pub,MaskCLIP-pub,SCLIP-pub,GEM-pub} \
nohup bash scripts/run_fair_eval.sh > ~/logs/fair_eval_uavid.log 2>&1 &
echo "launched (pid $!). Follow it: tail -f ~/logs/fair_eval_uavid.log"
