#!/usr/bin/env bash
# Run the explainer export for all four datasets. READ-ONLY on the caches.
#
#   cd ~/FreeTraining-OVSS && git pull
#   conda activate segov3
#   nohup bash scripts/run_explainer_export.sh > ~/logs/explainer_export.log 2>&1 &
#   tail -f ~/logs/explainer_export.log
#
# Writes results/explainer/*.npz + *.json (a few hundred KB in total). Each dataset
# prints a SELF-CHECK block; those numbers must match the recorded deployments
# (listed at the top of scripts/export_explainer_data.py).
#
# A missing cache is SKIPPED with a message, never guessed. If the UAVid
# corrected-vocabulary VAL cache has a different name, pass it:
#   UAVID_LOWVEG_VAL=~/outputs/<name>/cache bash scripts/run_explainer_export.sh
set -u
cd "$(dirname "$0")/.."
OUT=results/explainer
mkdir -p "$OUT" ~/logs
X="python scripts/export_explainer_data.py"
O=~/outputs

UAVID_EXCL='_(flipped|shifted)'
UAVID_LOWVEG_TRAIN=${UAVID_LOWVEG_TRAIN:-$O/uavid_train_lowveg/cache}
UAVID_LOWVEG_VAL=${UAVID_LOWVEG_VAL:-$O/uavid_val_lowveg/cache}

echo "== caches present =="
for d in "$O"/*/cache; do
  printf '  %-45s %6s files\n' "$d" "$(ls "$d" 2>/dev/null | grep -c '\.npz$')"
done
echo

have() { [ -d "$1" ] && ls "$1"/*.npz >/dev/null 2>&1 || { echo "  SKIP: $1 not found"; return 1; }; }

run() { echo; echo "================ $1 ================"; shift; "$@" || echo "  !! FAILED"; }

have $O/loveda_full_all/cache && run LoveDA \
  $X deploy --name loveda --cache $O/loveda_full_all/cache --tau 0.5 --calib 200 --seed 0 \
  --out $OUT/loveda

have $O/potsdam_full/cache && run Potsdam \
  $X deploy --name potsdam --cache $O/potsdam_full/cache --tau 0.1 --calib 200 --seed 0 \
  --out $OUT/potsdam

have $O/dlrsd_full/cache && run DLRSD \
  $X deploy --name dlrsd --cache $O/dlrsd_full/cache --tau 0.1 --calib 400 --seed 0 \
  --stratify-re '^([a-z]+)' --out $OUT/dlrsd

have $O/uavid_train_full/cache && have $O/uavid_val_full/cache && run "UAVid (published vocabulary)" \
  $X transfer --name uavid --src-cache $O/uavid_train_full/cache \
  --dst-cache $O/uavid_val_full/cache --tau 0.3 --src-exclude-re "$UAVID_EXCL" \
  --out $OUT/uavid

have "$UAVID_LOWVEG_TRAIN" && have "$UAVID_LOWVEG_VAL" && run "UAVid (low vegetation)" \
  $X transfer --name uavid_lowveg --src-cache "$UAVID_LOWVEG_TRAIN" \
  --dst-cache "$UAVID_LOWVEG_VAL" --tau 0.3 --src-exclude-re "$UAVID_EXCL" \
  --out $OUT/uavid_lowveg

echo; echo "== written =="; ls -la $OUT
echo "Next: git add results/explainer && git commit -m 'results: explainer export' && git push"
