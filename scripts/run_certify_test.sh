#!/usr/bin/env bash
# Certified-maps kill test, prereg/predict_certified_maps.md. CPU only, existing caches, nothing
# is written to any cache. Needs only numpy: any env works, nothing is installed.
#
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_certify_test.sh > ~/logs/certify.log 2>&1 &
#
# Seven caches, each gated (G0 scene count, G2 published-tau mIoU) before it is scored. A cache
# that fails a gate is skipped and named in the log; the scorer scales its bars to the caches
# that pass and refuses to score fewer than five.
set -u
cd "$(dirname "$0")/.."
OUT=results/certify
mkdir -p "$OUT" ~/logs
python scripts/test_certify.py || { echo "!! G1 (synthetic) failed; nothing run"; exit 1; }

pick() { for d in "$@"; do [ -d "$d" ] && { echo "$d"; return; }; done; echo "$1"; }
CL=$(pick ~/outputs/coninfer_loveda_full/cache ~/outputs/coninfer_loveda/cache)

# name | cache | published tau | scene rule | expected mIoU | expected scenes ('-' = not fixed)
RUNS=(
  "loveda_sam3|$HOME/outputs/loveda_full_all/cache|0.5|--scene-block 100|47.37|-"
  "potsdam_sam3|$HOME/outputs/potsdam_full/cache|0.1|--scene-re ^(\d+_\d+)_|57.87|14"
  "vaihingen_sam3|$HOME/outputs/vaihingen_full/cache|0.1|--scene-re (area\d+)(?=_)|60.75|17"
  "uavid_sam3|$HOME/outputs/uavid_train_full/cache|0.3|--scene-re ([a-z]+[0-9]*)(?=[-_][0-9]+$) --exclude-re _(flipped|shifted)|56.48|20"
  "dlrsd_sam3|$HOME/outputs/dlrsd_full/cache|0.1|--scene-per-tile|37.89|-"
  "loveda_coninfer|$CL|0.8|--scene-block 100|36.99|-"
  "potsdam_coninfer|$HOME/outputs/coninfer_potsdam_full/cache|0.1|--scene-re ^(\d+_\d+)_|47.31|14"
)
for r in "${RUNS[@]}"; do
  IFS='|' read -r name cache tau rule exp scenes <<< "$r"
  set -f; read -ra RULE <<< "$rule"; set +f
  ex=(); [ "$scenes" != "-" ] && ex=(--expect-scenes "$scenes")
  if [ ! -d "$cache" ]; then echo "!! $name: $cache missing; skipped"; continue; fi
  for a in 0.10 0.20; do
    fs=0; [ "$a" = 0.10 ] && fs=20                  # lever-1 cost rows at the primary alpha only
    echo; echo "######## $name  alpha=$a  $(date)"
    python scripts/certify_test.py --cache "$cache" --name "$name" --tau "$tau" "${RULE[@]}" \
      --expect-miou "$exp" "${ex[@]}" --alpha "$a" --fit-splits "$fs" \
      --json "$OUT/${name}_a$a.json" --md "$OUT/${name}_a$a.md" \
      || { echo "!! $name alpha=$a stopped at a gate (see above)"; break; }
  done
done
echo; echo "######## scorecard  $(date)"
python scripts/certify_score.py "$OUT"/*_a0.10.json --md "$OUT/SCORECARD.md"
echo ALL_DONE
