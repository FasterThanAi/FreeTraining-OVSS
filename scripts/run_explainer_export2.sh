#!/usr/bin/env bash
# Second explainer export: Vaihingen (dataset six) + real score pairs for the
# lever-2 figure. READ-ONLY on the caches; writes results/explainer/ only.
#
#   cd ~/FreeTraining-OVSS && git pull --rebase origin main
#   git fetch origin claude/sam3-eccv2026
#   git checkout origin/claude/sam3-eccv2026 -- scripts/export_score_pairs.py scripts/run_explainer_export2.sh
#   conda activate segov3
#   nohup bash scripts/run_explainer_export2.sh > ~/logs/explainer_export2.log 2>&1 &
#
# Vaihingen SELF-CHECK must print A 60.75 / B ~62.73 / C 63.01
# (results/week4/vaihingen_scale_transfer.md; eval.py measured 63.02).
set -u
cd "$(dirname "$0")/.."
OUT=results/explainer
mkdir -p "$OUT" ~/logs
O=~/outputs
have() { [ -d "$1" ] && ls "$1"/*.npz >/dev/null 2>&1 || { echo "  SKIP: $1 not found"; return 1; }; }

echo "================ Vaihingen (train -> val transfer) ================"
have $O/vaihingen_train_full/cache && have $O/vaihingen_full/cache && \
python scripts/export_explainer_data.py transfer --name vaihingen \
  --src-cache $O/vaihingen_train_full/cache --dst-cache $O/vaihingen_full/cache \
  --tau 0.1 --out $OUT/vaihingen || echo "  !! FAILED"

echo "================ score pairs (evaluation tiles only) ================"
P="python scripts/export_score_pairs.py"
have $O/uavid_val_full/cache && $P --cache $O/uavid_val_full/cache \
  --a tree --b vegetation --out $OUT/pairs_uavid
have $O/potsdam_full/cache && $P --cache $O/potsdam_full/cache \
  --a tree --b grass --skip-json $OUT/potsdam.json --out $OUT/pairs_potsdam
have $O/vaihingen_full/cache && $P --cache $O/vaihingen_full/cache \
  --a grass --b tree --out $OUT/pairs_vaihingen
have $O/loveda_full_all/cache && $P --cache $O/loveda_full_all/cache \
  --a water --b background --skip-json $OUT/loveda.json --out $OUT/pairs_loveda

echo; ls -la $OUT
echo "Next: git add scripts/export_score_pairs.py scripts/run_explainer_export2.sh results/explainer"
echo "      git commit -m 'results: explainer export 2 (Vaihingen + score pairs)' && git push origin main"
