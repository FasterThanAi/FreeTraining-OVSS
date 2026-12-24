#!/usr/bin/env bash
# Benchmark-resolvability test, prereg/predict_resolvability.md. CPU only; reads the caches listed in
# results/fair/*.json (each method's own cache, tau and evaluation grid); writes nothing to any cache.
#
#   cd ~/FreeTraining-OVSS && JOBS=4 nohup bash scripts/run_resolve_test.sh > ~/logs/resolve.log 2>&1 &
#
# A method whose cache is no longer on disk is listed as absent, not an error.
set -u
cd "$(dirname "$0")/.."
PHASE=${PHASE:-1}
OUT=results/resolve; [ "$PHASE" = 2 ] && OUT=results/resolve_phase2
ALT=(); [ -n "${ALT_ROOT:-}" ] && ALT=(--alt-root "$ALT_ROOT")
mkdir -p "$OUT" ~/logs
START=$(mktemp)
python scripts/test_resolve.py || { echo "!! G1 (synthetic) failed; nothing run"; exit 1; }
JOBS=${JOBS:-1}
# name ; dataset ; scene rule ; expected scenes ('-' = not fixed). ';' separated (regexes may hold '|').
RUNS=(
  "potsdam;potsdam;--scene-re ^(\d+_\d+)_;14"
  "vaihingen;vaihingen;--scene-re (area\d+)(?=_);17"
  "uavid;uavid;--scene-re ([a-z]+[0-9]+)(?=[-_][0-9]+$);7"
  "loveda;loveda;--scene-block 100;-"
  "dlrsd;dlrsd;--scene-per-tile;-"
  # sensitivity rows, descriptive only (not scored)
  "loveda_b50;loveda;--scene-block 50;-"
  "loveda_b200;loveda;--scene-block 200;-"
  "dlrsd_category;dlrsd;--scene-re ^([a-z]+);21"
)
one() {
  local name=$1 ds=$2 rule=$3 sc=$4 RULE ex
  set -f; read -ra RULE <<< "$rule"; set +f
  ex=(); [ "$sc" != "-" ] && ex=(--expect-scenes "$sc")
  echo "######## $name  $(date)"
  python scripts/resolve_test.py --dataset "$ds" --fair-json "results/fair/${ds}_*.json" "${RULE[@]}" "${ex[@]}" "${ALT[@]}" \
    --json "$OUT/$name.json" --md "$OUT/$name.md" || echo "!! $name stopped at a gate (see above)"
}
for r in "${RUNS[@]}"; do
  IFS=';' read -r name ds rule sc <<< "$r"
  if [ "$JOBS" -le 1 ]; then one "$name" "$ds" "$rule" "$sc"
  else
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
    one "$name" "$ds" "$rule" "$sc" > ~/logs/resolve_"$name".log 2>&1 &
    echo "   started $name (log ~/logs/resolve_$name.log)"
  fi
done
wait
for r in "${RUNS[@]}"; do IFS=';' read -r name _ <<< "$r"; [ ~/logs/resolve_"$name".log -nt "$START" ] && grep -hE "^RESOLVE|absent|G2|!!|⛔" ~/logs/resolve_"$name".log; done
echo "######## scorecard  $(date)"
python scripts/resolve_score.py "$OUT"/{loveda,potsdam,vaihingen,uavid,dlrsd}.json --phase "$PHASE" --md "$OUT/SCORECARD.md"
echo ALL_DONE
