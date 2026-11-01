#!/usr/bin/env bash
# prereg/predict_coninfer_b50_loveda_trainsplit.md, amendment A1 (descriptive). CPU, workstation, ~30 min.
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_b50_followup.sh > ~/logs/b50_followup.log 2>&1 &
# Reads the batch-50 caches Part A left in ~/outputs/coninfer_<ds>_b50/cache; writes results/b50_trainsplit/.
set -u -o pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd); RES=$REPO/results/b50_trainsplit; RUNS=$REPO/results/audit_wave2/runs
ALT=~/outputs/resolve_hist
die() { echo "!! $*"; echo ALL_DONE; exit 1; }
declare -A TAU=([loveda]=0.8 [potsdam]=0.1)
declare -A EQ=([loveda]="--scene-block 100" [potsdam]="--scene-re ^(\d+_\d+)_")
declare -A ST=([loveda]="--stats-scene-block 100" [potsdam]="--stats-scene-re ^(\d+_\d+)_")
declare -A LV=([loveda]="--scene-block 100" [potsdam]="--scene-re ^(\d+_\d+)_")
for ds in loveda potsdam; do
  echo "######## $ds  $(date)"
  for v in b50 b8; do
    # cache paths from the records (a tilde inside an associative-array value is not expanded)
    if [ $v = b50 ]; then c=$HOME/outputs/coninfer_${ds}_b50/cache
    else c=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['cache'])" "results/fair/${ds}_ConInfer.json"); fi
    st=$RUNS/${ds}_ConInfer-$v
    if [ ! -d "$c" ] && [ ! -f "$st.json" ]; then
      [ $v = b50 ] && die "$c missing"
      echo "   batch-8 cache $c is gone: the b50-vs-b8 scene interval is skipped (the batch effect stands from the records)"
      continue
    fi
    if [ ! -f "$st.json" ]; then
      set -f; read -ra o <<< "${EQ[$ds]}"; set +f
      (cd tools/eqcal && python -m eqcal report --tiles "$c" --out "$st" --name "ConInfer-$v" --dataset "$ds" \
         --tau "${TAU[$ds]}" --grid-stride 2 --batch "${v#b}" "${o[@]}") > ~/logs/b50f_eq_${ds}_$v.log 2>&1 \
         || { tail -n 8 ~/logs/b50f_eq_${ds}_$v.log; die "eqcal report $ds $v failed"; }
    fi
    grep -a "^EQCAL" ~/logs/b50f_eq_${ds}_$v.log 2>/dev/null | sed 's/^/   /'
  done
  set -f; read -ra so <<< "${ST[$ds]}"; set +f
  python scripts/audit_wave2.py pair --a "$RUNS/${ds}_ConInfer-b50" --b "$RUNS/${ds}_SegEarth-OV" "${so[@]}" \
    --json "$RES/pair_${ds}_ConInferb50_vs_SegEarthOV.json" || die "pair vs SegEarth-OV $ds failed"
  if [ -f "$RUNS/${ds}_ConInfer-b8.json" ]; then
    python scripts/audit_wave2.py pair --a "$RUNS/${ds}_ConInfer-b50" --b "$RUNS/${ds}_ConInfer-b8" "${so[@]}" \
      --json "$RES/pair_${ds}_ConInferb50_vs_b8.json" || die "pair b50 vs b8 $ds failed"
  fi
  # the SegEarth-OV -> ConInfer price at batch 50: the recorded fair-eval set with the batch-50 record as "ConInfer"
  F=$RES/fair_${ds}_b50; rm -rf "$F"; mkdir -p "$F"
  for j in results/fair/${ds}_*.json; do [ "$(basename "$j")" = "${ds}_ConInfer.json" ] || cp "$j" "$F/"; done
  python - "$REPO/results/fair_b50/${ds}_ConInfer-b50.json" "$F/${ds}_ConInfer.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); r['name'] = 'ConInfer'; r['note'] = 'batch 50 record (results/fair_b50), renamed for label_value'
json.dump(r, open(sys.argv[2], 'w'), indent=1)
PY
  set -f; read -ra lo <<< "${LV[$ds]}"; set +f
  python scripts/label_value.py run --dataset "$ds" --fair-json "$F/${ds}_*.json" --alt-root "$ALT" --boot 400 \
    "${lo[@]}" --json "$RES/lev_${ds}_b50.json" > ~/logs/b50f_lev_$ds.log 2>&1 \
    || { tail -n 15 ~/logs/b50f_lev_$ds.log; die "label_value $ds failed"; }
  grep -aE "^LEV.*ConInfer|bootstrap" ~/logs/b50f_lev_$ds.log | sed 's/^/   /'
  rm -rf "$F"
done
git add "$RES" "$RUNS"/*ConInfer-b* 2>/dev/null
git commit -qm "ConInfer batch 50: scene intervals and prices (amendment A1, descriptive)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" && git push -q || echo "!! push by hand"
echo ALL_DONE
