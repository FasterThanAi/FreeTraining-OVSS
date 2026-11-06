#!/usr/bin/env bash
# Part A of prereg/predict_audit_finish.md: logit adjustment against the per-class scale, CPU.
# Any env with numpy works (no package is installed). Never run anything that installs into segov3.
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_audit_finish.sh > ~/logs/audit_finish.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/logit_adjust ~/logs
echo "######## self-test  $(date)"
python scripts/logit_adjust.py --selftest > results/logit_adjust/selftest.log 2>&1 \
  || { tail -n 20 results/logit_adjust/selftest.log; echo "!! self-test failed"; echo ALL_DONE; exit 1; }
tail -n 1 results/logit_adjust/selftest.log

has_full() { python - "$1" <<'PY'
import glob, os, sys, numpy as np
f = sorted(glob.glob(os.path.expanduser(sys.argv[1]) + '/*.npz'))
print('yes' if f and 'logits' in np.load(f[0]).files else 'no')
PY
}
cache_of() { python -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['cache']); print(r.get('cal_cache') or '-')" "$1"; }

PRIMARY="loveda potsdam vaihingen uavid dlrsd"
for ds in $PRIMARY; do
  CELLS+=("results/fair/${ds}_SegEarth-OV3.json")
done
for ds in loveda potsdam; do
  for m in ProC-SAM3 ConInfer SegEarth-OV; do CELLS+=("results/fair/${ds}_${m}.json"); done
done

for ref in "${CELLS[@]}"; do
  name=$(basename "$ref" .json); out="results/logit_adjust/${name}.json"
  echo; echo "######## $name  $(date)"
  [ -f "$ref" ] || { echo "   no record $ref, skipped"; continue; }
  [ -f "$out" ] && { echo "   $out exists, skipped"; continue; }
  mapfile -t P < <(cache_of "$ref")
  [ "$(has_full "${P[0]}")" = yes ] || { echo "   evaluation cache ${P[0]} missing or not --cache-full, skipped"; continue; }
  if [ "${P[1]}" != "-" ] && [ "$(has_full "${P[1]}")" != yes ]; then
    echo "   calibration cache ${P[1]} missing or not --cache-full, skipped"; continue; fi
  python scripts/logit_adjust.py --ref "$ref" --json "$out" > "results/logit_adjust/${name}.log" 2>&1 \
    || { echo "   !! failed:"; tail -n 6 "results/logit_adjust/${name}.log"; continue; }
  grep -E "^LA \|" "results/logit_adjust/${name}.log" | sed 's/^/   /'
done
echo; echo "######## scorecard  $(date)"
python scripts/audit_finish_score.py
echo ALL_DONE
