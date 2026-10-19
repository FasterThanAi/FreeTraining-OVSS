#!/usr/bin/env bash
# Diagnose the ConInfer same-model failure, and smoke-test ProC-SAM3, before the family run.
#   cd ~/FreeTraining-OVSS && bash scripts/spill_family_diag.sh > ~/logs/spill_family_diag.log 2>&1; tail -n 40 ~/logs/spill_family_diag.log
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
CONINFER=${CONINFER:-~/ConInfer}
PROC=${PROC:-~/ProC-SAM3}
O=~/outputs
CIN_CFG=${CIN_CFG:-configs_ConInfer/cfg_potsdam_1gpu.py}
PROC_CFG=${PROC_CFG:-configs/cfg_potsdam_local.py}
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u

act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config configs/cfg_potsdam.py | tail -n 1)
echo "tiles $IMG  labels $ANN  reduce_zero_label $RZL"

echo "######## A  ConInfer's own code: where the GMM is fitted"
grep -n -i -E "gmm|kmeans|cluster|manual_seed|for .* in range\(.*(B|bs|batch)|\.shape\[0\]" \
  "$CONINFER/ConInfer_segmentor.py" | head -n 60
echo "######## B  ConInfer: random, batch-dependent, or a different model?"
act coninfer || die "no coninfer env"
cd "$CONINFER" || die "no $CONINFER"
python "$REPO/scripts/coninfer_determinism.py" --config "$CIN_CFG" --img-dir "$IMG" \
  --ref-cache "$O/coninfer_potsdam_full/cache" || echo "!! ConInfer diagnostic failed"
echo "######## C  ProC-SAM3 smoke test against its recorded cache"
act procsam3 || die "no procsam3 env"
cd "$PROC" || die "no $PROC"
export PYTHONPATH="$PROC:$PROC/configs${PYTHONPATH:+:$PYTHONPATH}"
python "$REPO/scripts/context_spill.py" run --backend procsam3 --config "$PROC_CFG" \
  --img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL" --arms spill,a,c --thin 2 \
  --out "$O/spill_potsdam_procsam3" --smoke --ref-cache "$O/procsam3_potsdam/cache" || echo "!! ProC-SAM3 smoke failed"
echo DIAG_DONE
