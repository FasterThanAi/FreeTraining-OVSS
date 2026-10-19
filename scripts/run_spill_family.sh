#!/usr/bin/env bash
# prereg/predict_context_family.md: ConInfer and ProC-SAM3 on the SAME tiles and surrounds as the SAM 3
# and SegEarth-OV runs, then the four-pipeline scoring. Three conda envs, one after the other.
#
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_spill_family.sh > ~/logs/spill_family.log 2>&1 &
#   bash scripts/spill_status.sh family        # progress; scores, commits and pushes when done
#
# Override any default with an env var: CONINFER, PROC, CIN_CFG, PROC_CFG, CIN_REF, PROC_REF, S3_REF.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
CONINFER=${CONINFER:-~/ConInfer}
PROC=${PROC:-~/ProC-SAM3}
O=~/outputs
CIN_REF=${CIN_REF:-$O/coninfer_potsdam_full/cache}
PROC_REF=${PROC_REF:-$O/procsam3_potsdam/cache}
S3_REF=${S3_REF:-$O/potsdam_full/cache}
die() { echo "!! $*" >&2; exit 1; }      # stderr, so a die inside $(pick ...) still reaches the log
# conda's activate/deactivate hooks read unset variables; relax -u around every conda call (18 Oct)
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u

# pick DIR STEM PREFER: the one config DIR/STEM*.py, preferring a name containing PREFER; dies if ambiguous
pick() {
  local c=( $(cd "$1" 2>/dev/null && ls "$2"*.py 2>/dev/null) )
  [ ${#c[@]} -gt 0 ] || die "no $1/$2*.py (set the config by hand: CIN_CFG=... or PROC_CFG=...)"
  local p=( $(printf '%s\n' "${c[@]}" | grep -- "$3") )
  if [ ${#c[@]} -eq 1 ]; then echo "$(basename "$1")/${c[0]}"
  elif [ ${#p[@]} -eq 1 ]; then echo "$(basename "$1")/${p[0]}"
  else die "several configs in $1 (${c[*]}): set CIN_CFG=... or PROC_CFG=..."; fi
}
for d in spill_potsdam spill_potsdam_ac spill_potsdam_clip; do
  [ -d "$O/$d/tiles" ] || die "$O/$d is missing (the SAM 3 / SegEarth-OV runs this compares against)"
done
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER (set CONINFER=...)"
[ -f "$PROC/eval.py" ] || die "ProC-SAM3 clone not found at $PROC (set PROC=...)"
CIN_CFG=${CIN_CFG:-$(pick "$CONINFER/configs_ConInfer" cfg_potsdam 1gpu)} || exit 1
PROC_CFG=${PROC_CFG:-$(pick "$PROC/configs" cfg_potsdam local)} || exit 1
echo "  ConInfer config  $CIN_CFG   reference cache $CIN_REF"
echo "  ProC-SAM3 config $PROC_CFG   reference cache $PROC_REF"

echo "######## 0 checks before any long step  $(date)"
act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/test_context_spill.py" | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"
read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config configs/cfg_potsdam.py | tail -n 1)
[ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the Potsdam dirs ($IMG / $ANN)"
echo "  tiles $IMG  labels $ANN  reduce_zero_label $RZL"
COMMON=(--img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL" --arms spill,a,c --thin 2)
# amendment A1: ConInfer's prediction depends on its batch-mates (its GMM is fitted over the batch) and its
# cache was made in batches of CIN_BATCH; arm ab = the tile inside that batch, and G0 is read on ab
CIN_BATCH=${CIN_BATCH:-8}
CIN=(--img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL" --arms spill,a,c,ab --batch-ref "$CIN_BATCH" --thin 2)
# the REAL models on one tile + one window, and against their recorded caches (~2 min each)
act coninfer || die "no coninfer env"
cd "$CONINFER" || die "no $CONINFER"
python "$REPO/scripts/context_spill.py" run --backend mmseg --config "$CIN_CFG" "${CIN[@]}" \
  --out "$O/spill_potsdam_coninfer" --smoke --ref-cache "$CIN_REF" || die "ConInfer smoke test failed"
act procsam3 || die "no procsam3 env"
cd "$PROC" || die "no $PROC"
export PYTHONPATH="$PROC:$PROC/configs${PYTHONPATH:+:$PYTHONPATH}"
python "$REPO/scripts/context_spill.py" run --backend procsam3 --config "$PROC_CFG" "${COMMON[@]}" \
  --out "$O/spill_potsdam_procsam3" --smoke --ref-cache "$PROC_REF" || die "ProC-SAM3 smoke test failed"

echo "######## 1 ConInfer: every arm (coninfer)  $(date)"
act coninfer || die "no coninfer env"
cd "$CONINFER" || die "no $CONINFER"
python "$REPO/scripts/context_spill.py" run --backend mmseg --config "$CIN_CFG" "${CIN[@]}" \
  --out "$O/spill_potsdam_coninfer" || die "ConInfer run failed"

echo "######## 2 ProC-SAM3: every arm (procsam3)  $(date)"
act procsam3 || die "no procsam3 env"
cd "$PROC" || die "no $PROC"
python "$REPO/scripts/context_spill.py" run --backend procsam3 --config "$PROC_CFG" "${COMMON[@]}" \
  --out "$O/spill_potsdam_procsam3" || die "ProC-SAM3 run failed"

echo "######## 3 score (prereg/predict_context_family.md)  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/context_spill.py family --sam3 "$O/spill_potsdam" "$O/spill_potsdam_ac" \
  --pipe "SegEarth-OV=$O/spill_potsdam_clip" --pipe "ConInfer=$O/spill_potsdam_coninfer" \
  --pipe "ProC-SAM3=$O/spill_potsdam_procsam3" \
  --ref "SAM 3=$S3_REF" --ref "ConInfer=$CIN_REF" --ref "ProC-SAM3=$PROC_REF" \
  --md results/spill/potsdam_family.md --json results/spill/potsdam_family.json || die "scoring failed"
echo ALL_DONE
