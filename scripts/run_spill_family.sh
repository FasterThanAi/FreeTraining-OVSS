#!/usr/bin/env bash
# The four-pipeline context family on the SAME tiles and surrounds, then its scoring.
#   potsdam   (default)  prereg/predict_context_family.md            — scored 19 Oct
#   vaihingen            prereg/predict_context_family_vaihingen.md
# Three conda envs, one after the other. Every run step is resumable (finished tiles are skipped).
#
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_spill_family.sh > ~/logs/spill_family.log 2>&1 &
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_spill_family.sh vaihingen > ~/logs/spill_family_vaihingen.log 2>&1 &
#   bash scripts/spill_status.sh family [vaihingen]     # progress; scores, commits and pushes when done
#
# Override any default with an env var: CONINFER, PROC, SEGOV, CIN_CFG, PROC_CFG, CLIP_CFG, CIN_REF,
# PROC_REF, S3_REF, CIN_BATCH.
set -u -o pipefail       # pipefail: a failed python before `| tee` must stop the run
DS=${1:-potsdam}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
CONINFER=${CONINFER:-~/ConInfer}
PROC=${PROC:-~/ProC-SAM3}
SEGOV=${SEGOV:-~/SegEarth-OV}
O=~/outputs
CIN_BATCH=${CIN_BATCH:-8}
die() { echo "!! $*" >&2; exit 1; }      # stderr, so a die inside $(pick ...) still reaches the log
# conda's activate/deactivate hooks read unset variables; relax -u around every conda call (18 Oct)
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u

case "$DS" in
  potsdam)
    S3_CFG=configs/cfg_potsdam.py; SPLITS=val; THIN=2
    S3_DIRS=("$O/spill_potsdam" "$O/spill_potsdam_ac"); CLIP_OUT=$O/spill_potsdam_clip
    CIN_OUT=$O/spill_potsdam_coninfer; PROC_OUT=$O/spill_potsdam_procsam3
    CIN_REF=${CIN_REF:-$O/coninfer_potsdam_full/cache}; PROC_REF=${PROC_REF:-$O/procsam3_potsdam/cache}
    S3_REF=${S3_REF:-$O/potsdam_full/cache}; RES=results/spill/potsdam_family ;;
  vaihingen)
    S3_CFG=configs/cfg_vaihingen.py; SPLITS=val,train; THIN=1
    S3_DIRS=("$O/spill_vaihingen" "$O/spill_vaihingen_ac"); CLIP_OUT=$O/spill_vaihingen_clip
    CIN_OUT=$O/spill_vaihingen_coninfer; PROC_OUT=$O/spill_vaihingen_procsam3
    # no recorded ConInfer / ProC-SAM3 Vaihingen cache exists: step 0b makes one (val split) with each
    # pipeline's own evaluation code, as the Potsdam references were made
    CIN_REF=${CIN_REF:-$O/coninfer_vaihingen_ref/cache}; PROC_REF=${PROC_REF:-$O/procsam3_vaihingen_ref/cache}
    S3_REF=${S3_REF:-$O/vaihingen_full/cache}; RES=results/spill/vaihingen_family ;;
  *) die "unknown dataset $DS (potsdam | vaihingen)" ;;
esac

# pick DIR STEM PREFER: the one config DIR/STEM*.py, preferring a name containing PREFER; dies if ambiguous
pick() {
  local c=( $(cd "$1" 2>/dev/null && ls "$2"*.py 2>/dev/null) )
  [ ${#c[@]} -gt 0 ] || die "no $1/$2*.py (set the config by hand: CIN_CFG=... or PROC_CFG=...)"
  local p=( $(printf '%s\n' "${c[@]}" | grep -- "$3") )
  if [ ${#c[@]} -eq 1 ]; then echo "$(basename "$1")/${c[0]}"
  elif [ ${#p[@]} -eq 1 ]; then echo "$(basename "$1")/${p[0]}"
  else die "several configs in $1 (${c[*]}): set CIN_CFG=... or PROC_CFG=..."; fi
}
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER (set CONINFER=...)"
[ -f "$PROC/eval.py" ] || die "ProC-SAM3 clone not found at $PROC (set PROC=...)"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "SegEarth-OV clone not found at $SEGOV (set SEGOV=...)"
CIN_CFG=${CIN_CFG:-$(pick "$CONINFER/configs_ConInfer" "cfg_$DS" 1gpu)} || exit 1
# ProC-SAM3's released configs name a prompt pool it does not ship (…_pgrf_max_…); the local config points at
# the shipped file and changes nothing else (19 Oct; Vaihingen prereg amendment A1)
if [ -z "${PROC_CFG:-}" ]; then      # idempotent; a hand-written local config is left as is
  bash "$REPO/scripts/make_procsam3_local_cfg.sh" "$DS" "$PROC" || die "could not write ProC-SAM3's local config"
fi
PROC_CFG=${PROC_CFG:-$(pick "$PROC/configs" "cfg_$DS" local)} || exit 1
CLIP_CFG=${CLIP_CFG:-configs/cfg_$DS.py}
[ -f "$SEGOV/$CLIP_CFG" ] || die "$SEGOV/$CLIP_CFG missing"
echo "  dataset $DS · splits $SPLITS · every ${THIN}th sampled tile"
echo "  SegEarth-OV config $CLIP_CFG"
echo "  ConInfer config  $CIN_CFG   reference cache $CIN_REF (batch $CIN_BATCH)"
echo "  ProC-SAM3 config $PROC_CFG   reference cache $PROC_REF"

echo "######## 0 checks before any long step  $(date)"
act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/test_context_spill.py" | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"
read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config "$S3_CFG" | tail -n 1)
[ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the $DS dirs ($IMG / $ANN)"
echo "  tiles $IMG  labels $ANN  reduce_zero_label $RZL"
COMMON=(--img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL" --splits "$SPLITS" --arms spill,a,c --thin "$THIN")
# amendment A1: ConInfer's prediction depends on its batch-mates (its GMM is fitted over the batch) and its
# reference cache is made in batches of CIN_BATCH; arm ab = the tile inside that batch, and G0 is read on ab
CIN=(--img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL" --splits "$SPLITS" --arms spill,a,c,ab
     --batch-ref "$CIN_BATCH" --thin "$THIN")
[ -d "${S3_DIRS[0]}/tiles" ] || die "${S3_DIRS[0]} is missing (the SAM 3 spill run this compares against)"

if [ "$DS" = vaihingen ]; then
  echo "######## 0b reference caches, val split, each pipeline's own evaluation code  $(date)"
  act coninfer || die "no coninfer env"
  cd "$CONINFER" || die "no $CONINFER"
  if [ -f "$CIN_REF/../ref.ALL_DONE" ]; then echo "  ConInfer reference: done"; else
    mkdir -p "$CIN_REF"
    python "$REPO/scripts/coninfer_cache.py" --config "$CIN_CFG" --out "$CIN_REF" --work-dir "$CIN_REF/../work" \
      --cfg-options "test_dataloader.batch_size=$CIN_BATCH" test_dataloader.num_workers=4 \
        test_dataloader.dataset.data_root=/ "test_dataloader.dataset.data_prefix.img_path=$IMG" \
        "test_dataloader.dataset.data_prefix.seg_map_path=$ANN" | tee "$CIN_REF/../ref.log" \
      || die "ConInfer reference cache failed"
    grep -q "does NOT describe" "$CIN_REF/../ref.log" && die "ConInfer reference: rule check failed"
    touch "$CIN_REF/../ref.ALL_DONE"
  fi
  act procsam3 || die "no procsam3 env"
  cd "$PROC" || die "no $PROC"
  export PYTHONPATH="$PROC:$PROC/configs${PYTHONPATH:+:$PYTHONPATH}"
  if [ -f "$PROC_REF/../ref.ALL_DONE" ]; then echo "  ProC-SAM3 reference: done"; else
    mkdir -p "$PROC_REF"
    python "$REPO/scripts/procsam3_cache.py" "$PROC_CFG" --out "$PROC_REF" --img-dir "$IMG" --ann-dir "$ANN" \
      | tee "$PROC_REF/../ref.log" || die "ProC-SAM3 reference cache failed"
    tail -n 3 "$PROC_REF/../ref.log" | grep -q ALL_DONE || die "ProC-SAM3 reference cache did not finish"
    grep -q "does NOT describe" "$PROC_REF/../ref.log" && die "ProC-SAM3 reference: rule check failed"
    touch "$PROC_REF/../ref.ALL_DONE"
  fi
fi

# the REAL models on one tile + one window, and against their recorded caches (~2 min each)
act coninfer || die "no coninfer env"
cd "$SEGOV" || die "no $SEGOV"
python "$REPO/scripts/context_spill.py" run --backend mmseg --config "$CLIP_CFG" "${COMMON[@]}" \
  --out "$CLIP_OUT" --smoke || die "SegEarth-OV smoke test failed"
cd "$CONINFER" || die "no $CONINFER"
python "$REPO/scripts/context_spill.py" run --backend mmseg --config "$CIN_CFG" "${CIN[@]}" \
  --out "$CIN_OUT" --smoke --ref-cache "$CIN_REF" || die "ConInfer smoke test failed"
act procsam3 || die "no procsam3 env"
cd "$PROC" || die "no $PROC"
export PYTHONPATH="$PROC:$PROC/configs${PYTHONPATH:+:$PYTHONPATH}"
python "$REPO/scripts/context_spill.py" run --backend procsam3 --config "$PROC_CFG" "${COMMON[@]}" \
  --out "$PROC_OUT" --smoke --ref-cache "$PROC_REF" || die "ProC-SAM3 smoke test failed"

if [ "$DS" = vaihingen ]; then
  echo "######## 1a SAM 3: tile-alone and real-window arms (segov3)  $(date)"
  act segov3 || die "no segov3 env"
  cd "$SEG3" || die "no $SEG3"
  python "$REPO/scripts/context_spill.py" run --config "$S3_CFG" --splits "$SPLITS" --arms a,c --thin "$THIN" \
    --out "${S3_DIRS[1]}" || die "SAM 3 a,c run failed"
  echo "######## 1b SegEarth-OV (CLIP): every arm (coninfer)  $(date)"
  act coninfer || die "no coninfer env"
  cd "$SEGOV" || die "no $SEGOV"
  python "$REPO/scripts/context_spill.py" run --backend mmseg --config "$CLIP_CFG" "${COMMON[@]}" \
    --out "$CLIP_OUT" || die "SegEarth-OV run failed"
fi

echo "######## 1 ConInfer: every arm (coninfer)  $(date)"
act coninfer || die "no coninfer env"
cd "$CONINFER" || die "no $CONINFER"
python "$REPO/scripts/context_spill.py" run --backend mmseg --config "$CIN_CFG" "${CIN[@]}" \
  --out "$CIN_OUT" || die "ConInfer run failed"

echo "######## 2 ProC-SAM3: every arm (procsam3)  $(date)"
act procsam3 || die "no procsam3 env"
cd "$PROC" || die "no $PROC"
python "$REPO/scripts/context_spill.py" run --backend procsam3 --config "$PROC_CFG" "${COMMON[@]}" \
  --out "$PROC_OUT" || die "ProC-SAM3 run failed"

echo "######## 3 score  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/context_spill.py family --sam3 "${S3_DIRS[@]}" \
  --pipe "SegEarth-OV=$CLIP_OUT" --pipe "ConInfer=$CIN_OUT" --pipe "ProC-SAM3=$PROC_OUT" \
  --ref "SAM 3=$S3_REF" --ref "ConInfer=$CIN_REF" --ref "ProC-SAM3=$PROC_REF" \
  --scorecard "$DS" --dataset "${DS^}" --md "$RES.md" --json "$RES.json" || die "scoring failed"
echo ALL_DONE
