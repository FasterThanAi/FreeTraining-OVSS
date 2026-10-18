#!/usr/bin/env bash
# prereg/predict_spillover_clip.md: SAM 3's real-window arms, then SegEarth-OV (CLIP) on the SAME
# tiles and surrounds, then the paired comparison. Two conda envs, run one after the other.
#
#   cd ~/FreeTraining-OVSS && nohup bash scripts/run_spill_clip.sh > ~/logs/spill_clip.log 2>&1 &
#   bash scripts/spill_status.sh clip          # progress; scores, commits and pushes when done
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
SEGOV=${SEGOV:-~/SegEarth-OV}
O=~/outputs
die() { echo "!! $*"; exit 1; }
# conda's activate/deactivate hooks (e.g. cuda-nvcc's) read unset variables, which `set -u` turns
# into a fatal error (18 Oct: "CUDAARCHS_BACKUP: unbound variable"). Relax -u around every conda call.
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
[ -d "$O/spill_potsdam/tiles" ] || die "the SAM 3 pilot run ($O/spill_potsdam) is missing"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "SegEarth-OV clone not found at $SEGOV (set SEGOV=...)"
[ -f "$SEGOV/configs/cfg_potsdam.py" ] || die "$SEGOV/configs/cfg_potsdam.py missing"

echo "######## 0 checks before any long step  $(date)"
act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/test_context_spill.py" | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"
read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config configs/cfg_potsdam.py | tail -n 1)
[ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the Potsdam dirs ($IMG / $ANN)"
echo "  tiles $IMG  labels $ANN  reduce_zero_label $RZL"
# the REAL SegEarth-OV model through the real path on one tile and one 1024 window (~1 min)
act coninfer || die "no coninfer env"
cd "$SEGOV" || die "no $SEGOV"
CLIP_ARGS=(--backend mmseg --config configs/cfg_potsdam.py --img-dir "$IMG" --ann-dir "$ANN" --rzl "$RZL"
           --arms spill,a,c --thin 2 --out "$O/spill_potsdam_clip")
python "$REPO/scripts/context_spill.py" run "${CLIP_ARGS[@]}" --smoke || die "SegEarth-OV smoke test failed"

echo "######## 1 SAM 3: tile-alone and real-window arms (segov3)  $(date)"
act segov3 || die "no segov3 env"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/context_spill.py" run --config configs/cfg_potsdam.py --arms a,c --thin 2 \
  --out "$O/spill_potsdam_ac" || die "SAM 3 a,c run failed"

echo "######## 2 SegEarth-OV (CLIP): every arm, same tiles and surrounds (coninfer)  $(date)"
act coninfer || die "no coninfer env"
cd "$SEGOV" || die "no $SEGOV"
python "$REPO/scripts/context_spill.py" run "${CLIP_ARGS[@]}" || die "SegEarth-OV run failed"

echo "######## 3 compare  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/context_spill.py compare --sam3 "$O/spill_potsdam" "$O/spill_potsdam_ac" \
  --clip "$O/spill_potsdam_clip" --md results/spill/potsdam_clip.md --json results/spill/potsdam_clip.json \
  || die "compare failed"
echo ALL_DONE
