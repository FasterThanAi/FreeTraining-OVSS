#!/usr/bin/env bash
# Realistic evaluation (prereg/predict_realistic_eval.md): every training-free method on the
# SAME calibration draws, at its published setting (A) and with an equal 200-tile calibration
# (B, C). Phase 1 = LoveDA + Potsdam, the decision point. Run in the `coninfer` env (never segov3):
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate coninfer
#   nohup bash scripts/run_fair_eval.sh > ~/logs/fair_eval.log 2>&1 &
#   sed -n '/==== SUMMARY/,$p' ~/logs/fair_eval.log        # paste this when it prints ALL_DONE
#
# Options (environment variables):
#   DATASETS=loveda,potsdam            phase 1 (default); phase 2 adds vaihingen,dlrsd (uavid needs the
#                                      four UAVID_* paths below)
#   CLIP_METHODS=vanilla,MaskCLIP,SCLIP,GEM,ClearCLIP,NACLIP,SegEarth-OV
#   SEGOV=~/SegEarth-OV                the upstream likyoo/SegEarth-OV clone (the audit used it)
#   KEEP=0                             delete each CLIP cache THIS run wrote once its JSON is saved
#   UAVID_VAL_IMG, UAVID_VAL_ANN, UAVID_TRN_IMG, UAVID_TRN_ANN   absolute dirs, for DATASETS=...,uavid
# Resumable: a method whose JSON exists is skipped; delete the JSON to redo it.
set -u
cd "$(dirname "$0")/.."
REPO=$(pwd)
OUT=~/outputs/fair; RES=results/fair; mkdir -p "$OUT" "$RES" ~/logs
SEG3=~/SegEarth-OV-3
SEGOV=${SEGOV:-~/SegEarth-OV}
DATASETS=${DATASETS:-loveda,potsdam}
CLIP_METHODS=${CLIP_METHODS:-vanilla,MaskCLIP,SCLIP,GEM,ClearCLIP,NACLIP,SegEarth-OV}
KEEP=${KEEP:-0}
die() { echo "!! $*"; echo ALL_DONE; exit 1; }

[ "${CONDA_DEFAULT_ENV:-}" = "coninfer" ] || die "activate the coninfer env first (conda activate coninfer); never run this in segov3"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "upstream SegEarth-OV clone not found at $SEGOV (set SEGOV=...)"

echo "######## 0. self-test  $(date)"
python scripts/test_fair_eval.py > "$OUT/selftest.log" 2>&1 || { tail -n 30 "$OUT/selftest.log"; die "self-test failed"; }
tail -n 1 "$OUT/selftest.log"

# DLRSD support in the SegEarth-OV clone: our config and class list, copied (never edited there)
cp -n configs/fair/cfg_dlrsd_segearthov.py "$SEGOV/configs/" 2>/dev/null
cp -n configs/segearth/cls_dlrsd.txt "$SEGOV/configs/cls_dlrsd.txt" 2>/dev/null

# absolute image / label dirs of a SegEarth-OV-3 config (the tiles every recorded number used)
paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])), os.path.abspath(os.path.join(r, d.data_prefix['seg_map_path'])))
PY
); }
has_full() { python - "$1" <<'PY'
import glob, sys, numpy as np
f = sorted(glob.glob(sys.argv[1] + '/*.npz'))
print('yes' if f and 'logits' in np.load(f[0]).files else 'no')
PY
}
miou_of() { grep -aoE "mIoU: [0-9.]+" "$1" | tail -n 1 | awk '{print $2}'; }

# ---- per dataset: tau of the SegEarth-OV configs, the SegEarth-OV config file, the split rule,
# the evaluation grid, and the paired supervised reference rows (same split seeds 0,1,2 and
# the same split code as the recorded students: STUDENT_RESULTS.md, prereg/predict_adaptive_fusion.md)
# ProC-SAM3 caches with full score stacks (the audit's LoveDA cache has none; re-cache to the _full path)
PROC_LOVEDA=${PROC_LOVEDA:-$( [ -d ~/outputs/procsam3_loveda_full/cache ] && echo ~/outputs/procsam3_loveda_full/cache || echo ~/outputs/procsam3_loveda/cache )}
PROC_POTSDAM=${PROC_POTSDAM:-$HOME/outputs/procsam3_potsdam/cache}
declare -A CLIP_TAU=([loveda]=0.3 [potsdam]=0.1 [vaihingen]=0.1 [uavid]=0.3 [dlrsd]=0.1)
declare -A CLIP_CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd_segearthov.py)
declare -A SPLIT=([loveda]="--group-block 100" [potsdam]="--group-re ^(\d+_\d+)_" [vaihingen]="" [uavid]="--exclude-re _(flipped|shifted)" [dlrsd]="--stratify-re ^([a-z]+)")
declare -A GRID=([loveda]=2 [potsdam]=2 [vaihingen]=2 [uavid]=4 [dlrsd]=2)
declare -A STRIDE=([loveda]=2 [potsdam]=2 [vaihingen]=2 [uavid]=4 [dlrsd]=2)
declare -A OLD=([loveda]=36.92 [potsdam]=47.13)     # recorded eval mIoU of the audit's SegEarth-OV caches
declare -A SUP=([loveda]="60.84 61.68 3" [potsdam]="79.20 81.02 3" [vaihingen]="79.62 81.44 3" [uavid]="66.58 69.09 1" [dlrsd]="68.53 68.01 3")

clip_overrides() {   # SegEarth-OV's own reimplementation of each method: only the attention changes
  case "$1" in
    SegEarth-OV) echo "" ;;                                           # the repo's defaults, unchanged
    vanilla|MaskCLIP|SCLIP|GEM|ClearCLIP|NACLIP) echo "model.model_type=$1 model.feature_up=False model.cls_token_lambda=0" ;;
    # faithful to SegEarth-OV's Table 1: the residual kept (prereg/predict_residual_check.md, Q1 8/8)
    vanilla-pub|MaskCLIP-pub|SCLIP-pub|GEM-pub) echo "model.model_type=${1%-pub} model.feature_up=False model.cls_token_lambda=0 model.ignore_residual=False" ;;
    *) return 1 ;;
  esac
}

# cache one CLIP method on one split; echoes "<cache dir> <eval.py mIoU> <created:0|1>"
clip_cache() {   # ds method split img ann
  local ds=$1 m=$2 sp=$3 img=$4 ann=$5 d="$OUT/${ds}_${3}_${2}" log
  log="$d.log"
  if [ -d "$d/cache" ] && [ "$(has_full "$d/cache")" = yes ] && grep -q ALL_DONE "$log" 2>/dev/null; then
    echo "$d/cache $(miou_of "$log") 0"; return 0; fi
  local ov; ov=$(clip_overrides "$m") || { echo "- - 0"; return 1; }
  local extra=(); [ "$ds" = dlrsd ] && extra=(--extra-module "$REPO/configs/fair/register_dlrsd.py")
  (cd "$SEGOV" && python "$REPO/scripts/coninfer_cache.py" --config "configs/${CLIP_CFG[$ds]}" \
      --cache-full --cache-stride "${STRIDE[$ds]}" --out "$d/cache" --work-dir "$d/work" "${extra[@]}" \
      --cfg-options test_dataloader.dataset.data_root= test_dataloader.dataset.data_prefix.img_path="$img" \
                    test_dataloader.dataset.data_prefix.seg_map_path="$ann" $ov) > "$log" 2>&1
  if ! grep -q ALL_DONE "$log"; then echo "- - 0"; return 1; fi
  if grep -q "cache does NOT describe" "$log"; then echo "- - 0"; return 1; fi
  echo "$d/cache $(miou_of "$log") 1"
}

fair() {   # ds name cache cal_cache tau expect  (cal_cache '-' = none, tau '-' = from meta)
  local ds=$1 n=$2 c=$3 cc=$4 t=$5 e=$6 j="$RES/${1}_${2}.json"
  [ -f "$j" ] && { echo "   $n: $j exists, skipped"; return 0; }
  local args=(--cache "$c" --name "$n" --dataset "$ds" --grid-stride "${GRID[$ds]}" --json "$j")
  [ "$cc" != "-" ] && args+=(--cal-cache "$cc")
  [ "$t" != "-" ] && args+=(--tau "$t")
  [ "$e" != "-" ] && [ -n "$e" ] && args+=(--expect "$e")
  local sp=(); set -f; read -ra sp <<< "${SPLIT[$ds]}"; set +f     # no glob expansion of the regexes
  python scripts/fair_eval.py "${args[@]}" "${sp[@]}" > "$OUT/fair_${ds}_${n}.log" 2>&1 \
    || { echo "   !! fair_eval failed for $n:"; tail -n 8 "$OUT/fair_${ds}_${n}.log"; return 1; }
  grep -E "^FAIR|gate:" "$OUT/fair_${ds}_${n}.log" | sed 's/^/   /'
}

for ds in ${DATASETS//,/ }; do
  echo; echo "######## dataset $ds  $(date)"
  # one run per dataset at a time: two runs would write, read and DELETE the same caches
  exec 9>"$OUT/.lock_$ds"
  flock -n 9 || { echo "!! another run_fair_eval is already on $ds (lock $OUT/.lock_$ds); $ds skipped"; continue; }
  # ---- tiles: the SegEarth-OV-3 configs' (evaluation) and, where a train split calibrates, train
  case $ds in
    loveda)    read EV_IMG EV_ANN < <(paths cfg_loveda.py);    TR_IMG=-; TR_ANN=- ;;
    potsdam)   read EV_IMG EV_ANN < <(paths cfg_potsdam.py);   TR_IMG=-; TR_ANN=- ;;
    dlrsd)     read EV_IMG EV_ANN < <(paths cfg_dlrsd.py);     TR_IMG=-; TR_ANN=- ;;
    vaihingen) read EV_IMG EV_ANN < <(paths cfg_vaihingen.py); TR_IMG=${EV_IMG/\/val/\/train}; TR_ANN=${EV_ANN/\/val/\/train} ;;
    uavid)     EV_IMG=${UAVID_VAL_IMG:-}; EV_ANN=${UAVID_VAL_ANN:-}; TR_IMG=${UAVID_TRN_IMG:-}; TR_ANN=${UAVID_TRN_ANN:-}
               [ -n "$EV_IMG" ] && [ -n "$TR_IMG" ] || { echo "!! uavid needs UAVID_VAL_IMG/ANN and UAVID_TRN_IMG/ANN; skipped"; continue; } ;;
    *) echo "!! unknown dataset $ds; skipped"; continue ;;
  esac
  for p in "$EV_IMG" "$EV_ANN"; do [ -d "$p" ] || { echo "!! $p missing; $ds skipped"; continue 2; }; done
  if [ "$TR_IMG" != "-" ]; then for p in "$TR_IMG" "$TR_ANN"; do [ -d "$p" ] || { echo "!! $p missing; $ds skipped"; continue 2; }; done; fi
  echo "   evaluation tiles: $EV_IMG"; [ "$TR_IMG" != "-" ] && echo "   calibration tiles: $TR_IMG"

  # ---- SAM 3 family and ConInfer: existing caches (never deleted by this script)
  case $ds in
    loveda)    fair loveda SegEarth-OV3 ~/outputs/loveda_full_all/cache - 0.5 47.37
               [ "$(has_full "$PROC_LOVEDA")" = yes ] && fair loveda ProC-SAM3 "$PROC_LOVEDA" - - 46.06
               [ "$(has_full ~/outputs/coninfer_loveda_full/cache)" = yes ] && fair loveda ConInfer ~/outputs/coninfer_loveda_full/cache - 0.8 36.99 ;;
    potsdam)   fair potsdam SegEarth-OV3 ~/outputs/potsdam_full/cache - 0.1 57.87
               [ "$(has_full "$PROC_POTSDAM")" = yes ] && fair potsdam ProC-SAM3 "$PROC_POTSDAM" - - 58.83
               [ "$(has_full ~/outputs/coninfer_potsdam_full/cache)" = yes ] && fair potsdam ConInfer ~/outputs/coninfer_potsdam_full/cache - 0.1 47.32 ;;
    vaihingen) VV=$(ls -d ~/outputs/vaihingen_full/cache 2>/dev/null); VT=$(ls -d ~/outputs/vaihingen_train_full/cache 2>/dev/null)
               [ -n "$VV" ] && [ -n "$VT" ] && fair vaihingen SegEarth-OV3 "$VV" "$VT" 0.1 60.76 || echo "!! Vaihingen SAM 3 caches not found" ;;
    dlrsd)     fair dlrsd SegEarth-OV3 ~/outputs/dlrsd_full/cache - 0.1 37.89 ;;
    uavid)     fair uavid SegEarth-OV3 ~/outputs/uavid_val_full/cache ~/outputs/uavid_train_full/cache 0.3 56.86 ;;
  esac

  # ---- CLIP family from the SegEarth-OV codebase
  for m in ${CLIP_METHODS//,/ }; do
    [ -f "$RES/${ds}_${m}.json" ] && { echo "   $m: done"; continue; }
    reuse=""
    [ "$m" = SegEarth-OV ] && [ "$(has_full ~/outputs/segearthov_${ds}/cache)" = yes ] && reuse=~/outputs/segearthov_${ds}/cache
    if [ -n "$reuse" ]; then
      fair "$ds" "$m" "$reuse" - "${CLIP_TAU[$ds]}" "${OLD[$ds]:--}"; continue
    fi
    echo "   caching $m  $(date +%H:%M)"
    read EC EM CR < <(clip_cache "$ds" "$m" val "$EV_IMG" "$EV_ANN")
    [ "$EC" = "-" ] && { echo "   !! $m caching failed: tail $OUT/${ds}_val_${m}.log"; tail -n 6 "$OUT/${ds}_val_${m}.log"; continue; }
    CC=-; TC=0
    if [ "$TR_IMG" != "-" ]; then
      read CC _ TC < <(clip_cache "$ds" "$m" train "$TR_IMG" "$TR_ANN")
      [ "$CC" = "-" ] && { echo "   !! $m train caching failed"; continue; }
    fi
    fair "$ds" "$m" "$EC" "$CC" "${CLIP_TAU[$ds]}" "$EM"
    if [ "$KEEP" = 0 ] && [ -f "$RES/${ds}_${m}.json" ]; then
      [ "$CR" = 1 ] && rm -rf "${EC:?}" && echo "   deleted $EC"
      [ "$TC" = 1 ] && [ "$CC" != "-" ] && rm -rf "${CC:?}" && echo "   deleted $CC"
    fi
  done

  # ---- pair everything on this dataset
  read SS FS NR <<< "${SUP[$ds]}"
  python scripts/fair_compare.py --json "$RES/${ds}_*.json" --ref SegEarth-OV \
    --family "CLIP=vanilla,MaskCLIP,SCLIP,GEM,ClearCLIP,NACLIP,SegEarth-OV" \
    --family "CLIP-published=vanilla-pub,MaskCLIP-pub,SCLIP-pub,GEM-pub,ClearCLIP,SegEarth-OV" \
    --spread-exclude vanilla,vanilla-pub \
    --family "SAM 3=SegEarth-OV3,ProC-SAM3" \
    --extra "SegFormer-B2 alone, same 200 labels ($NR draw(s))=$SS" \
    --extra "SAM 3 + SegFormer-B2, same 200 labels ($NR draw(s))=$FS" \
    --md "$RES/${ds}.md" > "$OUT/compare_${ds}.log" 2>&1 \
    || { echo "!! fair_compare failed on $ds:"; tail -n 5 "$OUT/compare_${ds}.log"; }
done

echo; echo "==== SUMMARY  (land cover = catch-all excluded mIoU; A = published setting, C = equal 200-tile calibration)"
for ds in ${DATASETS//,/ }; do [ -f "$RES/${ds}.md" ] && { echo; cat "$RES/${ds}.md"; }; done
grep -h "^FAIR\|gate:" "$OUT"/fair_*.log 2>/dev/null
echo; echo "---- G0: our rung A (all tiles) against the published number (±1.0; prereg/predict_realistic_eval.md)"
python - "$RES" <<'PY2'
import glob, json, sys
pub = json.load(open('configs/fair/published.json'))
for f in sorted(glob.glob(sys.argv[1] + '/*_*.json')):
    r = json.load(open(f))
    p = pub.get(r['dataset'], {}).get(r['name'].removesuffix('-pub'))
    ours = r['full_A_all_tiles']
    if p is None:
        print(f"G0 | {r['dataset']} | {r['name']} | ours {ours:.2f} | no published number -> 'reimplementation'")
    else:
        note = ' (different tiles: report only)' if r['dataset'] == 'uavid' else ''
        ok = abs(ours - p) <= 1.0
        print(f"G0 | {r['dataset']} | {r['name']} | ours {ours:.2f} vs published {p:.2f} | "
              f"{ours - p:+.2f} | {'ok' if ok else 'FAIL'}{note}")
PY2
grep -h "^COMPARE\|^FAMILY" "$OUT"/compare_*.log 2>/dev/null
echo
echo "To save:  git add -f results/fair && git commit -m 'Realistic evaluation results' && git push"
echo ALL_DONE
