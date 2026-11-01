#!/usr/bin/env bash
# prereg/predict_coninfer_b50_loveda_trainsplit.md. GPU, workstation.
#   Part A: ConInfer at its published batch size (50) on LoveDA and Potsdam -> fair_eval on the recorded draws.
#   Part B: LoveDA train-split calibration caches (6 CLIP methods + ConInfer hist-only, SegEarth-OV3 conf/pred),
#           then every LoveDA step re-priced with train calibration and all 1669 val tiles as evaluation.
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_b50_trainsplit.sh > ~/logs/b50_trainsplit.log 2>&1 &
#
# Resumable: a step whose log says ALL_DONE (caches) or whose JSON exists (fair_eval, label_value) is reused.
# Nothing recorded is touched or deleted. segov3 is only ACTIVATED (for SegEarth-OV3's train cache), never modified.
# Overrides: PARTS=A,B  LOVEDA_TR_IMG / LOVEDA_TR_ANN (train dirs)  CONINFER  SEGOV.
set -u -o pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
SEG3=~/SegEarth-OV-3
SEGOV=${SEGOV:-~/SegEarth-OV}
CONINFER=${CONINFER:-~/ConInfer}
O=~/outputs
LOG=~/logs/b50; mkdir -p "$LOG"
PARTS=${PARTS:-A,B}
die() { echo "!! $*"; echo ALL_DONE; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
[ "${CONDA_DEFAULT_ENV:-}" = "coninfer" ] || die "activate the coninfer env first; never run this in segov3"
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "upstream SegEarth-OV clone not found at $SEGOV"
pick() {   # the single-GPU ConInfer config the recorded runs used
  local c=( $(cd "$CONINFER/configs_ConInfer" && ls "cfg_$1"*.py 2>/dev/null) )
  local p=( $(printf '%s\n' "${c[@]}" | grep -- 1gpu) )
  [ ${#p[@]} -eq 1 ] && { echo "configs_ConInfer/${p[0]}"; return; }
  [ ${#c[@]} -eq 1 ] && { echo "configs_ConInfer/${c[0]}"; return; }
  die "cannot pick a ConInfer config for $1 (${c[*]})"
}
paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])), os.path.abspath(os.path.join(r, d.data_prefix['seg_map_path'])))
PY
); }
clip_overrides() {   # copied from run_fair_eval.sh
  case "$1" in
    SegEarth-OV) echo "" ;;
    vanilla|MaskCLIP|SCLIP|GEM|ClearCLIP|NACLIP) echo "model.model_type=$1 model.feature_up=False model.cls_token_lambda=0" ;;
    vanilla-pub|MaskCLIP-pub|SCLIP-pub|GEM-pub) echo "model.model_type=${1%-pub} model.feature_up=False model.cls_token_lambda=0 model.ignore_residual=False" ;;
    *) return 1 ;;
  esac
}

echo "######## 0 self-tests  $(date)"
python scripts/test_label_value.py | tail -n 1 | grep -q 'LABEL-VALUE-SELFTEST PASS' || die "label_value self-test failed"
python scripts/test_fair_eval.py > "$LOG/test_fair_eval.log" 2>&1 || die "fair_eval self-test failed ($LOG/test_fair_eval.log)"

# ======================================================================== Part A
if [[ ",$PARTS," == *",A,"* ]]; then
  mkdir -p results/fair_b50
  declare -A TAU=([loveda]=0.8 [potsdam]=0.1)
  declare -A SPLIT=([loveda]="--group-block 100" [potsdam]="--group-re ^(\d+_\d+)_")
  for ds in loveda potsdam; do
    echo; echo "######## A  $ds  ConInfer at batch 50  $(date)"
    J=results/fair_b50/${ds}_ConInfer-b50.json; [ -f "$J" ] && { echo "   $J exists, skipped"; continue; }
    CFG=$(pick "$ds") || exit 1
    C=$O/coninfer_${ds}_b50; L=$LOG/${ds}_cache.log
    if ! grep -q ALL_DONE "$L" 2>/dev/null; then
      run() { (cd "$CONINFER" && python "$REPO/scripts/coninfer_cache.py" --config "$CFG" --cache-full --cache-stride 2 \
                 --out "$C/cache" --work-dir "$C/work" "$@" --cfg-options test_dataloader.batch_size=50) > "$L" 2>&1; }
      echo "   $CFG, batch_size=50  $(date +%H:%M)"
      run
      if ! grep -q ALL_DONE "$L" && grep -qi "out of memory" "$L"; then   # the pre-declared fallback, OOM only
        echo "   CUDA out of memory at batch 50: re-running with the encoder in chunks of 8 (GMM still over all 50)"
        rm -rf "${C:?}/cache"; CONINFER_CHUNK=8 run --extra-module "$REPO/configs/fair/coninfer_chunk.py"
      fi
      grep -q ALL_DONE "$L" || { echo "   !! $ds cache failed:"; tail -n 8 "$L"; continue; }
    fi
    grep -q "cache does NOT describe" "$L" && { echo "   !! A0: rule check failed for $ds"; continue; }
    EV=$(grep -aoE "mIoU: [0-9.]+" "$L" | tail -n 1 | awk '{print $2}')
    echo "   eval.py mIoU at batch 50: $EV  (batch 8: $( [ $ds = loveda ] && echo 36.99 || echo 47.32 ); published LoveDA 39.33)"
    set -f; read -ra sp <<< "${SPLIT[$ds]}"; set +f
    python scripts/fair_eval.py --cache "$C/cache" --name ConInfer-b50 --dataset "$ds" --grid-stride 2 \
      --tau "${TAU[$ds]}" --expect "$EV" "${sp[@]}" --json "$J" > "$LOG/fair_${ds}.log" 2>&1 \
      || { echo "   !! fair_eval failed:"; tail -n 8 "$LOG/fair_${ds}.log"; continue; }
    grep -E "^FAIR|gate:" "$LOG/fair_${ds}.log" | sed 's/^/   /'
    rm -rf "${C:?}/work"
  done
fi

# ======================================================================== Part B
if [[ ",$PARTS," == *",B,"* ]]; then
  echo; echo "######## B  LoveDA train-split calibration caches  $(date)"
  read EV_IMG EV_ANN < <(paths cfg_loveda.py)
  TR_IMG=${LOVEDA_TR_IMG:-${EV_IMG/\/val/\/train}}; TR_ANN=${LOVEDA_TR_ANN:-${EV_ANN/\/val/\/train}}
  for p in "$TR_IMG" "$TR_ANN"; do [ -d "$p" ] || die "LoveDA train dir $p missing (set LOVEDA_TR_IMG / LOVEDA_TR_ANN)"; done
  NI=$(ls "$TR_IMG" | wc -l); NA=$(ls "$TR_ANN" | wc -l)
  echo "   train tiles: $TR_IMG ($NI) | $TR_ANN ($NA)"
  [ "$NI" = 2522 ] && [ "$NA" = 2522 ] || die "expected 2522 LoveDA train images and labels"
  TS=$O/loveda_trainsplit; mkdir -p "$TS"
  for m in MaskCLIP-pub SCLIP-pub GEM-pub ClearCLIP NACLIP SegEarth-OV; do
    d=$TS/$m; L=$LOG/train_$m.log
    if [ -d "$d/cache" ] && grep -q ALL_DONE "$L" 2>/dev/null; then echo "   $m: done"; continue; fi
    ov=$(clip_overrides "$m")
    echo "   $m (hist-only, grid 2)  $(date +%H:%M)"
    (cd "$SEGOV" && python "$REPO/scripts/coninfer_cache.py" --config configs/cfg_loveda.py --hist-only --cache-stride 2 \
        --out "$d/cache" --work-dir "$d/work" --cfg-options test_dataloader.dataset.data_root= \
        test_dataloader.dataset.data_prefix.img_path="$TR_IMG" test_dataloader.dataset.data_prefix.seg_map_path="$TR_ANN" $ov) \
        > "$L" 2>&1
    grep -q ALL_DONE "$L" || die "$m train cache failed ($L)"
    grep -q "cache does NOT describe" "$L" && die "$m: rule check failed"
    grep -aoE "mIoU: [0-9.]+" "$L" | tail -n 1 | sed "s/^/   $m train eval.py /"
    rm -rf "${d:?}/work"
  done
  d=$TS/ConInfer; L=$LOG/train_ConInfer.log
  if ! { [ -d "$d/cache" ] && grep -q ALL_DONE "$L" 2>/dev/null; }; then
    CFG=$(pick loveda) || exit 1
    echo "   ConInfer (hist-only, grid 2, batch 8 as its val record)  $(date +%H:%M)"
    (cd "$CONINFER" && python "$REPO/scripts/coninfer_cache.py" --config "$CFG" --hist-only --cache-stride 2 \
        --out "$d/cache" --work-dir "$d/work" --cfg-options test_dataloader.dataset.data_root= \
        test_dataloader.dataset.data_prefix.img_path="$TR_IMG" test_dataloader.dataset.data_prefix.seg_map_path="$TR_ANN") \
        > "$L" 2>&1
    grep -q ALL_DONE "$L" || die "ConInfer train cache failed ($L)"
    grep -q "cache does NOT describe" "$L" && die "ConInfer: rule check failed"
    grep -aoE "mIoU: [0-9.]+" "$L" | tail -n 1 | sed "s/^/   ConInfer train eval.py /"
    rm -rf "${d:?}/work"
  else echo "   ConInfer: done"; fi
  d=$TS/SegEarth-OV3; L=$LOG/train_SegEarth-OV3.log; LS=$LOG/train_SegEarth-OV3_stride.log
  NC=$(ls "$d/cache"/*.npz 2>/dev/null | wc -l)
  if [ "$NC" = 2522 ] && ls "$d"/*.md >/dev/null 2>&1; then
    echo "   SegEarth-OV3: cache complete ($NC tiles), inference not repeated"
  else
    echo "   SegEarth-OV3 ((conf, pred), stride 2, segov3 env, read-only)  $(date +%H:%M)"
    act segov3 || die "no segov3 env"
    (cd "$SEG3" && python "$REPO/scripts/measure_discard_rate.py" --config configs/cfg_loveda.py --tau 0.5 \
        --img-dir "$TR_IMG" --ann-dir "$TR_ANN" --out "$d" --cache-dir "$d/cache" --cache-stride 2) > "$L" 2>&1
    act coninfer || die "no coninfer env"
    NC=$(ls "$d/cache"/*.npz 2>/dev/null | wc -l)
    [ "$NC" = 2522 ] || { tail -n 20 "$L"; die "SegEarth-OV3 train cache failed: $NC of 2522 tiles ($L)"; }
  fi
  python scripts/set_cache_stride.py --cache "$d/cache" --ann "$TR_ANN" > "$LS" 2>&1 \
    || { cat "$LS"; die "SegEarth-OV3: stride check failed ($LS)"; }
  sed 's/^/   /' "$LS"
  grep -h "mIoU recomputed\|discarded to background" "$d"/*.md 2>/dev/null | sed 's/^/   SegEarth-OV3 train /'
  echo "   (descriptive: WEEK3 §9b recorded LoveDA train discard 14.54%)"

  echo; echo "######## B  LoveDA prices with train-split calibration  $(date)"
  mkdir -p results/loveda_trainsplit
  J=results/loveda_trainsplit/loveda.json
  [ -f "$J" ] || python scripts/label_value.py run --dataset loveda --fair-json 'results/fair/loveda_*.json' \
      --alt-root ~/outputs/resolve_hist --cal-split "$TS/{name}/cache" --boot 400 --scene-block 100 --json "$J" \
      > "$LOG/label_value.log" 2>&1 || { tail -n 15 "$LOG/label_value.log"; die "label_value failed"; }
  tail -n 25 "$LOG/label_value.log"
fi

echo; echo "######## score, commit, push  $(date)"
python scripts/b50_trainsplit_score.py --b50-log-dir "$LOG" --md results/b50_trainsplit/SCORECARD.md || die "scoring failed"
mkdir -p results/b50_trainsplit/logs
cp "$LOG"/*.log results/b50_trainsplit/logs/ 2>/dev/null
git add results/fair_b50 results/loveda_trainsplit results/b50_trainsplit 2>/dev/null
git commit -qm "Score ConInfer batch 50 and LoveDA train-split prices (prereg/predict_coninfer_b50_loveda_trainsplit.md)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" \
  && git push -q || echo "!! commit/push failed: push by hand"
echo ALL_DONE
