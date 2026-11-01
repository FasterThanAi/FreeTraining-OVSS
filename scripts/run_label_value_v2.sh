#!/usr/bin/env bash
# Label value on Vaihingen and UAVid (prereg/predict_label_value_v2.md). GPU ~1-2 h, then CPU scoring.
# Re-caches, HISTOGRAM-ONLY (~40 KB/tile), every CLIP cache the steps need that is no longer on disk — val and the
# train calibration split — with the exact config, overrides and grid of run_fair_eval.sh. Run in `coninfer`:
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_label_value_v2.sh > ~/logs/label_value_v2.log 2>&1 &
#   grep -aE "^(LEV|LABEL_VALUE)|re-cach|!!|DONE|STOPPED" ~/logs/label_value_v2.log
#
# Resumable: a re-cache whose log says ALL_DONE is reused. Nothing recorded is touched or deleted.
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd); ALT=~/outputs/resolve_hist; RES=results/label_value; mkdir -p "$ALT" "$RES" ~/logs
SEG3=~/SegEarth-OV-3; SEGOV=${SEGOV:-~/SegEarth-OV}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}; UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
die() { echo "!! $*"; echo "STOPPED — not done"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = coninfer ] || die "activate the coninfer env first; never run this in segov3"
[ -f "$SEGOV/segearth_segmentor.py" ] || die "upstream SegEarth-OV clone not found at $SEGOV (set SEGOV=...)"
echo "######## self-tests  $(date)"
python scripts/test_resolve.py > ~/logs/lv2_test_resolve.log 2>&1 || die "hist-only equivalence test failed (~/logs/lv2_test_resolve.log)"
python scripts/test_label_value.py | tail -n 1 | grep -q PASS || die "label_value self-test failed"
echo "   both PASS"

paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])), os.path.abspath(os.path.join(r, d.data_prefix['seg_map_path'])))
PY
); }
declare -A CLIP_CFG=([vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py)
declare -A GRID=([vaihingen]=2 [uavid]=4)
clip_overrides() {
  case "$1" in
    SegEarth-OV) echo "" ;;
    MaskCLIP|SCLIP|GEM|ClearCLIP|NACLIP) echo "model.model_type=$1 model.feature_up=False model.cls_token_lambda=0" ;;
    MaskCLIP-pub|SCLIP-pub|GEM-pub) echo "model.model_type=${1%-pub} model.feature_up=False model.cls_token_lambda=0 model.ignore_residual=False" ;;
    *) return 1 ;;
  esac
}
done_log() { [ -f "$1" ] && tail -n 3 "$1" | grep -q ALL_DONE; }
recache() {   # ds method split img ann dest
  local ds=$1 m=$2 sp=$3 img=$4 ann=$5 d=$6 ov
  ov=$(clip_overrides "$m") || return 0
  if [ -d "$d/cache" ] && done_log "$d.log"; then echo "   $m $sp: re-cache done"; return 0; fi
  echo "   re-caching $m $sp (hist-only, grid ${GRID[$ds]})  $(date +%H:%M)"
  (cd "$SEGOV" && python "$REPO/scripts/coninfer_cache.py" --config "configs/${CLIP_CFG[$ds]}" \
      --hist-only --cache-stride "${GRID[$ds]}" --out "$d/cache" --work-dir "$d/work" \
      --cfg-options test_dataloader.dataset.data_root= test_dataloader.dataset.data_prefix.img_path="$img" \
                    test_dataloader.dataset.data_prefix.seg_map_path="$ann" $ov) > "$d.log" 2>&1
  rm -rf "${d:?}/work"
  done_log "$d.log" || { echo "   !! $m $sp failed:"; tail -n 6 "$d.log"; return 1; }
  grep -q "cache does NOT describe" "$d.log" && { echo "   !! $m $sp rule check failed; discarded"; rm -rf "${d:?}/cache"; return 1; }
  echo "   $m $sp: $(ls "$d/cache" | grep -c npz) tiles"
}

for ds in vaihingen uavid; do
  echo; echo "######## $ds  $(date)   free disk: $(df -h ~ | awk 'NR==2{print $4}')"
  case $ds in
    vaihingen) read VI VA < <(paths cfg_vaihingen.py); TI=${VI/\/val/\/train}; TA=${VA/\/val/\/train} ;;
    uavid)     VI=$UAVID_ROOT/img_dir/val; VA=$UAVID_ROOT/ann_dir/val; TI=$UAVID_REAL/img; TA=$UAVID_REAL/ann ;;
  esac
  for p in "$VI" "$VA" "$TI" "$TA"; do [ -d "$p" ] || { echo "!! $p missing; $ds skipped (set UAVID_ROOT / UAVID_REAL)"; continue 2; }; done
  echo "   val $VI ($(ls "$VI" | wc -l))   train $TI ($(ls "$TI" | wc -l))"
  for j in results/fair/${ds}_*.json; do
    read m vc tc < <(python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['name'], d['cache'], d['cal_cache'])" "$j")
    clip_overrides "$m" >/dev/null || continue
    case $m in MaskCLIP|SCLIP|GEM) [ -f "results/fair/${ds}_${m}-pub.json" ] && continue ;; esac   # the step list uses -pub
    [ -d "${vc/#\~/$HOME}" ] || recache "$ds" "$m" val "$VI" "$VA" "$ALT/${ds}_${m}" || continue
    [ -d "${tc/#\~/$HOME}" ] || recache "$ds" "$m" train "$TI" "$TA" "$ALT/${ds}_${m}_train" || continue
  done
  echo "   scoring $ds  $(date +%H:%M)"
  python scripts/label_value.py run --dataset "$ds" --fair-json "results/fair/${ds}_*.json" --alt-root "$ALT" \
      --json "$RES/$ds.json" > ~/logs/label_value_$ds.log 2>&1 \
    || { tail -n 15 ~/logs/label_value_$ds.log; echo "!! $ds scoring failed"; continue; }
  grep -aE "^(LEV|LABEL_VALUE)|absent|V1" ~/logs/label_value_$ds.log
done
echo; echo "######## score  $(date)"
python scripts/label_value.py score --dir "$RES" --md "$RES/SCORECARD.md" | tail -n 9
git add "$RES" && git commit -q -m "Label value v2 (Vaihingen, UAVid): results (prereg/predict_label_value_v2.md)" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." || echo "⛔ push failed: run  git push"
nf=$(grep -c '^!!' ~/logs/label_value_v2.log 2>/dev/null || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  $nf step(s) failed: see the !! lines"
echo DONE
