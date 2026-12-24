#!/usr/bin/env bash
# Concentrated vs dispersed labelled tiles, Vaihingen (prereg/predict_geo_sampling.md, WP GEO). GPU, segov3.
#   Runs from the worktree ~/fable-geo (code built during the queue's freeze). 0 checks  1 smoke (override, 2 tiles)
#   2 per selection: FT, LR, FS (networks only)  3 card (no commit: results are merged into fable/research by hand).
#   Budget 14 h. nohup bash scripts/run_geo_sampling.sh > ~/logs/geo.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
OG=$HOME/fable_outputs/geo
RES=$REPO/results/geo
ONLY=vaihingen
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-14}
XL="$REPO/scripts/sam3ft_lora.py"
XF="$REPO/scripts/sam3ft_fuse.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000|iter [0-9]+/2000"
die() { echo "!! $*"; echo "GEO_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for the seed, ConceptBank and FSS-control runners, then for GPU jobs above 1 GB  $(date)"
while pgrep -f "run_[s]eeds3|run_[c]b_equal|run_[f]ss_controls" > /dev/null; do sleep 120; done
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 self-tests, records, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = tgrs-geo ] || die "not in the tgrs-geo worktree"
git -C "$HOME/fable-ovss" show fable/research:prereg/predict_geo_sampling.md > /dev/null || die "pre-registration not on fable/research"
[ -f "$OG/selections.json" ] || die "no selections (geo_sampling.py select)"
for k in $(python -c "import json; print(' '.join(json.load(open('$OG/selections.json'))))"); do
  [ -f "$OG/PC_$k.npz" ] || die "P_C missing for $k (geo_sampling.py tuned)"; done
mkdir -p "$OG/logs" "$RES"
for t in geo_sampling:GEO-SAMPLING-SELFTEST prompt_stageb:PROMPT-STAGEB-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3ft_fuse:SAM3FT-FUSE-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$OG/logs/selftest_$m.txt" 2>&1; tail -n 1 "$OG/logs/selftest_$m.txt" | grep -q "$k PASS" \
    || { tail -n 20 "$OG/logs/selftest_$m.txt"; die "self-test $m failed"; }
  echo "  $m self-test PASS"
done
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$HOME/fable_outputs/sam3ft_lora/F_${ds}_d${d}_L25.npz" ] || die "missing LR record $ds d$d"
  [ -f "$HOME/fable_outputs/sam3ft/F_${ds}_d${d}_n25.npz" ] || die "missing FT record $ds d$d"
  for f in FTS FTES; do [ -f "$HOME/fable_outputs/sam3ft/${f}_${ds}_d${d}_n25.npz" ] || die "missing $f record $ds d$d"; done
done; done
W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))") || die "no MiT-B2 weights"
[ -f "$W" ] || die "no MiT-B2 weights at $W"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9); [ "$free" -ge 5 ] || die "only ${free} GB free"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
paths() { python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])))
PY
}
declare -A EV CAL
for ds in $ONLY; do
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
done
args() { echo "--dataset $1 --config configs/${CFG[$1]} --img-ev ${EV[$1]} --img-cal ${CAL[$1]}"; }
XT="$REPO/scripts/sam3_finetune.py"
run() {   # name, done-marker, command...
  local name=$1 mark=$2; shift 2
  local l; l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $name"
  echo "#### $name  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$OG/logs/run_${name}.txt" | grep --line-buffered -E "G-|DONE|⛔|FT_B|FSr"
  tail -n 1 "$OG/logs/run_${name}.txt" | grep -q "$mark" || die "$name stopped or budget reached (see $OG/logs/run_${name}.txt)"
}
SELS=$(python -c "import json; print(' '.join(json.load(open('$OG/selections.json'))))")
first=$(echo $SELS | awk '{print $1}')

echo "######## 1 smoke (override, 2 tiles, $first)  $(date)"
rm -rf "$OG/smoke"; mkdir -p "$OG/smoke"
SB_SUBSET_FILE="$OG/subsets/$first.json" python "$XT" train $(args vaihingen) --out "$OG/smoke/ft" --units n25 --draws 0 --limit 2 2>&1 | grep -vE "$FILT" | grep -E "G-sub|G-override|n25:|⛔" | head -n 4
grep -q "G-sub not applicable" "$OG/smoke/ft/log_vaihingen.txt" || die "smoke: the override was not used by the fine-tune"
SB_SUBSET_FILE="$OG/subsets/$first.json" SAM3FT_FUSE_FS_ONLY=1 SAM3FT_STU_SHARE=geo_smoke python "$XF" run $(args vaihingen) --out "$OG/smoke/fs" \
  --unit n25 --draws 0 --limit 2 --student-weights "$W" 2>&1 | grep -vE "$FILT" | grep -E "G-|FSr|smoke ok|⛔" | head -n 6
grep -rq "smoke ok" "$OG/smoke/fs" || die "smoke: networks-only fusion failed"
rm -rf "$OG/smoke"

echo "######## 2 runs  $(date)"
for k in $SELS; do
  O="$OG/$k"; export SB_SUBSET_FILE="$OG/subsets/$k.json"
  run "${k}_ft" "TRAIN vaihingen n25 DONE" python "$XT" train $(args vaihingen) --out "$O/ft" --units n25 --draws 0
  run "${k}_lr" "TRAIN vaihingen L25 DONE" python "$XL" run-n25 $(args vaihingen) --out "$O/lr" --units L25 --draws 0
  run "${k}_fs" "FUSE vaihingen DONE" env SAM3FT_FUSE_FS_ONLY=1 SAM3FT_STU_SHARE="geo_$k" python "$XF" run $(args vaihingen) \
    --out "$O/fs" --unit n25 --draws 0 --student-weights "$W"
  rm -f "$O"/fs/tmp_fuse/*.pt
  grep -q "G-sub not applicable" "$OG/logs/run_${k}_ft.txt" || die "$k: the fine-tune did not use the override"
  unset SB_SUBSET_FILE
done

echo "######## 3 card  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/geo_sampling.py card --out "$OG" --md "$RES/SCORECARD.md" --json "$RES/geo.json" > "$OG/card.txt" 2>&1 || { tail -n 20 "$OG/card.txt"; die "card failed"; }
grep -E "^\| G[0-9]" "$RES/SCORECARD.md"
echo "GEO_DONE  $(date)"
