#!/usr/bin/env bash
# Never-labelled classes across partitions and executions (prereg/predict_held_partitions.md, WP HELD). GPU, segov3.
#   Runs from the worktree ~/fable-geo. 0 checks  1 smoke (partition 0, offset 2000, 2 tiles)  2 partitions 0, 1, 2 x
#   offsets 0, 1000, 2000 (except the recorded 1/0) x FT, LR x datasets, draw 0  3 card (merged by hand). Budget 45 h.
#   nohup bash scripts/run_held.sh > ~/logs/held.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
OH=$HOME/fable_outputs/held
RES=$REPO/results/held
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-45}
XL="$REPO/scripts/sam3ft_lora.py"
XF="$REPO/scripts/sam3ft_fuse.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000|iter [0-9]+/2000"
die() { echo "!! $*"; echo "HELD_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for the seed, ConceptBank, FSS-control and geography runners, then for GPU jobs above 1 GB  $(date)"
while pgrep -f "run_[s]eeds3|run_[c]b_equal|run_[f]ss_controls|run_[g]eo_sampling" > /dev/null; do sleep 120; done
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 self-tests, records, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = tgrs-geo ] || die "not in the tgrs-geo worktree"
git -C "$HOME/fable-ovss" show fable/research:prereg/predict_held_partitions.md > /dev/null || die "pre-registration not on fable/research"
for ds in $ONLY; do for f in sam3ft_anchor25 sam3ft_lora; do
  [ -f "$HOME/fable_outputs/$f/Y_FT_${ds}_d0.npz" ] || die "missing record $f $ds"; done; done
mkdir -p "$OH/logs" "$RES"
for t in held_card:HELD-CARD-SELFTEST sam3ft_anchor25:SAM3FT-ANCHOR25-SELFTEST prompt_stageb:PROMPT-STAGEB-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3ft_fuse:SAM3FT-FUSE-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$OH/logs/selftest_$m.txt" 2>&1; tail -n 1 "$OH/logs/selftest_$m.txt" | grep -q "$k PASS" \
    || { tail -n 20 "$OH/logs/selftest_$m.txt"; die "self-test $m failed"; }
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
XA="$REPO/scripts/sam3ft_anchor25.py"
run() {   # name, done-marker, command...
  local name=$1 mark=$2; shift 2
  local l; l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $name"
  echo "#### $name  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$OH/logs/run_${name}.txt" | grep --line-buffered -E "G-|DONE|⛔|partition"
  tail -n 1 "$OH/logs/run_${name}.txt" | grep -q "$mark" || die "$name stopped or budget reached (see $OH/logs/run_${name}.txt)"
}
first=$(echo $ONLY | awk '{print $1}')

echo "######## 1 smoke (partition 0, offset 2000, 2 tiles, $first)  $(date)"
rm -rf "$OH/smoke"; mkdir -p "$OH/smoke"
SB_UNSEEN_PART=0 SAM3FT_SEED_OFFSET=2000 python "$XA" run --arm FT $(args "$first") --out "$OH/smoke" --draws 0 --limit 2 2>&1 \
  | grep -vE "$FILT" | grep -E "partition|G-|⛔" | head -n 6
grep -q "(partition 0)" "$OH/smoke/a25_FT_${first}.txt" || die "smoke: partition 0 not used"
grep -q "seed offset 2000" "$OH/smoke/a25_FT_${first}.txt" || die "smoke: seed offset not used"
rm -rf "$OH/smoke"

echo "######## 2 runs  $(date)"
for p in 0 1 2; do for off in 0 1000 2000; do
  [ "$p" = 1 ] && [ "$off" = 0 ] && continue
  for ds in $ONLY; do
    run "ft_p${p}_o${off}_${ds}" "ANCHOR25 FT $ds DONE" env SB_UNSEEN_PART=$p SAM3FT_SEED_OFFSET=$off \
      python "$XA" run --arm FT $(args "$ds") --out "$OH/ft_p${p}_o${off}" --draws 0
    run "lr_p${p}_o${off}_${ds}" "ANCHOR25 FT $ds DONE" env SB_UNSEEN_PART=$p SAM3FT_SEED_OFFSET=$off \
      python "$XL" run-u25 $(args "$ds") --out "$OH/lr_p${p}_o${off}" --draws 0
    grep -q "(partition $p)" "$OH/logs/run_ft_p${p}_o${off}_${ds}.txt" || die "ft p$p o$off $ds: wrong partition"
    grep -q "(partition $p)" "$OH/logs/run_lr_p${p}_o${off}_${ds}.txt" || die "lr p$p o$off $ds: wrong partition"
  done
done; done

echo "######## 3 card  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/held_card.py card --md "$RES/SCORECARD.md" --json "$RES/held.json" > "$OH/card.txt" 2>&1 || { tail -n 20 "$OH/card.txt"; die "card failed"; }
grep -E "^\| Q[0-9]" "$RES/SCORECARD.md"
echo "HELD_DONE  $(date)"
