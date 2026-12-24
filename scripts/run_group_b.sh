#!/usr/bin/env bash
# Review-response GPU runs (group B; user-approved 12 Dec), queued after the LoRA-mix runner. GPU, segov3.
#   B1 matched-layer control (prereg/predict_lora_place.md): LoRA on the fine-tune's layers only, 25 tiles, draws 0-2
#   B2 second training seed (prereg/predict_seed2.md): LR, FTS, FTES at draw 0, seed + 1000, shared small networks
#   then the card (scripts/group_b.py), commit, push. Budget: 22 h of GPU time from when the GPU is free.
#   nohup bash scripts/run_group_b.sh > ~/logs/group_b.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
OP=$HOME/fable_outputs/lora_place
OS=$HOME/fable_outputs/seed2
RES=$REPO/results/group_b
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-22}
XL="$REPO/scripts/sam3ft_lora.py"
XF="$REPO/scripts/sam3ft_fuse.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000|iter [0-9]+/2000"
die() { echo "!! $*"; echo "GROUP_B_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for the LoRA-mix runner, then for GPU jobs above 1 GB  $(date)"
while pgrep -f "run_[l]ora_mix" > /dev/null; do sleep 60; done
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 self-tests, records, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_lora_place.md prereg/predict_seed2.md; do [ -f "$f" ] || die "missing $f"; done
mkdir -p "$OP" "$OS" "$RES"
for t in group_b:GROUP-B-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3ft_fuse:SAM3FT-FUSE-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$OP/selftest_$m.txt" 2>&1; tail -n 1 "$OP/selftest_$m.txt" | grep -q "$k PASS" \
    || { tail -n 20 "$OP/selftest_$m.txt"; die "self-test $m failed"; }
  echo "  $m self-test PASS"
done
for ds in $ONLY; do for d in 0 1 2; do
  [ -f "$HOME/fable_outputs/sam3ft_lora/F_${ds}_d${d}_L25.npz" ] || die "missing LR record $ds d$d"
  [ -f "$HOME/fable_outputs/sam3ft/F_${ds}_d${d}_n25.npz" ] || die "missing FT record $ds d$d"
done; [ -f "$HOME/fable_outputs/sam3ft/FTES_${ds}_d0_n25.npz" ] || die "missing FTES record $ds"; done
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
run() {   # name, done-marker, command...
  local name=$1 mark=$2; shift 2
  local l; l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $name"
  echo "#### $name  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$RES/run_${name}.txt" | grep --line-buffered -E "G-|DONE|⛔|FT_B|n25:"
  tail -n 1 "$RES/run_${name}.txt" | grep -q "$mark" || die "$name stopped or budget reached (see $RES/run_${name}.txt)"
}

echo "######## 1 smoke (placement, seed offset, shared networks)  $(date)"
rm -rf "$OP/smoke" "$OS/smoke"; mkdir -p "$OP/smoke" "$OS/smoke"
LORA_PLACE=after python "$XL" run-n25 $(args potsdam) --out "$OP/smoke" --units L25 --draws 0 --limit 2 2>&1 | grep -vE "$FILT" | tail -n 6
grep -q "smoke:" "$OP/smoke/log_potsdam.txt" || die "placement smoke failed"
grep -q "trunk 0 of 0" "$OP/smoke/log_potsdam.txt" || die "placement smoke: trunk adapters present"
SAM3FT_SEED_OFFSET=1000 SAM3FT_STU_SHARE=shared python "$XF" run $(args potsdam) --out "$OS/smoke" --unit n25 --draws 0 --limit 2 \
  --student-weights "$W" 2>&1 | grep -vE "$FILT" | tail -n 6
grep -q "smoke ok" "$OS/smoke/fuse_potsdam.txt" || die "seed-2 fused smoke failed"

echo "######## 2 B1 matched-layer control  $(date)"
for ds in $ONLY; do
  run "place_${ds}" "TRAIN $ds L25 DONE" env LORA_PLACE=after python "$XL" run-n25 $(args "$ds") --out "$OP" --units L25
done

echo "######## 3 B2 second seed, draw 0  $(date)"
for ds in $ONLY; do
  run "seed_lr_${ds}"   "TRAIN $ds L25 DONE" env SAM3FT_SEED_OFFSET=1000 python "$XL" run-n25 $(args "$ds") --out "$OS" --units L25 --draws 0
  run "seed_fts_${ds}"  "FUSE $ds DONE" env SAM3FT_SEED_OFFSET=1000 SAM3FT_STU_SHARE=shared python "$XF" run $(args "$ds") --out "$OS" --unit n25 --draws 0 --student-weights "$W"
  run "seed_ftes_${ds}" "FTES $ds DONE" env SAM3FT_SEED_OFFSET=1000 SAM3FT_STU_SHARE=shared python "$XF" run $(args "$ds") --out "$OS" --unit E25 --draws 0 --student-weights "$W"
done

echo "######## 4 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/group_b.py card --place "$OP" --seed "$OS" --md "$RES/SCORECARD.md" --json "$RES/group_b.json" > "$RES/card.txt" 2>&1 \
  || { tail -n 20 "$RES/card.txt"; die "card failed"; }
grep -E "^\| [PS][0-9]" "$RES/SCORECARD.md"
cp "$HOME/logs/group_b.log" "$RES/group_b_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Review-response runs (matched-layer control, second seed): scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "GROUP_B_DONE  $(date)"
