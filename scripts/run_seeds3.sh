#!/usr/bin/env bash
# Seed-aware 25-tile comparison (prereg/predict_seeds3.md, WP SEED of docs/TGRS_PLAN.md). GPU, segov3.
#   0 checks  1 smoke (both offsets)  2 seeds 2, 3 x draws 0-2 x datasets: FT, LR, FTS (+FS), FTES  3 card, commit, push.
#   Budget 90 h GPU. nohup bash scripts/run_seeds3.sh > ~/logs/seeds3.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
OSD=$HOME/fable_outputs/seeds
RES=$REPO/results/seeds3
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-90}
XL="$REPO/scripts/sam3ft_lora.py"
XF="$REPO/scripts/sam3ft_fuse.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000|iter [0-9]+/2000"
die() { echo "!! $*"; echo "SEEDS3_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for the pair-isolation runner, then for GPU jobs above 1 GB  $(date)"
while pgrep -f "run_[p]air_iso" > /dev/null; do sleep 60; done
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 self-tests, records, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_seeds3.md; do [ -f "$f" ] || die "missing $f"; done
mkdir -p "$OSD/s2" "$OSD/s3" "$RES"
for t in seeds_card:SEEDS-CARD-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3ft_fuse:SAM3FT-FUSE-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$OSD/selftest_$m.txt" 2>&1; tail -n 1 "$OSD/selftest_$m.txt" | grep -q "$k PASS" \
    || { tail -n 20 "$OSD/selftest_$m.txt"; die "self-test $m failed"; }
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
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$OSD/run_${name}.txt" | grep --line-buffered -E "G-|DONE|⛔|FT_B|n25:|FTS "
  tail -n 1 "$OSD/run_${name}.txt" | grep -q "$mark" || die "$name stopped or budget reached (see $OSD/run_${name}.txt)"
}

echo "######## 1 smoke (seed 3 offsets, 2 tiles)  $(date)"
rm -rf "$OSD/smoke"; mkdir -p "$OSD/smoke"
SAM3FT_SEED_OFFSET=2000 python "$XT" train $(args potsdam) --out "$OSD/smoke" --units n25 --draws 0 --limit 2 2>&1 | grep -vE "$FILT" | tail -n 4
SAM3FT_SEED_OFFSET=2000 SAM3FT_STU_SEED_OFFSET=2000 SAM3FT_STU_SHARE=shared python "$XF" run $(args potsdam) --out "$OSD/smoke" --unit n25 \
  --draws 0 --limit 2 --student-weights "$W" 2>&1 | grep -vE "$FILT" | tail -n 6
want=$(cd "$REPO" && python -c "import sys; sys.path.insert(0,'scripts'); import prompt_stagec as sc; print(sc.student_seed(0, 25, 'a') + 2000)")
grep -rhE "student a: .* seed $want," "$OSD/smoke" | head -n 1 | grep -q . || die "smoke: student a not trained with seed $want (recorded + 2000)"
echo "  smoke: student a seed $want = recorded + 2000 ✅"
grep -rq "G-rep' not applicable" "$OSD/smoke" || echo "  (smoke has no G-rep' line: limit mode skips it)"
rm -rf "$OSD/smoke/tmp_fuse"

echo "######## 2 runs  $(date)"
for s in 2 3; do
  OFF=$(( (s - 1) * 1000 )); O="$OSD/s$s"
  for d in 0 1 2; do
    for ds in $ONLY; do
      run "s${s}_d${d}_${ds}_ft" "TRAIN $ds n25 DONE" env SAM3FT_SEED_OFFSET=$OFF python "$XT" train $(args "$ds") --out "$O" --units n25 --draws $d
      if [ "$s" = 2 ] && [ "$d" = 0 ] && [ -f "$HOME/fable_outputs/seed2/F_${ds}_d0_L25.npz" ]; then
        cp "$HOME/fable_outputs/seed2/F_${ds}_d0_L25.npz" "$O/" && echo "  LR s2 d0 $ds: group B's run (offset 1000) reused"
      else
        run "s${s}_d${d}_${ds}_lr" "TRAIN $ds L25 DONE" env SAM3FT_SEED_OFFSET=$OFF python "$XL" run-n25 $(args "$ds") --out "$O" --units L25 --draws $d
      fi
      run "s${s}_d${d}_${ds}_fts" "FUSE $ds DONE" env SAM3FT_SEED_OFFSET=$OFF SAM3FT_STU_SEED_OFFSET=$OFF SAM3FT_STU_SHARE=shared \
        python "$XF" run $(args "$ds") --out "$O" --unit n25 --draws $d --student-weights "$W"
      run "s${s}_d${d}_${ds}_ftes" "FTES $ds DONE" env SAM3FT_SEED_OFFSET=$OFF SAM3FT_STU_SEED_OFFSET=$OFF SAM3FT_STU_SHARE=shared \
        python "$XF" run $(args "$ds") --out "$O" --unit E25 --draws $d --student-weights "$W"
      rm -f "$O"/tmp_fuse/stu_shared_"${ds}"_d"${d}"_*.pt
      free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9); [ "$free" -ge 3 ] || die "only ${free} GB free"
    done
  done
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/seeds_card.py card --md "$RES/SCORECARD.md" --json "$RES/seeds3.json" > "$OSD/card.txt" 2>&1 || { tail -n 20 "$OSD/card.txt"; die "card failed"; }
grep -E "^\| E[0-9]" "$RES/SCORECARD.md"
for f in "$OSD"/run_*.txt; do grep -hE "G-|⛔|student" "$f" > "$RES/$(basename "$f")" 2>/dev/null || true; done
cp "$HOME/logs/seeds3.log" "$RES/seeds3_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Seed-aware 25-tile comparison: runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SEEDS3_DONE  $(date)"
