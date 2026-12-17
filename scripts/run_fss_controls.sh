#!/usr/bin/env bash
# FSS-SAM3 geometry controls (prereg/predict_fss_controls.md, F1-F3; WP FSS of docs/TGRS_PLAN.md). GPU, segov3.
# Queued after the ConceptBank runner. 0 checks; 1 smoke (2 tiles, each mode); 2 small (draws 0-2), empty (draw 0); 3 card.
#   nohup bash scripts/run_fss_controls.sh > ~/logs/fss_controls.log 2>&1 &
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
REC=$HOME/fable_outputs/sam3ft
O=$HOME/fable_outputs/fss_controls
PCD=$HOME/outputs/promptc
RES=$REPO/results/fss_controls
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-16}
X="$REPO/scripts/fss_sam3.py"
die() { echo "!! $*"; echo "FSS_CONTROLS_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded"

echo "######## waiting for the seed and ConceptBank runners, then for GPU jobs above 1 GB  $(date)"
while pgrep -f "run_[s]eeds3|run_[c]b_equal" > /dev/null; do sleep 120; done
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 self-test, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
[ -f prereg/predict_fss_controls.md ] || die "pre-registration missing"
grep -q "predict_fss_controls" docs/DECISIONS.md || die "DECISIONS row missing"
mkdir -p "$O" "$RES"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'FSS-SAM3-SELFTEST PASS' \
  || { cat "$O/selftest.txt"; die "self-test failed"; }
python scripts/fss_controls.py selftest > "$O/selftest_card.txt" 2>&1; tail -n 1 "$O/selftest_card.txt" | grep -q 'FSS-CONTROLS-SELFTEST PASS' \
  || { cat "$O/selftest_card.txt"; die "card self-test failed"; }
for ds in $ONLY; do for d in 0 1 2; do
  for f in "$REC/F_${ds}_d${d}_n25.npz" "$PCD/C_${ds}_d${d}_n25.npz" "$HOME/outputs/promptb/pub_${ds}_d${d}.npz" \
           "$HOME/fable_outputs/fss_sam3/FSS_${ds}_d${d}.npz"; do
    [ -f "$f" ] || die "missing $f"; done
done; done
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free"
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

echo "######## 1 smoke (2 tiles, each mode)  $(date)"
first=$(echo $ONLY | awk '{print $1}')
for m in small empty; do
  rm -rf "$O/smoke_$m"; mkdir -p "$O/smoke_$m"
  python "$X" run $(args "$first") --out "$O/smoke_$m" --draws 0 --limit 2 --mode $m 2>&1 | grep --line-buffered -vE "$FILT" | tail -n 6
  grep -q "smoke ok" "$O/smoke_$m/fss_${first}.txt" || die "smoke $m failed"
  grep -q "G-pub.*✅" "$O/smoke_$m/fss_${first}.txt" || die "smoke $m: G-pub not passed"
done

echo "######## 2 runs  $(date)"
for m in small empty; do
  dr=$([ $m = small ] && echo 0,1,2 || echo 0)
  for ds in $ONLY; do
    l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $ds $m"
    echo "#### $ds $m  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
    timeout "$l" python "$X" run $(args "$ds") --out "$O" --draws $dr --mode $m 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/run_${ds}_${m}.txt" | grep --line-buffered -E "G-|FS[ME] |⛔|DONE"
    tail -n 1 "$O/run_${ds}_${m}.txt" | grep -q "FSS $ds DONE" || die "$ds $m stopped or budget reached"
  done
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/fss_controls.py card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/fss_controls.json" > "$O/card.txt" 2>&1 \
  || { tail -n 20 "$O/card.txt"; die "card failed"; }
grep -E "^\| F[0-9]" "$RES/SCORECARD.md"
for f in "$O"/run_*.txt; do grep -hE "G-|FS[ME] |⛔" "$f" > "$RES/$(basename "$f")" 2>/dev/null || true; done
git add "$RES" && git commit -q -m "FSS-SAM3 geometry controls: runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "FSS_CONTROLS_DONE  $(date)"
