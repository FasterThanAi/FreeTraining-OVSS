#!/usr/bin/env bash
# Task 4 (15 Dec): rule K on saved LoRA adapters (prereg/predict_lora_mix_rule.md), then LoRA at 5 and 200 tiles
#   (prereg/predict_lora_budgets.md). GPU, segov3. Budgets: rule 11 h (amendment A1), budgets 22 h (GPU time).
#   nohup bash scripts/run_task4.sh > ~/logs/task4.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=$HOME/fable_outputs/lora_mix; OB=$HOME/fable_outputs/lora_budgets
RES=$REPO/results/task4
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_R=${BUDGET_R:-11}; BUDGET_B=${BUDGET_B:-22}
X="$REPO/scripts/lora_mix.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000"
die() { echo "!! $*"; echo "TASK4_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for GPU jobs (compute processes above 1 GB; small services such as a 160 MB web app are ignored)  $(date)"
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)    # budget counts GPU time from here
left() { echo $(( $1 * 3600 - ($(date +%s) - $2) )); }

echo "######## 0 self-tests, records, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
grep -q "predict_lora_mix_rule" docs/DECISIONS.md && grep -q "predict_lora_budgets" docs/DECISIONS.md || die "DECISIONS row for this run missing"
mkdir -p "$O" "$OB" "$RES"
for t in task4:TASK4-SELFTEST lora_mix:LORA-MIX-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$O/selftest_$m.txt" 2>&1; tail -n 1 "$O/selftest_$m.txt" | grep -q "$k PASS" \
    || { tail -n 20 "$O/selftest_$m.txt"; die "self-test $m failed"; }
  echo "  $m self-test PASS"
done
[ -f results/sam3ft/sam3ft_lora.json ] || die "LoRA record missing"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 3 ] || die "only ${free} GB free"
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
L="$REPO/scripts/sam3ft_lora.py"
for ds in $ONLY; do for u in U25 L25; do for k in 0 1 2; do
  [ -f "$O/W_${u}_${ds}_d${k}.pt" ] || die "saved adapters W_${u}_${ds}_d${k}.pt missing"; done; done; done

echo "######## 1 smoke: rule K on saved adapters (potsdam U25 draw 0, 2 tiles), LoRA L5 (2 tiles, 3 steps)  $(date)"
rm -rf "$O/smokeK" "$OB/smoke"; mkdir -p "$O/smokeK" "$OB/smoke"
python "$X" run $(args potsdam) --out "$O/smokeK" --load "$O" --units U25 --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILT" | tail -n 8
grep -q "smoke ok" "$O/smokeK/log_potsdam.txt" || die "rule smoke failed"
python "$L" run-n25 $(args potsdam) --out "$OB/smoke" --units L5 --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILT" | tail -n 8
grep -q "G-hook.*✅" "$OB/smoke/log_potsdam.txt" 2>/dev/null || grep -rq "G-hook.*✅" "$OB/smoke" || die "L5 smoke: G-hook not passed"

echo "######## 2 rule K (no training)  $(date)"
TR=$(date +%s)
for ds in $ONLY; do
  l=$(left $BUDGET_R $TR); [ "$l" -gt 300 ] || die "rule budget reached before $ds"
  timeout "$l" python "$X" run $(args "$ds") --out "$O" --load "$O" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/runK_${ds}.txt" \
    | grep --line-buffered -E "G-|DONE|⛔"
  tail -n 1 "$O/runK_${ds}.txt" | grep -q "LORAMIX $ds DONE" || die "rule K stopped on $ds (see $O/runK_${ds}.txt)"
  cd "$REPO"
  python - "$O" "$ds" <<'PY' || die "G-ceil: PC* differs from the ceiling run on $ds"
import sys, numpy as np
o, ds = sys.argv[1:]
for u in ('U25', 'L25'):
    for k in (0, 1, 2):
        a = np.load('%s/MX_%s_%s_d%d.npz' % (o, u, ds, k))['PCS']; b = np.load('%s/MXK_%s_%s_d%d.npz' % (o, u, ds, k))['PCS']
        if not np.array_equal(a, b):
            sys.exit('  ⛔ G-ceil %s %s d%d: max |diff| %d' % (ds, u, k, np.abs(a - b).max()))
print('  G-ceil %s: PC* equals the ceiling run on 6 of 6 ✅' % ds)
PY
  cd "$SEG3"
done

echo "######## 3 LoRA at 5 tiles, then 200 tiles  $(date)"
TB=$(date +%s)
for u in L5 L200; do for ds in $ONLY; do
  l=$(left $BUDGET_B $TB); [ "$l" -gt 600 ] || { echo "  budget of ${BUDGET_B} h reached before $ds $u: card scores what is done"; break 2; }
  echo "#### $ds $u  $(date)  ($(( ($(date +%s) - TB) / 3600 )) h so far)"
  timeout "$l" python "$L" run-n25 $(args "$ds") --out "$OB" --units "$u" 2>&1 | grep --line-buffered -vE "$FILT" \
    | tee -a "$OB/run_${ds}_${u}.txt" | grep --line-buffered -E "G-|FT_B|DONE|⛔"
  tail -n 3 "$OB/run_${ds}_${u}.txt" | grep -q "DONE" || die "$ds $u stopped (see $OB/run_${ds}_${u}.txt)"
done; done

echo "######## 4 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/task4.py card --mix "$O" --bud "$OB" --md "$RES/SCORECARD.md" --json "$RES/task4.json" > "$OB/card.txt" 2>&1 \
  || { tail -n 20 "$OB/card.txt"; die "card failed"; }
grep -E "^\| [KC][0-9]" "$RES/SCORECARD.md"
for f in "$O"/runK_*.txt "$OB"/run_*.txt; do grep -hE "G-|FT_B|⛔" "$f" > "$RES/$(basename "$f")" 2>/dev/null || true; done
cp "$HOME/logs/task4.log" "$RES/task4_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Task 4: rule K and LoRA at 5 / 200 tiles: runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "TASK4_DONE  $(date)"
