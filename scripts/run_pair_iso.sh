#!/usr/bin/env bash
# Pair-isolated deferral on the saved U25 LoRA adapters (prereg/predict_pair_iso.md). GPU, segov3, no training.
#   0 self-tests, records  1 smoke  2 per dataset: PI run, G-rep (exact)  3 card, commit, push. Budget 6 h GPU.
#   nohup bash scripts/run_pair_iso.sh > ~/logs/pair_iso.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=$HOME/fable_outputs/lora_mix
RES=$REPO/results/pair_iso
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
BUDGET_H=${BUDGET_H:-6}
X="$REPO/scripts/lora_mix.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|step [0-9]+/2000"
die() { echo "!! $*"; echo "PAIR_ISO_STOPPED  $(date)"; exit 1; }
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
grep -q "predict_pair_iso" docs/DECISIONS.md || die "DECISIONS row for this run missing"
mkdir -p "$O" "$RES"
for t in pair_iso:PAIR-ISO-SELFTEST lora_mix:LORA-MIX-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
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
for ds in $ONLY; do for k in 0 1 2; do
  [ -f "$O/W_U25_${ds}_d${k}.pt" ] || die "saved adapters W_U25_${ds}_d${k}.pt missing"
  [ -f "$O/MX_U25_${ds}_d${k}.npz" ] || die "ceiling record MX_U25_${ds}_d${k}.npz missing (G-rep needs it)"; done; done

echo "######## 1 smoke: PI on saved adapters (first selected dataset, U25 draw 0, 2 tiles)  $(date)"
rm -rf "$O/smokePI"; mkdir -p "$O/smokePI"
SM=${ONLY%% *}      # the smoke runs on the first selected dataset (its paths are the ones set above)
python "$X" run $(args "$SM") --out "$O/smokePI" --load "$O" --pi --units U25 --draws 0 --limit 2 2>&1 | grep --line-buffered -vE "$FILT" | tail -n 8
grep -q "smoke ok" "$O/smokePI/log_${SM}.txt" || die "smoke failed"
grep -q "G-sup.*✅" "$O/smokePI/log_${SM}.txt" || die "G-sup not passed in the smoke"

echo "######## 2 runs  $(date)"
for ds in $ONLY; do
  l=$(left $BUDGET_H $T0); [ "$l" -gt 300 ] || die "budget of ${BUDGET_H} h reached before $ds"
  echo "#### $ds  $(date)"
  timeout "$l" python "$X" run $(args "$ds") --out "$O" --load "$O" --pi --units U25 2>&1 | grep --line-buffered -vE "$FILT" \
    | tee -a "$O/runPI_${ds}.txt" | grep --line-buffered -E "G-|DONE|⛔"
  tail -n 1 "$O/runPI_${ds}.txt" | grep -q "LORAMIX $ds DONE" || die "$ds stopped (see $O/runPI_${ds}.txt)"
  cd "$REPO"; python scripts/pair_iso.py rep --dir "$O" --dataset "$ds" | tee -a "$O/repPI.txt" || die "G-rep failed on $ds (root cause first)"
  cd "$SEG3"
done

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/pair_iso.py card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/pair_iso.json" > "$O/cardPI.txt" 2>&1 \
  || { tail -n 20 "$O/cardPI.txt"; die "card failed"; }
grep -E "^\| Q[0-9]" "$RES/SCORECARD.md"
cp "$O/repPI.txt" "$RES/rep.txt"; for ds in $ONLY; do grep -hE "G-|⛔" "$O/runPI_${ds}.txt" > "$RES/run_${ds}.txt" 2>/dev/null || true; done
cp "$HOME/logs/pair_iso.log" "$RES/pair_iso_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Pair-isolated deferral: runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "PAIR_ISO_DONE  $(date)"
