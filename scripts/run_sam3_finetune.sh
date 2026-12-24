#!/usr/bin/env bash
# Fine-tuned SAM 3 at equal labels (prereg/predict_sam3_finetune.md). GPU, segov3 (read-only use: nothing installed).
#   0  self-test (CPU), recorded arms present (Stage B, Stage C, G1), paths, disk
#   1  smoke: first dataset, draw 0, 3 tiles, 3 steps (gates G-cls, G-init, G-sub, G-grad, G-gt, G-restore)
#   2  phases, each followed by scorecard, commit, pull --rebase, push:
#      P1 n25 (+ weights kept) | budget check | P2 n5,n200 | P3 U | P4 E25 | P5 hindsight (draw 0) | P6 n50,n100
# ONLY="loveda uavid" runs a subset. Resumable per unit (finished F_*.npz files are skipped).
#   mkdir -p ~/logs && nohup bash scripts/run_sam3_finetune.sh > ~/logs/sam3ft.log 2>&1 &
#   sleep 3; tail -F ~/logs/sam3ft.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_OUT:-$HOME/fable_outputs/sam3ft}
PB=$HOME/outputs/promptb
PCD=$HOME/outputs/promptc
LCD=$HOME/fable_outputs/label_curve
RES=$REPO/results/sam3ft
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
MAX_H=${MAX_H:-80}
X="$REPO/scripts/sam3_finetune.py"
die() { echo "!! $*"; echo "SAM3FT_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
mkdir -p "$O" "$RES"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[c]pr_audit|run_[a]udit_wave2|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
i=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do
  [ $((i % 15)) = 0 ] && echo "  GPU memory in use by something else, waiting  $(date)"; i=$((i + 1)); sleep 120; done
echo "  GPU free  $(date)"

echo "######## 0 self-test, recorded arms, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
[ -f prereg/predict_sam3_finetune.md ] || die "pre-registration missing"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'SAM3-FINETUNE-SELFTEST PASS' \
  || { grep -E '✅|⛔|Error' "$O/selftest.txt" | tail -n 20; die "self-test failed"; }
for ds in $ONLY; do
  [ -n "${CFG[$ds]:-}" ] || die "unknown dataset $ds"
  for d in 0 1 2; do
    [ -f "$PB/pub_${ds}_d${d}.npz" ] || die "missing $PB/pub_${ds}_d${d}.npz"
    for t in n5 n25 n50 n100 n200 U; do [ -f "$PB/L_${ds}_d${d}_${t}.npz" ] || die "missing Stage B L_${ds}_d${d}_${t}"; done
    for n in 5 25 200; do [ -f "$PCD/C_${ds}_d${d}_n${n}.npz" ] || die "missing Stage C C_${ds}_d${d}_n${n}"; done
    for n in 50 100; do [ -f "$LCD/G_${ds}_d${d}_n${n}.npz" ] || die "missing G1 G_${ds}_d${d}_n${n}"; done
  done
done
echo "  recorded arms present"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 4 ] || die "only ${free} GB free on disk"
echo "  disk: ${free} GB free"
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
  [ -f "configs/${CFG[$ds]}" ] || die "$ds: configs/${CFG[$ds]} missing"
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
  for p in "${EV[$ds]}" "${CAL[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done
  echo "  $ds: evaluation images ${EV[$ds]}; calibration images ${CAL[$ds]}"
done

run() {   # $1 dataset, $2 units, rest: extra arguments
  local ds=$1 u=$2; shift 2
  python "$X" train --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" \
    --out "$O" --units "$u" "$@" 2>&1 | grep -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" \
    | tee -a "$O/run_${ds}.txt"
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && tail -n 1 "$O/run_${ds}.txt" | grep -q "TRAIN $ds $u DONE"
}

card() {  # $1 phase name
  cd "$REPO" || die "no $REPO"
  python "$X" card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/sam3ft.json" > "$O/card.txt" 2>&1 \
    || { tail -n 20 "$O/card.txt"; echo "!! card failed after $1"; cd "$SEG3"; return 1; }
  grep -E "^\| F[0-9]" "$RES/SCORECARD.md"
  cp "$HOME/logs/sam3ft.log" "$RES/sam3ft_log.txt" 2>/dev/null || true
  for ds in $ONLY; do grep -E "G-|FT_B|⛔|step 250/|step 1000/|step 500/" "$O/log_${ds}.txt" > "$RES/log_${ds}.txt" 2>/dev/null || true; done
  git add "$RES" && git commit -q -m "Fine-tuned SAM 3 at equal labels, $1 (prereg/predict_sam3_finetune.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed ($1)"
  git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed ($1)"
  cd "$SEG3" || die "no $SEG3"
}

echo "######## 1 smoke: first dataset, draw 0, 3 tiles, 3 steps  $(date)"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
python "$X" train --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke" --units n25 --draws 0 --limit 3 2>&1 | grep -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" \
  | tail -n 20
grep -q "smoke:" "$O/smoke/log_${first}.txt" || die "smoke test failed"
grep -q "G-restore: .*✅" "$O/smoke/log_${first}.txt" || die "smoke: G-restore did not pass"

phase() {  # $1 name, $2 units, rest: extra arguments
  local name=$1 u=$2; shift 2
  echo "######## $name: units $u  $(date)"
  for ds in $ONLY; do
    echo "#### $ds $u  $(date)"
    run "$ds" "$u" "$@" || die "$name stopped on $ds (see $O/run_${ds}.txt)"
  done
  card "$name"
}

T0=$(date +%s)
phase P1 n25 --save-weights
el=$(( $(date +%s) - T0 ))
python - "$O" "$el" "$MAX_H" "$ONLY" <<'PY' || die "budget check: ASK_USER before going on"
import json, sys
import numpy as np
from pathlib import Path
O, el, mx, only = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split()
rest = 0.0
for ds in only:
    m = [json.loads(str(np.load(O / ('F_%s_d%d_n25.npz' % (ds, d)))['meta']))['info'] for d in range(3)]
    s, e = np.mean([x['s_per_step'] for x in m]), np.mean([x['exact_s_per_tile'] for x in m])
    n_ev = 70 if ds == 'uavid' else 300
    unit = lambda steps, n, mult=1.0: steps * s * mult + (n + n_ev + 10) * e
    rest += 3 * (unit(250, 5) + unit(1000, 200)) + 3 * unit(1000, 200) + 3 * unit(250, 25, 1.25) \
        + unit(250, 25) * 2 + unit(1000, 25) + 3 * (unit(500, 50) + unit(1000, 100))
tot = el / 3600 + rest / 3600
print('BUDGET | phase 1 took %.1f h; projected total %.1f GPU-hours, %.1f to go (limit %.0f)' % (el / 3600, tot, rest / 3600, mx))
if tot > mx:
    print('ASK_USER | the remaining phases need ~%.1f GPU-hours, more than the limit: ask before running' % (rest / 3600))
    sys.exit(1)
PY
phase P2 n5,n200
phase P3 U
phase P4 E25
phase P5 Hlr025,Hlr4,Hs1000 --draws 0
phase P6 n50,n100
echo "SAM3FT_DONE  $(date)"
