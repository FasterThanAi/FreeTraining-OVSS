#!/usr/bin/env bash
# Revision GPU runs (prereg/predict_revision_gpu.md). segov3 used read-only (nothing is installed).
#   0  self-tests (CPU), paths, weights, disk; tuned arm at 10/15 and the region lever fits (CPU, gate G-lev)
#   1  smoke: one 20-iteration network
#   2  G3 LoveDA regions (25, 200)
#   3  G2 textual inversion, support draws 1 and 2 at 25 tiles (their venv)
#   4  G1 label curve: budgets 10, 15, 50, 100, then 25, 200, 5 (full-pool network)
#   5  scorecard, commit, pull --rebase, push
#   nohup bash scripts/run_revision_gpu.sh > ~/logs/revision_gpu.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${LC_OUT:-$HOME/fable_outputs/label_curve}
RES=$REPO/results/label_curve
ONLY=${ONLY:-dlrsd vaihingen potsdam uavid loveda}
STEPS=${STEPS:-G3 G2 G1}
G1_BUDGETS=${G1_BUDGETS:-10 15 50 100 25 200 5}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
EXT=${HEO_ROOT:-$HOME/fable_ext/FewShot-OVRS-TI}
HO=${HEO_OUT:-$HOME/fable_outputs/heo}
X="$REPO/scripts/label_curve.py"
die() { echo "!! $*" >&2; echo "!! $*"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
pgrep -f "run_[f]usion_ext|run_[r]skt_price.sh|run_[p]rompt_stage|run_[c]ombiner.sh|run_[h]eo|run_[j]oint" > /dev/null && die "another GPU runner is running"
mkdir -p "$O" "$RES"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 self-tests, paths, weights, disk, levers  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'LABEL-CURVE-SELFTEST PASS' || { tail -n 20 "$O/selftest.txt"; die "label_curve self-test failed"; }
python scripts/heo_audit.py selftest 2>&1 | tail -n 1 | grep -q 'HEO-AUDIT-SELFTEST PASS' || die "heo_audit self-test failed"
echo "  self-tests passed"
cd "$SEG3" || die "no $SEG3"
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
  for p in "${EV[$ds]}" "${CAL[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done
  echo "  $ds: evaluation images ${EV[$ds]}; labelled images ${CAL[$ds]}"
done
cd "$REPO" || die "no $REPO"
W=${MIT_WEIGHTS:-$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))")} \
  || die "could not find the MiT-B2 weights"
[ -f "$W" ] || die "MiT-B2 weights not found at $W"
free_gb=$(df -BG --output=avail "$O" | tail -1 | tr -dc 0-9)
echo "  MiT-B2 weights: $W; free disk ${free_gb} GB"
[ "$free_gb" -ge 6 ] || die "need >= 6 GB free at $O"
python "$X" levers --out "$O" --only $ONLY 2>&1 | grep -vE "⚠️|note:|cache meta|⭐ no catch|Treating|confirm the config"
[ "${PIPESTATUS[0]}" = 0 ] || die "levers failed (G-lev?)"

stu() { python "$X" students --unit "$1" --dataset "$2" --budgets "$3" --draws "$4" --img-cal "${CAL[$2]}" --out "$O" --student-weights "$W" "${@:5}"; }
sco() { python "$X" score --unit "$1" --dataset "$2" --budgets "$3" --draws "$4" --img-ev "${EV[$2]}" --img-cal "${CAL[$2]}" --out "$O" "${@:5}" 2>&1 \
          | grep -vE "⚠️|note:|cache meta|⭐ no catch|Treating|confirm the config"; return "${PIPESTATUS[0]}"; }
card() { python "$X" card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/label_curve.json" > "$O/card.txt" 2>&1 \
          || { tail -n 30 "$O/card.txt"; die "card failed"; }; cat "$O/card.txt"; }

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
stu curve "$first" 10 0 --limit-iters 20 || die "network smoke failed"

for step in $STEPS; do
  case $step in
  G3)
    echo "######## 2 G3 LoveDA regions  $(date)"
    for d in 0 1 2; do
      for n in 25 200; do
        [ -f "$O/R_loveda_d${d}_n${n}.npz" ] && { echo "  region draw $d n$n: done before"; continue; }
        echo "#### region draw $d n$n  $(date)"
        stu region loveda $n $d || die "region draw $d n$n networks failed"
        sco region loveda $n $d || die "region draw $d n$n scoring failed (a gate?)"
      done
    done
    card ;;
  G2)
    echo "######## 3 G2 textual inversion, support draws  $(date)"
    [ -x "$EXT/.venv/bin/python" ] || die "no venv at $EXT/.venv"
    for ds in vaihingen potsdam loveda; do
      for s in 1 2; do
        echo "#### $ds support draw $s  $(date)"
        (cd "$EXT" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python "$REPO/scripts/heo_audit.py" run \
           --plan "$HO/plan.json" --dataset "$ds" --out "$HO" --ns 25 --support-seed "$s" --ev-sub ~/outputs/promptb 2>&1 \
           | grep -vE "step [0-9]+/300|UserWarning|torch.from_numpy" | tee -a "$O/ti_runs.txt")
        [ "${PIPESTATUS[0]}" = 0 ] && tail -n 1 "$O/ti_runs.txt" | grep -q "^RUN $ds DONE" || die "$ds support draw $s failed"
      done
    done
    card ;;
  G1)
    for n in $G1_BUDGETS; do
      echo "######## 4 G1 label curve, n = $n  $(date)"
      for ds in $ONLY; do
        for d in 0 1 2; do
          [ -f "$O/G_${ds}_d${d}_n${n}.npz" ] && { echo "  $ds draw $d n$n: done before"; continue; }
          echo "#### $ds draw $d n$n  $(date)"
          stu curve "$ds" $n $d || die "$ds draw $d n$n networks failed"
          sco curve "$ds" $n $d || die "$ds draw $d n$n scoring failed (a gate?)"
        done
      done
      card
    done ;;
  esac
done

echo "######## 5 commit, push  $(date)"
cp ~/logs/revision_gpu.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Revision GPU runs (label curve, full-pool network, LoveDA regions, textual-inversion support draws): results

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo "ALL_DONE $(date)"
