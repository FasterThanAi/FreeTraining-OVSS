#!/usr/bin/env bash
# Revision GPU queue (prereg/predict_revision_gpu.md, prereg/predict_revision_gpu2.md). One job on the card at a time.
# segov3 is used read-only (nothing is installed); textual inversion runs in its own venv.
#   0  self-tests, paths, weights, disk; CPU lever fits (gates G-lev, G-fit, G-draw)
#   1  smoke: one 20-iteration network
#   then the parts in $STEPS (default G3 V T10 G2 D G1). A failed gate stops its part (written to failures.txt);
#   the queue goes on with the next part. Each part ends with its scorecard and a local commit; push at the end.
#   nohup bash scripts/run_revision_gpu.sh > ~/logs/revision_gpu.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${LC_OUT:-$HOME/fable_outputs/label_curve}
OV=${V_OUT:-$HOME/fable_outputs/unseen25}
RES=$REPO/results/label_curve
RESV=$REPO/results/unseen25
ONLY=${ONLY:-dlrsd vaihingen potsdam uavid loveda}
STEPS=${STEPS:-G3 V T10 G2 D G1}
G1_BUDGETS=${G1_BUDGETS:-10 15 50 100 25 200 5}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
EXT=${HEO_ROOT:-$HOME/fable_ext/FewShot-OVRS-TI}
HO=${HEO_OUT:-$HOME/fable_outputs/heo}
X="$REPO/scripts/label_curve.py"
XV="$REPO/scripts/unseen25.py"
FAIL="$O/failures.txt"
die() { echo "!! $*" >&2; echo "!! $*"; exit 1; }
FILT='⚠️|note:|cache meta|⭐ no catch|Treating|confirm the config'
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
pgrep -f "run_[f]usion_ext|run_[r]skt_price.sh|run_[p]rompt_stage|run_[c]ombiner.sh|run_[h]eo|run_[j]oint" > /dev/null && die "another GPU runner is running"
mkdir -p "$O" "$OV" "$RES" "$RESV"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 self-tests, paths, weights, disk, levers  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'LABEL-CURVE-SELFTEST PASS' || { tail -n 20 "$O/selftest.txt"; die "label_curve self-test failed"; }
python "$XV" selftest 2>&1 | tail -n 1 | grep -q 'UNSEEN25-SELFTEST PASS' || die "unseen25 self-test failed"
python scripts/heo_audit.py selftest 2>&1 | tail -n 1 | grep -q 'HEO-AUDIT-SELFTEST PASS' || die "heo_audit self-test failed"
[ -f "$RESV/plan.json" ] || die "no near-synonym plan (results/unseen25/plan.json)"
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
python "$X" levers --out "$O" --only $ONLY 2>&1 | grep -vE "$FILT"
[ "${PIPESTATUS[0]}" = 0 ] || die "levers failed (G-lev / G-fit / G-draw?)"

stu() { python "$X" students --unit "$1" --dataset "$2" --budgets "$3" --draws "$4" --img-cal "${CAL[$2]}" --out "$O" --student-weights "$W"; }
sco() { python "$X" score --unit "$1" --dataset "$2" --budgets "$3" --draws "$4" --img-ev "${EV[$2]}" --img-cal "${CAL[$2]}" --out "$O" 2>&1 \
          | grep -vE "$FILT"; return "${PIPESTATUS[0]}"; }
card() { python "$X" card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/label_curve.json" > "$O/card.txt" 2>&1 \
          || { tail -n 30 "$O/card.txt"; echo "!! label_curve card failed"; return 1; }; cat "$O/card.txt"; }
cardv() { python "$XV" card --dir "$OV" --md "$RESV/SCORECARD.md" --json "$RESV/unseen25.json" > "$OV/card.txt" 2>&1 \
          || { tail -n 30 "$OV/card.txt"; echo "!! unseen25 card failed"; return 1; }; cat "$OV/card.txt"; }
commit() { cp ~/logs/revision_gpu.log "$RES/run_log.txt" 2>/dev/null || true
           git add "$RES" "$RESV" && git commit -q -m "Revision GPU queue: $1 scored

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed ($1)" || echo "  nothing to commit ($1)"; }
ti() { (cd "$EXT" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python "$REPO/scripts/heo_audit.py" run \
          --plan "$HO/plan.json" --dataset "$1" --out "$HO" --ns 25 --ev-sub ~/outputs/promptb "${@:2}" 2>&1 \
          | grep -vE "step [0-9]+/300|UserWarning|torch.from_numpy" | tee -a "$O/ti_runs.txt"); local rc=$?
       [ "$rc" = 0 ] && tail -n 1 "$O/ti_runs.txt" | grep -q "^RUN $1 DONE"; }

echo "######## 1 smoke  $(date)"
first=$(echo $ONLY | awk '{print $1}')
python "$X" students --unit curve --dataset "$first" --budgets 10 --draws 0 --img-cal "${CAL[$first]}" --out "$O" \
  --student-weights "$W" --limit-iters 20 || die "network smoke failed"

part_G3() {
  for d in 0 1 2; do for n in 25 200; do
    [ -f "$O/R_loveda_d${d}_n${n}.npz" ] && continue
    echo "#### region draw $d n$n  $(date)"
    stu region loveda $n $d && sco region loveda $n $d || return 1
  done; done; card; }
part_V() {
  for unit in third syn; do for ds in $ONLY; do for d in 0 1 2; do
    [ -f "$OV/V_${unit}_${ds}_d${d}.npz" ] && continue
    echo "#### unlabelled ($unit) $ds draw $d  $(date)"
    python "$XV" students --unit $unit --dataset "$ds" --draws $d --img-cal "${CAL[$ds]}" --out "$OV" --student-weights "$W" || return 1
    python "$XV" score --unit $unit --dataset "$ds" --draws $d --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" --out "$OV" 2>&1 \
      | grep -vE "$FILT"; [ "${PIPESTATUS[0]}" = 0 ] || return 1
  done; done; done; cardv; }
part_T10() {
  [ -x "$EXT/.venv/bin/python" ] || { echo "no venv at $EXT/.venv"; return 1; }
  echo "#### G-off: five support tiles with offloading, draw 0  $(date)"
  for ds in vaihingen potsdam loveda; do ti "$ds" --draws 0 --offload || return 1; done
  python "$X" tigate || return 1
  echo "#### ten support tiles  $(date)"
  for s in 0 1 2; do for ds in vaihingen potsdam loveda; do
    ti "$ds" --k-max 10 --offload --support-seed $s || { echo "  ten support tiles failed on $ds seed $s (infeasible on this card?)"; return 1; }
  done; done; card; }
part_G2() {
  for s in 1 2; do for ds in vaihingen potsdam loveda; do ti "$ds" --support-seed $s || return 1; done; done; card; }
part_D() {
  for ds in $ONLY; do for d in 3 4 5 6 7 8 9; do
    [ -f "$O/D_${ds}_d${d}_n25.npz" ] && continue
    echo "#### extra draw: $ds draw $d  $(date)"
    stu draws "$ds" 25 $d && sco draws "$ds" 25 $d || return 1
  done; done; card; }
part_G1() {
  for n in $G1_BUDGETS; do
    echo "######## G1 label curve, n = $n  $(date)"
    for ds in $ONLY; do for d in 0 1 2; do
      [ -f "$O/G_${ds}_d${d}_n${n}.npz" ] && continue
      echo "#### $ds draw $d n$n  $(date)"
      stu curve "$ds" $n $d && sco curve "$ds" $n $d || return 1
    done; done
    card; commit "G1 n=$n"
  done; }

for step in $STEPS; do
  echo "######## part $step  $(date)"
  if "part_$step"; then echo "  part $step done  $(date)"; else echo "!! part $step stopped (see above)  $(date)"; echo "$step $(date)" >> "$FAIL"; fi
  commit "part $step"
done

echo "######## push  $(date)"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed" \
  || echo "!! pull/push failed: run  git pull --rebase && git push"
echo "ALL_DONE $(date)"
