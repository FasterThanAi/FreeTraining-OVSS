#!/usr/bin/env bash
# Part T10 re-opened (prereg/predict_revision_gpu2.md, amendment A1). Waits for the revision queue to finish (the
# card is too small to run textual inversion beside it), then: N (two plain reruns of the five-support record runs),
# the revised gate G-off', the ten-support runs (whatever G-off' says), the scorecard, commit and push.
#   nohup bash scripts/run_t10_reopen.sh > ~/logs/t10_reopen.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
O=${LC_OUT:-$HOME/fable_outputs/label_curve}
RES=$REPO/results/label_curve
EXT=${HEO_ROOT:-$HOME/fable_ext/FewShot-OVRS-TI}
HO=${HEO_OUT:-$HOME/fable_outputs/heo}
X="$REPO/scripts/label_curve.py"
QLOG=~/logs/revision_gpu.log
die() { echo "!! $*"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
cd "$REPO"

echo "######## waiting for the revision queue  $(date)"
while pgrep -f "run_[r]evision_gpu" > /dev/null && ! grep -q "ALL_DONE" "$QLOG"; do sleep 300; done
while pgrep -f "run_[r]evision_gpu" > /dev/null; do sleep 60; done
echo "  queue ended  $(date)"
[ -x "$EXT/.venv/bin/python" ] || die "no venv at $EXT/.venv"

echo "######## 0 self-tests  $(date)"
python scripts/t10_diag.py selftest || die "t10_diag self-test"
python "$X" selftest > /dev/null || die "label_curve self-test"

# one textual-inversion run; $1 output folder, $2 dataset, rest: extra arguments
ti() { local out=$1 ds=$2; shift 2
  (cd "$EXT" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python "$REPO/scripts/heo_audit.py" run \
     --plan "$HO/plan.json" --dataset "$ds" --out "$out" --ns 25 --ev-sub ~/outputs/promptb "$@" 2>&1 \
     | grep -vE "step [0-9]+/300|UserWarning|torch.from_numpy" | tee -a "$O/ti_reopen_runs.txt"); local rc=$?
  [ "$rc" = 0 ] && tail -n 1 "$O/ti_reopen_runs.txt" | grep -q "^RUN $ds DONE"; }

echo "######## 1 N: plain reruns of the five-support record, draw 0  $(date)"
for r in 1 2; do
  D=$HOME/fable_outputs/heo_rerun$r
  mkdir -p "$D"; ln -sfn "$HO/plan.json" "$D/plan.json"
  for ds in vaihingen potsdam loveda; do
    mkdir -p "$D/$ds"
    for f in zs_ev.npz zs_cal.npz; do ln -sfn "$HO/$ds/$f" "$D/$ds/$f"; done
    echo "#### rerun $r $ds  $(date)"
    ti "$D" "$ds" --draws 0 || die "plain rerun $r failed on $ds"
  done
done

echo "######## 2 G-off'  $(date)"
python scripts/t10_diag.py logs --rec-log ~/logs/heo_audit.log --off-log "$QLOG" || die "log analysis"
python scripts/t10_diag.py gate --reruns ~/fable_outputs/heo_rerun1 ~/fable_outputs/heo_rerun2 || die "gate scoring"

echo "######## 3 ten support tiles (offloaded), three draws, support seeds 0 1 2  $(date)"
ok=1
for s in 0 1 2; do for ds in vaihingen potsdam loveda; do
  echo "#### ten support tiles: $ds seed $s  $(date)"
  if ! ti "$HO" "$ds" --k-max 10 --offload --support-seed $s; then
    echo "!! ten support tiles stopped on $ds seed $s; last lines:"; tail -n 30 "$O/ti_reopen_runs.txt"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv; ok=0; break 2
  fi
done; done

echo "######## 4 scorecard  $(date)"
[ $ok = 1 ] && { python scripts/t10_diag.py ten || echo "!! descriptive ten - five failed"; }
python "$X" card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/label_curve.json" > "$O/card_t10.txt" 2>&1 \
  || echo "!! card failed (see $O/card_t10.txt)"
grep -E "^\| T[0-9]" "$RES/SCORECARD.md"
cp ~/logs/t10_reopen.log "$RES/t10_reopen_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "T10 re-opened (amendment A1): noise reruns, G-off', ten support tiles, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed"
echo "T10_REOPEN_DONE  $(date)"
