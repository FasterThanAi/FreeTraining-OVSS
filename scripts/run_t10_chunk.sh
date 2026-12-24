#!/usr/bin/env bash
# Part T10, ten support tiles (prereg/predict_revision_gpu2.md amendment A2): steps split into chunks of 7 images.
# Waits for the CPR-SAM3 audit (one GPU job at a time), then: self-tests, gate G-chunk (five tiles, chunks of 4, with
# the one-batch check at step 1), a timed first ten-tile call with a 24 GPU-hour budget stop, the rest, scorecard,
# commit, push.
#   nohup bash scripts/run_t10_chunk.sh > ~/logs/t10_chunk.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
O=${LC_OUT:-$HOME/fable_outputs/label_curve}
RES=$REPO/results/label_curve
EXT=${HEO_ROOT:-$HOME/fable_ext/FewShot-OVRS-TI}
HO=${HEO_OUT:-$HOME/fable_outputs/heo}
X="$REPO/scripts/label_curve.py"
MAX_H=${MAX_H:-24}
die() { echo "!! $*"; echo "T10_CHUNK_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
cd "$REPO" || exit 1

echo "######## waiting for the CPR-SAM3 audit  $(date)"
while pgrep -f "run_[c]pr_audit|run_[a]udit_wave2|run_[r]evision_gpu|run_[t]10_reopen" > /dev/null; do sleep 120; done
i=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do
  [ $((i % 15)) = 0 ] && echo "  GPU memory in use by something else, waiting  $(date)"; i=$((i + 1)); sleep 120; done
echo "  GPU free  $(date)"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
grep -q "Amendment A2 — T10 ten support tiles" prereg/predict_revision_gpu2.md || die "amendment A2 missing"

echo "######## 0 self-tests  $(date)"
python scripts/heo_audit.py selftest | tail -n 1 | grep -q PASS || die "heo_audit self-test (segov3)"
(cd "$EXT" && .venv/bin/python "$REPO/scripts/heo_audit.py" selftest) | tail -n 1 | grep -q PASS || die "heo_audit self-test (venv)"
python scripts/t10_diag.py selftest || die "t10_diag self-test"
python "$X" selftest > /dev/null || die "label_curve self-test"

# one textual-inversion run; $1 output folder, $2 dataset, $3 log, rest: extra arguments
ti() { local out=$1 ds=$2 lg=$3; shift 3
  (cd "$EXT" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python "$REPO/scripts/heo_audit.py" run \
     --plan "$HO/plan.json" --dataset "$ds" --out "$out" --ns 25 --ev-sub ~/outputs/promptb "$@" 2>&1 \
     | grep -vE "step [0-9]+/300|UserWarning|torch.from_numpy" | tee -a "$lg"); local rc=$?
  [ "$rc" = 0 ] && tail -n 1 "$lg" | grep -q "^RUN $ds DONE"; }

echo "######## 1 gate G-chunk: five support tiles, chunks of 4, draw 0  $(date)"
D=$HOME/fable_outputs/heo_chunk5
GL=$O/ti_chunk_gate.txt
mkdir -p "$D"; ln -sfn "$HO/plan.json" "$D/plan.json"
for ds in vaihingen potsdam loveda; do
  mkdir -p "$D/$ds"
  for f in zs_ev.npz zs_cal.npz; do ln -sfn "$HO/$ds/$f" "$D/$ds/$f"; done
  echo "#### G-chunk $ds  $(date)"
  HEO_CHUNK_CHECK=1 ti "$D" "$ds" "$GL" --draws 0 --offload --chunk 4 || die "G-chunk run failed on $ds"
done
python scripts/t10_diag.py chunk --dir "$D" --log "$GL" --chunk 4 | tail -n 1 | grep -q "G-CHUNK PASS" \
  || { tail -n 12 "$RES/T10_GATE2.md"; die "gate G-chunk failed: find the cause before any ten-tile run"; }
tail -n 10 "$RES/T10_GATE2.md"

echo "######## 2 ten support tiles, chunks of 7: timed first call (vaihingen, seed 0, three draws)  $(date)"
TL=$O/ti_ten_runs.txt
t0=$(date +%s)
ti "$HO" vaihingen "$TL" --k-max 10 --offload --chunk 7 --support-seed 0 \
  || { tail -n 30 "$TL"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv; die "ten tiles stopped on vaihingen seed 0"; }
el=$(( $(date +%s) - t0 ))
grep -aE "_k10: trained in" "$TL" | tail -n 3
python - "$el" "$MAX_H" <<'PY' || die "budget check: ASK_USER before going on"
import sys
el, mx = float(sys.argv[1]), float(sys.argv[2])
rec = {'vaihingen': 1600.0, 'potsdam': 1890.0, 'loveda': 2065.0}     # recorded five-tile training s per draw
tot = el * sum(rec.values()) / rec['vaihingen'] * 3 / 3600         # 3 datasets' share, 3 support seeds
rest = tot - el / 3600
print('BUDGET | first call %.2f h; projected total %.1f GPU-hours, %.1f to go (limit %.0f)' % (el / 3600, tot, rest, mx))
if tot > mx:
    print('ASK_USER | the ten-tile runs need ~%.1f GPU-hours in all, more than a day: ask before running' % tot)
    sys.exit(1)
PY

echo "######## 3 the other ten-tile runs  $(date)"
for s in 0 1 2; do for ds in vaihingen potsdam loveda; do
  echo "#### ten support tiles: $ds seed $s  $(date)"
  ti "$HO" "$ds" "$TL" --k-max 10 --offload --chunk 7 --support-seed $s \
    || { tail -n 30 "$TL"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv; die "ten tiles stopped on $ds seed $s"; }
done; done

echo "######## 4 scorecard  $(date)"
python scripts/t10_diag.py ten || echo "!! descriptive ten - five failed"
python "$X" card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/label_curve.json" > "$O/card_t10c.txt" 2>&1 \
  || echo "!! card failed (see $O/card_t10c.txt)"
grep -E "^\| T[0-9]" "$RES/SCORECARD.md"
cp ~/logs/t10_chunk.log "$RES/t10_chunk_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "T10 ten support tiles (amendment A2, chunked steps): G-chunk, runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed"
echo "T10_CHUNK_DONE  $(date)"
