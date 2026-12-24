#!/usr/bin/env bash
# Stage D: Heo & Park's textual inversion at equal labels (prereg/predict_heo_audit.md). GPU, about half a day.
#   nohup bash scripts/run_heo_audit.sh > ~/logs/heo_audit.log 2>&1 &
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-$HOME/miniforge3/envs/segov3/bin/python}
EXT=${HEO_ROOT:-$HOME/fable_ext/FewShot-OVRS-TI}
O=${HEO_OUT:-$HOME/fable_outputs/heo}
RES="$REPO/results/heo"
die() { echo "!! $*"; exit 1; }
cd "$REPO" || die "no repo"
mkdir -p "$O" "$RES"
[ -x "$EXT/.venv/bin/python" ] || die "no venv at $EXT/.venv"
echo "######## 0 self-test, plan  $(date)"
"$PY" scripts/heo_audit.py selftest || die "self-test failed"
[ -f "$O/plan.json" ] || "$PY" scripts/heo_audit.py plan --out "$O/plan.json" | grep -vE "⚠️|note:|cache meta" || die "plan failed"
echo "  their code: $(git -C "$EXT" rev-parse --short HEAD), $(git -C "$EXT" status --porcelain | grep -vc '^??') tracked files modified"
echo "######## 1 runs  $(date)"
for ds in ${ONLY:-vaihingen potsdam loveda}; do
  (cd "$EXT" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python "$REPO/scripts/heo_audit.py" run \
     --plan "$O/plan.json" --dataset "$ds" --out "$O" 2>&1 | grep -vE "step [0-9]+/300|UserWarning|torch.from_numpy") \
     ; [ "${PIPESTATUS[0]}" = 0 ] && grep -q "^RUN $ds DONE" ~/logs/heo_audit.log || die "$ds failed (a gate?)"
done
echo "######## 2 score  $(date)"
"$PY" scripts/heo_audit.py score --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/heo.json" 2>&1 \
  | grep -vE "⚠️|note:|cache meta" ; [ -f "$RES/SCORECARD.md" ] || die "score failed"
cp ~/logs/heo_audit.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Stage D (textual inversion at equal labels): results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed" \
  || echo "!! commit/pull/push failed"
echo "ALL_DONE $(date)"
