#!/usr/bin/env bash
# Which tiles to label (prereg/predict_tile_select.md). CPU only.
#   nohup bash scripts/run_tile_select.sh > ~/logs/tile_select.log 2>&1 &
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-$HOME/miniforge3/envs/segov3/bin/python}
O=${TS_OUT:-$HOME/fable_outputs/tile_select}
WORKERS=${WORKERS:-16}
RES="$REPO/results/tile_select"
die() { echo "!! $*"; exit 1; }
cd "$REPO" || die "no repo"
mkdir -p "$O" "$RES"
echo "######## 0 self-test  $(date)"
"$PY" scripts/tile_select.py selftest || die "self-test failed"
echo "######## 1 runs  $(date)"
for ds in ${ONLY:-potsdam vaihingen loveda uavid dlrsd}; do
  [ -f "$O/ts_$ds.json" ] && { echo "  $ds: done before"; continue; }
  "$PY" scripts/tile_select.py run --dataset "$ds" --out "$O" --workers "$WORKERS" || die "$ds failed (a gate?)"
done
echo "######## 2 score  $(date)"
"$PY" scripts/tile_select.py score --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/tile_select.json" || die "score failed"
cp ~/logs/tile_select.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Tile selection ceiling: results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed" \
  || echo "!! commit/pull/push failed"
echo "ALL_DONE $(date)"
