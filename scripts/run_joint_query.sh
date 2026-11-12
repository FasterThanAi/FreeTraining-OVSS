#!/usr/bin/env bash
# Joint query on LoveDA and UAVid (prereg/predict_joint_query.md). GPU, under an hour.
#   nohup bash scripts/run_joint_query.sh > ~/logs/joint_query.log 2>&1 &
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-$HOME/miniforge3/envs/segov3/bin/python}
SEG3=${SEG3:-$HOME/SegEarth-OV-3}
O=${JQ_OUT:-$HOME/fable_outputs/joint}
RES="$REPO/results/joint_query"
die() { echo "!! $*"; exit 1; }
cd "$REPO" || die "no repo"
mkdir -p "$O" "$RES"
pgrep -f "[h]eo_audit.py run|[r]un_rskt_price|[s]pecialist_panel.py" > /dev/null && die "another GPU job is running"
echo "######## 0 self-test  $(date)"
"$PY" scripts/joint_query.py selftest || die "self-test failed"
cmp -s "$REPO/reference/segearthov3_segmentor.py" "$SEG3/segearthov3_segmentor.py" || die "the clone's segmentor is not the instrumented reference"
echo "######## 1 joint queries  $(date)"
for ds in loveda uavid; do
  [ -f "$O/$ds/meta.json" ] && { echo "  $ds: done before"; continue; }
  (cd "$SEG3" && "$PY" "$REPO/scripts/joint_query.py" run --dataset "$ds" --out "$O") 2>&1 \
    | grep --line-buffered -vE "⚠️|note:|cache meta|Warning|warn"
  [ -f "$O/$ds/meta.json" ] || die "$ds failed (a gate?)"
done
echo "######## 2 score  $(date)"
"$PY" scripts/joint_query.py score --dir "$O" --md "$RES/SCORECARD.md" 2>&1 | grep -vE "⚠️|note:|cache meta"
[ -f "$RES/SCORECARD.md" ] || die "score failed"
cp ~/logs/joint_query.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Joint query on LoveDA and UAVid: results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed" \
  || echo "!! commit/pull/push failed"
echo "ALL_DONE $(date)"
