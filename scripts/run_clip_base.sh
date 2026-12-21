#!/usr/bin/env bash
# The second base model (prereg/predict_clip_base.md). GPU, env coninfer, stage 1 about 18 h, stop at 23 h.
#   STAGE=1 (default): learning rates on pool tiles, 5 and 25 tiles, networks, never-labelled classes, LoveDA region
#   STAGE=2: 200 tiles, about 12 h (needs the user's approval)
#   nohup bash scripts/run_clip_base.sh > ~/logs/clip_base.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
O=${CLIP_OUT:-$HOME/fable_outputs/clip_base}
RES=$REPO/results/clip_base
STAGE=${STAGE:-1}
BUDGET_H=${BUDGET_H:-23}
ALL="loveda potsdam vaihingen uavid dlrsd"
PY=$HOME/miniforge3/envs/coninfer/bin/python
X=$REPO/scripts/clip_adapt.py
FILTER="Warning|warn\(|^ *from |no stride recorded|catch-all"
die() { echo "!! $*"; echo "CLIP_BASE_STOPPED  $(date)"; exit 1; }
if pgrep -af 'run_.*\.sh' | grep -v run_clip_base; then die "another runner is active"; fi
T0=$(date +%s)
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_clip_base.md scripts/clip_adapt.py scripts/clip_card.py scripts/coninfer_cache_conv.py scripts/run_clip_base.sh; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 && git diff --quiet HEAD -- "$f" || die "$f is not committed"
done
mkdir -p "$O" "$RES"
echo "######## 0 self-tests  $(date)  code $(git log -1 --format=%h -- scripts/clip_adapt.py)"
$PY "$X" selftest | tail -n 1 | grep -q 'CLIP-ADAPT-SELFTEST PASS' || die "self-test"
$PY scripts/clip_card.py selftest | grep -q PASS || die "card self-test"
W=${MIT_WEIGHTS:-$($PY -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))" | tail -n 1)}
[ -f "$W" ] || die "network weights missing: $W"
[ "$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)" -ge 3 ] || die "under 3 GB free"
cd ~/SegEarth-OV || die "no ~/SegEarth-OV"
[ -z "$(git status --porcelain -- '*.py' configs | grep '^ M')" ] || echo "  note: SegEarth-OV has local edits: $(git status --porcelain | tr '\n' ' ')"
run() {  # tag, arguments: runs one step and requires its DONE line
  local tag=$1; shift
  local h=$(( ($(date +%s) - T0) / 3600 ))
  [ "$h" -lt "$BUDGET_H" ] || die "ASK_USER: ${h} h used (budget ${BUDGET_H}); finished draws are kept"
  echo "#### $tag  $(date)  (${h} h)"
  $PY "$X" "$@" --out "$O" --lr-file "$RES/dev_lr.json" --student-weights "$W" 2>&1 | grep --line-buffered -vE "$FILTER" | tee "$O/last.txt"
  grep -q "^$tag DONE" "$O/last.txt" || die "$tag did not finish"
}
save() {
  cd "$REPO" || die "no $REPO"
  mkdir -p "$RES/logs" && cp "$O"/log_*.txt "$RES/logs/" 2>/dev/null
  cp "$HOME/logs/clip_base.log" "$RES/logs/runner_stage$STAGE.txt" 2>/dev/null
  git add "$RES" && git commit -q -m "Second base model (prereg/predict_clip_base.md): $1

Co-Authored-By: Claude Code <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
  git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
  cd ~/SegEarth-OV || die "no ~/SegEarth-OV"
}
if [ "$STAGE" = 1 ]; then
  if [ ! -f "$RES/dev_lr.json" ] || ! ls "$O"/D_*.npz > /dev/null 2>&1; then
    echo "######## 1 learning rates (pool tiles)  $(date)"
    for ds in $ALL; do run "DEV $ds" dev --dataset $ds; done
    run "PICK" pick
    for ds in $ALL; do run "DEVEDGE $ds" devedge --dataset $ds; done
    run "PICK" pick
    save "learning rates, chosen on pool tiles"
  fi
  if ! ls "$O"/D_*.npz > /dev/null 2>&1; then
    echo "######## 2 smoke  $(date)"
    run "SMOKE uavid" draw --dataset uavid --draws 0 --limit 2
  fi
  echo "######## 3 five and 25 tiles  $(date)"
  for d in 0 1 2; do for ds in $ALL; do run "DRAW1 $ds" draw --dataset $ds --draws $d; done; done
  echo "######## 4 LoveDA region  $(date)"
  run "REGION loveda" region
else
  for d in 0 1 2; do for ds in $ALL; do run "DRAW2 $ds" draw --dataset $ds --draws $d --stage 2; done; done
fi
echo "######## 5 scorecard  $(date)"
cd "$REPO" && $PY scripts/clip_card.py card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/clip_base.json" > "$O/card.txt" 2>&1; tail -n 12 "$O/card.txt"
grep -q "CLIP-CARD DONE" "$O/card.txt" || die "card failed"
save "stage $STAGE scored"
echo "CLIP_BASE_DONE stage $STAGE  $(date)"
