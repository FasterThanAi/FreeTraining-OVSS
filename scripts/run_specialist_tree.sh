#!/usr/bin/env bash
# A released tree-cover specialist against SAM 3 (prereg/predict_specialist_tree.md). GPU, about 1-2 h.
#   0  self-tests (segov3: composition/scoring; procsam3: windowing with a fake model)
#   1  prep (segov3, CPU): manifest of the recorded draw-0 evaluation tiles
#   2  WAIT until Stage C has left the GPU, then predict (procsam3, GPU). Resumable per dataset.
#   3  score (segov3, CPU): gates G-A, G-C, G-grid, G-id; scorecard; commit, pull --rebase, push to fable/research
# Reads ~/outputs and ~/SegEarth-OV-3/data, writes only ~/fable_outputs/a1_tree and results/specialist_tree.
#   cd ~/fable-ovss && nohup bash scripts/run_specialist_tree.sh > ~/logs/a1tree.log 2>&1 &
#   sleep 3; tail -F ~/logs/a1tree.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/fable_outputs/a1_tree}
RES=$REPO/results/specialist_tree
BRANCH=fable/research
PY_CPU=$HOME/miniforge3/envs/segov3/bin/python        # read-only use: nothing is installed
PY_GPU=$HOME/miniforge3/envs/procsam3/bin/python      # read-only use: nothing is installed
die() { echo "!! $*" >&2; exit 1; }
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on $BRANCH"
git log -1 --format=%H -- prereg/predict_specialist_tree.md | grep -q . || die "the pre-registration is not committed"
mkdir -p "$OUT" "$RES"
echo "######## 0 self-tests  $(date)"
nice -n 10 $PY_CPU scripts/specialist_tree.py selftest > "$OUT/selftest.txt" 2>&1
tail -n 1 "$OUT/selftest.txt" | grep -q 'SPECIALIST-TREE-SELFTEST PASS' || { tail -n 40 "$OUT/selftest.txt"; die "self-test failed"; }
nice -n 10 $PY_GPU scripts/specialist_tree.py selftest-predict > "$OUT/selftest_predict.txt" 2>&1
tail -n 1 "$OUT/selftest_predict.txt" | grep -q 'SPECIALIST-TREE-PREDICT-SELFTEST PASS' || { tail -n 40 "$OUT/selftest_predict.txt"; die "predict self-test failed"; }
echo "  both self-tests pass"
echo "######## 1 prep  $(date)"
nice -n 10 $PY_CPU scripts/specialist_tree.py prep --out "$OUT" 2>&1 | grep -v "⚠️\|note:\|cache meta\|⭐" || die "prep failed"
[ -s "$OUT/manifest.json" ] || die "no manifest"
echo "######## 2 waiting for the GPU (one GPU job at a time)  $(date)"
while pgrep -f "run_prompt_stagec.sh" > /dev/null || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 60; done
echo "  GPU free  $(date)"
$PY_GPU scripts/specialist_tree.py predict --out "$OUT" || die "predict stopped (a gate?)"
echo "######## 3 score, commit, push  $(date)"
nice -n 10 $PY_CPU scripts/specialist_tree.py score --out "$OUT" 2>&1 | grep -v "⚠️\|note:\|cache meta\|⭐" ; [ "${PIPESTATUS[0]}" = 0 ] || die "score stopped (a gate?)"
[ -s "$RES/SCORECARD.md" ] || die "score wrote no scorecard"
cp ~/logs/a1tree.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Tree-cover specialist against SAM 3 (direction A, step A1): results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" \
  && git pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "$BRANCH" && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase origin $BRANCH && git push origin $BRANCH"
echo ALL_DONE
