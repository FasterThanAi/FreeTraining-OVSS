#!/usr/bin/env bash
# A panel of released specialists added to untuned SAM 3 (prereg/predict_specialist_panel.md). GPU, about 2-4 h.
#   0 self-tests  1 wait for the GPU (one job at a time)  2 predict (procsam3 python)  3 score, commit, push
#   cd ~/fable-ovss && nohup bash scripts/run_specialist_panel.sh > ~/logs/panel.log 2>&1 &
#   sleep 3; tail -F ~/logs/panel.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/fable_outputs/panel}
RES=$REPO/results/specialist_panel
BRANCH=fable/research
PY_CPU=$HOME/miniforge3/envs/segov3/bin/python        # read-only use
PY_GPU=$HOME/miniforge3/envs/procsam3/bin/python      # read-only use
die() { echo "!! $*" >&2; exit 1; }
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "not on $BRANCH"
git log -1 --format=%H -- prereg/predict_specialist_panel.md | grep -q . || die "the pre-registration is not committed"
[ -s "$HOME/fable_outputs/a1_tree/manifest.json" ] || die "no A1 manifest"
mkdir -p "$OUT" "$RES"
echo "######## 0 self-tests  $(date)"
nice -n 10 $PY_CPU scripts/specialist_panel.py selftest > "$OUT/selftest.txt" 2>&1
tail -n 1 "$OUT/selftest.txt" | grep -q 'SPECIALIST-PANEL-SELFTEST PASS' || { tail -n 30 "$OUT/selftest.txt"; die "self-test failed"; }
CUDA_VISIBLE_DEVICES= nice -n 10 $PY_GPU scripts/specialist_panel.py selftest-predict > "$OUT/selftest_predict.txt" 2>&1
tail -n 1 "$OUT/selftest_predict.txt" | grep -q 'SPECIALIST-PANEL-PREDICT-SELFTEST PASS' || { tail -n 30 "$OUT/selftest_predict.txt"; die "predict self-test failed"; }
echo "  both self-tests pass"
echo "######## 1 waiting for the GPU  $(date)"
while pgrep -f "run_rskt_price.sh|run_prompt_stagec.sh|run_zero_label.sh|chain_rskt" > /dev/null || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 60; done
echo "######## 2 predict  $(date)"
$PY_GPU scripts/specialist_panel.py predict --out "$OUT" || die "predict stopped (a gate?)"
echo "######## 3 score, commit, push  $(date)"
nice -n 10 $PY_CPU scripts/specialist_panel.py score --out "$OUT" 2>&1 | grep -Ev "⚠️|note:|cache meta|⭐ no"; [ "${PIPESTATUS[0]}" = 0 ] || die "score stopped (a gate?)"
[ -s "$RES/SCORECARD.md" ] || die "score wrote no scorecard"
cp ~/logs/panel.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Specialist panel on untuned SAM 3: results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "$BRANCH" && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase origin $BRANCH && git push origin $BRANCH"
echo ALL_DONE
