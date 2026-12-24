#!/usr/bin/env bash
# Stage 0 ceiling checks (prereg/predict_stage0_ceiling.md). CPU only, recorded caches; ~1-2 h.
#   0  self-test (synthetic) and pre-flight check (records, caches, draws, presence, 49 cells)
#   1  concept: does the class concept carry the precision curve across datasets (S1)
#   2  probe: per-pixel correctness probe, leave one dataset out and in-domain (S2, C1, C2, Z)
#   3  score, commit results/stage0/, pull --rebase, push
# Resumable: sampled datasets and scored datasets under $WORK are skipped.
#   Only after ~/logs/xtile.log ends ALL_DONE. Then:
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_stage0.sh > ~/logs/stage0.log 2>&1 &
#   sleep 3; tail -F ~/logs/stage0.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-~/outputs/stage0}
CELLS=${CELLS:-~/outputs/amortcal/cells}
RES=$REPO/results/stage0
X="$REPO/scripts/stage0_ceiling.py"
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
pgrep -f run_xtile_attn.sh > /dev/null && die "the cross-tile attention runner is still running; wait for ALL_DONE in ~/logs/xtile.log"
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"          # read-only use: nothing is installed
cd "$REPO" || die "no $REPO"
mkdir -p "$RES" "$WORK"
echo "######## 0 self-test, check  $(date)"
python "$X" selftest > /tmp/stage0_selftest.txt 2>&1; tail -n 1 /tmp/stage0_selftest.txt | grep -q 'STAGE0-SELFTEST PASS' \
  || { cat /tmp/stage0_selftest.txt; die "self-test failed"; }
grep -E '✅|⛔' /tmp/stage0_selftest.txt
python "$X" check --cells "$CELLS" || die "pre-flight check failed (a gate?)"
echo "######## 1 concept  $(date)"
python "$X" concept --cells "$CELLS" --json "$RES/concept.json" || die "concept failed"
echo "######## 2 probe  $(date)"
python "$X" probe --work "$WORK" --json "$RES/probe.json" || die "probe failed (a gate?)"
echo "######## 3 score, commit, push  $(date)"
python "$X" score --dir "$RES" --md "$RES/SCORECARD.md" || die "score failed"
cp ~/logs/stage0.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Stage 0 ceiling checks: results" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
