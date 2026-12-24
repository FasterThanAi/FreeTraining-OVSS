#!/usr/bin/env bash
# Learned zero-target-label calibration (prereg/predict_amortcal.md). CPU only, recorded caches; ~1 h (loading).
#   0  self-test (synthetic)
#   1  build: per-cell histograms; gates V0 (draws), VA (A_land within 0.02), VB (same ground truth)
#   2  fit: leave one dataset out; cross-backbone arm
#   3  score, commit results/amortcal/, pull --rebase, push
# Resumable: built cells are skipped.
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_amortcal.sh > ~/logs/amortcal.log 2>&1 &
#   sleep 3; tail -F ~/logs/amortcal.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
CELLS=${CELLS:-~/outputs/amortcal/cells}
RES=$REPO/results/amortcal
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"          # read-only use: nothing is installed
cd "$REPO" || die "no $REPO"
echo "######## 0 self-test  $(date)"
python scripts/amortcal.py selftest | tee /tmp/amortcal_selftest.txt | tail -n 1 | grep -q 'AMORTCAL-SELFTEST PASS' \
  || { cat /tmp/amortcal_selftest.txt; die "self-test failed"; }
echo "######## 1 build  $(date)"
python scripts/amortcal.py build --alt-root ~/outputs/resolve_hist --out "$CELLS" || die "build failed (a gate?)"
echo "######## 2 fit  $(date)"
mkdir -p "$RES"
python scripts/amortcal.py fit --cells "$CELLS" --json "$RES/amortcal.json" || die "fit failed"
echo "######## 3 score, commit, push  $(date)"
python scripts/amortcal.py score --json "$RES/amortcal.json" --md "$RES/SCORECARD.md" || die "score failed"
cp "$CELLS/_build.json" "$RES/build_gates.json"
cp ~/logs/amortcal.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Learned zero-target-label calibration: results" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
