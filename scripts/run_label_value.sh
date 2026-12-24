#!/usr/bin/env bash
# The label value of a published step (prereg/predict_label_value.md). CPU only, ~1-2 h, no GPU,
# writes nothing but results/label_value/. Needs any env with numpy (coninfer is fine).
#
#   conda activate coninfer
#   nohup bash scripts/run_label_value.sh > ~/logs/label_value.log 2>&1 &
#   grep -aE "^(LEV|LABEL_VALUE)|!!|⛔|DONE|STOPPED" ~/logs/label_value.log
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "do not run in segov3 (conda activate coninfer)"
RES=results/label_value; mkdir -p "$RES" ~/logs
echo "######## self-test  $(date)"
python scripts/test_label_value.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_label_value.py"
echo "   LABEL-VALUE-SELFTEST PASS"
for ds in loveda potsdam dlrsd; do
  echo; echo "######## $ds  $(date)"
  python scripts/label_value.py run --dataset "$ds" --fair-json "results/fair/${ds}_*.json" \
      --alt-root ~/outputs/resolve_hist --json "$RES/$ds.json" > ~/logs/label_value_$ds.log 2>&1 \
    || { tail -n 15 ~/logs/label_value_$ds.log; echo "!! $ds failed"; continue; }
  grep -aE "^(LEV|LABEL_VALUE)|absent|V1" ~/logs/label_value_$ds.log
done
echo; echo "######## score  $(date)"
python scripts/label_value.py score --dir "$RES" --md "$RES/SCORECARD.md" | tail -n 14
git add "$RES" && git commit -q -m "Label value of a published step: results (prereg/predict_label_value.md)" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
nf=$(grep -c '^!!' ~/logs/label_value.log 2>/dev/null || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  $nf step(s) failed: see the !! lines"
echo DONE
