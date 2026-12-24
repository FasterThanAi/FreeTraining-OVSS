#!/usr/bin/env bash
# Price robustness (prereg/predict_price_robustness.md): scene-bootstrap intervals, grid brackets, equal-budget gap,
# threshold firing and units, for every label-value cell and every priced free choice. CPU only (~3-4 h), no GPU,
# reads the same caches as run_label_value*.sh and run_price_list.sh, writes results/price_robust/ only.
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_price_robust.sh > ~/logs/price_robust.log 2>&1 &
#   grep -aE "^(LEV|PRICE|  ROBUST|  bootstrap)|fires|!!|⛔|DONE|STOPPED" ~/logs/price_robust.log
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done (see the !! line above)"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "do not run in segov3 (conda activate coninfer)"
B=${B:-400}
RES=results/price_robust; ALT=~/outputs/resolve_hist; mkdir -p "$RES/items" ~/logs
echo "######## self-tests  $(date)"
python scripts/test_label_value.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_label_value.py"
python scripts/test_price_list.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_price_list.py"
echo "   LABEL-VALUE-SELFTEST PASS, PRICE-LIST-SELFTEST PASS"
ds_run() {   # dataset scene-args...
  echo; echo "######## $1  $(date)"
  python scripts/label_value.py run --dataset "$1" --fair-json "results/fair/${1}_*.json" --alt-root "$ALT" \
      --boot "$B" "${@:2}" --json "$RES/$1.json" > ~/logs/price_robust_$1.log 2>&1 \
    || { tail -n 15 ~/logs/price_robust_$1.log; echo "!! $1 failed"; return; }
  grep -aE "^(LEV|LABEL_VALUE)|bootstrap|fires|absent" ~/logs/price_robust_$1.log
}
ds_run loveda    --scene-block 100
ds_run potsdam   --scene-re '^(\d+_\d+)_'
ds_run vaihingen --scene-re '(area\d+)(?=_)'
ds_run uavid     --scene-re '([a-z]+[0-9]+)(?=[-_][0-9]+$)'
ds_run dlrsd                                       # every image is its own scene
item() {     # item base-json target expected-full scene-args...
  echo; echo "######## $1  $(date)"
  python scripts/price_list.py run --item "$1" --base-json "$2" --target "$3" --expect-full "$4" --boot "$B" "${@:5}" \
      --json "$RES/items/$1.json" > ~/logs/price_robust_$1.log 2>&1 \
    || { tail -n 12 ~/logs/price_robust_$1.log; echo "!! $1 failed"; return; }
  grep -aE "^(PRICE|  G|  A1|  ROBUST)" ~/logs/price_robust_$1.log
}
item P-ctx  results/fair/potsdam_SegEarth-OV3.json   ${P_CTX:-$HOME/outputs/potsdam_ctx_full/cache}   62.07 --scene-re '^(\d+_\d+)_'
item V-ctx  results/fair/vaihingen_SegEarth-OV3.json ${V_CTX:-$HOME/outputs/vaihingen_ctx_full/cache} 63.54 --phase-match --scene-re '(area\d+)(?=_)'
item U-word results/fair/uavid_SegEarth-OV3.json     ${U_WORD:-$HOME/outputs/uavid_val_lowveg/cache}  60.39 --scene-re '([a-z]+[0-9]+)(?=[-_][0-9]+$)'
echo; echo "######## score  $(date)"
python scripts/price_robust_score.py --dir "$RES" --md "$RES/SCORECARD.md" || echo "!! scorer failed"
git add "$RES" && git commit -q -m "Price robustness: results (prereg/predict_price_robustness.md)" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
nf=$(grep -c '^!!' ~/logs/price_robust.log 2>/dev/null || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  $nf step(s) failed: see the !! lines"
echo DONE
