#!/usr/bin/env bash
# The price list (prereg/predict_price_list.md). CPU only, ~1-2 h; reads existing caches, writes results/price_list/.
#
#   conda activate coninfer
#   nohup bash scripts/run_price_list.sh > ~/logs/price_list.log 2>&1 &
#   ONLY=V-ctx re-runs one item and keeps the others
#   grep -aE "^(PRICE|  G)|!!|⛔|DONE|STOPPED" ~/logs/price_list.log
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "do not run in segov3 (conda activate coninfer)"
RES=results/price_list; mkdir -p "$RES" ~/logs
echo "######## self-test  $(date)"
python scripts/test_price_list.py | tail -n 1 | grep -q PASS || die "self-test failed: python scripts/test_price_list.py"
echo "   PRICE-LIST-SELFTEST PASS"
ONLY=${ONLY:-}
item() {   # item base-json target expected-full [extra args]
  [ -n "$ONLY" ] && [ "$ONLY" != "$1" ] && { echo "   $1: kept from the earlier run (ONLY=$ONLY)"; return; }
  echo; echo "######## $1  $(date)"
  python scripts/price_list.py run --item "$1" --base-json "$2" --target "$3" --expect-full "$4" "${@:5}" \
      --json "$RES/$1.json" > ~/logs/price_list_$1.log 2>&1 \
    || { tail -n 12 ~/logs/price_list_$1.log; echo "!! $1 failed"; return; }
  grep -aE "^(PRICE|  G|  A1)" ~/logs/price_list_$1.log
}
item P-ctx  results/fair/potsdam_SegEarth-OV3.json   ${P_CTX:-$HOME/outputs/potsdam_ctx_full/cache}   62.07
item V-ctx  results/fair/vaihingen_SegEarth-OV3.json ${V_CTX:-$HOME/outputs/vaihingen_ctx_full/cache} 63.54 --phase-match   # A1
item U-word results/fair/uavid_SegEarth-OV3.json     ${U_WORD:-$HOME/outputs/uavid_val_lowveg/cache}  60.39
echo; echo "######## score  $(date)"
python scripts/price_list.py score --dir "$RES" --md "$RES/SCORECARD.md" | tail -n 12
git add "$RES" && git commit -q -m "Price list: results (prereg/predict_price_list.md)" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
nf=$(grep -c '^!!' ~/logs/price_list.log 2>/dev/null || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  $nf item(s) failed: see the !! lines"
echo DONE
