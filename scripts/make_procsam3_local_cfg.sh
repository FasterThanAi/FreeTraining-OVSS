#!/usr/bin/env bash
# Write ProC-SAM3's configs/cfg_<DS>_local.py: its shipped cfg_<DS>.py with ONE change, the prompt-pool path.
#
# Why: the released configs point at prompt_pools/cfg_<DS>_pgrf_max_expanded_prompt_pool_hybrid_strict.pkl,
# but the repo ships prompt_pools/cfg_<DS>_expanded_prompt_pool_hybrid_strict.pkl (no "pgrf_max"), for every
# dataset (checked on GitHub 19 Oct). Unpatched, their eval.py would REGENERATE the pool with Qwen3-VL, which
# is no longer the published method; our frozen check refuses instead. Pointing the config at the shipped file
# is the fix. Nothing else in the config changes (dataset paths are overridden on the command line by
# --img-dir/--ann-dir). Prints the diff and the pool's sha256. Idempotent.
#
#   bash ~/FreeTraining-OVSS/scripts/make_procsam3_local_cfg.sh vaihingen [REPO]
set -euo pipefail
trap 'rm -f "${DST:-}.tmp"' EXIT
DS=${1:?dataset, e.g. vaihingen}
REPO=${2:-$HOME/ProC-SAM3}
SRC=$REPO/configs/cfg_$DS.py
DST=$REPO/configs/cfg_${DS}_local.py
POOL=./prompt_pools/cfg_${DS}_expanded_prompt_pool_hybrid_strict.pkl
[ -f "$SRC" ] || { echo "⛔ $SRC not found"; exit 1; }
[ -f "$REPO/$POOL" ] || { echo "⛔ shipped pool $REPO/$POOL not found:"; ls "$REPO/prompt_pools"; exit 1; }
n=$(grep -c "expanded_prompt_pool_path" "$SRC" || true)
[ "$n" = 1 ] || { echo "⛔ expected one expanded_prompt_pool_path in $SRC, found $n"; exit 1; }
# the value may sit on the line after the key (their configs are mmengine dumps), so replace the PATH itself,
# which must occur exactly once
m=$(grep -oE "\./prompt_pools/[^'\"]*\.pkl" "$SRC" | wc -l)
[ "$m" = 1 ] || { echo "⛔ expected one prompt_pools/*.pkl path in $SRC, found $m"; exit 1; }
if [ -f "$DST" ] && ! grep -q "make_procsam3_local_cfg" "$DST"; then
  echo "  $DST exists and was written by hand: left as is"; grep -n "expanded_prompt_pool_path" "$DST"
  exit 0
fi
{ echo "# written by FreeTraining-OVSS/scripts/make_procsam3_local_cfg.sh from cfg_$DS.py: pool path only"
  sed -E "s#\./prompt_pools/[^'\"]*\.pkl#$POOL#" "$SRC"; } > "$DST.tmp"
echo "=== $SRC -> $DST"
diff "$SRC" "$DST.tmp" || true
[ "$(diff "$SRC" "$DST.tmp" | grep -c '^[<>]')" -le 3 ] || { echo "⛔ more than the pool line changed"; exit 1; }
grep -qF "$POOL" "$DST.tmp" || { echo "⛔ pool path not set"; exit 1; }
mv "$DST.tmp" "$DST"      # a failed check never leaves a half-made config behind
(cd "$REPO" && sha256sum "$POOL")
