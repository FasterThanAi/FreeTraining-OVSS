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
DS=${1:?dataset, e.g. vaihingen}
REPO=${2:-$HOME/ProC-SAM3}
SRC=$REPO/configs/cfg_$DS.py
DST=$REPO/configs/cfg_${DS}_local.py
POOL=./prompt_pools/cfg_${DS}_expanded_prompt_pool_hybrid_strict.pkl
[ -f "$SRC" ] || { echo "⛔ $SRC not found"; exit 1; }
[ -f "$REPO/$POOL" ] || { echo "⛔ shipped pool $REPO/$POOL not found:"; ls "$REPO/prompt_pools"; exit 1; }
n=$(grep -c "expanded_prompt_pool_path" "$SRC" || true)
[ "$n" = 1 ] || { echo "⛔ expected one expanded_prompt_pool_path line in $SRC, found $n"; exit 1; }
if [ -f "$DST" ] && ! grep -q "make_procsam3_local_cfg" "$DST"; then
  echo "  $DST exists and was written by hand: left as is"; grep -n "expanded_prompt_pool_path" "$DST"
  exit 0
fi
{ echo "# written by FreeTraining-OVSS/scripts/make_procsam3_local_cfg.sh from cfg_$DS.py: pool path only"
  sed -E "s#(expanded_prompt_pool_path *= *)['\"][^'\"]*['\"]#\1'$POOL'#" "$SRC"; } > "$DST"
echo "=== $SRC -> $DST"
diff "$SRC" "$DST" || true
[ "$(diff "$SRC" "$DST" | grep -c '^[<>]')" -le 3 ] || { echo "⛔ more than the pool line changed"; exit 1; }
grep -q "'$POOL'" "$DST" || { echo "⛔ pool path not set"; exit 1; }
(cd "$REPO" && sha256sum "$POOL")
