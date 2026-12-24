#!/usr/bin/env bash
# prereg/predict_coninfer_batch_permutation.md. GPU, workstation, ~14 ConInfer passes (~2-3 h), then CPU scoring.
#   per dataset (LoveDA, Potsdam): G0 sorted order at batch 50 (gate), then 3 random orders at batch 8 and 50.
#   Each pass: --cache-full cache (grid stride 2; fair_eval needs full scores for lever 2) -> fair_eval on the recorded draws -> cache deleted.
#
#   cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#   nohup bash scripts/run_coninfer_batchperm.sh > ~/logs/batchperm.log 2>&1 &
#   tail -f ~/logs/batchperm.log            # ends with DONE (or STOPPED and a !! line)
#
# Resumable: an arm whose JSON exists in results/batchperm/ is skipped. Nothing recorded is touched.
#
# Amendment A2 (20 more random orders at batch 50, numpy seeds 1000k+7 for k = 4..23; ~40 passes, ~6-8 h):
#   nohup env PERMS="$(seq -s ' ' 4 23)" SIZES=50 bash scripts/run_coninfer_batchperm.sh > ~/logs/batchperm_a2.log 2>&1 &
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
die() { echo "!! $*"; echo "STOPPED — not done (see the !! line above)"; exit 1; }
[ "${CONDA_DEFAULT_ENV:-}" = coninfer ] || die "activate the coninfer env first (never segov3)"
REPO=$(pwd); RES=$REPO/results/batchperm; LOG=~/logs/batchperm; O=~/outputs/batchperm
CONINFER=${CONINFER:-~/ConInfer}; CONINFER=${CONINFER/#\~/$HOME}
mkdir -p "$RES/orders" "$LOG" "$O"
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER (set CONINFER=...)"
python scripts/test_fair_eval.py > "$LOG/test_fair_eval.log" 2>&1 || die "fair_eval self-test failed"
python scripts/batchperm_score.py --selftest | grep -q PASS || die "scorer self-test failed"
declare -A TAU=([loveda]=0.8 [potsdam]=0.1)
declare -A SPLIT=([loveda]="--group-block 100" [potsdam]="--group-re ^(\d+_\d+)_")
declare -A G0=([loveda]=39.79 [potsdam]=50.52)
PERMS=${PERMS:-1 2 3}; SIZES=${SIZES:-8 50}
echo "   orders k = $PERMS, batch sizes $SIZES" 
pick() {
  local c=( $(cd "$CONINFER/configs_ConInfer" && ls "cfg_$1"*.py 2>/dev/null) )
  local p=( $(printf '%s\n' "${c[@]}" | grep -- 1gpu) )
  [ ${#p[@]} -eq 1 ] && { echo "configs_ConInfer/${p[0]}"; return; }
  [ ${#c[@]} -eq 1 ] && { echo "configs_ConInfer/${c[0]}"; return; }
  die "cannot pick a ConInfer config for $1 (${c[*]})"
}
orders() {   # write the sorted list and the permutations k in $PERMS (prereg seeds 1000k+7), stems without suffix
  local ds=$1 cfg=$2
  (cd "$CONINFER" && python - "$cfg" "$RES/orders" "$ds" $PERMS <<'PY'
import os, sys
import numpy as np
from mmengine.config import Config
cfg, out, ds = sys.argv[1:4]
ks = [int(k) for k in sys.argv[4:]] or [1, 2, 3]
d = Config.fromfile(cfg).test_dataloader.dataset
root = d.get('data_root', '') or ''
img = os.path.join(root, d.data_prefix['img_path'])
# the config may not set img_suffix (LoveDA/Potsdam take it from the dataset class): read it off the folder
files = os.listdir(img)
suf = d.get('img_suffix') or max(('.png', '.jpg', '.tif', '.tiff'), key=lambda e: sum(f.endswith(e) for f in files))
stems = sorted(f[:-len(suf)] for f in files if f.endswith(suf))
assert stems, f'no images with suffix {suf} in {img}'
other = [f for f in files if not f.endswith(suf)]
assert not other, f'{len(other)} files in {img} without suffix {suf}, e.g. {other[:3]}'
sp = os.path.join(out, f'{ds}_sorted.txt')
if os.path.isfile(sp):   # a later amendment must see the same tiles in the same sorted order
    assert open(sp).read().split() == stems, f'{ds}: tile list differs from the recorded sorted order'
open(sp, 'w').write('\n'.join(stems) + '\n')
for k in ks:
    p = np.random.default_rng(1000 * k + 7).permutation(len(stems))
    open(os.path.join(out, f'{ds}_perm{k}.txt'), 'w').write('\n'.join(stems[i] for i in p) + '\n')
print(f'   {ds}: {len(stems)} tiles, suffix {suf}')
PY
  ) || die "could not list $ds tiles"
}
arm() {   # ds order bs
  local ds=$1 ord=$2 bs=$3 name="ConInfer-b$3-$2"
  local J=$RES/${ds}_${name}.json
  [ -f "$J" ] && { echo "   $name exists, skipped"; return 0; }
  local C=$O/${ds}_${name} L=$LOG/${ds}_${name}.log
  local AF=$RES/orders/${ds}_${ord}.txt
  run() { (cd "$CONINFER" && python "$REPO/scripts/coninfer_cache.py" --config "$CFG" --cache-full --cache-stride 2 \
             --out "$C/cache" --work-dir "$C/work" "$@" \
             --cfg-options test_dataloader.batch_size="$bs" test_dataloader.dataset.ann_file="$AF") > "$L" 2>&1; }
  echo "   $ds $name  $(date +%H:%M)"
  rm -rf "${C:?}"; run
  if ! grep -q ALL_DONE "$L" && grep -qi "out of memory" "$L"; then
    echo "   CUDA out of memory: encoder in chunks of 8 (GMM still over the whole batch)"
    rm -rf "${C:?}"; CONINFER_CHUNK=8 run --extra-module "$REPO/configs/fair/coninfer_chunk.py"
  fi
  grep -q ALL_DONE "$L" || { tail -n 10 "$L"; die "$ds $name cache failed ($L)"; }
  grep -q "cache does NOT describe" "$L" && die "$ds $name: rule check failed"
  local EV; EV=$(grep -aoE "mIoU: [0-9.]+" "$L" | tail -n 1 | awk '{print $2}')
  echo "      eval.py mIoU $EV"
  if [ "$ord" = sorted ]; then
    python - "$EV" "${G0[$ds]}" <<'PY' || die "G0: sorted ann_file at batch 50 does not reproduce the recorded mIoU"
import sys; v, r = map(float, sys.argv[1:]); print(f'      G0 {v:.2f} vs recorded {r:.2f}', '✅' if abs(v - r) <= 0.05 else '⛔'); sys.exit(abs(v - r) > 0.05)
PY
  fi
  set -f; read -ra sp <<< "${SPLIT[$ds]}"; set +f
  python scripts/fair_eval.py --cache "$C/cache" --name "$name" --dataset "$ds" --grid-stride 2 \
      --tau "${TAU[$ds]}" --expect "$EV" "${sp[@]}" --json "$J" > "$LOG/fair_${ds}_${name}.log" 2>&1 \
    || { tail -n 8 "$LOG/fair_${ds}_${name}.log"; die "fair_eval failed for $ds $name"; }
  grep -E "^FAIR|gate:" "$LOG/fair_${ds}_${name}.log" | sed 's/^/      /'
  rm -rf "${C:?}"
}
for ds in loveda potsdam; do
  echo; echo "######## $ds  $(date)"
  CFG=$(pick "$ds") || exit 1
  orders "$ds" "$CFG"
  arm "$ds" sorted 50
  for k in $PERMS; do for bs in $SIZES; do arm "$ds" "perm$k" "$bs"; done; done
done
echo; echo "######## score  $(date)"
python scripts/batchperm_score.py --dir "$RES" --md "$RES/SCORECARD.md" || die "scorer failed"
git add "$RES" && git commit -q -m "ConInfer batch-order permutations: results, orders $PERMS at batch $SIZES (prereg/predict_coninfer_batch_permutation.md)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  and tell Claude"
echo DONE
