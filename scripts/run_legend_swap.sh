#!/usr/bin/env bash
# Legend-swap test (prereg/predict_legend_swap.md). GPU ~30-40 min, budget stop 3 h (ASK_USER); CPU ~25 min.
#   0  waits for every earlier GPU runner (including the concept-bank run); self-test, committed code, disk >= 3 GB
#   1  smoke: LoveDA, 2 tiles; projection > 3 h stops with ASK_USER
#   2  per dataset and split: cache the legend words and the four names (resumable)
#   3  score (CPU), scorecard, commit, push
#   nohup bash scripts/run_legend_swap.sh > ~/logs/legend_swap.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${LEGEND_SWAP_OUT:-$HOME/fable_outputs/legend_swap}
RES=$REPO/results/legend_swap
ONLY=${ONLY:-loveda potsdam vaihingen}
BUDGET_H=${BUDGET_H:-3}
X="$REPO/scripts/legend_swap.py"
W="$REPO/scripts/cache_word_scores.py"
die() { echo "!! $*"; echo "LEGEND_SWAP_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=configs/cfg_loveda.py [potsdam]=configs/cfg_potsdam.py [vaihingen]=configs/cfg_vaihingen.py)
declare -A STRIDE=([loveda]=8 [potsdam]=4 [vaihingen]=4)
declare -A ROOT=([loveda]=data/LoveDA [potsdam]=data/Potsdam [vaihingen]=data/Vaihingen)
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded|bg_idx|cache meta"

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_|run_[c]oncept_bank|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
T0=$(date +%s)
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
for f in prereg/predict_legend_swap.md scripts/legend_swap.py scripts/cache_word_scores.py scripts/run_legend_swap.sh; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
  git diff --quiet HEAD -- "$f" || die "$f differs from the committed version"
done
echo "  code: $(git log -1 --format=%h -- scripts/legend_swap.py) (legend_swap.py), pre-registration $(git log -1 --format=%h -- prereg/predict_legend_swap.md)"
mkdir -p "$O" "$RES"
python "$X" --self-test > "$O/selftest.txt" 2>&1; grep -q 'self-test passed' "$O/selftest.txt" || { cat "$O/selftest.txt"; die "self-test failed"; }
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 3 ] || die "ASK_USER: only ${free} GB free (need 3)"
for ds in $ONLY; do
  python "$X" prepare --dataset "$ds" --out "$O/$ds" 2>&1 | grep -Ev "$FILTER" || die "prepare $ds failed"
done
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"

echo "######## 1 smoke: LoveDA, 2 tiles  $(date)"
rm -rf "$O/smoke"
python "$W" --config "${CFG[loveda]}" --pool "$O/loveda/pool.json" --tiles "$O/loveda/tiles_ev.txt" \
  --img-dir data/LoveDA/img_dir/val --ann-dir data/LoveDA/ann_dir/val --stride 8 --limit 2 --out "$O/smoke" 2>&1 \
  | grep -Ev "$FILTER" | tee "$O/smoke_log.txt"
[ -f "$O/smoke/_gates.json" ] || die "smoke test wrote no gates"
spt=$(grep -Eo '[0-9.]+ s/tile' "$O/smoke_log.txt" | tail -n 1 | grep -Eo '^[0-9.]+')
[ -n "$spt" ] || die "smoke test printed no s/tile"
proj=$(python -c "print(round($spt * 1500 / 3600 * 1.15 + 0.3, 1))")      # 1500 tiles at LoveDA's s/tile, +15%, +loads
echo "  smoke: ${spt} s/tile; projected GPU time ${proj} h (budget ${BUDGET_H} h)"
python -c "import sys; sys.exit(0 if $proj <= $BUDGET_H else 1)" || die "ASK_USER: projected ${proj} h > ${BUDGET_H} h"

echo "######## 2 caches  $(date)"
for ds in $ONLY; do
  for sp in ev cal; do
    [ -f "$O/$ds/tiles_$sp.txt" ] || continue
    split=val; [ "$sp" = cal ] && split=train
    echo "  ---- $ds $sp ($split)  $(date)"
    python "$W" --config "${CFG[$ds]}" --pool "$O/$ds/pool.json" --tiles "$O/$ds/tiles_$sp.txt" \
      --img-dir "${ROOT[$ds]}/img_dir/$split" --ann-dir "${ROOT[$ds]}/ann_dir/$split" --stride "${STRIDE[$ds]}" \
      --out "$O/$ds/cache_$sp" 2>&1 | grep -Ev "$FILTER"
    want=$(wc -w < "$O/$ds/tiles_$sp.txt")
    n=$(ls "$O/$ds/cache_$sp" | grep -c '\.npz$')
    [ "$n" -eq "$want" ] || die "$ds $sp cache has $n of $want tiles"
  done
  el=$(( ($(date +%s) - T0) / 3600 ))
  [ "$el" -lt "$BUDGET_H" ] || die "ASK_USER: budget ${BUDGET_H} h reached after $ds"
done

echo "######## 3 scoring (CPU)  $(date)"
cd "$REPO" || die "no $REPO"
files=()
for ds in $ONLY; do
  python "$X" score --dataset "$ds" --dir "$O/$ds" --out "$RES/$ds.json" 2>&1 | grep -Ev "$FILTER" | tee "$RES/score_log_$ds.txt"
  [ -f "$RES/$ds.json" ] || die "$ds scoring wrote nothing"
  grep -q '"stopped": "gate"' "$RES/$ds.json" && die "G-leg FAILED on $ds: root cause before anything is read"
  grep -q 'SCORED' "$RES/score_log_$ds.txt" || die "$ds scoring stopped (G-def or error): see $RES/score_log_$ds.txt"
  files+=("$RES/$ds.json")
done
python "$X" card --files "${files[@]}" --out "$RES/SCORECARD.md" > /dev/null || die "scorecard failed"
cat "$RES/SCORECARD.md"
git add "$RES" && git commit -q -m "Legend-swap test (prereg/predict_legend_swap.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" || die "commit failed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "LEGEND_SWAP_DONE  $(date)"
