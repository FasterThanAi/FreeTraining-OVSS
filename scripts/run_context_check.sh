#!/usr/bin/env bash
# Context feasibility on two more benchmarks, CPU only, no model (scripts/context_dataset_check.py).
#   iSAID   how much of each evaluated 896 patch has real source image around it (from the masks)
#   LoveDA  can its 1024 tiles be put back together by edge matching (controls: LoveDA quadrants and
#           Potsdam, whose tile names carry their boxes)
# Writes results/context_check/, commits and pushes. Safe to re-run.
#
#   cd ~/FreeTraining-OVSS && git pull && nohup bash scripts/run_context_check.sh > ~/logs/context_check.log 2>&1 &
#   tail -f ~/logs/context_check.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
OUT=$REPO/results/context_check
LOVEDA=${LOVEDA:-~/data/loveda/img_dir}
ISAID_MASKS=${ISAID_MASKS:-~/data/isaid_raw/ValidationData/val/Semantic_masks/images/images}
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
mkdir -p "$OUT"
act segov3 || die "no segov3 env"
cd "$REPO" || die "no $REPO"
CHK="python $REPO/scripts/context_dataset_check.py"

echo "######## 0 synthetic gate  $(date)"
$CHK selftest | tail -n 1 | grep -q 'SELFTEST PASS' || die "selftest failed"

echo "######## 1 iSAID  $(date)"
if [ ! -d "$ISAID_MASKS" ]; then             # look for the full-image colour masks anywhere under ~/data
  f=$(find ~/data -name '*_instance_color_RGB.png' -size +100k 2>/dev/null | head -n 1)
  [ -n "$f" ] && ISAID_MASKS=$(dirname "$f")
fi
if [ -d "$ISAID_MASKS" ]; then
  DOTA=$(find ~/data -maxdepth 6 -type d \( -iname images -o -iname 'val*' \) -not -path '*ann_dir*' \
         -not -ipath '*mask*' 2>/dev/null \
         | while read -r d; do ls "$d"/P0*.png >/dev/null 2>&1 && ! ls "$d"/P0*_instance* >/dev/null 2>&1 && echo "$d"; done | head -n 1)
  echo "  masks: $ISAID_MASKS"; echo "  DOTA images: ${DOTA:-none found}"
  $CHK isaid --raw-masks "$ISAID_MASKS" --patch-dir "$SEG3/data/iSAID/ann_dir/val" \
      --img-dir "$SEG3/data/iSAID/img_dir/val" --raw-images "${DOTA:-}" \
      --md "$OUT/isaid.md" --json "$OUT/isaid.json" || echo "  (iSAID check reported a problem; see $OUT/isaid.md)"
else
  echo "  ⛔ no iSAID masks found (set ISAID_MASKS=...); skipping" | tee "$OUT/isaid.md"
fi

echo "######## 2 LoveDA  $(date)"
[ -d "$LOVEDA/val" ] || die "no $LOVEDA/val (set LOVEDA=... to the folder holding img_dir/{val,train,test})"
cd "$SEG3" || die "no $SEG3"
read -r PIMG _ _ < <(python "$REPO/scripts/context_spill.py" dirs --config configs/cfg_potsdam.py | tail -n 1)
cd "$REPO" || die "no $REPO"
KNOWN=(); [ -d "${PIMG:-/nonexistent}" ] && KNOWN=(--known-dir "$PIMG") || echo "  (Potsdam dir not found: quadrant control only)"
$CHK jigsaw --target "$LOVEDA/val" --pool "$LOVEDA/train,$LOVEDA/test" "${KNOWN[@]}" \
    --mosaic-dir "$OUT/loveda_mosaics" --mosaic-px 64 --map-out "$OUT/loveda_map.json" \
    --md "$OUT/loveda.md" --json "$OUT/loveda.json" || echo "  (LoveDA check: see $OUT/loveda.md)"

echo "######## 3 commit  $(date)"
cp ~/logs/context_check.log "$OUT/run_log.txt" 2>/dev/null || true
git add "$OUT" && git commit -q -m "Context feasibility checks: iSAID patch context and LoveDA reassembly" \
  || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  (GitHub token) and tell Claude"
echo ALL_DONE
