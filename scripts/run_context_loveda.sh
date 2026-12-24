#!/usr/bin/env bash
# LoveDA context for SAM 3 from the reassembled layout (prereg/predict_context_loveda.md).
#   0  synthetic gate; instrumented segmentor; recorded cache for G0; smoke (one tile + one 2048 window)
#   1  window 2048, arms a,f,c, every eligible tile (1,236)        ~1.5 h
#   2  window 1536, arms f,c, the same tiles (--eligible-window 2048) ~1 h
#   3  score (context_spill.py context), commit results/spill/loveda_context.{md,json}, push
# Resumable: finished tiles are skipped. Override with env vars S3_REF (recorded cache), LAYOUT.
#
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_context_loveda.sh > ~/logs/ctx_loveda.log 2>&1 &
#   tail -f ~/logs/ctx_loveda.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=~/outputs
LAYOUT=${LAYOUT:-$REPO/results/context_check/loveda_map.json}
R1=$O/ctx_loveda_2048
R2=$O/ctx_loveda_1536
RES=$REPO/results/spill/loveda_context
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
[ -f "$LAYOUT" ] || die "no layout $LAYOUT (git pull?)"
act segov3 || die "no segov3 env"

echo "######## 0 checks before any long step  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/test_context_spill.py | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"
cd "$SEG3" || die "no $SEG3"
if ! cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py; then
  echo "  installing the instrumented segmentor (reference/segearthov3_segmentor.py)"
  cp "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "could not copy the segmentor"
fi
# G0: the recorded LoveDA SAM 3 cache that stores a prediction (tile 2522 is in every full-split cache)
if [ -z "${S3_REF:-}" ]; then
  for c in "$O/week3_fused/cache" "$O/week2_tau0.5_instrumented/cache" "$O/loveda_full_all/cache" "$O/week3_heads/cache"; do
    python -c "import numpy as np,sys; z=np.load(sys.argv[1]); sys.exit(0 if {'pred','conf','gt'} <= set(z.files) else 1)" \
      "$c/2522.npz" 2>/dev/null && { S3_REF=$c; break; }
  done
fi
[ -n "${S3_REF:-}" ] || die "no recorded LoveDA cache with pred/conf/gt found (set S3_REF=...)"
echo "  layout $LAYOUT"
echo "  G0 reference cache $S3_REF"
COMMON=(--config configs/cfg_loveda.py --layout "$LAYOUT" --per-area 0 --eligible-window 2048)
python "$REPO/scripts/context_spill.py" run "${COMMON[@]}" --window 2048 --arms a,f,c --out "$R1" \
  --smoke --ref-cache "$S3_REF" || die "smoke test failed"

echo "######## 1 window 2048, arms a,f,c  $(date)"
python "$REPO/scripts/context_spill.py" run "${COMMON[@]}" --window 2048 --arms a,f,c --out "$R1" \
  || die "run 1 failed"
echo "######## 2 window 1536, arms f,c  $(date)"
python "$REPO/scripts/context_spill.py" run "${COMMON[@]}" --window 1536 --arms f,c --out "$R2" \
  || die "run 2 failed"

echo "######## 3 score, commit, push  $(date)"
cd "$REPO" || die "no $REPO"
mkdir -p "$(dirname "$RES")"
python scripts/context_spill.py context --run "$R1" --run2 "$R2" --layout "$LAYOUT" --block 4 \
  --ref "$S3_REF" --domain-split 3513 --title "LoveDA: context for SAM 3 from a reassembled layout" \
  --md "$RES.md" --json "$RES.json" || die "scoring failed"
cp ~/logs/ctx_loveda.log "$RES.log.txt" 2>/dev/null || true
git add "$RES.md" "$RES.json" "$RES.log.txt" 2>/dev/null
git commit -q -m "LoveDA context for SAM 3 (prereg/predict_context_loveda.md): scored" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  (GitHub token) and tell Claude"
echo ALL_DONE
