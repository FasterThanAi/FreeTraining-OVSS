#!/usr/bin/env bash
# Fine-tuned SAM 3 with labels from one LoveDA region (prereg/predict_sam3ft_region.md). GPU, segov3, ~2.5-3 h.
#   0  waits for the fine-tuning phases, the ensemble control and the 200-tile fused fine-tune; self-test, files, disk
#   1  smoke: region 0, 2 tiles, 3 steps (gates G-init, G-sub, G-reg, G-restore, G-gt)
#   2  regions 0-2, n = 25 and 200 (resumable per unit), scorecard, commit, push
#   nohup bash scripts/run_sam3ft_region.sh > ~/logs/sam3ft_region.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${SAM3FT_OUT:-$HOME/fable_outputs/sam3ft}
LCD=$HOME/fable_outputs/label_curve
RES=$REPO/results/sam3ft
X="$REPO/scripts/sam3ft_region.py"
die() { echo "!! $*"; echo "SAM3FT_REGION_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u

echo "######## waiting for other GPU runners  $(date)"
while pgrep -f "run_[s]am3_finetune|run_[s]am3ft_ens|run_[s]am3ft_f200|run_[s]am3ft_fuse|run_[c]pr_audit|run_[r]evision_gpu|run_[t]10_|run_[p]rompt_stage|run_[h]eo_audit" > /dev/null; do sleep 120; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do sleep 60; done
echo "  GPU free  $(date)"

echo "######## 0 self-test, files, paths, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
git ls-files --error-unmatch prereg/predict_sam3ft_region.md > /dev/null 2>&1 || die "pre-registration not committed"
python "$X" selftest > "$O/region_selftest.txt" 2>&1; tail -n 1 "$O/region_selftest.txt" | grep -q 'SAM3FT-REGION-SELFTEST PASS' \
  || { cat "$O/region_selftest.txt"; die "self-test failed"; }
for d in 0 1 2; do
  [ -f "$LCD/levR_loveda_d${d}.json" ] || die "missing G3 lever fit levR_loveda_d${d}"
  for n in 25 200; do [ -f "$LCD/R_loveda_d${d}_n${n}.npz" ] || die "missing G3 unit R_loveda_d${d}_n${n}"; done
done
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 2 ] || die "only ${free} GB free"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
IMG=$(python - <<'PY'
import os
from mmengine.config import Config
d = Config.fromfile('configs/cfg_loveda.py').test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
PY
) || die "no LoveDA image path"
echo "  LoveDA images: $IMG"

echo "######## 1 smoke  $(date)"
rm -rf "$O/smoke_region"; mkdir -p "$O/smoke_region"
python "$X" run --config configs/cfg_loveda.py --img "$IMG" --out "$O/smoke_region" --draws 0 --limit 2 2>&1 \
  | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" | tail -n 12
grep -q "smoke ok" "$O/smoke_region/region_loveda.txt" || die "smoke failed"

echo "######## 2 runs  $(date)"
python "$X" run --config configs/cfg_loveda.py --img "$IMG" --out "$O" 2>&1 \
  | grep --line-buffered -vE "Warning|warn\(|^ *from |recompute_context|no stride recorded" | tee -a "$O/region_run_loveda.txt"
tail -n 1 "$O/region_run_loveda.txt" | grep -q "REGION loveda DONE" || die "stopped (see $O/region_run_loveda.txt)"

echo "######## 3 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --dir "$O" --md "$RES/SCORECARD_region.md" --json "$RES/sam3ft_region.json" > "$O/card_region.txt" 2>&1 \
  || { tail -n 20 "$O/card_region.txt"; die "card failed"; }
grep -E "^\| R[0-9]" "$RES/SCORECARD_region.md"
grep -E "G-|region d|⛔" "$O/region_loveda.txt" > "$RES/region_log_loveda.txt" 2>/dev/null || true
cp "$HOME/logs/sam3ft_region.log" "$RES/sam3ft_region_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Fine-tuned SAM 3 with labels from one LoveDA region (prereg/predict_sam3ft_region.md): runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "SAM3FT_REGION_DONE  $(date)"
