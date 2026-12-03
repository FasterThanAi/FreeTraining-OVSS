#!/usr/bin/env bash
# Root cause of the anchor25 G-rep' stop on DLRSD (results/sam3ft/ANCHOR25_GREP_CAUSE.md). GPU, segov3, ~45 min.
#   1  W-probe: the recorded FT(25) weights through sam3ft_anchor25's own R scoring path (scripts/anchor25_rep_diag.py)
#   2  a second same-seed retrain, arm R, unchanged script, separate output folder
#   nohup bash scripts/run_anchor25_repdiag.sh > ~/logs/anchor25_repdiag.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=$HOME/fable_outputs/sam3ft_anchor25
RECD=$HOME/fable_outputs/sam3ft
FILTER="Warning|warn\(|^ *from |recompute_context|no stride recorded|cache meta: bg_idx|no catch-all class"
die() { echo "!! $*"; echo "ANCHOR25_REPDIAG_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; do sleep 60; done
cd "$REPO" || die "no repo"
for f in scripts/anchor25_rep_diag.py scripts/run_anchor25_repdiag.sh scripts/sam3ft_anchor25.py results/sam3ft/ANCHOR25_GREP_CAUSE.md; do
  git diff --quiet HEAD -- "$f" && git ls-files --error-unmatch "$f" > /dev/null 2>&1 || die "$f not committed"
done
python scripts/anchor25_rep_diag.py selftest | tail -n 1 | grep -q PASS || die "self-test failed"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "segmentor differs from reference/"
EV=$(python - <<'PY'
import os
from mmengine.config import Config
d = Config.fromfile('configs/cfg_dlrsd.py').test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
PY
)
ARGS=(--arm R --dataset dlrsd --config configs/cfg_dlrsd.py --img-ev "$EV" --img-cal "$EV" --rec-dir "$RECD")
echo "######## 1 W-probe  $(date)"
python "$REPO/scripts/anchor25_rep_diag.py" wprobe "${ARGS[@]}" --out "$O/diag_w" 2>&1 | grep --line-buffered -vE "$FILTER"
echo "######## 2 same-seed retrain  $(date)"
python "$REPO/scripts/sam3ft_anchor25.py" run "${ARGS[@]}" --out "$O/diag_rerun" 2>&1 | grep --line-buffered -vE "$FILTER"
echo "ANCHOR25_REPDIAG_DONE  $(date)"
