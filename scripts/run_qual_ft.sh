#!/usr/bin/env bash
# Example maps with the saved draw-0 fine-tunes (scripts/qual_ft.py; DECISIONS row 23). GPU, segov3, ~30-60 min.
# Queued after the OEM runner.   nohup bash scripts/run_qual_ft.sh > ~/logs/qual_ft.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=$HOME/fable_outputs/qual_ft
RES=$REPO/results/qual_ft
BUDGET_H=${BUDGET_H:-3}
X="$REPO/scripts/qual_ft.py"
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded"
die() { echo "!! $*"; echo "QUAL_FT_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## waiting for the FTES, LoRA, FSS-SAM3 and OEM runners, then for any compute process  $(date)"
while pgrep -f "run_[s]am3ft_ftes|run_[s]am3ft_lora|run_[f]ss_sam3|run_[o]em_equal" > /dev/null; do sleep 60; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')" ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
mkdir -p "$O" "$RES"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'QUAL-FT-SELFTEST PASS' || { cat "$O/selftest.txt"; die "self-test failed"; }
for ds in loveda potsdam vaihingen uavid dlrsd; do [ -f "$HOME/fable_outputs/sam3ft/W_${ds}_d0_n25.pt" ] || die "no saved weights for $ds"; done
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
paths() { python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
PY
}
declare -A EV
for ds in loveda potsdam vaihingen dlrsd; do EV[$ds]=$(paths "${CFG[$ds]}"); done
EV[uavid]=$HOME/data/uavid/img_dir/val
echo "######## smoke  $(date)"
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
python "$X" run --dataset potsdam --config "configs/${CFG[potsdam]}" --img-ev "${EV[potsdam]}" --out "$O/smoke" --limit 2 2>&1 \
  | grep --line-buffered -vE "$FILT" | tee "$O/smoke.txt" | tail -n 5
grep -q "smoke ok" "$O/smoke.txt" || die "smoke failed"
echo "######## runs  $(date)"
for ds in loveda potsdam vaihingen uavid dlrsd; do
  l=$(( BUDGET_H * 3600 - ($(date +%s) - T0) )); [ "$l" -gt 120 ] || die "budget reached before $ds"
  timeout "$l" python "$X" run --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --out "$O" 2>&1 \
    | grep --line-buffered -vE "$FILT" | tee "$O/run_${ds}.txt" | grep -E "G-|DONE|⛔"
  grep -q "QUAL $ds DONE\|QUAL $ds done before" "$O/run_${ds}.txt" || die "$ds stopped"
done
echo "######## figure  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" fig --maps "$O" --main paper_equal/fig_qual_main.png --supp paper_equal/fig_qual_ft.png \
  --json "$RES/qual_tiles.json" --img $(for ds in loveda potsdam vaihingen uavid dlrsd; do printf '%s=%s ' "$ds" "${EV[$ds]}"; done) \
  2>&1 | grep -vE "$FILT" | tee "$O/fig.txt" | tail -n 7
grep -q "FIG DONE" "$O/fig.txt" || die "figure failed"
grep -hE "G-W|G-init|G-restore" "$O"/run_*.txt > "$RES/gates.txt" 2>/dev/null || true
git add "$RES" paper_equal/fig_qual_main.png paper_equal/fig_qual_ft.png && git commit -q -m "Example maps with the saved draw-0 fine-tunes (rule FT − P_A median / 10th percentile; gates G-pub, G-px, G-W)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "QUAL_FT_DONE  $(date)"
