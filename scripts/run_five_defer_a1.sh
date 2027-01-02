#!/usr/bin/env bash
# Amendment A1 of prereg/predict_five_defer.md: cause test, then LoRA's other draws if the rule allows. GPU, segov3, about 4 h; stop at 4.3 h.
#   nohup bash scripts/run_five_defer_a1.sh > ~/logs/five_defer_a1.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=$(cd "$(dirname "$0")/.." && pwd); O=$HOME/fable_outputs/five_defer; G=$O/diag
PY=$HOME/miniforge3/envs/segov3/bin/python; X="$REPO/scripts/five_defer.py"; C="$REPO/scripts/five_defer_cause.py"; BUDGET_S=${BUDGET_S:-15480}
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded|cache meta|catch-all"
die() { echo "!! $*"; echo "DEFER_STOPPED  $(date)"; exit 1; }
cd "$REPO" || die "no repo"
git diff --quiet HEAD -- prereg/predict_five_defer.md scripts/five_defer.py scripts/five_defer_cause.py scripts/five_draws.py scripts/sam3_finetune.py scripts/sam3ft_lora.py scripts/sam3ft_scope.py scripts/prompt_stageb.py || die "uncommitted changes"
[ -e "$G" ] && die "$G exists: an earlier cause test is there"
mkdir -p "$G" results/five_defer
for s in "$X" "$C"; do CUDA_VISIBLE_DEVICES= "$PY" "$s" selftest 2>&1 | tail -n 1 | grep -q "SELFTEST PASS" || die "self-test $s"; done
cd ~/SegEarth-OV-3 || die "no SegEarth-OV-3"
IMG=$("$PY" - 2>/dev/null <<'Q'
import os
from mmengine.config import Config
d = Config.fromfile('configs/cfg_dlrsd.py').test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))
Q
)
[ -d "$IMG" ] || die "image folder"
while [ "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)" -gt 0 ]; do sleep 60; done
T0=$(date +%s); left() { echo $(( BUDGET_S - ($(date +%s) - T0) )); }
echo "######## 1 exact test  $(date)"
for p in rec new; do
  timeout 1800 "$PY" "$C" side --path $p --config configs/cfg_dlrsd.py --img-ev "$IMG" > "$G/$p.txt" 2>&1 || { tail -n 15 "$G/$p.txt"; die "side $p"; }
done
CUDA_VISIBLE_DEVICES= "$PY" "$C" report --exact-only 2>&1 | grep -vE "$FILT" | tee "$G/exact.txt"; grep -q "EXACT PASS" "$G/exact.txt" || die "code fault: the two paths differ"
echo "######## 2 recorded code, three reruns  $(date)"
for i in 1 2 3; do
  timeout 2700 "$PY" "$REPO/scripts/five_draws.py" train --arm LR --dataset dlrsd --config configs/cfg_dlrsd.py --img-ev "$IMG" --img-cal "$IMG" --draws 3 --out "$G/rerun$i" > "$G/rerun$i.txt" 2>&1 || { tail -n 15 "$G/rerun$i.txt"; die "rerun $i"; }
  grep "FT_B" "$G/rerun$i.txt"
done
{ echo "# Why G-rep stopped on LoRA, DLRSD draw 3 (amendment A1, 2 Jan)"; echo; CUDA_VISIBLE_DEVICES= "$PY" "$C" report 2>&1 | grep -vE "$FILT"; } | tee "$REPO/results/five_defer/GREP_CAUSE.md"
grep -q "^CAUSE TRAINING NOISE" "$REPO/results/five_defer/GREP_CAUSE.md" || die "the rule does not allow LoRA to continue"
echo "######## 3 LoRA, the other draws  $(date)"
timeout "$(left)" "$PY" "$X" run --arm LR --config configs/cfg_dlrsd.py --img-ev "$IMG" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/run_LR.txt" | grep --line-buffered -E "draw [0-9]+:|DONE|⛔|Error"
tail -n 1 "$O/run_LR.txt" | grep -q "DEFER LR DONE" || die "LR (time limit or error, see $O/run_LR.txt)"
echo "######## 4 scorecard  $(date)"
cd "$REPO" && "$PY" "$X" card 2>&1 | grep -vE "$FILT" | tee "$O/card.txt"; grep -q "CARD DONE" "$O/card.txt" || die "card"
git add results/five_defer && git commit -q -m "Deferral on the classes that five DLRSD tiles miss: cause of the G-rep stop, runs and scorecard

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" -- results/five_defer && echo "  committed (not pushed)"
echo "DEFER_DONE  $(date)"
