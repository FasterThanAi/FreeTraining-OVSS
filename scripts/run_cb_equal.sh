#!/usr/bin/env bash
# ConceptBank at equal labels (prereg/predict_conceptbank_equal.md, WP CB of docs/TGRS_PLAN.md). GPU, segov3.
#   waits for the seed runner; 0 checks  1 smoke (LoveDA d0 n5: build + 2 tiles)  2 reproduction pilot (G-repro, hard
#   stop)  3 equal labels: n25, n5, n200 x LoveDA, Potsdam, Vaihingen x draws 0-2  4 card, commit, push. Budget 30 h.
#   nohup bash scripts/run_cb_equal.sh > ~/logs/cb_equal.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=$(cd "$(dirname "$0")/.." && pwd)
CBD=$HOME/ConceptBank
ROOT=$HOME/fable_outputs/cb_equal
RES=$REPO/results/cb_equal
BUDGET_H=${BUDGET_H:-30}
X="$REPO/scripts/cb_equal.py"
CKPT=$HOME/SegEarth-OV-3/weights/sam3/sam3.pt
BPE=$HOME/SegEarth-OV-3/sam3/assets/bpe_simple_vocab_16e6.txt.gz
export PYTHONPATH=$HOME/SegEarth-OV-3:$CBD${PYTHONPATH:+:$PYTHONPATH}
FILT="Warning|warn\(|^ *from |FutureWarning|it/s\]|s/it\]"
die() { echo "!! $*"; echo "CB_EQUAL_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u

echo "######## waiting for the seed and FSS-control runners, then for GPU jobs above 1 GB  $(date)"
while pgrep -f "run_[s]eeds3|run_[f]ss_controls" > /dev/null; do sleep 120; done
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }

echo "######## 0 checks  $(date)"
cd "$REPO" || die "no $REPO"
[ -f prereg/predict_conceptbank_equal.md ] || die "no pre-registration"
grep -q "predict_conceptbank_equal" docs/DECISIONS.md || die "DECISIONS row missing"
python "$X" selftest > /tmp/cb_selftest.txt 2>&1; tail -n 1 /tmp/cb_selftest.txt | grep -q "CB-EQUAL-SELFTEST PASS" || die "self-test failed"
[ "$(git -C "$CBD" rev-parse --short HEAD)" = 3c890c7 ] || die "ConceptBank is not at the pinned commit"
sha256sum "$CBD/configs/concept_bank/cb_sam3_rs.pt" | grep -q "^f41bdd88097e07accc6c" || die "released bank checksum differs"
mkdir -p "$ROOT"/{support,banks,pred,logs} "$RES"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9); [ "$free" -ge 3 ] || die "only ${free} GB free"

build() {   # dataset draw budget -> bank file (their builder, released RS settings)
  local ds=$1 d=$2 b=$3 tag="${1}_d${2}_${3}"
  python "$X" prep --dataset "$ds" --draw "$d" --budget "$b" --root "$ROOT" | tee -a "$ROOT/logs/$tag.txt" | grep -q "G-budget" || die "prep $tag"
  [ -f "$ROOT/banks/$tag.pt" ] && return 0
  local l; l=$(left); [ "$l" -gt 600 ] || die "budget reached before $tag"
  ( cd "$CBD" && timeout "$l" python sam3_concept_bank.py --users "${ds}=configs/cfg_${ds}.py" \
      --img_path "$ROOT/support/$tag/img" --seg_path "$ROOT/support/$tag/ann" --checkpoint_path "$CKPT" --bpe_path "$BPE" \
      --pad_ratio 0.05 --tau_w 0.15 --bg_thr_mode dice --output_pt "$ROOT/banks/$tag.pt" ) 2>&1 | grep -vE "$FILT" >> "$ROOT/logs/$tag.txt"
  [ -f "$ROOT/banks/$tag.pt" ] || { tail -n 25 "$ROOT/logs/$tag.txt"; die "bank $tag not built"; }
}
predict() {  # dataset draw budget
  local ds=$1 d=$2 b=$3 tag="${1}_d${2}_${3}"
  local l; l=$(left); [ "$l" -gt 600 ] || die "budget reached before predicting $tag"
  timeout "$l" python "$X" predict --dataset "$ds" --draw "$d" --bank "$ROOT/banks/$tag.pt" --out "$ROOT/pred/$tag" 2>&1 \
    | grep -vE "$FILT" | tee -a "$ROOT/logs/$tag.txt" | grep -E "PREDICT|⛔|Error" || die "predict $tag"
  n=$(ls "$ROOT/pred/$tag" | wc -l); [ "$n" -eq 300 ] || die "predict $tag: $n of 300 maps"
}

echo "######## 1 smoke (LoveDA d0 n5: bank + 2 tiles)  $(date)"
build loveda 0 n5
python "$X" predict --dataset loveda --draw 0 --bank "$ROOT/banks/loveda_d0_n5.pt" --out "$ROOT/smoke" --limit 2 2>&1 | grep -vE "$FILT" | tail -n 3
[ "$(ls "$ROOT/smoke" | wc -l)" -eq 2 ] || die "smoke: no prediction maps"
grep -iE "crop|class|query|weight" "$ROOT/logs/loveda_d0_n5.txt" | tail -n 8

echo "######## 2 reproduction pilot: released bank, full LoveDA validation (G-repro: within 1.0 of 49.4)  $(date)"
if [ ! -f "$ROOT/pilot.txt" ]; then
  python "$X" predict --dataset loveda --tiles all --bank "$CBD/configs/concept_bank/cb_sam3_rs.pt" --out "$ROOT/pilot" 2>&1 \
    | grep -vE "$FILT" | grep -E "PREDICT|⛔|Error"
  python "$X" pilot --pred "$ROOT/pilot" --dataset loveda | tee "$ROOT/pilot.txt"
fi
m=$(grep -oE "mIoU [0-9.]+" "$ROOT/pilot.txt" | awk '{print $2}')
python -c "import sys; sys.exit(0 if abs($m - 49.4) <= 1.0 else 1)" || die "G-repro: pilot mIoU $m vs reported 49.4 (root cause first)"
echo "  G-repro ✅ pilot $m vs 49.4"

echo "######## 3 equal labels  $(date)"
for b in n25 n5 n200; do for ds in loveda potsdam vaihingen; do for d in 0 1 2; do
  echo "#### $ds d$d $b  $(date)  ($(( ($(date +%s) - T0) / 3600 )) h so far)"
  build "$ds" "$d" "$b"
  predict "$ds" "$d" "$b"
done; done; done

echo "######## 4 card  $(date)"
python "$X" card --root "$ROOT" --md "$RES/SCORECARD.md" --json "$RES/cb_equal.json" > "$ROOT/card.txt" 2>&1 || { tail -n 20 "$ROOT/card.txt"; die "card failed"; }
grep -E "^\| B[0-9]" "$RES/SCORECARD.md"
cp "$ROOT/pilot.txt" "$RES/"; for f in "$ROOT"/logs/*.txt; do grep -hE "G-|PREDICT|crop|⛔" "$f" > "$RES/$(basename "$f")" 2>/dev/null || true; done
git add "$RES" && git commit -q -m "ConceptBank at equal labels: pilot, runs, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "CB_EQUAL_DONE  $(date)"
