#!/usr/bin/env bash
# The paper's advice tested on OpenEarthMap (prereg/predict_oem_confirm.md, A1-A9). GPU, segov3. Finished units are skipped on a re-launch.
#   0 checks  1 smoke, memory  2 LoRA, 25 tiles  3 G-rep  4 never-labelled units (3 partitions x LoRA, FT)  5 five tiles  6 card, commit
#   nohup bash scripts/run_oem_confirm.sh > ~/logs/oem_confirm.log 2>&1 &
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation, same computation (DECISIONS row 41)
unset LORA_PLACE SAM3FT_SEED_OFFSET SB_SUBSET_FILE SB_UNSEEN_PART
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
D=~/SegEarth-OV-3/data/OpenEarthMap
O=$HOME/fable_outputs/oem_confirm
RES=$REPO/results/oem_confirm
BUDGET_H=${BUDGET_H:-23}
X="$REPO/scripts/oem_confirm.py"
A=(--dataset openearthmap --config configs/cfg_openearthmap.py --img-ev "$D/val/images" --img-cal "$D/train/images")
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded"
die() { echo "!! $*"; echo "OEM_CONFIRM_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
big() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }
while [ "$(big)" -gt 0 ]; do sleep 60; done
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }
run() {   # name, done-marker, command...
  local nm=$1 mark=$2 l; shift 2; l=$(left); [ "$l" -gt 600 ] || die "budget of ${BUDGET_H} h reached before $nm"
  echo "#### $nm  $(date)  ($(( ($(date +%s) - T0) / 60 )) min so far)"
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/logs/$nm.txt"
  tail -n 1 "$O/logs/$nm.txt" | grep -q "$mark" || die "$nm stopped (see $O/logs/$nm.txt)"
}

echo "######## 0 checks  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
git ls-files --error-unmatch prereg/predict_oem_confirm.md > /dev/null 2>&1 || die "pre-registration not committed"
git diff --quiet HEAD -- prereg/predict_oem_confirm.md scripts/oem_confirm.py scripts/oem_equal.py scripts/sam3ft_lora.py scripts/sam3ft_anchor25.py \
    scripts/sam3_finetune.py scripts/prompt_stageb.py scripts/prompt_ceiling.py scripts/sam3ft_scope.py || die "uncommitted changes in the code or pre-registration"
mkdir -p "$O/logs" "$RES"
for t in oem_confirm:OEM-CONFIRM-SELFTEST oem_equal:OEM-EQUAL-SELFTEST sam3ft_lora:SAM3FT-LORA-SELFTEST sam3ft_anchor25:SAM3FT-ANCHOR25-SELFTEST sam3_finetune:SAM3-FINETUNE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$O/logs/selftest_$m.txt" 2>&1; tail -n 1 "$O/logs/selftest_$m.txt" | grep -q "$k PASS" || { tail -n 20 "$O/logs/selftest_$m.txt"; die "self-test $m failed"; }
  echo "  $m self-test PASS"
done
python scripts/oem_confirm.py gold 2>&1 | grep "G-old" | tee "$O/logs/gold.txt"; grep -q "✅" "$O/logs/gold.txt" || die "G-old failed"
[ "$(ls "$D/val/images" | grep -c '\.tif$')" = 384 ] || die "expected 384 validation tiles"
free=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9); [ "$free" -ge 3 ] || die "only ${free} GB free"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"

echo "######## 1 smoke  $(date)"
if [ ! -f "$O/logs/smoke_ok" ]; then
  rm -rf "$O/smoke"; mkdir -p "$O/smoke"
  python "$X" run full LR "${A[@]}" --out "$O/smoke" --units L25 --draws 0 --limit 2 2>&1 | grep -vE "$FILT" | tee "$O/logs/smoke_full.txt"
  grep -q "smoke\|EV 2 tiles" "$O/logs/smoke_full.txt" || die "smoke of the LoRA unit did not finish"
  for ad in LR FT; do
    SB_UNSEEN_PART=0 python "$X" run held $ad "${A[@]}" --out "$O/smoke" --draws 0 --limit 2 2>&1 | grep -vE "$FILT" | tee "$O/logs/smoke_held_$ad.txt"
    grep -q "smoke ok" "$O/logs/smoke_held_$ad.txt" && grep -q "(partition 0)" "$O/logs/smoke_held_$ad.txt" || die "smoke of the never-labelled $ad unit failed"
  done
  pk=$(grep -oE "peak [0-9]+ MB" "$O/logs/smoke_full.txt" | grep -oE "[0-9]+" | sort -n | tail -n 1)
  echo "  smoke peak ${pk:-unknown} MB (limit 15500)"; [ "${pk:-99999}" -le 15500 ] || die "memory: smoke peak ${pk:-unknown} MB"
  rm -rf "$O/smoke"; touch "$O/logs/smoke_ok"
else echo "  done before"; fi

echo "######## 2 LoRA with all classes labelled, 25 tiles  $(date)"
run lr25 "TRAIN openearthmap L25 DONE" python "$X" run full LR "${A[@]}" --out "$O/lr25" --units L25
echo "######## 3 G-rep  $(date)"
run rep "ANCHOR25 R openearthmap DONE" python "$X" run rep FT "${A[@]}" --out "$O/rep"
echo "######## 4 a third of the classes never labelled  $(date)"
for p in 1 0 2; do for ad in LR FT; do
  n="$(echo $ad | tr A-Z a-z)_p$p"
  run "$n" "ANCHOR25 FT openearthmap DONE" env SB_UNSEEN_PART=$p python "$X" run held $ad "${A[@]}" --out "$O/$n"
  grep -q "(partition $p)" "$O/logs/$n.txt" || die "$n: wrong partition"
done; done
echo "######## 5 five tiles  $(date)"
if [ "$(left)" -gt $(( 5 * 3600 )) ]; then
  for ad in LR FT; do u=n5; [ $ad = LR ] && u=L5    # smoke of the 5-tile path (amendment A2)
    rm -rf "$O/smoke5"; mkdir -p "$O/smoke5"
    python "$X" run full $ad "${A[@]}" --out "$O/smoke5" --units $u --draws 0 --limit 2 2>&1 | grep -vE "$FILT" > "$O/logs/smoke5_$ad.txt"
    grep -q "smoke:" "$O/logs/smoke5_$ad.txt" || die "smoke of the 5-tile $ad unit failed"; echo "  5-tile $ad smoke ok"
  done; rm -rf "$O/smoke5"
  run lr5 "TRAIN openearthmap L5 DONE" python "$X" run full LR "${A[@]}" --out "$O/lr5" --units L5
  run ft5 "TRAIN openearthmap n5 DONE" python "$X" run full FT "${A[@]}" --out "$O/ft5" --units n5
else echo "  not run: less than 5 h of the budget left"; fi

echo "######## 6 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/oem_confirm.py card --md "$RES/SCORECARD.md" --json "$RES/oem_confirm.json" > "$O/logs/card.txt" 2>&1 || { tail -n 20 "$O/logs/card.txt"; die "card failed"; }
grep -E "^\| A[0-9]" "$RES/SCORECARD.md"
grep -hE "G-|⛔|DONE|draw [0-2] " "$O"/logs/{gold,lr25,rep,lr_p?,ft_p?,lr5,ft5}.txt > "$RES/gates_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "OpenEarthMap as a test of the paper's advice (prereg/predict_oem_confirm.md): scored

Co-Authored-By: Claude Code <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" -- "$RES" && git push -q origin fable/research && echo "  committed and pushed"
echo "OEM_CONFIRM_DONE  $(date)"
