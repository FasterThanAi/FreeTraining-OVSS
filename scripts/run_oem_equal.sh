#!/usr/bin/env bash
# OpenEarthMap as a sixth dataset at 25 tiles (prereg/predict_oem_equal.md, O1-O5). GPU, segov3.
# Queued after FTES, LoRA and FSS-SAM3. Every stage is resumable (finished units are skipped on a re-launch).
#   0 self-tests, disk; 1 caches (G-cache); 2 fair record; 3 Stage B (published, n25); 4 Stage C (n25);
#   5 FT (n25); 6 FTS; 7 scorecard, commit.
#   nohup bash scripts/run_oem_equal.sh > ~/logs/oem_equal.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
D=~/SegEarth-OV-3/data/OpenEarthMap   # the config's data_root; its val/ and train/ link to ~/data/openearthmap (DECISIONS row 26)
EVC=$HOME/outputs/openearthmap_full
CAC=$HOME/outputs/openearthmap_train_full
O=$HOME/fable_outputs/oem
RES=$REPO/results/oem_equal
REC=$REPO/results/fair/openearthmap_SegEarth-OV3.json
BUDGET_H=${BUDGET_H:-24}
X="$REPO/scripts/oem_equal.py"
CFG=configs/cfg_openearthmap.py
DS=openearthmap
ANCHOR=44.16
FILT="Warning|warn\(|^ *from |recompute_context|no stride recorded"
die() { echo "!! $*"; echo "OEM_EQUAL_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u

echo "######## waiting for the FTES, LoRA and FSS-SAM3 runners, then for any compute process  $(date)"
while pgrep -f "run_[s]am3ft_ftes|run_[s]am3ft_lora|run_[f]ss_sam3" > /dev/null; do sleep 60; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')" ]; do sleep 60; done
echo "  GPU free  $(date)"
T0=$(date +%s)
left() { echo $(( BUDGET_H * 3600 - ($(date +%s) - T0) )); }
need_disk() { local f; f=$(df -BG --output=avail "$HOME" | tail -n 1 | tr -dc 0-9); [ "$f" -ge "$1" ] || die "G-disk: only ${f} GB free (need $1) before $2"; echo "  disk: ${f} GB free before $2"; }
run() {   # name, then the command; stops on failure or budget
  local nm=$1; shift; local l; l=$(left); [ "$l" -gt 300 ] || die "budget of ${BUDGET_H} h reached before $nm"
  echo "#### $nm  $(date)  ($(( ($(date +%s) - T0) / 60 )) min so far)"
  timeout "$l" "$@" 2>&1 | grep --line-buffered -vE "$FILT" | tee -a "$O/${nm}.txt"
  return "${PIPESTATUS[0]}"
}

echo "######## 0 self-tests, files, disk  $(date)"
cd "$REPO" || die "no $REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = fable/research ] || die "not on fable/research"
[ -f prereg/predict_oem_equal.md ] || die "pre-registration missing"
mkdir -p "$O" "$RES"
for t in oem_equal:OEM-EQUAL-SELFTEST prompt_stageb:PROMPT-STAGEB-SELFTEST prompt_stagec:PROMPT-STAGEC-SELFTEST \
         sam3_finetune:SAM3-FINETUNE-SELFTEST sam3ft_fuse:SAM3FT-FUSE-SELFTEST; do
  m=${t%%:*}; k=${t#*:}
  python "scripts/$m.py" selftest > "$O/selftest_$m.txt" 2>&1; tail -n 1 "$O/selftest_$m.txt" | grep -q "$k PASS" \
    || { tail -n 20 "$O/selftest_$m.txt"; die "self-test $m failed"; }
  echo "  $m self-test PASS"
done
for p in "$D/val/images" "$D/val/labels" "$D/train/images" "$D/train/labels"; do [ -d "$p" ] || die "missing $p"; done
[ "$(ls "$D/val/images" | grep -c '\.tif$')" = 384 ] || die "expected 384 validation tiles"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "the instrumented segmentor differs from reference/"
[ -f "$CFG" ] || die "no $CFG"
W=${MIT_WEIGHTS:-$(python -c "import sys; sys.path.insert(0,'$REPO/scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))")} \
  || die "no SegFormer-B2 weights"
[ -f "$W" ] || die "no student weights at $W"

echo "######## 1 caches  $(date)"
cache() {   # out img ann extra...
  local out=$1 img=$2 ann=$3; shift 3
  if [ -f "$out/discard_summary.md" ] && [ -f "$out/cache/_meta.json" ]; then echo "  $out done before"; return 0; fi
  need_disk 3 "cache $out"
  mkdir -p "$out"
  run "cache_$(basename "$out")" python "$REPO/scripts/measure_discard_rate.py" --config "$CFG" --img-dir "$img" \
      --ann-dir "$ann" --tau 0.1 --reduce-zero-label false --cache-full --cache-stride 2 --out "$out" "$@" \
    || die "caching failed for $out"
}
cache "$EVC" "$D/val/images" "$D/val/labels"
m=$(grep -oE "mIoU recomputed from confusion matrix: \*\*[0-9.]+\*\*" "$EVC/discard_summary.md" | grep -oE "[0-9]+\.[0-9]+")
python -c "import sys; v=float('$m'); sys.exit(0 if abs(v-$ANCHOR) <= 0.05 else 1)" \
  || die "G-cache: evaluation mIoU $m vs anchor $ANCHOR (limit 0.05)"
echo "  G-cache: evaluation mIoU $m vs anchor $ANCHOR ✅  ($(ls "$EVC/cache" | grep -c npz) tiles)"
cache "$CAC" "$D/train/images" "$D/train/labels" --sample 400 --seed 0
[ "$(ls "$CAC/cache" | grep -c npz)" = 400 ] || die "G-cache: calibration cache does not hold 400 tiles"
echo "  calibration cache: 400 tiles ✅"

echo "######## 2 fair record  $(date)"
cd "$REPO" || die "no $REPO"
if [ ! -f "$REC" ]; then
  run fair python scripts/fair_eval.py --cache "$EVC/cache" --cal-cache "$CAC/cache" --name SegEarth-OV3 --dataset "$DS" \
      --grid-stride 2 --tau 0.1 --expect "$ANCHOR" --json "$REC" || die "fair_eval failed"
fi
python -c "import json,sys; r=json.load(open('$REC')); print('  fair record: A %.2f (grid) vs %.2f, gate %s' % (r['full_A_all_tiles'], r['expect'], r['gate_ok'])); sys.exit(0 if r['gate_ok'] else 1)" \
  || die "G-cache: the fair record's grid gate failed"

echo "######## 3 Stage B: published arms, then learned words at n25  $(date)"
run sb_published python "$X" stage prompt_stageb published --dataset "$DS" --out "$O/promptb" || die "Stage B published failed"
grep -q "PUBLISHED $DS DONE" "$O/sb_published.txt" || die "Stage B published did not finish"
cd "$SEG3" || die "no $SEG3"
A=(--dataset "$DS" --config "$CFG" --img-ev "$D/val/images" --img-cal "$D/train/images")
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
run sb_smoke python "$X" stage prompt_stageb train "${A[@]}" --out "$O/smoke" --draws 0 --limit 2 || die "Stage B smoke failed"
grep -q "smoke:" "$O/sb_smoke.txt" || die "Stage B smoke did not reach the end of its unit"
run sb_train python "$X" stage prompt_stageb train "${A[@]}" --out "$O/promptb" || die "Stage B training failed"
grep -q "TRAIN $DS DONE" "$O/sb_train.txt" || die "Stage B did not finish"

echo "######## 4 Stage C at n25  $(date)"
need_disk 2 "Stage C"
cd "$REPO" || die "no $REPO"
run sc_students python "$X" stage prompt_stagec students --dataset "$DS" --img-cal "$D/train/images" --out "$O/promptc" \
    --student-weights "$W" --budgets 25 || die "Stage C students failed"
grep -q "STUDENTS $DS DONE" "$O/sc_students.txt" || die "Stage C students did not finish"
cd "$SEG3" || die "no $SEG3"
run sc_score python "$X" stage prompt_stagec score "${A[@]}" --out "$O/promptc" --promptb "$O/promptb" --budgets 25 \
  || die "Stage C scoring failed"
grep -q "SCORE $DS DONE" "$O/sc_score.txt" || die "Stage C scoring did not finish"

echo "######## 5 FT at n25  $(date)"
run ft python "$X" stage sam3_finetune train "${A[@]}" --out "$O/sam3ft" --units n25 || die "FT failed"
grep -q "TRAIN $DS n25 DONE" "$O/ft.txt" || die "FT did not finish"

echo "######## 6 FTS at n25  $(date)"
run fts python "$X" stage sam3ft_fuse run "${A[@]}" --out "$O/sam3ft" --student-weights "$W" || die "FTS failed"
grep -q "FUSE $DS DONE" "$O/fts.txt" || die "FTS did not finish"

echo "######## 7 scorecard  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" card --md "$RES/SCORECARD.md" --json "$RES/oem_equal.json" > "$O/card.txt" 2>&1 || { tail -n 20 "$O/card.txt"; die "card failed"; }
grep -E "^\| O[0-9]|G-scene" "$RES/SCORECARD.md"
grep -hE "G-|gate|⛔|DONE" "$O"/*.txt > "$RES/gates_log.txt" 2>/dev/null || true
cp "$HOME/logs/oem_equal.log" "$RES/oem_equal_log.txt" 2>/dev/null || true
git add "$RES" "$REC" && git commit -q -m "OpenEarthMap as a sixth dataset at 25 tiles: caches, fair record, units, scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6NegwgEG2HNjCWxrf1" && echo "  committed"
git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "  pushed"
echo "OEM_EQUAL_DONE  $(date)"
