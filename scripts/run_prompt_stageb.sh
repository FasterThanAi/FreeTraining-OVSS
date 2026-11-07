#!/usr/bin/env bash
# Stage B: learned concept prompts on frozen SAM 3 - label curve, unseen classes, cross-domain
# (prereg/predict_prompt_stageb.md). GPU, segov3 (read-only use: nothing is installed).
#   0  self-tests (Stage A CPU + real SAM 3 on the GPU with random weights; Stage B CPU); paths
#   1  published arms per dataset and draw, from the caches (CPU; gate G-lev: levers at n = 200 equal the record)
#   2  smoke: first dataset, draw 0, 3 tiles, 3 steps (gates G-cls, G-init, G-grad, G-gt; prints s/step and an ETA)
#   3  per dataset: train + score n = 5/25/50/100/200 and the unseen-class unit, draws 0-2 (resumable per unit)
#   4  cross-domain: Potsdam -> Vaihingen and Vaihingen -> Potsdam, published tau
#   5  scorecard, commit results/promptb/, pull --rebase, push
# ONLY="loveda uavid" runs a subset (the cross-domain stage needs potsdam and vaihingen).
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && conda activate segov3
#   nohup bash scripts/run_prompt_stageb.sh > ~/logs/promptb.log 2>&1 &
#   sleep 3; tail -F ~/logs/promptb.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${PROMPTB_OUT:-$HOME/outputs/promptb}
RES=$REPO/results/promptb
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
X="$REPO/scripts/prompt_stageb.py"
A="$REPO/scripts/prompt_ceiling.py"
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"            # read-only use: nothing is installed
pgrep -f "run_rskt_price.sh|run_xtile_attn.sh|run_stage0.sh|run_prompt_ceiling.sh" > /dev/null && die "another GPU runner is running"
mkdir -p "$O" "$RES"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 self-tests, paths  $(date)"
cd "$REPO" || die "no $REPO"
python "$A" selftest > /tmp/promptb_selftest_a.txt 2>&1; tail -n 1 /tmp/promptb_selftest_a.txt | grep -q 'PROMPT-CEILING-SELFTEST PASS' \
  || { cat /tmp/promptb_selftest_a.txt; die "Stage A CPU self-test failed"; }
python "$A" selftest --real --sam3-root "$SEG3" --device cuda > /tmp/promptb_selftest_real.txt 2>&1
tail -n 1 /tmp/promptb_selftest_real.txt | grep -q 'PROMPT-CEILING-SELFTEST PASS' \
  || { grep -E '✅|⛔|Error|error' /tmp/promptb_selftest_real.txt | tail -n 20; die "real SAM 3 self-test failed"; }
python "$X" selftest > /tmp/promptb_selftest_b.txt 2>&1; tail -n 1 /tmp/promptb_selftest_b.txt | grep -q 'PROMPT-STAGEB-SELFTEST PASS' \
  || { grep -E '✅|⛔|Error|error' /tmp/promptb_selftest_b.txt | tail -n 30; die "Stage B CPU self-test failed"; }
grep -E '✅|⛔' /tmp/promptb_selftest_b.txt | sed 's/^/  /'
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py \
  || cp "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "could not install the instrumented segmentor"
paths() { python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])))
PY
}
declare -A EV CAL
for ds in $ONLY; do
  [ -n "${CFG[$ds]:-}" ] || die "unknown dataset $ds"
  [ -f "configs/${CFG[$ds]}" ] || die "$ds: configs/${CFG[$ds]} missing in $SEG3 (DLRSD: bash scripts/install_dlrsd.sh)"
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
  for p in "${EV[$ds]}" "${CAL[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done
  echo "  $ds: evaluation images ${EV[$ds]}; calibration images ${CAL[$ds]}"
done

echo "######## 1 published arms (CPU, caches)  $(date)"
cd "$REPO" || die "no $REPO"
for ds in $ONLY; do
  python "$X" published --dataset "$ds" --out "$O" > "$O/published_${ds}.txt" 2>&1 \
    || { tail -n 20 "$O/published_${ds}.txt"; die "$ds published arms failed (G-lev?)"; }
  grep -vE '^ *cache meta' "$O/published_${ds}.txt" | sed 's/^/  /'
  grep -q "PUBLISHED $ds DONE" "$O/published_${ds}.txt" || die "$ds published arms did not finish"
done

echo "######## 2 smoke: first dataset, draw 0, 3 tiles  $(date)"
cd "$SEG3" || die "no $SEG3"
first=$(echo $ONLY | awk '{print $1}')
rm -rf "$O/smoke"
python "$X" train --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke" --draws 0 --limit 3 || die "smoke failed (a gate?)"

echo "######## 3 datasets  $(date)"
for ds in $ONLY; do
  echo "######## $ds  $(date)"
  python "$X" train --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" \
    --out "$O" || die "$ds failed (a gate?)"
done

echo "######## 4 cross-domain  $(date)"
if [[ " $ONLY " == *" potsdam "* && " $ONLY " == *" vaihingen "* ]]; then
  python "$X" cross --src potsdam --tgt vaihingen --config "configs/${CFG[vaihingen]}" --img-ev "${EV[vaihingen]}" \
    --out "$O" || die "cross potsdam -> vaihingen failed"
  python "$X" cross --src vaihingen --tgt potsdam --config "configs/${CFG[potsdam]}" --img-ev "${EV[potsdam]}" \
    --out "$O" || die "cross vaihingen -> potsdam failed"
else
  echo "  skipped (needs potsdam and vaihingen in ONLY)"
fi

echo "######## 5 score, commit, push  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" score --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/stageb.json" > "$O/score.txt" 2>&1 \
  || { tail -n 30 "$O/score.txt"; die "score failed"; }
grep -E '^\| (B1|B2|B3|B4|X) ' "$RES/SCORECARD.md"
for ds in $ONLY; do
  cp "$O/log_${ds}.txt" "$RES/${ds}_log.txt" 2>/dev/null || true
  cp "$O/published_${ds}.txt" "$RES/${ds}_published.txt" 2>/dev/null || true
done
cp "$O/smoke/log_${first}.txt" "$RES/smoke_log.txt" 2>/dev/null || true
cp ~/logs/promptb.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Learned concept prompts, Stage B: results ($ONLY)" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
