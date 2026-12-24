#!/usr/bin/env bash
# Stage A: learned concept prompts on frozen SAM 3 (prereg/predict_prompt_ceiling.md). GPU, segov3 (read-only).
#   0  self-tests (CPU, and real SAM 3 code on the GPU with random weights); paths
#   1  smoke: LoveDA, 3 tiles, 1 epoch (gates G-init, G-surr, G-grad; prints s/step and an ETA)
#   2  per dataset: published arms + gates, PEEK ceiling, CAL few-label (resumable: done datasets skipped)
#   3  scorecard, commit results/prompt/, pull --rebase, push
# ONLY="loveda uavid" runs a subset.
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && conda activate segov3
#   nohup bash scripts/run_prompt_ceiling.sh > ~/logs/prompt.log 2>&1 &
#   sleep 3; tail -F ~/logs/prompt.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${PROMPT_OUT:-$HOME/outputs/prompt}
RES=$REPO/results/prompt
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
X="$REPO/scripts/prompt_ceiling.py"
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"            # read-only use: nothing is installed
pgrep -f "run_rskt_price.sh|run_xtile_attn.sh|run_stage0.sh" > /dev/null && die "another GPU runner is running"
mkdir -p "$O" "$RES"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 self-tests, paths  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" selftest > /tmp/prompt_selftest.txt 2>&1; tail -n 1 /tmp/prompt_selftest.txt | grep -q 'PROMPT-CEILING-SELFTEST PASS' \
  || { cat /tmp/prompt_selftest.txt; die "CPU self-test failed"; }
python "$X" selftest --real --sam3-root "$SEG3" --device cuda > /tmp/prompt_selftest_real.txt 2>&1
tail -n 1 /tmp/prompt_selftest_real.txt | grep -q 'PROMPT-CEILING-SELFTEST PASS' \
  || { grep -E '✅|⛔|Error|error' /tmp/prompt_selftest_real.txt | tail -n 20; die "real SAM 3 self-test failed"; }
grep -E 'real SAM 3' /tmp/prompt_selftest_real.txt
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
  [ -f "configs/${CFG[$ds]}" ] || die "$ds: configs/${CFG[$ds]} missing in $SEG3 (DLRSD: bash scripts/install_dlrsd.sh)"
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
  for p in "${EV[$ds]}" "${CAL[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done
  echo "  $ds: evaluation images ${EV[$ds]}; calibration images ${CAL[$ds]}"
done

echo "######## 1 smoke: LoveDA, 3 tiles, 1 epoch  $(date)"
first=$(echo $ONLY | awk '{print $1}')
python "$X" run --dataset "$first" --config "configs/${CFG[$first]}" --img-ev "${EV[$first]}" --img-cal "${CAL[$first]}" \
  --out "$O/smoke" --limit 3 || die "smoke failed (a gate?)"

echo "######## 2 datasets  $(date)"
for ds in $ONLY; do
  echo "######## $ds  $(date)"
  python "$X" run --dataset "$ds" --config "configs/${CFG[$ds]}" --img-ev "${EV[$ds]}" --img-cal "${CAL[$ds]}" \
    --out "$O/$ds" || die "$ds failed (a gate?)"
  cp "$O/$ds/result.json" "$RES/$ds.json"
  cp "$O/$ds/log.txt" "$RES/${ds}_log.txt"
done

echo "######## 3 score, commit, push  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" score --dir "$RES" --md "$RES/SCORECARD.md" || die "score failed"
cp ~/logs/prompt.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Learned concept prompts, Stage A: results ($ONLY)" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
