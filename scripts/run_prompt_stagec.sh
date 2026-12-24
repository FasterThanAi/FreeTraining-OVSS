#!/usr/bin/env bash
# Stage C: learned concept prompts against a trained student, at equal labels on the same tiles
# (prereg/predict_prompt_stagec.md). GPU, segov3 (read-only use: nothing is installed).
#   0  self-test (CPU); Stage B outputs present; paths; MiT-B2 weights; disk
#   1  H0, the ceiling first: students and scoring for draw 0, n = 25 only; STOP here if H0 fails
#   2  the full run: students for every draw and budget (5, 25, 200), then scoring (resumable per unit)
#   3  scorecard, commit results/promptc/, pull --rebase, push
# ONLY="loveda uavid" runs a subset. PROMPTB_OUT points at Stage B's outputs (default ~/outputs/promptb).
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && conda activate segov3
#   nohup bash scripts/run_prompt_stagec.sh >> ~/logs/promptc.log 2>&1 &
#   sleep 3; tail -F ~/logs/promptc.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${PROMPTC_OUT:-$HOME/outputs/promptc}
PB=${PROMPTB_OUT:-$HOME/outputs/promptb}
RES=$REPO/results/promptc
ONLY=${ONLY:-loveda potsdam vaihingen uavid dlrsd}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
X="$REPO/scripts/prompt_stagec.py"
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"
pgrep -f "run_rskt_price.sh|run_xtile_attn.sh|run_stage0.sh|run_prompt_ceiling.sh|run_prompt_stageb.sh" > /dev/null \
  && die "another GPU runner is running"
mkdir -p "$O" "$RES"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 self-test, Stage B outputs, paths, weights, disk  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" selftest > /tmp/promptc_selftest.txt 2>&1; tail -n 1 /tmp/promptc_selftest.txt | grep -q 'PROMPT-STAGEC-SELFTEST PASS' \
  || { grep -E '✅|⛔|Error|error' /tmp/promptc_selftest.txt | tail -n 30; die "Stage C CPU self-test failed"; }
grep -E '^  (✅|⛔)' /tmp/promptc_selftest.txt
for ds in $ONLY; do
  [ -n "${CFG[$ds]:-}" ] || die "unknown dataset $ds"
  for d in 0 1 2; do
    [ -f "$PB/pub_${ds}_d${d}.npz" ] || die "Stage B output missing: $PB/pub_${ds}_d${d}.npz"
    for n in 5 25 200; do
      for f in "$PB/L_${ds}_d${d}_n${n}.npz" "$PB/R_${ds}_d${d}_n${n}.pt"; do [ -f "$f" ] || die "Stage B output missing: $f"; done
    done
  done
done
echo "  Stage B outputs present in $PB"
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
  case $ds in
    uavid)     EV[$ds]=$UAVID_ROOT/img_dir/val; CAL[$ds]=$UAVID_REAL/img ;;
    vaihingen) EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]/\/val/\/train} ;;
    *)         EV[$ds]=$(paths "${CFG[$ds]}"); CAL[$ds]=${EV[$ds]} ;;
  esac
  for p in "${EV[$ds]}" "${CAL[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done
  echo "  $ds: evaluation images ${EV[$ds]}; calibration images ${CAL[$ds]}"
done
cd "$REPO" || die "no $REPO"
if [ -n "${MIT_WEIGHTS:-}" ]; then W=$MIT_WEIGHTS; else
  W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))") \
    || die "could not fetch the MiT-B2 weights; set MIT_WEIGHTS=/path/to/pytorch_model.bin"
fi
[ -f "$W" ] || die "MiT-B2 weights not found at $W"
echo "  MiT-B2 weights: $W"
free_gb=$(df -BG --output=avail "$O" | tail -1 | tr -dc 0-9)
have=$(ls "$O"/stu_*.pt 2>/dev/null | wc -l)
need_gb=$(( (135 - have) * 120 / 1000 + 3 ))          # ~110 MB per remaining student, plus 3 GB margin
echo "  free disk at $O: ${free_gb} GB; $have of 135 students saved; need about ${need_gb} GB more"
[ "$free_gb" -ge "$need_gb" ] || die "need >= ${need_gb} GB free at $O (free space, or set PROMPTC_OUT=... to a bigger disk)"
first=$(echo $ONLY | awk '{print $1}')

stu() { python "$X" students --dataset "$1" --img-cal "${CAL[$1]}" --out "$O" --student-weights "$W" "${@:2}"; }
sco() { (cd "$SEG3" && python "$X" score --dataset "$1" --config "configs/${CFG[$1]}" --img-ev "${EV[$1]}" \
          --img-cal "${CAL[$1]}" --out "$O" --promptb "$PB" "${@:2}"); }

echo "######## 1 H0, the ceiling: draw 0, n = 25  $(date)"
echo "  smoke: one student, 20 iterations"
stu "$first" --draws 0 --budgets 25 --limit-iters 20 || die "student smoke failed"
for ds in $ONLY; do
  echo "######## $ds students, draw 0, n = 25  $(date)"
  stu "$ds" --draws 0 --budgets 25 || die "$ds students failed"
done
echo "  smoke: scoring 3 tiles (gates G-sub, G-B, G-L, G-pix, G-gt)"
sco "$first" --draws 0 --budgets 25 --limit 3 || die "scoring smoke failed (a gate?)"
for ds in $ONLY; do
  echo "######## $ds scoring, draw 0, n = 25  $(date)"
  sco "$ds" --draws 0 --budgets 25 || die "$ds scoring failed (a gate?)"
done
python "$X" ceiling --dir "$O" --md "$RES/CEILING.md" | tee "$O/ceiling.txt"
if grep -q "CEILING FAIL" "$O/ceiling.txt"; then
  echo "######## H0 failed: C2 cannot pass; the full run is not made (pre-registered)  $(date)"
  for ds in $ONLY; do cp "$O/score_${ds}.txt" "$RES/${ds}_score_log.txt" 2>/dev/null || true; done
  cp ~/logs/promptc.log "$RES/run_log.txt" 2>/dev/null || true
  git add "$RES" && git commit -q -m "Learned concept prompts, Stage C: H0 (ceiling) failed, full run not made" \
    && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
  echo ALL_DONE; exit 0
fi

echo "######## 2 full run: students  $(date)"
for ds in $ONLY; do
  echo "######## $ds students  $(date)"
  stu "$ds" || die "$ds students failed"
done
echo "######## 2 full run: scoring  $(date)"
for ds in $ONLY; do
  echo "######## $ds scoring  $(date)"
  sco "$ds" || die "$ds scoring failed (a gate?)"
done

echo "######## 3 score, commit, push  $(date)"
python "$X" score-card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/stagec.json" > "$O/scorecard.txt" 2>&1 \
  || { tail -n 30 "$O/scorecard.txt"; die "score-card failed"; }
grep -E '^\| (C1|C2|C3|C4) ' "$RES/SCORECARD.md"
for ds in $ONLY; do
  cp "$O/score_${ds}.txt" "$RES/${ds}_score_log.txt" 2>/dev/null || true
  cp "$O/students_${ds}.txt" "$RES/${ds}_students_log.txt" 2>/dev/null || true
done
cp ~/logs/promptc.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Learned concept prompts, Stage C: results ($ONLY)" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
