#!/usr/bin/env bash
# Fusion extension (prereg/predict_fusion_ext.md). GPU, segov3 (read-only use: nothing is installed).
#   0  self-test (CPU), paths, weights, disk
#   1  smoke: one 20-iteration student and three scored tiles for K and for U
#   2  part K (25 tiles, CLIP pipeline + maps): per dataset students, then scoring (students dropped after scoring)
#   3  part U (200 tiles, classes never labelled): the same
#   4  scorecard, commit results/fusion_ext/, pull --rebase, push
#   nohup bash scripts/run_fusion_ext.sh > ~/logs/fusion_ext.log 2>&1 &
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=${FUSION_OUT:-$HOME/fable_outputs/fusion_ext}
RES=$REPO/results/fusion_ext
ONLY=${ONLY:-dlrsd vaihingen potsdam uavid loveda}
PARTS=${PARTS:-K U}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
X="$REPO/scripts/fusion_ext.py"
die() { echo "!! $*" >&2; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; conda activate segov3 || die "no segov3 env"; set -u
pgrep -f "run_[r]skt_price.sh|run_[p]rompt_stage|run_[c]ombiner.sh|run_[h]eo|run_[j]oint" > /dev/null && die "another GPU runner is running"
mkdir -p "$O" "$RES"
declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd.py)

echo "######## 0 self-test, paths, weights, disk  $(date)"
cd "$REPO" || die "no $REPO"
python "$X" selftest > "$O/selftest.txt" 2>&1; tail -n 1 "$O/selftest.txt" | grep -q 'FUSION-EXT-SELFTEST PASS' \
  || { tail -n 30 "$O/selftest.txt"; die "CPU self-test failed"; }
echo "  self-test passed"
cd "$SEG3" || die "no $SEG3"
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
W=${MIT_WEIGHTS:-$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))")} \
  || die "could not find the MiT-B2 weights"
[ -f "$W" ] || die "MiT-B2 weights not found at $W"
free_gb=$(df -BG --output=avail "$O" | tail -1 | tr -dc 0-9)
echo "  MiT-B2 weights: $W; free disk ${free_gb} GB"
[ "$free_gb" -ge 6 ] || die "need >= 6 GB free at $O"
first=$(echo $ONLY | awk '{print $1}')

stu() { python "$X" students --dataset "$1" --part "$2" --img-cal "${CAL[$1]}" --out "$O" --student-weights "$W" "${@:3}"; }
CLIP_ALT=${CLIP_ALT:-$HOME/fable_outputs/clip_full}
sco() { python "$X" score --dataset "$1" --part "$2" --img-ev "${EV[$1]}" --img-cal "${CAL[$1]}" --out "$O" --clip-alt-root "$CLIP_ALT" "${@:3}"; }

echo "######## 1 smoke  $(date)"
for part in $PARTS; do
  stu "$first" $part --draws 0 --limit-iters 20 || die "student smoke failed ($part)"
done

for part in $PARTS; do
  echo "######## 2 part $part  $(date)"
  for ds in $ONLY; do
    for d in 0 1 2; do
      [ -f "$O/${part}_${ds}_d${d}.npz" ] && { echo "  $ds $part draw $d: done before"; continue; }
      echo "#### $ds part $part draw $d  $(date)"
      stu "$ds" $part --draws $d || die "$ds $part draw $d students failed"
      if ! sco "$ds" $part --draws $d --drop-students 2> >(tee -a "$O/stderr_${part}_${ds}.txt" >&2); then
        if grep -q "G-clip" "$O/stderr_${part}_${ds}.txt" "$O/score_${part}_${ds}.txt" 2>/dev/null; then
          echo "  !! $ds DROPPED from part K (G-clip, amendment A1)"; echo "$ds" >> "$O/dropped_K.txt"; continue 2
        fi
        die "$ds $part draw $d scoring failed (a gate?)"
      fi
    done
  done
  python "$X" card --dir "$O" --md "$RES/SCORECARD.md" --json "$RES/fusion_ext.json" > "$O/card.txt" 2>&1 \
    || { tail -n 30 "$O/card.txt"; die "card failed"; }
  grep -E '^\| (K|U)[0-9] ' "$O/card.txt"
done

echo "######## 4 commit, push  $(date)"
cp ~/logs/fusion_ext.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Fusion extension (CLIP pipeline, classes never labelled): results

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" \
  && git pull -q --rebase --autostash origin fable/research && git push -q origin fable/research && echo "pushed" \
  || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo "ALL_DONE $(date)"
