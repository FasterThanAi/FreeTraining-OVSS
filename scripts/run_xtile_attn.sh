#!/usr/bin/env bash
# Cross-tile attention for SAM 3 (prereg/predict_xtile_attn.md). One GPU: datasets run in sequence.
#   0  CPU self-test on the vendored sam3; instrumented segmentor; LoveDA reference run present
#   1  smoke: 6 Vaihingen tiles, every arm, gate G-dup                       ~2 min
#   2  Vaihingen, 398 tiles, arms a,k,k12,kf,ke,c                            ~0.5 h
#   3  LoveDA, 1,236 tiles, arms a,k,k12,kf,ke (c, f from the recorded run)   ~2 h
#   4  Potsdam, 2,016 tiles, arms a,k,k12,kf,ke,c                            ~2.5 h
#   5  score, scorecard, commit results/xtile/, push
# Resumable: finished tiles are skipped. ONLY="vaihingen loveda" runs a subset; KEEP=48 sets the GPU state cache.
#
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_xtile_attn.sh > ~/logs/xtile.log 2>&1 &
#   sleep 3; tail -F ~/logs/xtile.log        # -F waits for the file; plain -f can race the background start
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
O=~/outputs
RES=$REPO/results/xtile
LAYOUT=$REPO/results/context_check/loveda_map.json
LREF=${LREF:-$O/ctx_loveda_2048}
ONLY=${ONLY:-vaihingen loveda potsdam}
KEEP=${KEEP:-48}
X="$REPO/scripts/xtile_attn.py"
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
act segov3 || die "no segov3 env"

echo "######## 0 checks  $(date)"
cd "$SEG3" || die "no $SEG3"
python "$X" selftest --sam3-root "$SEG3" | tee /tmp/xtile_selftest.txt | tail -n 1 | grep -q 'XTILE-SELFTEST PASS' \
  || { cat /tmp/xtile_selftest.txt; die "self-test failed on the vendored sam3"; }
grep -E '✅|⛔' /tmp/xtile_selftest.txt
if ! cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py; then
  echo "  installing the instrumented segmentor (reference/segearthov3_segmentor.py)"
  cp "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "could not copy the segmentor"
fi
if [[ " $ONLY " == *" loveda "* ]]; then
  n=$(ls "$LREF"/tiles/*.npz 2>/dev/null | wc -l)
  [ "$n" -ge 1236 ] || die "LoveDA reference run $LREF has $n tiles, not 1236 (set LREF=...)"
  [ -f "$LAYOUT" ] || die "no layout $LAYOUT"
fi
nvidia-smi --query-gpu=name,memory.used,memory.total,power.limit --format=csv

echo "######## 1 smoke: 6 Vaihingen tiles  $(date)"
rm -rf "$O/xtile_smoke"
python "$X" run --config configs/cfg_vaihingen.py --arms a,k,k12,kf,ke,c --limit 6 --keep "$KEEP" \
  --out "$O/xtile_smoke" || die "smoke failed"
cat "$O/xtile_smoke/gate_dup.json"; echo; cat "$O/xtile_smoke/timing.json"; echo

for ds in $ONLY; do
  echo "######## run $ds  $(date)"
  case $ds in
    vaihingen) python "$X" run --config configs/cfg_vaihingen.py --arms a,k,k12,kf,ke,c --keep "$KEEP" \
                 --out "$O/xtile_vaihingen" || die "vaihingen run failed" ;;
    potsdam)   python "$X" run --config configs/cfg_potsdam.py --arms a,k,k12,kf,ke,c --keep "$KEEP" \
                 --out "$O/xtile_potsdam" || die "potsdam run failed" ;;
    loveda)    python "$X" run --config configs/cfg_loveda.py --arms a,k,k12,kf,ke --keep "$KEEP" \
                 --layout "$LAYOUT" --eligible-window 2048 --out "$O/xtile_loveda" || die "loveda run failed" ;;
    *) die "unknown dataset $ds" ;;
  esac
done

echo "######## 5 score, scorecard, commit, push  $(date)"
cd "$REPO" || die "no $REPO"
mkdir -p "$RES"
J=()
for ds in $ONLY; do
  case $ds in
    vaihingen) python "$X" score --run "$O/xtile_vaihingen" --dataset vaihingen --ref-miou a=60.75,c=63.54 \
                 --md "$RES/vaihingen.md" --json "$RES/vaihingen.json" || die "scoring vaihingen failed" ;;
    potsdam)   python "$X" score --run "$O/xtile_potsdam" --dataset potsdam --ref-miou a=57.87,c=62.07 \
                 --md "$RES/potsdam.md" --json "$RES/potsdam.json" || die "scoring potsdam failed" ;;
    loveda)    python "$X" score --run "$O/xtile_loveda" --dataset loveda --ref-run "$LREF" --block 4 \
                 --md "$RES/loveda.md" --json "$RES/loveda.json" || die "scoring loveda failed" ;;
  esac
  cp "$O/xtile_$ds/timing.json" "$RES/${ds}_timing.json"
  cp "$O/xtile_$ds/gate_dup.json" "$RES/${ds}_gate_dup.json"
  cp "$O/xtile_$ds/neighbours.json" "$RES/${ds}_neighbours.json"
done
ls "$RES"/{loveda,potsdam,vaihingen}.json 2>/dev/null | xargs python "$X" scorecard --md "$RES/SCORECARD.md" --json \
  || die "scorecard failed"
cp ~/logs/xtile.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "Cross-tile attention: results ($ONLY)" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
