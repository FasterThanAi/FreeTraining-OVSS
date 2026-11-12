#!/usr/bin/env bash
# Pricing a trained open-vocabulary segmenter, RSKT-Seg, against training-free SAM 3 (prereg/predict_rskt_price.md).
#   0  self-tests (segov3, read-only); paths of the SAM 3 records' tiles; disk
#   1  G-env: RSKT-Seg on its own OVRSISBench LoveDA test set (rsktseg env)
#   2  RSKT-Seg caches on the SAM 3 records' tiles, val + train where a train split calibrates (rsktseg env, GPU)
#   3  fair_eval (same draws as SegEarth-OV3) and label_value (both directions) (segov3, CPU)
#   4  scorecard, commit results/rskt/ and the four records, pull --rebase, push
# Resumable: written tiles, records and label-value JSONs are skipped. ONLY="loveda potsdam" runs a subset.
#   RSKT_WEIGHTS=/path/model_final.pth nohup bash scripts/run_rskt_price.sh > ~/logs/rskt.log 2>&1 &
#   sleep 3; tail -F ~/logs/rskt.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
RROOT=${RSKT_ROOT:-$HOME/RSKT-Seg}
W=${RSKT_WEIGHTS:-}
O=${RSKT_OUT:-$HOME/outputs/rskt}      # RSKT_OUT=/mnt/bigdisk/rskt puts the caches (~10 GB) elsewhere
RES=$REPO/results/rskt
ONLY=${ONLY:-loveda potsdam vaihingen uavid}
UAVID_ROOT=${UAVID_ROOT:-$HOME/data/uavid}
UAVID_REAL=${UAVID_REAL:-$HOME/data/uavid_train_real}
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
pgrep -f "run_prompt_stagec.sh|run_prompt_stageb.sh|run_prompt_ceiling.sh|run_xtile_attn.sh|run_stage0.sh" > /dev/null \
  && die "another GPU runner is running (wait for it to finish)"
[ -n "$W" ] && [ -f "$W" ] || die "set RSKT_WEIGHTS to the downloaded RSKT-Seg DLRSD ViT-L checkpoint (.pth)"
[ -d "$RROOT/RSKT_Seg" ] || die "no RSKT-Seg clone at $RROOT (bash scripts/setup_rsktseg.sh)"
declare -A SPLIT=([loveda]="--group-block 100" [potsdam]="--group-re ^(\d+_\d+)_" [vaihingen]="" [uavid]="--exclude-re _(flipped|shifted)")
declare -A GRID=([loveda]=2 [potsdam]=2 [vaihingen]=2 [uavid]=4)
declare -A EXCL=([loveda]="" [potsdam]="" [vaihingen]="" [uavid]="_(flipped|shifted)")
mkdir -p "$O" "$RES"

echo "######## 0 self-tests, paths, disk  $(date)"
act segov3 || die "no segov3 env"            # read-only use: nothing is installed
cd "$REPO" || die "no $REPO"
python scripts/rskt_cache.py selftest | tail -n 1 | grep -q 'RSKT-CACHE-SELFTEST PASS' || die "rskt_cache self-test failed"
python scripts/rskt_price.py selftest | tail -n 1 | grep -q 'RSKT-PRICE-SELFTEST PASS' || die "rskt_price self-test failed"
paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])))
PY
); }
recf() { python -c "import json,sys; r=json.load(open('results/fair/$1_SegEarth-OV3.json')); print(r['$2'] or '-')"; }
declare -A IMG_EV IMG_TR REF_EV REF_TR
for ds in $ONLY; do
  case $ds in
    loveda)    IMG_EV[$ds]=$(paths cfg_loveda.py);  IMG_TR[$ds]=- ;;
    potsdam)   IMG_EV[$ds]=$(paths cfg_potsdam.py); IMG_TR[$ds]=- ;;
    vaihingen) IMG_EV[$ds]=$(paths cfg_vaihingen.py); IMG_TR[$ds]=${IMG_EV[$ds]/\/val/\/train} ;;
    uavid)     IMG_EV[$ds]=$UAVID_ROOT/img_dir/val; IMG_TR[$ds]=$UAVID_REAL/img ;;
    *) die "unknown dataset $ds" ;;
  esac
  REF_EV[$ds]=$(recf "$ds" cache); REF_TR[$ds]=$(recf "$ds" cal_cache)
  for p in "${IMG_EV[$ds]}" "${REF_EV[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done
  if [ "${REF_TR[$ds]}" != "-" ]; then for p in "${IMG_TR[$ds]}" "${REF_TR[$ds]}"; do [ -d "$p" ] || die "$ds: $p missing"; done; fi
  echo "  $ds: tiles ${IMG_EV[$ds]} (reference ${REF_EV[$ds]}); calibration ${IMG_TR[$ds]} (reference ${REF_TR[$ds]})"
done
free_gb=$(df -BG --output=avail "$O" | tail -1 | tr -dc 0-9)
echo "  free disk at $O: ${free_gb} GB"; [ "$free_gb" -ge "${RSKT_MIN_FREE_GB:-15}" ] || die "need >= ${RSKT_MIN_FREE_GB:-15} GB free at $O for the caches (set RSKT_OUT=... to a bigger disk)"

echo "######## 1 G-env  $(date)"
act rsktseg || die "no rsktseg env (bash scripts/setup_rsktseg.sh)"
if [ -f "$O/envcheck/genv.json" ] && grep -q '"ok": true' "$O/envcheck/genv.json"; then
  echo "  passed before: $(cat "$O/envcheck/genv.json" | tr -d '\n ')"
else
  python "$REPO/scripts/rskt_cache.py" envcheck --rskt-root "$RROOT" --weights "$W" --work "$O/envcheck" || die "G-env failed"
fi

echo "######## 2 RSKT-Seg caches  $(date)"
for ds in $ONLY; do
  ex=(); [ -n "${EXCL[$ds]}" ] && ex=(--exclude-re "${EXCL[$ds]}")
  python "$REPO/scripts/rskt_cache.py" run --rskt-root "$RROOT" --weights "$W" --dataset "$ds" \
    --ref-cache "${REF_EV[$ds]}" --img-dir "${IMG_EV[$ds]}" --out "$O/$ds/cache" "${ex[@]}" || die "$ds caching failed"
  if [ "${REF_TR[$ds]}" != "-" ]; then
    python "$REPO/scripts/rskt_cache.py" run --rskt-root "$RROOT" --weights "$W" --dataset "$ds" \
      --ref-cache "${REF_TR[$ds]}" --img-dir "${IMG_TR[$ds]}" --out "$O/${ds}_train/cache" "${ex[@]}" \
      || die "$ds train caching failed"
  fi
done

echo "######## 3 fair_eval and label_value  $(date)"
act segov3 || die "no segov3 env"
cd "$REPO" || die "no $REPO"
for ds in $ONLY; do
  j="results/fair/${ds}_RSKT-Seg.json"
  if [ ! -f "$j" ]; then
    args=(--cache "$O/$ds/cache" --name RSKT-Seg --dataset "$ds" --grid-stride "${GRID[$ds]}" --tau 0.0 --json "$j")
    [ "${REF_TR[$ds]}" != "-" ] && args+=(--cal-cache "$O/${ds}_train/cache")
    sp=(); set -f; read -ra sp <<< "${SPLIT[$ds]}"; set +f
    python scripts/fair_eval.py "${args[@]}" "${sp[@]}" > "$O/fair_${ds}.log" 2>&1 \
      || { tail -n 20 "$O/fair_${ds}.log"; die "fair_eval failed on $ds"; }
    grep -E "^FAIR" "$O/fair_${ds}.log" | sed 's/^/  /'
  fi
  [ -f "$RES/$ds.json" ] || python scripts/label_value.py run --dataset "$ds" --fair-json "results/fair/${ds}_*.json" \
      --alt-root ~/outputs/resolve_hist --steps 'SegEarth-OV3:RSKT-Seg,RSKT-Seg:SegEarth-OV3' --json "$RES/$ds.json" \
      || die "label_value failed on $ds (a V-gate?)"
done

echo "######## 4 score, commit, push  $(date)"
python scripts/rskt_price.py score --fair-dir results/fair --lv-dir "$RES" --md "$RES/SCORECARD.md" --json "$RES/rskt_price.json" \
  || die "score failed"
cp "$O/envcheck/genv.json" "$RES/genv.json"
for ds in $ONLY; do
  cp "$O/${ds}/cache_timing.json" "$RES/${ds}_timing.json" 2>/dev/null || true
  cp "$O/${ds}/cache/_meta.json" "$RES/${ds}_meta.json"
done
cp ~/logs/rskt.log "$RES/run_log.txt" 2>/dev/null || true
git add "$RES" results/fair/*_RSKT-Seg.json && git commit -q -m "RSKT-Seg pricing: results ($ONLY)" \
  && git pull -q --rebase --autostash && git push -q && echo "pushed" || echo "!! commit/pull/push failed: run  git pull --rebase && git push"
echo ALL_DONE
