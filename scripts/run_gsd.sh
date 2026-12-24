#!/usr/bin/env bash
# GSD as a hidden choice (prereg/predict_gsd.md). Three pipelines, three datasets, the same scenes
# shown at coarser ground sampling distance (area-average down by k, bilinear back to size).
#   stage 1  LoveDA k = 1,2,4,8,16 and Potsdam k = 1,2,4,8   (every 2nd tile of each)
#   stage 2  Vaihingen k = 1,2,4                             (all val tiles; train calibrates)
# Per (dataset, k): write the degraded tiles; per pipeline: cache (--cache-full, stride 2), export the
# per-tile confusion at the published threshold, fair_eval.py (rungs A/B/C, 3 draws of 200 tiles),
# delete the cache. Then score, commit results/gsd/ and push. Resumable: a finished JSON is skipped.
#
#   cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_gsd.sh > ~/logs/gsd.log 2>&1 &
#   tail -f ~/logs/gsd.log
# Env: DATASETS (default loveda,potsdam,vaihingen), PIPES (default SegEarth-OV3,SegEarth-OV,ConInfer),
#      KEEP=1 keeps the caches, SEGOV=~/SegEarth-OV, CONINFER=~/ConInfer.
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
SEGOV=${SEGOV:-~/SegEarth-OV}
CONINFER=${CONINFER:-~/ConInfer}
O=$HOME/outputs/gsd
RES=$REPO/results/gsd
DATASETS=${DATASETS:-loveda,potsdam,vaihingen}
PIPES=${PIPES:-SegEarth-OV3,SegEarth-OV,ConInfer}
KEEP=${KEEP:-0}
mkdir -p "$O" "$RES/tiles" ~/logs
die() { echo "!! $*" >&2; echo ALL_DONE; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
[ -f "$SEGOV/segearth_segmentor.py" ] || die "SegEarth-OV clone not found at $SEGOV"
[ -f "$CONINFER/ConInfer_segmentor.py" ] || die "ConInfer clone not found at $CONINFER"

# ---- fixed in the pre-registration
declare -A LEVELS=([loveda]="1 2 4 8 16" [potsdam]="1 2 4 8" [vaihingen]="1 2 4")
declare -A THIN=([loveda]=2 [potsdam]=2 [vaihingen]=1)
declare -A TAU3=([loveda]=0.5 [potsdam]=0.1 [vaihingen]=0.1)          # SegEarth-OV3's published prob_thd
declare -A SPLIT=([loveda]="--group-block 100" [potsdam]="--group-re ^(\d+_\d+)_" [vaihingen]="")
declare -A REF3=([loveda]=$HOME/outputs/loveda_full_all/cache [potsdam]=$HOME/outputs/potsdam_full/cache [vaihingen]=$HOME/outputs/vaihingen_full/cache)
declare -A REFOV=([loveda]=$HOME/outputs/segearthov_loveda/cache [potsdam]=$HOME/outputs/segearthov_potsdam/cache [vaihingen]=-)

pick_cin() {   # the ConInfer config the recorded runs used (same rule as run_coninfer_rescale.sh)
  local c=( $(cd "$CONINFER/configs_ConInfer" 2>/dev/null && ls "cfg_$1"*.py 2>/dev/null) )
  [ ${#c[@]} -gt 0 ] || return 1
  local p=( $(printf '%s\n' "${c[@]}" | grep -- 1gpu) )
  if [ ${#c[@]} -eq 1 ]; then echo "configs_ConInfer/${c[0]}"
  elif [ ${#p[@]} -eq 1 ]; then echo "configs_ConInfer/${p[0]}"
  else return 1; fi
}
miou_log() { grep -aoE "mIoU: [0-9.]+" "$1" | tail -n 1 | awk '{print $2}'; }
miou_sam() { grep -aoE "mIoU recomputed from confusion matrix: \*\*[0-9.]+" "$1" | grep -oE "[0-9.]+$"; }

# cache_one P ds img ann outdir  -> writes outdir/cache, echoes the eval mIoU
cache_one() {
  local P=$1 ds=$2 img=$3 ann=$4 d=$5 log="$5.log"
  if [ -f "$d/cache/_meta.json" ] && [ -f "$d.done" ]; then cat "$d.done"; return 0; fi
  rm -rf "$d"; mkdir -p "$d"
  case $P in
    SegEarth-OV3)
      act segov3 || return 1
      (cd "$SEG3" && python "$REPO/scripts/measure_discard_rate.py" --config "configs/cfg_$ds.py" \
         --img-dir "$img" --ann-dir "$ann" --derived-manifest "$(dirname "$img")/manifest.json" --out "$d" --cache-dir "$d/cache" --cache-full --cache-stride 2) > "$log" 2>&1 \
        || { tail -n 8 "$log" >&2; return 1; }
      local m; m=$(miou_sam "$d/discard_summary.md") ;;
    SegEarth-OV|ConInfer)
      act coninfer || return 1
      local root cfg
      if [ "$P" = SegEarth-OV ]; then root=$SEGOV; cfg="configs/cfg_$ds.py"; else root=$CONINFER; cfg=$(pick_cin "$ds") || { echo "no ConInfer config for $ds" >&2; return 1; }; fi
      (cd "$root" && python "$REPO/scripts/coninfer_cache.py" --config "$cfg" --cache-full --cache-stride 2 \
         --out "$d/cache" --work-dir "$d/work" \
         --cfg-options test_dataloader.dataset.data_root= test_dataloader.dataset.data_prefix.img_path="$img" \
                       test_dataloader.dataset.data_prefix.seg_map_path="$ann") > "$log" 2>&1
      grep -q ALL_DONE "$log" || { tail -n 8 "$log" >&2; return 1; }
      grep -q "cache does NOT describe" "$log" && { echo "rule check failed ($log)" >&2; return 1; }
      local m; m=$(miou_log "$log") ;;
  esac
  [ -n "$m" ] || { echo "no mIoU in $log" >&2; return 1; }
  echo "$m" > "$d.done"; echo "$m"
}

echo "######## 0 checks  $(date)"
act segov3 || die "no segov3 env"
python "$REPO/scripts/test_gsd.py" | tail -n 1 | grep -q 'GSD-SYNTH PASS' || die "synthetic gate failed"
cd "$SEG3" || die "no $SEG3"
cmp -s "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py \
  || cp "$REPO/reference/segearthov3_segmentor.py" segearthov3_segmentor.py || die "could not install the segmentor"
for ds in ${DATASETS//,/ }; do [ -d "${REF3[$ds]}" ] || die "recorded SAM 3 cache ${REF3[$ds]} missing (needed for G0)"; done

for ds in ${DATASETS//,/ }; do
  act segov3 || die "no segov3 env"
  cd "$SEG3" || die "no $SEG3"
  read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config "configs/cfg_$ds.py" | tail -n 1)
  [ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the $ds dirs"
  SPL=(val); [ "$ds" = vaihingen ] && SPL=(val train)
  for k in ${LEVELS[$ds]}; do
    echo; echo "######## $ds  k = $k  $(date)"
    D=$O/${ds}_x$k
    alldone=1
    for P in ${PIPES//,/ }; do [ -f "$RES/${ds}_x${k}_${P}.json" ] || alldone=0; done
    [ $alldone = 1 ] && { echo "   done"; continue; }
    act segov3 || die "no segov3 env"
    for sp in "${SPL[@]}"; do
      si=$IMG; sa=$ANN; [ "$sp" = train ] && { si=${IMG/\/val/\/train}; sa=${ANN/\/val/\/train}; }
      [ -f "$D/$sp/manifest.json" ] || python "$REPO/scripts/gsd.py" make --img-dir "$si" --ann-dir "$sa" \
        --factor "$k" --thin "${THIN[$ds]}" --out "$D/$sp" || die "make failed ($ds k=$k $sp)"
    done
    for P in ${PIPES//,/ }; do
      J=$RES/${ds}_x${k}_${P}.json
      [ -f "$J" ] && { echo "   $P done"; continue; }
      t0=$(date +%s)
      EM=$(cache_one "$P" "$ds" "$D/val/img" "$D/val/ann" "$D/$P/val") || die "$P caching failed ($ds k=$k)"
      CAL=()
      if [ "$ds" = vaihingen ]; then
        cache_one "$P" "$ds" "$D/train/img" "$D/train/ann" "$D/$P/train" > /dev/null || die "$P train caching failed"
        CAL=(--cal-cache "$D/$P/train/cache")
      fi
      act segov3 || die "no segov3 env"
      cd "$REPO" || die "no $REPO"
      TAU=auto; FT=(); [ "$P" = SegEarth-OV3 ] && { TAU=${TAU3[$ds]}; FT=(--tau "$TAU"); }
      REF=(); if [ "$k" = 1 ]; then
        [ "$P" = SegEarth-OV3 ] && REF=(--ref-cache "${REF3[$ds]}")
        [ "$P" = SegEarth-OV ] && [ "${REFOV[$ds]}" != - ] && [ -d "${REFOV[$ds]}" ] && REF=(--ref-cache "${REFOV[$ds]}")
      fi
      python scripts/gsd.py export --cache "$D/$P/val/cache" --tau "$TAU" --grid 2 "${REF[@]}" \
        --out "$RES/tiles/${ds}_x${k}_${P}.npz" || die "export failed ($P $ds k=$k)"
      if [ "$k" = 1 ] && [ "$P" = SegEarth-OV3 ]; then
        python scripts/gsd.py check-g0 --tiles "$RES/tiles/${ds}_x1_${P}.npz" || die "G0 failed on $ds: stop before any coarse level"
      fi
      sp=(); set -f; read -ra sp <<< "${SPLIT[$ds]}"; set +f
      python scripts/fair_eval.py --cache "$D/$P/val/cache" "${CAL[@]}" --name "$P" --dataset "$ds" \
        --grid-stride 2 "${FT[@]}" --expect "$EM" "${sp[@]}" --json "$J" > "$D/fair_$P.log" 2>&1 \
        || { tail -n 8 "$D/fair_$P.log"; die "fair_eval failed ($P $ds k=$k)"; }
      grep -E "^FAIR|gate:" "$D/fair_$P.log" | sed 's/^/   /'
      echo "   $P  $(( ($(date +%s) - t0) / 60 )) min"
      [ "$KEEP" = 0 ] && rm -rf "$D/$P/val/cache" "$D/$P/train/cache"
      cd "$SEG3" || die "no $SEG3"
    done
    [ "$k" != 1 ] && [ "$KEEP" = 0 ] && rm -rf "$D/val/img" "$D/train/img"
  done
done

echo; echo "######## score, commit, push  $(date)"
act segov3 || die "no segov3 env"
cd "$REPO" || die "no $REPO"
python scripts/gsd.py score --res "$RES" --datasets "$DATASETS" --md "$RES/gsd.md" --json "$RES/gsd.json" || die "scoring failed"
cp ~/logs/gsd.log "$RES/log.txt" 2>/dev/null || true
git add "$RES" && git commit -q -m "GSD as a hidden choice (prereg/predict_gsd.md): scored" || echo "  nothing new to commit"
GIT_TERMINAL_PROMPT=0 git push -q 2>/dev/null || { GIT_TERMINAL_PROMPT=0 git pull -q --no-rebase --no-edit && \
  GIT_TERMINAL_PROMPT=0 git push -q; } && echo "✅ pushed — tell Claude it is pushed." \
  || echo "⛔ push failed: run  git push  (GitHub token) and tell Claude"
echo ALL_DONE
