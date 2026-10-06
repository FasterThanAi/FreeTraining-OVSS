#!/usr/bin/env bash
# Idea 1, every available split pair, one command. CPU only; finds the caches itself and
# skips any pair whose cache is missing. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main
#   nohup bash scripts/run_label_shift.sh > ~/logs/label_shift.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/label_shift.log; do sleep 60; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/label_shift.log
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/label_shift; mkdir -p "$OUT"
PY="python scripts/label_shift_transfer.py"
first() { for d in "$@"; do [ -d "$d" ] && ls "$d"/*.npz >/dev/null 2>&1 && { echo "$d"; return; }; done; }

LOVE=$(first ~/outputs/loveda_full_all/cache ~/outputs/week3_fused/cache ~/outputs/week2_tau0.5_instrumented/cache)
LOVE_TR=$(first ~/outputs/loveda_train/cache)
MAP=~/splits/loveda_domain.txt
UAV_TR=$(first ~/outputs/uavid_train_full/cache ~/outputs/uavid_train/cache)
UAV_VA=$(first ~/outputs/uavid_val_full/cache ~/outputs/uavid_val/cache)
POT=$(first ~/outputs/potsdam_full/cache ~/outputs/potsdam/cache)
VAI=$(first $(ls -d ~/outputs/*vaihingen*/cache 2>/dev/null | grep -v -i -E 'proc|word|head' ))
SOV=$(first ~/outputs/segearthov_loveda/cache)
CIL=$(first ~/outputs/coninfer_loveda_full/cache ~/outputs/coninfer_loveda/cache)
echo "caches: LOVE=$LOVE LOVE_TR=$LOVE_TR UAV=$UAV_TR -> $UAV_VA POT=$POT VAI=$VAI SOV=$SOV CIL=$CIL"

CALIB=${CALIB:-200}
run() { local tag=$1; shift; echo; echo "######## $tag"
        $PY "$@" --md "$OUT/$tag.md" --json "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
        local rc=$?; grep -v -E '^\s+[0-9]+/[0-9]+$' "$OUT/$tag.log" | tail -n 60
        [ $rc -eq 0 ] || echo "!! $tag FAILED (exit $rc) — full log $OUT/$tag.log"; }

if [ -n "$LOVE" ] && [ -f "$MAP" ]; then
  run sam3_loveda_rural2urban --cache "$LOVE" --map "$MAP" --src rural --dst urban --tau 0.5 --calib $CALIB
  run sam3_loveda_urban2rural --cache "$LOVE" --map "$MAP" --src urban --dst rural --calib $CALIB --tau 0.5
else echo "skip SAM3 LoveDA domains (cache or $MAP missing)"; fi
[ -n "$LOVE_TR" ] && [ -n "$LOVE" ] && run sam3_loveda_train2val --src-cache "$LOVE_TR" --dst-cache "$LOVE" --calib $CALIB --tau 0.5 \
  || echo "skip LoveDA train->val"
[ -n "$UAV_TR" ] && [ -n "$UAV_VA" ] && run sam3_uavid_train2val --src-cache "$UAV_TR" --dst-cache "$UAV_VA" --tau 0.3 \
  --src-exclude-re '_(flipped|shifted)' --calib 25 || echo "skip UAVid"
if [ -n "$POT" ] && [ -n "$VAI" ]; then
  run sam3_potsdam2vaihingen --src-cache "$POT" --dst-cache "$VAI" --calib $CALIB --tau 0.1
  run sam3_vaihingen2potsdam --src-cache "$VAI" --dst-cache "$POT" --calib $CALIB --tau 0.1
else echo "skip Potsdam<->Vaihingen"; fi
if [ -f "$MAP" ]; then
  [ -n "$SOV" ] && run segov_loveda_rural2urban --cache "$SOV" --map "$MAP" --src rural --dst urban --calib $CALIB --tau 0.3
  [ -n "$SOV" ] && run segov_loveda_urban2rural --cache "$SOV" --map "$MAP" --src urban --dst rural --calib $CALIB --tau 0.3
  [ -n "$CIL" ] && run coninfer_loveda_rural2urban --cache "$CIL" --map "$MAP" --src rural --dst urban --calib $CALIB --tau 0.8
  [ -n "$CIL" ] && run coninfer_loveda_urban2rural --cache "$CIL" --map "$MAP" --src urban --dst rural --calib $CALIB --tau 0.8
fi
echo; echo "==== SUMMARY  (Δ land cover vs published τ; S=copy, R*=true priors, Rm=label-free, M=200 target labels, O=peek)"
python - "$OUT" <<'PY'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    j = json.load(open(f)); r = {x['arm']: x for x in j['rows']}
    print(f"{j['name'][:48]:48s} A {j['A_real']:.2f} | " + ' | '.join(f"{k} {r[k]['d_real']:+.2f}" for k in ['S','R*','Rm','Rb','M','O'])
          + f" | TV* {j['tv_star']:.3f} / floor {j['tv_floor']:.3f} | prior L1 S {j['prior_l1']['S']:.3f} MLLS {j['prior_l1']['Rm']:.3f}")
PY
echo ALL_DONE
