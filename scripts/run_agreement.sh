#!/usr/bin/env bash
# Idea 2, both datasets, one command. CPU only (~1 h). Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_agreement_calibration.py
#   nohup bash scripts/run_agreement.sh > ~/logs/agreement.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/agreement.log; do sleep 60; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/agreement.log
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/agreement; mkdir -p "$OUT"
first() { for d in "$@"; do [ -d "$d" ] && ls "$d"/*.npz >/dev/null 2>&1 && { echo "$d"; return; }; done; }

L_SAM=$(first ~/outputs/loveda_full_all/cache ~/outputs/week3_fused/cache)
L_SOV=$(first ~/outputs/segearthov_loveda/cache)
L_CIN=$(first ~/outputs/coninfer_loveda_full/cache ~/outputs/coninfer_loveda/cache)
P_SAM=$(first ~/outputs/potsdam_full/cache ~/outputs/potsdam/cache)
P_SOV=$(first ~/outputs/segearthov_potsdam/cache)
P_CIN=$(first ~/outputs/coninfer_potsdam_full/cache ~/outputs/coninfer_potsdam/cache)
echo "LoveDA: $L_SAM | $L_SOV | $L_CIN"
echo "Potsdam: $P_SAM | $P_SOV | $P_CIN"

run() { local tag=$1; shift; echo; echo "######## $tag"
        python scripts/agreement_calibration.py --name "$tag" "$@" \
          --md "$OUT/$tag.md" --json "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
        local rc=$?; grep -v -E '^\s+[0-9]+/[0-9]+$' "$OUT/$tag.log" | tail -n 80
        [ $rc -eq 0 ] || echo "!! $tag FAILED (exit $rc) — full log $OUT/$tag.log"; }

if [ -n "$L_SAM" ] && [ -n "$L_SOV" ] && [ -n "$L_CIN" ]; then
  run loveda --cache "sam3=$L_SAM:0.5" --cache "segov=$L_SOV:0.3" --cache "coninfer=$L_CIN:0.8"
else echo "!! skip LoveDA: a cache is missing"; fi
if [ -n "$P_SAM" ] && [ -n "$P_SOV" ] && [ -n "$P_CIN" ]; then
  run potsdam --cache "sam3=$P_SAM:0.1" --cache "segov=$P_SOV:0.1" --cache "coninfer=$P_CIN:0.1"
else echo "!! skip Potsdam: a cache is missing"; fi

echo; echo "==== SUMMARY  (Δ land cover vs published τ; DS = label-free, CONS = agreement pseudo-labels, P* = labelled ceiling, M = 200 labels, O = peek)"
python - "$OUT" <<'PY'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    j = json.load(open(f))
    print(f"{j['name']}: within-class phi " + ', '.join(f'{k} {v:+.3f}' for k, v in j['phi'].items()))
    for n, t in j['targets'].items():
        r = {x['arm']: x for x in t['rows']}
        print(f"  target {n:9s} A {t['A_real']:.2f} | " + ' | '.join(f"{k} {r[k]['d_real']:+.2f}" for k in ['DS','CONS','P*','M','O'])
              + f" | curve err DS {r['DS']['curve_err']:.3f} P* {r['P*']['curve_err']:.3f} CONS {r['CONS']['curve_err']:.3f} | DS folds+ {r['DS']['pos']}/5")
PY
echo ALL_DONE
