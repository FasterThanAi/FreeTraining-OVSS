#!/usr/bin/env bash
# Qualitative context figure (docs/fig_context_qual): three Potsdam tiles chosen by fixed rules from the recorded
# context runs (scripts/fig_context_qual.py, docstring), re-run with their recorded surrounds and saved masks.
# GPU, ~10 min. Two envs, activated only (segov3 for SAM 3, coninfer for ConInfer); nothing is installed.
#
#   cd ~/FreeTraining-OVSS && git pull && nohup bash scripts/run_fig_context.sh > ~/logs/fig_context.log 2>&1 &
#
# Gate: every re-run tile's confusions must equal the recorded run's, arm by arm (same model, same surrounds).
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SEG3=~/SegEarth-OV-3
CONINFER=${CONINFER:-~/ConInfer}
O=~/outputs; F=$O/fig_context
SP=$O/spill_potsdam; AC=$O/spill_potsdam_ac; CN=$O/spill_potsdam_coninfer
SEL=$REPO/results/fig_context/selection.json
die() { echo "!! $*" >&2; echo ALL_DONE; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u
for d in "$SP" "$AC" "$CN"; do [ -d "$d/tiles" ] || die "recorded run $d is missing"; done
mkdir -p "$F" "$REPO/results/fig_context"

echo "######## 1 select (fixed rules, recorded records)  $(date)"
act segov3 || die "no segov3 env"
python "$REPO/scripts/fig_context_qual.py" select --sam3 "$SP" --sam3-ac "$AC" --coninfer "$CN" --json "$SEL" \
  || die "selection failed"
S3=$(python -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['context']['stem']+','+s['sam3_spill']['stem'])" "$SEL")
SC=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['coninfer_erase']['stem'])" "$SEL")

echo "######## 2 SAM 3 re-run of $S3 (segov3)  $(date)"
cd "$SEG3" || die "no $SEG3"
python "$REPO/scripts/test_context_spill.py" | tail -n 1 | grep -q 'G-SYNTH PASS' || die "synthetic gate failed"
python "$REPO/scripts/context_spill.py" run --config configs/cfg_potsdam.py --arms spill,a,c \
  --only "$S3" --save-masks --out "$F/sam3" || die "SAM 3 re-run failed"
python "$REPO/scripts/fig_context_qual.py" check --new "$F/sam3" --old "$SP" --old "$AC" || die "SAM 3 gate failed"
read IMG ANN RZL < <(python "$REPO/scripts/context_spill.py" dirs --config configs/cfg_potsdam.py | tail -n 1)
[ -d "$IMG" ] && [ -d "$ANN" ] || die "could not read the Potsdam dirs"

echo "######## 3 ConInfer re-run of $SC (coninfer)  $(date)"
act coninfer || die "no coninfer env"
cd "$CONINFER" || die "no $CONINFER"
CFG=$(cd configs_ConInfer && ls cfg_potsdam*1gpu*.py | head -n 1); [ -n "$CFG" ] || die "no ConInfer 1gpu Potsdam config"
python "$REPO/scripts/context_spill.py" run --backend mmseg --config "configs_ConInfer/$CFG" --img-dir "$IMG" \
  --ann-dir "$ANN" --rzl "$RZL" --splits val --arms spill --thin 2 --only "$SC" --save-masks --out "$F/coninfer" \
  || die "ConInfer re-run failed"
python "$REPO/scripts/fig_context_qual.py" check --new "$F/coninfer" --old "$CN" || die "ConInfer gate failed"

echo "######## 4 render, commit, push  $(date)"
cd "$REPO" || die "no $REPO"
python scripts/fig_context_qual.py render --selection "$SEL" --sam3-masks "$F/sam3" --coninfer-masks "$F/coninfer" \
  --out docs/fig_context_qual || die "render failed"
git add docs/fig_context_qual.pdf docs/fig_context_qual.png docs/fig_context_qual.json "$SEL"
git commit -qm "Qualitative context figure (fixed-rule tiles, re-runs reproduce the recorded records)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PYy3rmgiCsd9oohzBGhGhR" && git push -q || echo "!! push by hand"
echo ALL_DONE
