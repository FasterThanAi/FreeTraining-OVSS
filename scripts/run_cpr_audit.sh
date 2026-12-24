#!/usr/bin/env bash
# Audit wave 2, CPR-SAM3 part (prereg/predict_audit_wave2.md, amendment A1). Follows the revision GPU queue and the
# T10 re-open (one GPU job at a time), then:
#   0  self-tests (scorer, CPR imports on all four datasets)
#   1  10-tile smoke test per dataset; budget check: > 24 GPU-hours or too little disk -> stop, ask the user
#   2  every CPR pass and its scoring (run_audit_wave2.sh PART=C: banks, halves, caches, `cpr` / `oem`)
#   3  arm E against the equal-label fused model, the scorecard, one commit, push to this branch
#
#   nohup bash scripts/run_cpr_audit.sh > ~/logs/cpr_audit.log 2>&1 &
#   grep -aE "^(SMOKE|BUDGET|CPR|OEM|G-E|E |HALVES)|!!|ASK_USER|CPR_AUDIT_" ~/logs/cpr_audit.log
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || exit 1
export LOG=${LOG:-$HOME/logs/cpr_audit.log}
RES=$REPO/results/audit_wave2
OUT=$HOME/outputs/wave2
CPR=$HOME/CPR-SAM3
PY=$HOME/miniforge3/envs/segov3/bin/python        # numpy scorers only; nothing is installed anywhere
DS=${DS:-vaihingen,potsdam,loveda,openearthmap}
MAX_H=${MAX_H:-24}
die() { echo "!! $*"; echo "CPR_AUDIT_STOPPED  $(date)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u

echo "######## waiting for the revision queue and the T10 re-open  $(date)"
while pgrep -f "run_[r]evision_gpu|run_[t]10_reopen" > /dev/null; do sleep 600; done
i=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -gt 1500 ]; do
  [ $((i % 6)) = 0 ] && echo "  GPU memory in use by something else, waiting  $(date)"; i=$((i + 1)); sleep 600; done
echo "  GPU free  $(date)"
BR=$(git rev-parse --abbrev-ref HEAD)
[ "$BR" = fable/research ] || die "on branch $BR, not fable/research"
[ "$(git -C "$CPR" rev-parse HEAD)" = 9ab2f549cdeab6ae312c0e7c816cde6a90b81dd7 ] || die "CPR-SAM3 is not at the pinned 9ab2f54"

echo "######## 0 self-tests  $(date)"
$PY scripts/test_audit_wave2.py | tail -n 1 | grep -q PASS || die "audit_wave2 self-test (segov3 python)"
for ds in ${DS//,/ }; do
  (cd "$CPR" && conda run --no-capture-output -n cprsam3 python "$REPO/scripts/cpr_cache.py" --dataset "$ds" \
     --paths paths.json --img-dir /tmp --ann-dir /tmp --bank "$OUT/cpr_banks/vaihingen_all.pt" --out "$OUT/_check" \
     --check-imports 2>&1) | grep "CPR-IMPORTS" || die "CPR import check on $ds"
done
set +u; conda activate coninfer || die "no coninfer env"; set -u

echo "######## 1 smoke test, 10 tiles per dataset  $(date)"
PART=C SMOKE_ONLY=1 SMOKE_N=10 DATASETS_C=$DS NO_COMMIT=1 bash scripts/run_audit_wave2.sh 2>&1 | grep -avE "^\| |^## |^$"
for ds in ${DS//,/ }; do
  grep -q ALL_DONE "$OUT/cpr_${ds}_smoke.log" 2>/dev/null || {
    echo "   last lines of $OUT/cpr_${ds}_smoke.log:"; tail -n 25 "$OUT/cpr_${ds}_smoke.log" | cut -c1-300
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    die "smoke test failed on $ds: find the cause (our wrapper, CPR, environment) before any change"; }
done
$PY - "$OUT" "$MAX_H" "${DS}" <<'PY' || die "budget check: see BUDGET lines; ASK_USER before going on"
import json, shutil, sys
from pathlib import Path
out, max_h, dss = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3].split(',')
D = Path('~/SegEarth-OV-3/data').expanduser()
img = {'vaihingen': [D / 'Vaihingen/img_dir/val'] * 3 + [D / 'Vaihingen/img_dir/train'],
       'potsdam': [D / 'Potsdam/img_dir/val'] * 3, 'loveda': [D / 'LoveDA/img_dir/val'] * 3,
       'openearthmap': [D / 'OpenEarthMap/val/images'] * 3}       # published bank + the two half banks (+ train)
h = gb = 0.0
for ds in dss:
    m = json.loads((out / f'cpr_{ds}_smoke' / '_meta.json').read_text())
    n = sum(sum(1 for p in d.iterdir() if p.is_file()) for d in img[ds])
    hh, g = m['sec_per_tile'] * n / 3600, m['cache_bytes'] / m['tiles'] * n / 2 ** 30
    h, gb = h + hh, gb + g
    print(f"BUDGET | {ds} | {m['sec_per_tile']:.2f} s/tile, peak {m['peak_gpu_mb']:.0f} MB | {n} tile passes -> "
          f"{hh:.1f} h, {g:.1f} GB | G1-C mismatch {m['g1_mismatch_px']}")
free = shutil.disk_usage(out).free / 2 ** 30
h += 1.0                                                          # banks for the halves, scoring
print(f"BUDGET | total ~{h:.1f} GPU-hours (limit {max_h:.0f}), cache ~{gb:.1f} GB of {free:.1f} GB free")
if h > max_h:
    print(f"ASK_USER | the CPR part needs ~{h:.1f} GPU-hours, more than a day: ask before running"); sys.exit(1)
if gb > free - 5:
    print(f"ASK_USER | the caches need ~{gb:.1f} GB and only {free:.1f} GB are free"); sys.exit(1)
PY

echo "######## 2 CPR passes and scoring  $(date)"
PART=C DATASETS_C=$DS NO_COMMIT=1 bash scripts/run_audit_wave2.sh 2>&1 | grep -avE "^\| |^## |^$"

echo "######## 3 arm E, scorecard  $(date)"
$PY scripts/audit_wave2.py equal --json "$RES/equal.json" || echo "!! arm E failed: find the cause before closing"
$PY scripts/audit_wave2.py scorecard --dir "$RES" --md "$RES/SCORECARD.md" | sed -n '/CPR-SAM3 −/,$p'
cp "$LOG" "$RES/cpr_run_log.txt" 2>/dev/null
git add "$RES" && git commit -q -m "Audit wave 2: CPR-SAM3 scored (amendment A1: K0-K4, H, arm E, OpenEarthMap)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01MFUo6N54NwgAojKMvURyrb" && echo "  committed"
git pull -q --rebase --autostash origin "$BR" && git push -q origin "$BR" && echo "pushed"
nf=$(grep -ac '^!!' "$LOG" || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  $nf line(s) start with !!: each needs a root cause"
echo "CPR_AUDIT_DONE  $(date)"
