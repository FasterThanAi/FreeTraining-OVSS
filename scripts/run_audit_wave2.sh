#!/usr/bin/env bash
# Audit wave 2 (prereg/predict_audit_wave2.md): RSCLIP vs SegEarth-OV and CPR-SAM3 vs SegEarth-OV3,
# under the fair-eval draws. Resumable: every cache whose log ends in ALL_DONE is reused.
#
#   one-time:  bash scripts/setup_cprsam3.sh        (CPR env; needs the DINOv3 LVD-1689M ViT-L checkpoint)
#              git clone https://github.com/wangshanwen001/RSCLIP ~/RSCLIP && git -C ~/RSCLIP checkout 4953fce
#   run:       cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
#              nohup bash scripts/run_audit_wave2.sh > ~/logs/audit_wave2.log 2>&1 &
#              grep -aE "^(SMOKE|PAIR|CPR|EQCAL|HALVES|G-)|!!|ALL_DONE|STOPPED" ~/logs/audit_wave2.log
#
# PART=R (RSCLIP only), PART=C (CPR only), PART=S (score only); default all.
# DATASETS_R=loveda,potsdam,vaihingen,uavid,dlrsd    DATASETS_C=vaihingen,potsdam,loveda
# SMOKE_ONLY=1 stops after the CPR one-tile-per-dataset timing test.
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
OUT=~/outputs/wave2; RES=$REPO/results/audit_wave2; mkdir -p "$OUT" "$RES/runs" ~/logs
SEG3=~/SegEarth-OV-3; SEGOV=${SEGOV:-~/SegEarth-OV}; RSCLIPDIR=${RSCLIPDIR:-~/RSCLIP}; CPR=${CPR:-~/CPR-SAM3}
PART=${PART:-all}
DATASETS_R=${DATASETS_R:-loveda,potsdam,vaihingen,uavid,dlrsd}
DATASETS_C=${DATASETS_C:-vaihingen,potsdam,loveda}
SMOKE_ONLY=${SMOKE_ONLY:-0}
KEEP=${KEEP:-0}     # 0: delete each score cache THIS run wrote once its eqcal report exists (the disk is small)
die() { echo "!! $*"; echo "STOPPED — not done (see the !! line above)"; exit 1; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; set -u
[ "${CONDA_DEFAULT_ENV:-}" = coninfer ] || die "activate the coninfer env first; never run this in segov3"

declare -A CFG=([loveda]=cfg_loveda.py [potsdam]=cfg_potsdam.py [vaihingen]=cfg_vaihingen.py [uavid]=cfg_uavid.py [dlrsd]=cfg_dlrsd_segearthov.py [openearthmap]=cfg_openearthmap.py)
declare -A STRIDE=([loveda]=2 [potsdam]=2 [vaihingen]=2 [uavid]=4 [dlrsd]=2 [openearthmap]=2)
declare -A SCENE=([loveda]="--stats-scene-block 100" [potsdam]="--stats-scene-re ^(\d+_\d+)_" [vaihingen]="--stats-scene-re (area\d+)(?=_)" [uavid]="--stats-scene-re ([a-z]+[0-9]*)(?=[-_][0-9]+\$)" [dlrsd]="--stats-scene-re ^([a-z]+)" [openearthmap]="--stats-scene-re ^(.*)_\d+\$")
declare -A HALF=([loveda]="--scene-block 100" [potsdam]="--scene-re ^(\d+_\d+)_" [vaihingen]="--scene-re (area\d+)(?=_)" [openearthmap]="--scene-re ^(.*)_\d+\$")
done_log() { [ -f "$1" ] && tail -n 3 "$1" | grep -q ALL_DONE; }
has_full() { python - "$1" <<'PY'
import glob, sys, numpy as np
f = sorted(glob.glob(sys.argv[1] + '/*.npz'))
print('yes' if f and 'logits' in np.load(f[0]).files else 'no')
PY
}
paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])), os.path.abspath(os.path.join(r, d.data_prefix['seg_map_path'])))
PY
); }
rec() { python -c "import json,sys; r=json.load(open('$REPO/results/fair/$1_$2.json')); v=r$3; print('' if v is None else v)"; }
eq_opts() {   # eqcal split options from the recorded SegEarth-OV3 fair-eval run of a dataset
  python - "$REPO/results/fair/$1_SegEarth-OV3.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))['split']
o = []
if s.get('group_re'): o += ['--scene-re', s['group_re']]
if s.get('group_block'): o += ['--scene-block', str(s['group_block'])]
if s.get('stratify_re'): o += ['--stratify-re', s['stratify_re']]
if s.get('exclude_re'): o += ['--exclude-re', s['exclude_re']]
print('\n'.join(o))
PY
}
eqrep() {   # ds name cache calcache tau -> results/audit_wave2/runs/<ds>_<name>.{json,npz,md}
  local st="$RES/runs/$1_$2"; [ -f "$st.json" ] && { echo "   eqcal $1 $2: exists"; return 0; }
  local o=(); mapfile -t o < <(eq_opts "$1" | sed "/^$/d")
  local c=(); [ "$4" != - ] && c=(--cal-tiles "$4")
  (cd tools/eqcal && python -m eqcal report --tiles "$3" "${c[@]}" --out "$st" --name "$2" --dataset "$1" \
     --tau "$5" --grid-stride "${STRIDE[$1]}" "${o[@]}") > "$OUT/eqcal_$1_$2.log" 2>&1 \
     || { tail -n 5 "$OUT/eqcal_$1_$2.log"; return 1; }
  grep -a "^EQCAL" "$OUT/eqcal_$1_$2.log"
}

echo "######## 0. self-tests  $(date)"
python scripts/test_audit_wave2.py | tail -n 1 | grep -q PASS || die "audit_wave2 self-test failed"
echo "   AUDIT-WAVE2-SELFTEST PASS"

# ===================================================================== R: RSCLIP vs SegEarth-OV
clip_cache() {   # ds method split img ann codebase overrides... -> echoes cache dir or '-'
  local ds=$1 m=$2 sp=$3 img=$4 ann=$5 cb=$6; shift 6
  local d="$OUT/${ds}_${sp}_${m}"
  if done_log "$d.log" && [ "$(has_full "$d/cache")" = yes ]; then echo "$d/cache"; return 0; fi
  local extra=()
  [ "$ds" = dlrsd ] && extra+=(--extra-module "$REPO/configs/fair/register_dlrsd.py")
  [ "$ds" = uavid ] && [ "$cb" = "$RSCLIPDIR" ] && extra+=(--extra-module "$REPO/configs/fair/register_uavid.py")
  (cd "$cb" && python "$REPO/scripts/coninfer_cache.py" --config "configs/${CFG[$ds]}" --cache-full \
      --cache-stride "${STRIDE[$ds]}" --out "$d/cache" --work-dir "$d/work" "${extra[@]}" \
      --cfg-options test_dataloader.dataset.data_root= test_dataloader.dataset.data_prefix.img_path="$img" \
                    test_dataloader.dataset.data_prefix.seg_map_path="$ann" "$@") > "$d.log" 2>&1
  if done_log "$d.log" && ! grep -q "cache does NOT describe" "$d.log"; then echo "$d/cache"; else echo -; fi
}
if [ "$PART" = all ] || [ "$PART" = R ]; then
  [ -f "$RSCLIPDIR/segmentor.py" ] || die "RSCLIP checkout not found at $RSCLIPDIR"
  [ "$(git -C "$RSCLIPDIR" rev-parse --short=7 HEAD)" = 4953fce ] || die "RSCLIP is not at commit 4953fce"
  # configs RSCLIP does not ship (secondary datasets): SegEarth-OV's own, copied, never edited
  for f in cfg_uavid.py cls_uavid.txt; do cp -n "$SEGOV/configs/$f" "$RSCLIPDIR/configs/" 2>/dev/null; done
  cp -n configs/fair/cfg_dlrsd_segearthov.py "$RSCLIPDIR/configs/" 2>/dev/null
  cp -n configs/segearth/cls_dlrsd.txt "$RSCLIPDIR/configs/cls_dlrsd.txt" 2>/dev/null
  cp -n configs/fair/cfg_dlrsd_segearthov.py configs/segearth/cls_dlrsd.txt "$SEGOV/configs/" 2>/dev/null
  for ds in ${DATASETS_R//,/ }; do
    echo; echo "######## R. $ds  $(date)   free disk: $(df -h --output=avail "$OUT" | tail -n 1 | tr -d ' ')"
    tau=$(rec "$ds" SegEarth-OV "['tau']")
    case $ds in
      vaihingen) read EI EA < <(paths cfg_vaihingen.py); TI=${EI/\/val/\/train}; TA=${EA/\/val/\/train} ;;
      uavid) EI=${UAVID_VAL_IMG:-}; EA=${UAVID_VAL_ANN:-}; TI=${UAVID_TRN_IMG:-}; TA=${UAVID_TRN_ANN:-}
             [ -n "$EI" ] && [ -n "$TI" ] || { echo "!! uavid needs UAVID_VAL_IMG/ANN, UAVID_TRN_IMG/ANN; skipped"; continue; } ;;
      dlrsd) read EI EA < <(paths cfg_dlrsd.py); TI=-; TA=- ;;
      *) read EI EA < <(paths "${CFG[$ds]}"); TI=-; TA=- ;;
    esac
    for m in SegEarth-OV RSCLIP RSCLIP-ovvocab; do
      [ "$m" = RSCLIP-ovvocab ] && [ "$ds" != loveda ] && continue
      case $m in
        SegEarth-OV) cb=$SEGOV; ov=() ;;
        RSCLIP) cb=$RSCLIPDIR; ov=(model.model_type=RSCLIP) ;;
        RSCLIP-ovvocab) cb=$RSCLIPDIR; ov=(model.model_type=RSCLIP model.name_path="$SEGOV/configs/cls_loveda.txt") ;;
      esac
      ec=; cc=-
      if [ -f "$RES/runs/${ds}_${m}.json" ]; then  # scored already: its caches are not needed again
        echo "   $m: eqcal report exists, skipped"; continue; fi
      if [ "$m" = SegEarth-OV ]; then              # the recorded cache if it is still on disk
        rc=$(rec "$ds" SegEarth-OV "['cache']"); rcc=$(rec "$ds" SegEarth-OV ".get('cal_cache')")
        if [ "$(has_full "$rc")" = yes ] && { [ -z "$rcc" ] || [ "$(has_full "$rcc")" = yes ]; }; then
          ec=$rc; [ -n "$rcc" ] && cc=$rcc; echo "   $m: recorded cache reused"; fi
      fi
      if [ -z "$ec" ]; then
        echo "   caching $m val  $(date +%H:%M)"; ec=$(clip_cache "$ds" "$m" val "$EI" "$EA" "$cb" "${ov[@]}")
        [ "$ec" = - ] && { echo "!! $m val caching failed ($OUT/${ds}_val_${m}.log), last lines:"
                           grep -av "^\s*$" "$OUT/${ds}_val_${m}.log" | tail -n 12 | sed 's/^/     | /'; continue; }
        grep -aE "mIoU: |RULE CHECK" "$OUT/${ds}_val_${m}.log" | tail -n 2 | sed 's/^/     /'
        if [ "$TI" != - ]; then
          echo "   caching $m train  $(date +%H:%M)"; cc=$(clip_cache "$ds" "$m" train "$TI" "$TA" "$cb" "${ov[@]}")
          [ "$cc" = - ] && { echo "!! $m train caching failed ($OUT/${ds}_train_${m}.log), last lines:"
                             grep -av "^\s*$" "$OUT/${ds}_train_${m}.log" | tail -n 12 | sed 's/^/     | /'; continue; }
        fi
      fi
      eqrep "$ds" "$m" "$ec" "$cc" "$tau" || echo "!! eqcal report failed for $ds $m"
      if [ "$KEEP" = 0 ] && [ -f "$RES/runs/${ds}_${m}.json" ]; then    # never a recorded cache
        for x in "$ec" "$cc"; do case "$x" in "$OUT"/*/cache) rm -rf "${x:?}" && echo "   deleted $x";; esac; done
      fi
      if [ "$m" = SegEarth-OV ]; then              # G-recache: must reproduce the recorded fair-eval run
        python - "$RES/runs/${ds}_SegEarth-OV.json" "$REPO/results/fair/${ds}_SegEarth-OV.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
d = abs(a['full_A_all_tiles'] - b['full_A_all_tiles'])
print(f"G-recache | {a['dataset']} | SegEarth-OV full A {a['full_A_all_tiles']:.2f} vs recorded "
      f"{b['full_A_all_tiles']:.2f} | {'ok' if d <= 0.01 else 'FAIL'}")
PY
      fi
    done
    sc=(); set -f; read -ra sc <<< "${SCENE[$ds]}"; set +f
    [ -f "$RES/runs/${ds}_RSCLIP.json" ] && python scripts/audit_wave2.py pair --a "$RES/runs/${ds}_RSCLIP" \
        --b "$RES/runs/${ds}_SegEarth-OV" "${sc[@]}" --json "$RES/rsclip_${ds}_pair.json"
    [ "$ds" = loveda ] && [ -f "$RES/runs/loveda_RSCLIP-ovvocab.json" ] && python scripts/audit_wave2.py pair \
        --a "$RES/runs/loveda_RSCLIP" --b "$RES/runs/loveda_RSCLIP-ovvocab" "${sc[@]}" --json "$RES/rsclip_loveda_vocab_pair.json"
    python - "$RES/runs/${ds}_RSCLIP.json" "$ds" <<'PY' 2>/dev/null
import json, sys
log = {'loveda': 38.02, 'potsdam': 47.4, 'vaihingen': 28.91}
r = json.load(open(sys.argv[1])); d = sys.argv[2]
if d in log:
    x = r['full_A_all_tiles']
    print(f"G0-R | {d} | RSCLIP full A {x:.2f} vs its log {log[d]:.2f} | {x - log[d]:+.2f} | "
          f"{'ok' if abs(x - log[d]) <= 1.0 else 'outside +-1.0: report as our run'}")
PY
  done
fi

# ===================================================================== C: CPR-SAM3 vs SegEarth-OV3
cpr() { conda run --no-capture-output -n cprsam3 python "$@"; }
RUN_C=0
if [ "$PART" = all ] || [ "$PART" = C ]; then
  if [ -f "$CPR/paths.json" ]; then RUN_C=1
  else echo; echo "!! CPR-SAM3 not set up (bash scripts/setup_cprsam3.sh): part C skipped; scoring and pushing what exists"; fi
fi
if [ "$RUN_C" = 1 ]; then
  for ds in ${DATASETS_C//,/ }; do
    echo; echo "######## C. $ds  $(date)"
    read EI EA < <(paths "${CFG[$ds]}")
    B="$OUT/cpr_banks"; mkdir -p "$B"
    # published bank: the evaluation images, as CPR's README builds it
    if [ ! -f "$B/${ds}_all.pt" ]; then
      (cd "$CPR" && cpr build_prototypes.py --dataset "$ds" --paths paths.json --images "$EI" \
         --output "$B/${ds}_all.pt") > "$OUT/bank_${ds}_all.log" 2>&1 || { tail -n 8 "$OUT/bank_${ds}_all.log"; echo "!! bank failed"; continue; }
    fi
    # timing smoke test: SMOKE_N tiles (amendment A1: 10)
    sm="$OUT/cpr_${ds}_smoke"
    if ! done_log "$sm.log"; then
      (cd "$CPR" && cpr "$REPO/scripts/cpr_cache.py" --dataset "$ds" --paths paths.json --img-dir "$EI" \
         --ann-dir "$EA" --bank "$B/${ds}_all.pt" --out "$sm" --limit "${SMOKE_N:-10}") > "$sm.log" 2>&1
    fi
    done_log "$sm.log" || { tail -n 12 "$sm.log"; echo "!! CPR smoke test failed on $ds"; continue; }
    n=$(ls "$EI" | wc -l)
    python - "$sm/_meta.json" "$ds" "$n" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); s = m['sec_per_tile']; n = int(sys.argv[3])
print(f"SMOKE | {sys.argv[2]} | {s:.1f} s/tile -> ~{s * n / 3600:.1f} h per pass over {n} tiles | G1-C mismatch {m['g1_mismatch_px']}")
PY
    [ "$SMOKE_ONLY" = 1 ] && continue
    # scene halves and their banks
    hj="$RES/${ds}_halves.json"
    hs=(); set -f; read -ra hs <<< "${HALF[$ds]}"; set +f
    [ -f "$hj" ] || python scripts/audit_wave2.py halves --img-dir "$EI" "${hs[@]}" --json "$hj" --link-root "$OUT/halves_${ds}"
    for h in H1 H2; do
      [ -f "$B/${ds}_b${h}.pt" ] || (cd "$CPR" && cpr build_prototypes.py --dataset "$ds" --paths paths.json \
          --images "$OUT/halves_${ds}/$h" --output "$B/${ds}_b${h}.pt") > "$OUT/bank_${ds}_${h}.log" 2>&1 \
          || { tail -n 8 "$OUT/bank_${ds}_${h}.log"; echo "!! bank $h failed"; continue 2; }
    done
    # caches: published bank on val (+ train for Vaihingen's calibration), and each half's bank on val
    runs=("all val $EI $EA" "bH1 val $EI $EA" "bH2 val $EI $EA")
    [ "$ds" = vaihingen ] && runs+=("all train ${EI/\/val/\/train} ${EA/\/val/\/train}")
    ok=1
    for r in "${runs[@]}"; do
      read bk sp im an <<< "$r"; d="$OUT/cpr_${ds}_${bk}_${sp}"
      if ! done_log "$d.log"; then
        echo "   CPR $bk on $sp  $(date +%H:%M)"
        (cd "$CPR" && cpr "$REPO/scripts/cpr_cache.py" --dataset "$ds" --paths paths.json --img-dir "$im" \
           --ann-dir "$an" --bank "$B/${ds}_${bk}.pt" --out "$d") > "$d.log" 2>&1
      fi
      done_log "$d.log" || { tail -n 8 "$d.log"; echo "!! CPR $bk $sp failed"; ok=0; break; }
      grep -aE "mIoU: |G1-C" "$d.log" | tail -n 2 | sed 's/^/     /'
    done
    [ "$ok" = 1 ] || continue
    if [ "$ds" = openearthmap ]; then   # amendment A1: no full-score SegEarth-OV3 cache of OEM; rung A only
      python scripts/audit_wave2.py oem --cpr "$OUT/cpr_${ds}_all_val" --cpr-h1 "$OUT/cpr_${ds}_bH1_val" \
        --cpr-h2 "$OUT/cpr_${ds}_bH2_val" --halves "$hj" --expect-full 44.16 --json "$RES/openearthmap_cprA.json" \
        || echo "!! scoring failed on $ds"
      continue
    fi
    base=$(rec "$ds" SegEarth-OV3 "['cache']"); bcal=$(rec "$ds" SegEarth-OV3 ".get('cal_cache')")
    tau=$(rec "$ds" SegEarth-OV3 "['tau']")
    o=(); mapfile -t o < <(eq_opts "$ds" | sed 's/^--scene-re$/--split-scene-re/; s/^--scene-block$/--split-scene-block/; s/^--stratify-re$/--split-stratify-re/; /^$/d')
    sc=(); set -f; read -ra sc <<< "${SCENE[$ds]}"; set +f
    x=(); [ -n "$bcal" ] && x=(--base-cal "$bcal" --cpr-cal "$OUT/cpr_${ds}_all_train")
    python scripts/audit_wave2.py cpr --dataset "$ds" --base "$base" "${x[@]}" --tau "$tau" "${o[@]}" "${sc[@]}" \
      --grid-stride "${STRIDE[$ds]}" --cpr "$OUT/cpr_${ds}_all_val" --cpr-h1 "$OUT/cpr_${ds}_bH1_val" \
      --cpr-h2 "$OUT/cpr_${ds}_bH2_val" --halves "$hj" --json "$RES/${ds}_cpr.json" --quiet \
      || echo "!! scoring failed on $ds"
  done
fi

# ===================================================================== S: scorecard, commit, push
echo; echo "######## S. scorecard  $(date)"
python scripts/audit_wave2.py scorecard --dir "$RES" --md "$RES/SCORECARD.md" | tail -n 16
LOG=${LOG:-$HOME/logs/audit_wave2.log}
if [ "${NO_COMMIT:-0}" != 1 ]; then    # run_cpr_audit.sh sets NO_COMMIT=1 and commits once at its end
  cp "$LOG" "$RES/run.log" 2>/dev/null
  git add "$RES" && git add -f "$RES/run.log" 2>/dev/null
  git commit -q -m "Audit wave 2: results (prereg/predict_audit_wave2.md)" || echo "  nothing new to commit"
  BR=$(git rev-parse --abbrev-ref HEAD)
  GIT_TERMINAL_PROMPT=0 git pull -q --rebase --autostash origin "$BR" && GIT_TERMINAL_PROMPT=0 git push -q origin "$BR" \
    && echo "✅ pushed" || echo "⛔ push failed: run  git push  (GitHub token)"
fi
nf=$(grep -c '^!!' "$LOG" 2>/dev/null || true)
[ "${nf:-0}" -gt 0 ] && echo "⚠️  finished WITH $nf failed or skipped step(s): see the lines starting with !! above"
echo ALL_DONE
