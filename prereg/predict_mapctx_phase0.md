# Pre-registration: map-context phase 0 — is there room for a label-free arbiter between two views?

**Written 5 Nov 2026, before `scripts/mapctx_phase0.py` has read any real cache.** The commit hash is the timestamp.
Direction: `RESEARCH_DIRECTION_MAPCTX.md`. CPU only, from caches that already exist on the workstation.

## Why

The proposed architecture learns, without target labels, to combine a tile seen alone at its native scale (view a) with
the tile seen inside its real neighbourhood (view c). Before any module is built, two things must be true:

1. **Room.** Some pixels are right in one view and wrong in the other, enough to be worth arbitrating.
2. **A label-free signal.** Where the two views disagree must be where the errors are, so the disagreement can serve as
   a training signal without labels.

If either is false, the arbitration part of the architecture is dropped before it is written.

## Data and arms

Potsdam (primary): tile cache `~/outputs/potsdam_full/cache`, context cache `~/outputs/potsdam_ctx_full/cache`, τ 0.1,
all tiles common to both, scored on the context cache's stride-2 grid. Vaihingen (secondary): `~/outputs/vaihingen_full/cache`
and `~/outputs/vaihingen_ctx_full/cache`, τ 0.1; tiles at odd offsets are skipped and counted.

Arms (pipeline rule: argmax, below τ → catch-all): a, c, G (geometric mean of the two views' scores, the primary
label-free fusion), M (max), S (view with the higher top score), Opix (per-pixel oracle), Otile (per-tile oracle).
Oracles use labels and are upper bounds only.

## Gates

| | | bar |
|---|---|---|
| K0 | Potsdam arms a and c reproduce the recorded 57.87 and 62.07 full mIoU (`results/context/presence_swap_potsdam.md`, same grid) | ± 0.02 |
| K1 | ground truth of the two caches agrees on every scored pixel | 0 px |
| K2 | `--selftest` passes | PASS |

## Predictions (land-cover mIoU unless stated)

| | prediction | bar |
|---|---|---|
| ⭐ P1 | room exists: Opix − c on Potsdam | ≥ +3.0 |
| P2 | the cheap label-free fusion does **not** solve it: G − c on Potsdam | < +0.5 |
| ⭐ P3 | disagreement locates errors: c's error rate where the views disagree ÷ where they agree, Potsdam | ≥ 3.0, and ≥ 40% of c's errors inside the disagreement |
| P4 | a per-tile switch has little room: Otile − c on Potsdam | ≤ +1.0 |
| P5 | P1 and P3 hold on Vaihingen as well | both bars |

## Branches (fixed now)

| outcome | what follows |
|---|---|
| P1 ✅ P3 ✅ | phase 1 (the learned cross-tile module with view-disagreement self-distillation) is pre-registered next |
| P1 ✅ P3 ⛔ | room exists but disagreement is not a usable label-free signal; phase 1 needs another training signal and is re-planned before any code |
| P1 ⛔ | the per-pixel arbiter is dropped; the architecture keeps only the local presence field, re-planned |
| P2 ⛔ (G beats c by ≥ 0.5) | G becomes a training-free baseline that every later arm must beat, reported as such |
| P4 ⛔ | a per-tile switch is a second training-free baseline |

No bar, arm or dataset is changed after the run. A failed prediction is reported as failed.

## Run (workstation)

```bash
cd ~/FreeTraining-OVSS && git pull
python scripts/mapctx_phase0.py --selftest
python scripts/mapctx_phase0.py --tile-cache ~/outputs/potsdam_full/cache --ctx-cache ~/outputs/potsdam_ctx_full/cache \
    --tau 0.1 --name Potsdam --md results/mapctx/phase0_potsdam.md
python scripts/mapctx_phase0.py --tile-cache ~/outputs/vaihingen_full/cache --ctx-cache ~/outputs/vaihingen_ctx_full/cache \
    --tau 0.1 --name Vaihingen --md results/mapctx/phase0_vaihingen.md
git add results/mapctx && git commit -m "Map-context phase 0 results" && git push
```
