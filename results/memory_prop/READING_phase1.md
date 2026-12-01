# Propagation phase 1: root-cause check and reading (1 Dec 2026, descriptive)

Scorecard: `SCORECARD_phase1.md` (`4ed5c4c`), generated. M1 ⭐ ⛔ (0 of 3) M2 ⛔ (1 of 3) M3 ✅ (2 of 3) M4 ⛔ (0 of 3)
M5 ⛔. Each verdict was read against its table. M3 passes by its rule, but the sizes are +0.04 [+0.002, +0.08]
(Potsdam) and +0.03 [+0.01, +0.06] (LoveDA) whole-map land-cover mIoU: real, and too small to matter. Numbers are
copied from `SCORECARD_phase1.md`, `memory_prop1.json` and `~/logs/memory_prop1.log`.

## 1. Is the M1 failure our code? Checks

- Self-tests passed (phase 1: nine injected bugs each fail it; phase 0's test as before).
- Gates in the run: G-load exact; G-self 99.63–99.98 on every draw; G-init and every G-restore at agreement 1.00000,
  max |Δ| 0.0000; G-P 0.999569–1.000000; G-loss held (no stop). The only ⛔ lines in the log are verdicts.
- The propagation arm reproduces phase 0: PR − P on targets at 25 tiles is Potsdam +6.62 [+2.89, +10.70], Vaihingen
  +2.66, LoveDA +9.04 (phase 0, one tile away: +7.00, +3.61, +5.24).
- The fine-tune arm reproduces the recorded fine-tune: FT − P over the whole map at 25 tiles Potsdam +13.18,
  Vaihingen +7.29, LoveDA +5.45; recorded FT − P_A at 25 tiles on EV300 (`SCORECARD_fuse.md`, `SCORECARD.md`): Potsdam
  77.66 − 66.04, Vaihingen 78.84 − 71.52 = +7.32, LoveDA +6.69 (FT_A − P_A). At 5 LoveDA tiles FT is below the published
  model here (−4.75 whole map), as recorded (F5: LoveDA −0.62 on EV300, the only dataset where 5 tiles harm).

Both arms behave as measured before; no fault was found. M1's failure is a measured result.

## 2. Reading

1. **The fine-tune already holds what the memory carries next to a labelled tile, and more.** On the same target tiles
   at 25 labelled tiles, FT beats propagation: PR − FT −4.46 (Potsdam), −4.70 (Vaihingen), −0.77 n.s. (LoveDA). Overriding
   the fine-tune with propagated labels therefore costs where the fine-tune is better: FTPR − FT −1.52 n.s., −2.08
   [−3.58, −0.58], +0.73 n.s.
2. **Where the fine-tune fails, propagation helps:** at 5 LoveDA tiles the fine-tune is no better than the published
   model on targets (−0.17) and below it on the whole map (−4.75); propagation adds +2.68 [+0.49, +5.05] on targets
   (M2's single pass). This is a narrow regime (5 tiles, the one dataset where fine-tuning on 5 tiles harms).
3. **At map scale it cannot matter:** targets are 0.8–5.1% of the map on Potsdam and LoveDA (14.6% on Vaihingen at
   25 tiles, a small map), so even PR − P's local +3 to +9 becomes +0.03 to +0.43 over the whole map.
4. Vaihingen at 5 tiles: propagation is below the published model on targets (−1.43, 12 targets per draw, wide
   interval), unlike phase 0's one-tile result there (+3.61); with few targets this is noise-sized.

## 3. Consequence (pre-registered branch)

M1 ⛔: propagation through SAM 3's frozen tracker is reported as a measured negative for the equal-label question:
it carries real, location-specific labels one tile from a labelled tile (phase 0 and PR − P here), but a fine-tune on
the same tiles is better on exactly those tiles, and combining the two does not help. No phase 2. The direction
closes here unless a new pre-registration names what is different.
