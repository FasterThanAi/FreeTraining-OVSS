# Map-scale label propagation, phase 0: root-cause check of Q4 and reading (1 Dec 2026, descriptive)

Scorecard: `SCORECARD.md` (`d974f1b`), generated. Q1 ⭐ ✅ (2 of 3) Q2 ✅ (2 of 3) Q3 ✅ (3 of 3) Q4 ⛔ (0 of 3) Q5 ✅.
Each verdict was read against its table: Q1 passes on Potsdam (+7.00 [+4.10, +10.04]) and Vaihingen (+3.61
[+0.24, +7.13]); LoveDA +5.24 has an interval containing 0 ([−3.21, +10.84]). Every number below is copied from
`SCORECARD.md` or `~/logs/memory_prop.log`.

## 1. Is the Q4 failure our code? Checks

- Self-test (CPU) includes an oracle tracker that must give TP = ground truth at d = 1 **and d = 3**; it passed, and six
  injected bugs (direction sign, fallback, claim threshold, overlapping target, class-id mix-up, ground truth from the
  wrong frame) each made it fail. So frames 4 and 6 are cropped, scored and paired with their ground truth correctly.
- Gates in the full run: G-load (0 missing, 0 unexpected), G-geom on every path (asserted in code), G-pub 17 of 17
  checks at agreement 1.000000, G-self 99.94 / 99.87 / 99.67. The only ⛔ in the log is the Q4 verdict line.
- Arms P, TP, T at d = 1, 2, 3 come from one propagation per path (frames 0–6), so d = 3 differs from d = 1 only by
  four more tracked frames.

No fault was found. The failure is a measured property: the propagated labels decay with distance.

## 2. Reading (not a prediction)

1. **The effect is local.** TP − P: d = 1 +7.00 / +3.61 / +5.24; d = 2 −0.81 / −3.38 / −6.35 (LoveDA interval
   [−14.71, −0.80]); d = 3 −0.84 / +0.05 / −10.69 (LoveDA [−19.97, −2.65]). One labelled tile helps the next tile and
   hurts on LoveDA two and three tiles out. Q5 only guarded d = 1; at d ≥ 2 on LoveDA the method is unsafe.
2. **Why it decays:** the tracker keeps claiming pixels but is wrong more often. Claimed share Potsdam 67.0% → 50.4% →
   48.9%, LoveDA 77.8% → 78.2% → 72.7%, while T − P falls to −19.11 / −31.37 / −38.14 (Potsdam) and −4.04 / −18.12 /
   −22.52 (LoveDA). On LoveDA, building (68.3 → 48.2 at d = 2) and road (57.0 → 40.5) are lost: classes absent from
   the anchor or drifting masks are confidently claimed.
3. **The overlap is part of the gain** (Q2): path − jump at d = 1 +3.11 / +1.64 / +1.17 (LoveDA n.s.). The jump arm
   alone is still above P at d = 1 on all three (70.55 vs 66.65; 71.06 vs 69.09; 51.45 vs 47.38).
4. **The place is essential** (Q3): an anchor from another area (Tsai et al.'s failing condition, our control D) is far
   below the published model at d = 1 (58.31 vs 66.65; 63.17 vs 69.09; 32.58 vs 47.38). The memory carries
   location-specific labels, not a transferable class appearance; this agrees with Tsai et al. and is the opposite of
   cross-tile attention's K3 (where the wrong place did as well).
5. Where it helps at d = 1, by class: Potsdam tree 37.8 → 56.1, clutter 18.3 → 31.0; LoveDA water 46.2 → 67.2,
   background 42.6 → 52.0; LoveDA building loses (68.3 → 62.9).
6. Scope: one labelled tile per path, adjacent targets only scored in a ring 1–3 tiles out; Vaihingen has 65 targets per
   distance, LoveDA 101 in 11 layout components, so intervals are wide. Cost: 0.47–0.49 s per tracked frame, peak
   9.2–9.7 GB.

## 3. What the pre-registered branch says

Q1 ✅: phase 1 gets its own pre-registration (in-area labels at 5 and 25 tiles against FT and FTS on the same tiles,
and fused with them), with its GPU budget estimated first. Point 1 above must shape it: a propagation radius of one
tile (the only distance with a measured gain) is a design choice phase 1 has to name and justify, not something
tuned on its own test tiles.
