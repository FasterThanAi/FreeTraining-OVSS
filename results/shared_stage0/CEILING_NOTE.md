# Stage 0a: reading (21 Dec)

S0a ⛔ and S0a-px ⛔, both as predicted. The tile-level oracle over deferral's additions gains at most +0.30 protected
mIoU (DLRSD), and even the pixel-level bound (keep exactly the correct added pixels) at most +0.35; the stop rule
asks for +1.0 on 3 of 5.

**Code checks.** G-ceil is enforced in `analyse`: adding every tile reproduces deferral's IoU exactly and adding none
the frozen model's, for every class and draw (the run would stop otherwise). Deferral − frozen per class equals the
recorded `defer_added` values (LoveDA forest +0.66, DLRSD ship +4.58, UAVid vegetation −0.46). The prefix rule
equals brute force on 300 random cases and the reversed order fails (self-test).

**Why there is no room.** Deferral adds few pixels (under 5% of its mask for 12 of 14 classes), and where it adds
many they are mostly right (DLRSD ship 92.5%), so nothing is lost by accepting them all. Where they are mostly wrong
(UAVid vegetation, 6.8% correct) the whole addition is worth −0.46, which bounds what selection can win back.

**Consequence (pre-registered branch).** The note's real-data family is closed for Paper 2: there is nothing for an
estimator to find. Any real-data experiment needs a different nested family with measured room; it needs its own
pre-registration and ceiling first.
