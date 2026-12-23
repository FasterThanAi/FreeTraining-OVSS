# Why C3 failed (adapted CLIP alone against the small network, 25 tiles)

Written 23 Dec, after the stage 1 scorecard. Descriptive; no new prediction. Numbers: `c3_cause.json`, `SCORECARD.md`.

- **Code or logic fault: none found.** Every adapted model equals the published segmentor run with its weights (G-pub), the losses
  fall, the learning rates were chosen on other tiles, and FT and LoRA beat the tuned rule on 5 of 5. The pre-registration gave
  C3 less than even odds.
- **Small objects carry most of it.** FT minus the network is -15.4 (Potsdam), -23.3 (Vaihingen) and -46.2 (UAVid) IoU points on
  `car`; `human` (UAVid) is 0.0. Leaving these classes out of the mean, FT and LoRA beat the network on Potsdam (+2.80, +4.00),
  are within 0.8 of it on Vaihingen (-0.79, +0.80), and halve the gap on UAVid (-16.3 to -8.1).
- **Likely reason, not tested:** SegEarth-OV resizes every image to 448 pixels and CLIP reads it in 16-pixel patches. On a UAVid
  frame (3840 pixels wide) one patch covers about 137 pixels. The network sees the same frame at 960 pixels.
- **What it does not explain:** the other UAVid classes are still about 8 points behind, and LoveDA `building` is 7.3 behind.
- **The other side:** on DLRSD adapted CLIP beats the network (+3.84, +4.03), mostly on `airplane` (+31.2), which is absent from the
  labelled tiles of at least one draw.
- **At 200 tiles (stage 2):** the network leads on 5 of 5. Without `car`, FT and LoRA are ahead of it on Potsdam (+0.67, +1.50) and
  0.6 to 1.4 behind on Vaihingen; UAVid stays about 10 behind. Eight times the labels did not close the gap, which fits a limit
  in the input and not in the labels.
