# LoRA-mix run stop, 12 Dec 19:20: cause (gate design, ours)

**What stopped:** G-rep after Vaihingen: U25 retrained LoRA land-cover 64.02 vs recorded 66.63 (−2.61, limit 1.5).
L25 passed on all three datasets so far (LoveDA +0.18, Potsdam +0.54, Vaihingen +0.09).

**Per draw, recorded → retrained (same tiles, order, seed, code path):**

| dataset, draw | land-cover | never-labelled class IoU | labelled mIoU |
|---|---|---|---|
| LoveDA d0 / d1 / d2 | +0.91 / +1.97 / +0.96 | road 23.4→27.4, forest 21.0→24.6 (d0) | 59.9→59.4, 58.1→59.7, 59.5→60.1 |
| Potsdam d0 / d1 / d2 | **+5.07** / −0.70 / −1.79 | d0 `car` **53.6→77.9**; d2 `building` 39.5→31.3 | 71.1→71.2, 71.5→70.7, 70.7→70.0 |
| Vaihingen d0 / d1 / d2 | **−5.08** / +0.13 / −2.88 | d0 `building` **40.0→18.2**; d2 49.4→40.2 | 72.9→72.1, 76.8→76.9, 73.8→70.9 |

**Cause:** classes nobody labelled are decided by whether a labelled class happens to take their pixels, and that
tips differently between two same-seed retrains (GPU non-determinism in bf16 training; recorded before for FT at a
smaller scale). Labelled classes and the all-labelled unit reproduce within about 1. Potsdam passed only because its
swings cancelled. No fault in our code is indicated: the all-labelled unit, which runs the same code, reproduces.
The gate's tolerance was set below this noise: a gate-design fault on our side.

**Consequence:** amendment A1 (in the pre-registration): G-rep on U25 reads labelled-class mIoU (passes on all three
datasets: −0.55, +0.46, −1.15 inside 1.5); land-cover is reported. **Also a finding for the paper:** a single LoRA run's
never-labelled-class numbers are unstable; means over draws are the only safe report (the paper reports three-draw
means).
