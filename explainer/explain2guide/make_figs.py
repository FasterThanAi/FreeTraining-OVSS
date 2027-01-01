"""Figures for explain2guide.tex. Every number is copied from a results file named next to it.
Run:  python3 explainer/explain2guide/make_figs.py   (writes explainer/explain2guide/figs/*.pdf)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight"})
DS = ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"]
COL = {"LoveDA": "#2a6fdb", "Potsdam": "#e0a33a", "Vaihingen": "#1e8a5a", "UAVid": "#b4483b", "DLRSD": "#7b5ea7"}
MK = {"LoveDA": "o", "Potsdam": "s", "Vaihingen": "^", "UAVid": "D", "DLRSD": "P"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


# 1. the target of the threshold law, q* = I / (1 + I)  (pure arithmetic)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
I = np.linspace(0, 1, 201)
ax.plot(I, I / (1 + I), color="#1e8a5a", lw=2)
for i in (0.2, 0.5, 0.8, 1.0):
    q = i / (1 + i)
    ax.plot([i], [q], "o", color="#b4483b")
    ax.annotate(f"IoU {i:.1f} → {q:.2f}", (i, q), textcoords="offset points", xytext=(-62, 6), fontsize=8)
ax.set_xlabel("IoU of the class at its best threshold")
ax.set_ylabel("required correctness q of new pixels")
ax.set_ylim(0, 0.55)
save(fig, "target_curve")

# 2. toy threshold example (INVENTED numbers, from docs/fit_explainer on branch fable/research)
scores = np.array([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])
truth = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 0])
ts = np.linspace(0.0, 0.95, 400)
iou = []
for t in ts:
    p = scores >= t
    tp = (p & (truth == 1)).sum(); fp = (p & (truth == 0)).sum(); fn = ((~p) & (truth == 1)).sum()
    iou.append(tp / (tp + fp + fn) if tp + fp + fn else 0)
fig, ax = plt.subplots(figsize=(4.6, 2.6))
ax.plot(ts, iou, color="#2a6fdb", lw=2)
ax.axvline(0.25, ls=":", color="k")
ax.text(0.27, 0.15, "best threshold\n(IoU 5/7 = 0.71)", fontsize=8)
ax.set_xlabel("threshold for 'water'")
ax.set_ylabel("IoU of water (toy)")
ax.set_ylim(0, 0.8)
save(fig, "toy_threshold")

# 3. Potsdam, per-class IoU at A (published), B (+thresholds), C (+scales): docs/fit_explainer/numbers.tex
cls = ["road", "building", "grass", "tree", "car"]
A = [73.7, 84.1, 57.5, 37.0, 77.7]
B = [74.5, 80.8, 58.3, 37.4, 81.9]
C = [75.2, 81.2, 62.2, 57.6, 83.5]
fig, ax = plt.subplots(figsize=(5.6, 2.7))
x = np.arange(len(cls)); w = 0.27
for k, (v, lab, c) in enumerate([(A, "published (A)", "#9aa7b0"), (B, "+ per-class threshold (B)", "#0f7c77"),
                                 (C, "+ per-class scale (C)", "#c8651b")]):
    bars = ax.bar(x + (k - 1) * w, v, w, label=lab, color=c)
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 1, f"{val:.1f}", ha="center", fontsize=6.5, rotation=90)
ax.set_xticks(x, cls); ax.set_ylabel("IoU (%)"); ax.set_ylim(0, 105)
ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "potsdam_abc")

# 4. gains of the two settings at 200 tiles: results/fair/<dataset>.md, SegEarth-OV3 row (mean of 3 draws)
Afair = [47.68, 65.98, 71.62, 57.15, 37.90]
Bfair = [48.79, 66.71, 73.79, 58.17, 39.50]
Cfair = [49.89, 72.29, 74.15, 64.82, 43.74]
g1 = [b - a for a, b in zip(Afair, Bfair)]; g2 = [c - b for b, c in zip(Bfair, Cfair)]
fig, ax = plt.subplots(figsize=(5.4, 2.8))
x = np.arange(5)
b1 = ax.bar(x - 0.18, g1, 0.36, color="#0f7c77", label="per-class threshold (B − A)")
b2 = ax.bar(x + 0.18, g2, 0.36, color="#c8651b", label="per-class scale added (C − B)")
for bars, vals in ((b1, g1), (b2, g2)):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:+.2f}", ha="center", fontsize=7)
ax.set_xticks(x, DS); ax.set_ylabel("mIoU gain (land cover)"); ax.set_ylim(0, 7.6)
ax.legend(fontsize=7.5, loc="upper left")
save(fig, "lever_gains")

# 5. price list: paper_audit/numbers_price.tex (\lvStepRows): published gain and price (LEV) of 22 steps
steps = [
    ("LoveDA", "MaskCLIP → SCLIP", 4.91, 9), ("LoveDA", "SCLIP → GEM", 2.26, 5),
    ("LoveDA", "GEM → ClearCLIP", 0.29, 0.5), ("LoveDA", "NACLIP → SegEarth-OV", 4.37, 18),
    ("LoveDA", "SegEarth-OV → ConInfer", 3.67, 14), ("Potsdam", "MaskCLIP → SCLIP", 6.54, 300),
    ("Potsdam", "GEM → ClearCLIP", 5.12, 111), ("Potsdam", "NACLIP → SegEarth-OV", 6.78, 300),
    ("Potsdam", "SegEarth-OV → ConInfer", 2.76, 56), ("Potsdam", "SegEarth-OV3 → ProC-SAM3", 0.60, 62),
    ("Vaihingen", "MaskCLIP → SCLIP", 3.62, 4), ("Vaihingen", "GEM → ClearCLIP", 2.77, 3),
    ("Vaihingen", "ClearCLIP → NACLIP", 1.96, 2), ("Vaihingen", "NACLIP → SegEarth-OV", 0.80, 0.5),
    ("UAVid", "MaskCLIP → SCLIP", 3.99, 3), ("UAVid", "SCLIP → GEM", 2.25, 5),
    ("UAVid", "GEM → ClearCLIP", 3.22, 7), ("UAVid", "ClearCLIP → NACLIP", 0.65, 2),
    ("UAVid", "NACLIP → SegEarth-OV", 4.60, 300), ("DLRSD", "MaskCLIP → SCLIP", 6.75, 300),
    ("DLRSD", "SCLIP → GEM", 0.63, 42), ("DLRSD", "NACLIP → SegEarth-OV", 3.05, 300),
]
steps = sorted(steps, key=lambda s: s[3])
fig, ax = plt.subplots(figsize=(6.4, 5.6))
y = np.arange(len(steps))[::-1]
for yy, (d, s, g, p) in zip(y, steps):
    ax.hlines(yy, 0.5, p, color="#c9d6e8", lw=2.2)
    ax.plot(p, yy, MK[d], color=COL[d], ms=6)
    lab = "<1" if p < 1 else (">200" if p > 200 else f"{p:g}")
    ax.text(p * 1.12, yy, lab, va="center", fontsize=7)
ax.set_yticks(y, [f"{d}: {s}  (+{g:.2f})" for d, s, g, p in steps], fontsize=7)
ax.set_xscale("log"); ax.set_xlim(0.45, 600)
ax.set_xticks([1, 5, 25, 100, 200], ["1", "5", "25", "100", "200"])
ax.axvline(200, color="#888", lw=1); ax.axvline(5, color="#2a6fdb", ls=":", lw=1)
ax.text(5.3, len(steps) - 0.3, "median of the 17 steps\nwithin 200 tiles: 5", fontsize=7, color="#2a6fdb", va="top")
ax.set_xlabel("price: labelled tiles the older method needs to reach the newer one (log scale)")
ax.grid(axis="y", visible=False)
save(fig, "price_list")

# 6. label curve, per-class threshold only: results/promptb/SCORECARD.md, column P_B - P_A
n = [5, 25, 50, 100, 200]
pb = {"LoveDA": [-2.33, -0.38, -0.05, 0.32, 0.65], "Potsdam": [-1.42, -0.86, -0.35, 0.86, 0.38],
      "Vaihingen": [0.72, 2.05, 2.05, 2.14, 2.01], "UAVid": [-0.24, 0.96, 1.03, 1.02, 1.02],
      "DLRSD": [-5.83, -2.46, -0.72, 1.26, 1.81]}
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for d in DS:
    ax.plot(n, pb[d], marker=MK[d], color=COL[d], label=d, lw=1.6)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xticks(n, [str(v) for v in n])
ax.set_xlabel("labelled tiles n"); ax.set_ylabel("gain over published (mIoU)")
ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
save(fig, "label_curve_tau")

# 7. thresholds + scales (P_C) at n = 5..200: results/promptb/SCORECARD.md, minus published A
pc = {"LoveDA": [44.64, 46.93, 48.74, 48.93, 49.23], "Potsdam": [70.06, 71.18, 71.36, 72.59, 72.02],
      "Vaihingen": [72.43, 73.45, 73.31, 73.66, 73.98], "UAVid": [63.61, 64.66, 64.83, 64.84, 64.82],
      "DLRSD": [32.02, 38.30, 41.80, 42.96, 43.91]}
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for d, a in zip(DS, Afair):
    ax.plot(n, [v - a for v in pc[d]], marker=MK[d], color=COL[d], label=d, lw=1.6)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xticks(n, [str(v) for v in n])
ax.set_xlabel("labelled tiles n"); ax.set_ylabel("gain over published (mIoU)")
ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
save(fig, "label_curve_both")

# 8. point budget, stratified points: results/pointbudget/SCORECARD.md (branch fable/research), share of dense gain
m = [100, 300, 1000, 3000, 10000]
share = {"LoveDA": [-119, -12, 50, 79, 95], "Potsdam": [30, 72, 92, 92, 98], "Vaihingen": [-1, 42, 78, 89, 92],
         "UAVid": [42, 68, 84, 89, 93], "DLRSD": [-1, 51, 81, 95, 96]}
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for d in DS:
    ax.plot(m, share[d], marker=MK[d], color=COL[d], label=d, lw=1.6)
ax.axhline(90, color="#888", ls=":", lw=1); ax.text(110, 93, "90% of the 200-tile gain", fontsize=7, color="#555")
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xticks(m, ["100", "300", "1,000", "3,000", "10,000"])
ax.set_ylim(-40, 110)
ax.set_xlabel("labelled points (spread over the 200 tiles)"); ax.set_ylabel("share of the 200-tile gain (%)")
ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.text(105, -36, "LoveDA at 100 points: −119% (off the chart)", fontsize=6.5, color=COL["LoveDA"])
save(fig, "point_budget")

# 9. Stage C: four uses of the same tiles: results/promptc/SCORECARD.md (P_C, L_B, SS, FS)
sc = {  # n: (tuned P_C, words L_B, network SS, fused FS)
    "LoveDA": {5: (44.64, 45.27, 39.71, 44.54), 25: (46.93, 48.17, 53.28, 52.46), 200: (49.23, 49.69, 60.65, 61.32)},
    "Potsdam": {5: (70.06, 69.02, 58.14, 70.81), 25: (71.18, 69.67, 71.73, 76.60), 200: (72.02, 74.48, 78.94, 80.61)},
    "Vaihingen": {5: (72.43, 74.62, 63.86, 74.40), 25: (73.45, 75.39, 74.06, 77.91), 200: (73.98, 77.00, 79.77, 81.34)},
    "UAVid": {5: (63.61, 64.73, 52.47, 63.40), 25: (64.66, 65.17, 62.41, 66.61), 200: (64.82, 67.08, 66.40, 69.00)},
    "DLRSD": {5: (32.02, 37.64, 14.39, 32.50), 25: (38.30, 39.77, 43.42, 41.66), 200: (43.91, 53.92, 72.21, 69.38)},
}
arms = [("tuned SAM 3", "#9aa7b0", "o"), ("learned words", "#7b5ea7", "s"), ("network alone", "#b4483b", "^"),
        ("network + SAM 3 (fused)", "#0f7c77", "D")]
fig, axs = plt.subplots(1, 5, figsize=(10.5, 3.0))
for ax, d in zip(axs, DS):
    for k, (lab, c, mk) in enumerate(arms):
        ax.plot([0, 1, 2], [sc[d][nn][k] for nn in (5, 25, 200)], marker=mk, color=c, label=lab, lw=1.5, ms=4)
    ax.set_xticks([0, 1, 2], ["5", "25", "200"]); ax.set_xlim(-0.3, 2.3); ax.set_title(d, fontsize=9)
    ax.set_xlabel("labelled tiles", fontsize=8)
axs[0].set_ylabel("land-cover mIoU")
fig.tight_layout(rect=(0, 0.1, 1, 1))
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
save(fig, "stagec")

# 10. tree specialist vs SAM 3: results/specialist_tree/SCORECARD.md (branch fable/research), T3 and T2
sam = [36.5, 57.6, 74.1, 74.1, 68.4]; spe = [36.4, 62.8, 56.1, 67.1, 66.1]; dm = [-0.19, 1.71, -4.55, -3.45, -0.19]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 2.6))
x = np.arange(5)
a1.bar(x - 0.18, sam, 0.36, color="#0f7c77", label="tuned SAM 3"); a1.bar(x + 0.18, spe, 0.36, color="#e0a33a", label="tree specialist")
a1.set_xticks(x, DS, fontsize=7.5); a1.set_ylabel("tree (forest) IoU"); a1.legend(fontsize=7); a1.set_ylim(0, 85)
bars = a2.bar(x, dm, 0.5, color=["#b4483b" if v < 0 else "#1e8a5a" for v in dm])
for b, v in zip(bars, dm):
    a2.text(b.get_x() + b.get_width() / 2, v + (0.15 if v >= 0 else -0.55), f"{v:+.2f}", ha="center", fontsize=7)
a2.axhline(0, color="k", lw=0.8); a2.set_xticks(x, DS, fontsize=7.5); a2.set_ylabel("change in land-cover mIoU")
a2.set_ylim(-5.6, 2.6)
save(fig, "specialist")

print("figures written to", OUT)
