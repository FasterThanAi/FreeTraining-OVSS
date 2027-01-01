"""Figures for specialists.tex. Every number is copied from a scorecard on branch fable/research:
results/specialist/SCORECARD.md (room), results/specialist_tree/SCORECARD.md (tree),
results/conflict/SCORECARD.md (conflict rules), results/specialist_panel/SCORECARD.md (panel).
Run: python3 explainer/specialists/make_figs.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#dddddd", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight"})
DS = ["LoveDA", "Potsdam", "Vaihingen", "UAVid", "DLRSD"]
COL = {"LoveDA": "#2a6fdb", "Potsdam": "#e0a33a", "Vaihingen": "#1e8a5a", "UAVid": "#b4483b", "DLRSD": "#7b5ea7"}
MK = {"LoveDA": "o", "Potsdam": "s", "Vaihingen": "^", "UAVid": "D", "DLRSD": "P"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


# 1. room: gain over base C vs simulated specialist IoU (results/specialist/SCORECARD.md, base C tables)
q = [0.6, 0.7, 0.8, 0.9, 1.0]
room = {
    "LoveDA": {"building": [-1.15, 0.70, 2.53, 4.34, 6.13], "road": [0.80, 2.59, 4.38, 6.15, 7.91],
               "water": [-1.08, 0.94, 2.92, 4.87, 6.79], "forest": [3.44, 5.37, 7.27, 9.15, 11.01],
               "agricultural": [0.07, 3.17, 6.14, 8.99, 11.74]},
    "Potsdam": {"road": [-8.20, -4.20, -0.43, 3.16, 6.58], "building": [-8.41, -5.02, -1.78, 1.33, 4.33],
                "tree": [0.34, 3.91, 7.35, 10.68, 13.92]},
    "Vaihingen": {"road": [-6.89, -2.96, 0.76, 4.32, 7.73], "building": [-11.11, -7.18, -3.41, 0.22, 3.73],
                  "tree": [-5.87, -2.00, 1.72, 5.30, 8.77]},
    "UAVid": {"building": [-10.58, -7.22, -4.06, -1.07, 1.78], "road": [-1.33, 0.89, 3.05, 5.16, 7.23],
              "tree": [-6.11, -2.57, 0.88, 4.27, 7.60]},
    "DLRSD": {"buildings": [-0.72, 0.21, 1.10, 1.96, 2.79], "field": [2.26, 3.00, 3.72, 4.42, 5.12],
              "trees": [-1.52, -0.53, 0.42, 1.32, 2.20], "water": [2.13, 2.98, 3.81, 4.61, 5.40]},
}
CC = {"building": "#b4483b", "buildings": "#b4483b", "road": "#555555", "water": "#2a6fdb", "forest": "#1e8a5a",
      "tree": "#1e8a5a", "trees": "#1e8a5a", "agricultural": "#e0a33a", "field": "#e0a33a"}
fig, axs = plt.subplots(1, 5, figsize=(11, 2.9), sharey=True)
for ax, d in zip(axs, DS):
    for c, v in room[d].items():
        ax.plot(q, v, marker="o", ms=3, color=CC[c], label=c, lw=1.5)
    ax.axhline(0, color="k", lw=0.8); ax.axhline(2, color="#888", ls=":", lw=0.9)
    ax.set_title(d, fontsize=9); ax.set_xlabel("specialist IoU q", fontsize=8); ax.set_xticks(q)
    ax.legend(fontsize=6.5, loc="upper left")
axs[0].set_ylabel("gain over tuned SAM 3 (mIoU)")
fig.tight_layout()
save(fig, "room_curves")

# 2. IoU needed for +2.0 vs SAM 3's own IoU (base C)
cells = [("LoveDA", "forest", 36.59, 0.53), ("LoveDA", "road", 53.89, 0.67), ("LoveDA", "agricultural", 46.59, 0.67),
         ("LoveDA", "water", 62.40, 0.76), ("LoveDA", "building", 64.00, 0.78), ("Potsdam", "tree", 58.55, 0.65),
         ("Potsdam", "road", 75.05, 0.87), ("Potsdam", "building", 82.76, 0.93), ("Vaihingen", "tree", 73.71, 0.81),
         ("Vaihingen", "road", 78.57, 0.84), ("Vaihingen", "building", 87.73, 0.96), ("UAVid", "road", 67.39, 0.76),
         ("UAVid", "tree", 74.06, 0.84), ("DLRSD", "field", 17.91, 0.57), ("DLRSD", "water", 40.59, 0.59),
         ("DLRSD", "buildings", 62.72, 0.91), ("DLRSD", "trees", 67.65, 0.98)]
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for d, c, s, n in cells:
    ax.plot(s, n * 100, MK[d], color=COL[d], ms=7)
    ax.annotate(c, (s, n * 100), textcoords="offset points", xytext=(4, -3), fontsize=6.5)
ax.plot([10, 100], [10, 100], color="#888", ls="--", lw=1)
ax.text(70, 66, "needed = SAM 3's own IoU", fontsize=7, color="#555", rotation=33)
for d in DS:
    ax.plot([], [], MK[d], color=COL[d], label=d)
ax.legend(fontsize=7, loc="lower right")
ax.set_xlabel("SAM 3's IoU for the class (tuned, 200 tiles)")
ax.set_ylabel("specialist IoU needed for +2.0 mIoU")
ax.set_xlim(10, 100); ax.set_ylim(45, 100)
save(fig, "iou_needed")

# 3. tree specialist: IoU and composition gains (results/specialist_tree/SCORECARD.md, policy R)
sam = [36.5, 57.6, 74.1, 74.1, 68.4]; spe = [36.4, 62.8, 56.1, 67.1, 66.1]
zC = [-0.19, 1.71, -4.55, -3.45, -0.19]; hC = [-0.15, 2.83, -2.12, -3.41, -0.02]; zA = [0.34, 7.21, -3.52, 2.26, 0.15]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 2.8))
x = np.arange(5)
a1.bar(x - 0.18, sam, 0.36, color="#0f7c77", label="SAM 3 (tuned)"); a1.bar(x + 0.18, spe, 0.36, color="#e0a33a", label="tree specialist")
a1.set_xticks(x, DS, fontsize=7.5); a1.set_ylabel("tree (forest) IoU"); a1.legend(fontsize=7, loc="upper left"); a1.set_ylim(0, 90)
w = 0.26
for k, (v, lab, c) in enumerate([(zA, "over published SAM 3 (no labels at all)", "#9aa7b0"),
                                 (zC, "over tuned SAM 3, threshold 0.5", "#e0a33a"),
                                 (hC, "over tuned SAM 3, best threshold (hindsight)", "#7b5ea7")]):
    a2.bar(x + (k - 1) * w, v, w, color=c, label=lab)
a2.axhline(0, color="k", lw=0.8); a2.set_xticks(x, DS, fontsize=7.5); a2.set_ylabel("change in land-cover mIoU")
a2.legend(fontsize=6.5, loc="lower left"); a2.set_ylim(-6, 9)
save(fig, "tree")

# 4. conflict rules (results/conflict/SCORECARD.md, land-cover, policy R, over published SAM 3)
rules = {"override": [0.34, 7.21, -3.52, 2.26, 0.15], "fill": [0.19, 0.14, 0.02, 0.11, 0.22],
         "add-only": [0.42, 8.44, -0.04, 3.36, 0.48], "veto-only": [-0.16, -1.37, -3.52, -1.07, -0.38],
         "quantile": [0.44, 7.98, 0.46, 3.13, 0.46]}
rc = {"override": "#b4483b", "fill": "#9aa7b0", "add-only": "#0f7c77", "veto-only": "#7b5ea7", "quantile": "#e0a33a"}
fig, ax = plt.subplots(figsize=(7.6, 2.9))
w = 0.16
for k, (r, v) in enumerate(rules.items()):
    ax.bar(x + (k - 2) * w, v, w, color=rc[r], label=r)
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x, DS); ax.set_ylabel("gain over published SAM 3 (mIoU)")
ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.16))
save(fig, "conflict_rules")

# 5. who is right in each kind of disagreement (tree; results/conflict/SCORECARD.md)
spec_right = [36, 81, 47, 65, 73]; sam_right = [39, 17, 47, 31, 12]; neither = [24, 2, 6, 4, 15]
veto_truth_tree = [30, 77, 64, 78, 55]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 2.7))
a1.bar(x, spec_right, 0.55, color="#e0a33a", label="specialist right (it is tree)")
a1.bar(x, sam_right, 0.55, bottom=spec_right, color="#0f7c77", label="SAM 3 right (its class)")
a1.bar(x, neither, 0.55, bottom=np.array(spec_right) + np.array(sam_right), color="#cccccc", label="neither")
a1.set_xticks(x, DS, fontsize=7.5); a1.set_ylabel("% of disputed pixels"); a1.set_ylim(0, 105)
a1.set_title("specialist says tree, SAM 3 says another class", fontsize=8.5)
a1.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
a2.bar(x, veto_truth_tree, 0.55, color="#7b5ea7")
for xx, v in zip(x, veto_truth_tree):
    a2.text(xx, v + 2, f"{v}%", ha="center", fontsize=7)
a2.axhline(50, color="#888", ls=":", lw=1)
a2.set_xticks(x, DS, fontsize=7.5); a2.set_ylim(0, 100); a2.set_ylabel("% that truly are tree")
a2.set_title("SAM 3 says tree, specialist says no", fontsize=8.5)
save(fig, "who_is_right")

# 6. panel: specialist IoU vs SAM 3 IoU, every channel (results/specialist_panel/SCORECARD.md)
pan = [("LoveDA", "building", 63.9, 48.2), ("LoveDA", "water", 51.4, 24.2), ("LoveDA", "field", 48.5, 14.8),
       ("LoveDA", "bare", 35.9, 0.6), ("LoveDA", "FLAIR tree", 33.8, 30.6), ("LoveDA", "road", 53.8, 30.0),
       ("LoveDA", "tree", 33.8, 36.4), ("Potsdam", "building", 84.1, 73.2), ("Potsdam", "grass", 57.5, 26.3),
       ("Potsdam", "FLAIR tree", 37.0, 7.4), ("Potsdam", "road", 73.7, 26.9), ("Potsdam", "tree", 37.0, 62.8),
       ("Vaihingen", "building", 87.2, 60.8), ("Vaihingen", "grass", 52.1, 1.0), ("Vaihingen", "FLAIR tree", 74.2, 0.5),
       ("Vaihingen", "road", 76.0, 30.7), ("Vaihingen", "tree", 74.2, 56.1), ("UAVid", "building", 90.7, 32.4),
       ("UAVid", "FLAIR tree", 53.2, 16.1), ("UAVid", "road", 67.9, 8.1), ("UAVid", "tree", 53.2, 67.1),
       ("DLRSD", "building", 61.8, 47.7), ("DLRSD", "water", 48.5, 38.7), ("DLRSD", "field", 13.2, 79.3),
       ("DLRSD", "grass", 26.5, 42.4), ("DLRSD", "bare", 19.3, 13.8), ("DLRSD", "FLAIR tree", 63.2, 53.8),
       ("DLRSD", "tree", 63.2, 66.1)]
fig, ax = plt.subplots(figsize=(5.4, 4.6))
for d, c, s, p in pan:
    ax.plot(s, p, MK[d], color=COL[d], ms=6)
    if p > s or c in ("bare", "road") and d in ("LoveDA", "UAVid"):
        ax.annotate(f"{d} {c}", (s, p), textcoords="offset points", xytext=(4, 2), fontsize=6)
ax.plot([0, 100], [0, 100], color="#888", ls="--", lw=1)
ax.text(3, 93, "above the line: specialist better", fontsize=7.5, color="#1e8a5a"); ax.text(70, 44, "below: SAM 3 better", fontsize=7.5, color="#b4483b")
for d in DS:
    ax.plot([], [], MK[d], color=COL[d], label=d)
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
ax.set_xlabel("SAM 3 IoU (published setting)"); ax.set_ylabel("specialist IoU (as released)")
ax.set_xlim(0, 100); ax.set_ylim(-2, 100)
save(fig, "panel_scatter")

# 7. panel rules (results/specialist_panel/SCORECARD.md, land-cover over published SAM 3)
pr = {"new classes, add-only": [-10.55, -6.16, -5.07, -1.71, -5.32],
      "new classes, override": [-22.36, -20.11, -27.91, -20.01, -2.75],
      "whole panel, add-only": [-9.79, 1.88, -4.48, 1.68, -4.67],
      "whole panel, quantile": [-9.74, 5.92, -2.14, 2.08, -3.95],
      "200 labelled tiles (tuned SAM 3)": [2.22, 5.94, 2.10, 7.67, 5.97]}
pcol = ["#0f7c77", "#b4483b", "#2a6fdb", "#e0a33a", "#9aa7b0"]
fig, ax = plt.subplots(figsize=(8.2, 3.0))
w = 0.16
for k, ((lab, v), c) in enumerate(zip(pr.items(), pcol)):
    ax.bar(x + (k - 2) * w, v, w, color=c, label=lab)
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x, DS); ax.set_ylabel("change in land-cover mIoU")
ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.22))
save(fig, "panel_rules")
print("figures written to", OUT)
