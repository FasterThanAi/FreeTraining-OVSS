"""Figures for joint_query.tex. Numbers are copied from branch fable/research:
results/joint_fill/CEILING.md (stage 1, the ceiling) and results/joint_query/SCORECARD.md (stage 2, the joint query).
Run: python3 explainer/joint_query/make_figs.py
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


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


# 1. the ceiling (results/joint_fill/CEILING.md, "The gaps" table)
gaps = [38.9, 5.7, 7.8, 16.5, 6.3]
right = [18.8, 42.7, 45.1, 19.8, 40.9]
orc = [9.00, 1.52, 2.66, 4.19, 0.83]
allf = [-6.32, -0.04, 0.20, -2.80, -0.17]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 2.9))
x = np.arange(5)
a1.bar(x - 0.18, gaps, 0.36, color="#9aa7b0", label="pixels in gaps (% of labelled)")
a1.bar(x + 0.18, right, 0.36, color="#0f7c77", label="gaps whose best class is right (%)")
for xx, g, r in zip(x, gaps, right):
    a1.text(xx - 0.18, g + 1, f"{g:.1f}", ha="center", fontsize=7); a1.text(xx + 0.18, r + 1, f"{r:.1f}", ha="center", fontsize=7)
a1.set_xticks(x, DS, fontsize=8); a1.set_ylim(0, 55); a1.legend(fontsize=7, loc="upper right")
b1 = a2.bar(x - 0.18, orc, 0.36, color="#1e8a5a", label="fill exactly the right gaps (oracle)")
b2 = a2.bar(x + 0.18, allf, 0.36, color="#b4483b", label="fill every gap")
for bars, vals in ((b1, orc), (b2, allf)):
    for b, v in zip(bars, vals):
        a2.text(b.get_x() + b.get_width() / 2, v + (0.3 if v >= 0 else -0.9), f"{v:+.2f}", ha="center", fontsize=7)
a2.axhline(0, color="k", lw=0.8); a2.axhline(3, color="#888", ls=":", lw=1)
a2.text(4.45, 3.2, "bar +3.0", fontsize=7, color="#555", ha="right")
a2.set_xticks(x, DS, fontsize=8); a2.set_ylabel("change in land-cover mIoU"); a2.set_ylim(-8, 11)
a2.legend(fontsize=7, loc="upper right")
save(fig, "ceiling")

# 2. what a selector must do vs what the joint map did (CEILING.md grids; SCORECARD "What the joint map does")
grid_f = [0, 10, 25, 50, 100]
rows = {"LoveDA": {25: [2.25, 0.19, -2.43, -5.95, -11.20], 50: [4.50, 2.34, -0.40, -4.09, -9.57],
                   75: [6.75, 4.49, 1.63, -2.23, -7.95], 100: [9.00, 6.64, 3.65, -0.36, -6.32]},
        "UAVid": {25: [1.05, 0.20, -0.97, -2.67, -5.44], 50: [2.09, 1.22, 0.03, -1.72, -4.56],
                  75: [3.14, 2.25, 1.02, -0.77, -3.68], 100: [4.19, 3.27, 2.02, 0.18, -2.80]}}
meas = {"LoveDA": [("comma", 0.0, 0.0), ("or", 0.8, 1.4)], "UAVid": [("comma", 12.9, 16.6), ("or", 0.2, 0.2)]}
be = {"LoveDA": 22, "UAVid": 25}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
for ax, d in zip(axs, ["LoveDA", "UAVid"]):
    ax.fill_between([0, be[d]], 50, 100, color="#1e8a5a", alpha=0.12)
    ax.text(1.5, 92, "target zone: ≥ 50% of right gaps,\nfewer wrong gaps than break-even", fontsize=7, color="#1e8a5a", va="top")
    for (lab, f, r), mk in zip(meas[d], ["o", "s"]):
        ax.plot(f, r, mk, color="#b4483b", ms=8)
        ax.annotate(f"joint map ({lab}): {r:.1f}% right, {f:.1f}% wrong", (f, r), textcoords="offset points",
                    xytext=(10, 24 if lab == "comma" else 10) if d == "LoveDA" else (8, 6 if lab == "comma" else 10), fontsize=7,
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
    ax.plot([be[d]], [50], "D", color="#1e8a5a", ms=6)
    ax.annotate(f"break-even at 50% right: {be[d]}% wrong", (be[d], 50), textcoords="offset points", xytext=(6, -12), fontsize=7)
    ax.set_xlim(-2, 60); ax.set_ylim(-3, 100)
    ax.set_xlabel("share of the WRONG gaps it fills (%)"); ax.set_ylabel("share of the RIGHT gaps it fills (%)")
    ax.set_title(d, fontsize=9)
save(fig, "selector")

# 3. arms (SCORECARD "Arms" table, land-cover change over A)
labels = ["LoveDA\ncomma", "LoveDA\n'or'", "UAVid\ncomma", "UAVid\n'or'"]
fill = [0.00, -0.20, -0.44, -0.01]; ctl = [0.00, 0.07, 0.58, 0.05]; fmc = [0.00, -0.27, -1.02, -0.06]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
x = np.arange(4); w = 0.26
for k, (v, lab, c) in enumerate([(fill, "fill by the joint map", "#0f7c77"),
                                 (ctl, "control: lower the threshold, same number of pixels", "#9aa7b0"),
                                 (fmc, "fill − control", "#b4483b")]):
    bars = ax.bar(x + (k - 1) * w, v, w, color=c, label=lab)
    for b, vv in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, vv + (0.04 if vv >= 0 else -0.12), f"{vv:+.2f}", ha="center", fontsize=6.5)
ax.axhline(0, color="k", lw=0.8); ax.axhline(1.0, color="#888", ls=":", lw=1); ax.text(3.45, 1.03, "bar +1.0", fontsize=7, ha="right", color="#555")
ax.set_xticks(x, labels, fontsize=8); ax.set_ylabel("change in land-cover mIoU"); ax.set_ylim(-1.3, 1.25)
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
save(fig, "arms")

# 4. where the joint map fires (SCORECARD "What the joint map does")
fires = [0.0, 3.9, 29.2, 6.8]; rg = [0.0, 1.4, 16.6, 0.2]; wg = [0.0, 0.8, 12.9, 0.2]; vet = [100.0, 93.7, 67.3, 91.7]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
w = 0.2
for k, (v, lab, c) in enumerate([(fires, "fires on (% of labelled pixels)", "#2a6fdb"),
                                 (rg, "% of right gaps", "#1e8a5a"), (wg, "% of wrong gaps", "#b4483b"),
                                 (vet, "% of kept pixels it is silent on", "#9aa7b0")]):
    bars = ax.bar(x + (k - 1.5) * w, v, w, color=c, label=lab)
    for b, vv in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, vv + 1.5, f"{vv:.1f}", ha="center", fontsize=6, rotation=90)
ax.set_xticks(x, labels, fontsize=8); ax.set_ylabel("%"); ax.set_ylim(0, 125)
ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
save(fig, "fires")
print("figures written to", OUT)
