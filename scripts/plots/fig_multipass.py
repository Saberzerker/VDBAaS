#!/usr/bin/env python3
"""Figure 4 — Multipass Anchor Learning (grouped bar chart)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
})

# ── Data ──────────────────────────────────────────────────────────────
groups = [
    {"label": "CAsT\nFH τ=.95",  "cloud": 0.7973, "passes": [0.5412, 0.6183, 0.6467]},
    {"label": "CAsT\nFH τ=.97",  "cloud": 0.7973, "passes": [0.7131, 0.7376, 0.7400]},
    {"label": "QReCC\nRC τ=.88", "cloud": 0.6800, "passes": [0.4526, 0.6228, 0.6351]},
    {"label": "QReCC\nFH τ=.95", "cloud": 0.6800, "passes": [0.6399, 0.6496, 0.6597]},
    {"label": "QReCC\nPH τ=.95", "cloud": 0.6800, "passes": [0.6361, 0.6418, 0.6607]},
]

n_groups = len(groups)
n_passes = 3
bar_width = 0.22
group_width = n_passes * bar_width + 0.15
group_centers = np.arange(n_groups) * (group_width + 0.6)

shades = ["0.75", "0.50", "0.20"]  # light, medium, dark gray
pass_labels = ["Pass 1", "Pass 2", "Pass 3"]

fig, ax = plt.subplots(figsize=(6.5, 2.8))

for i, g in enumerate(groups):
    cx = group_centers[i]
    for p in range(n_passes):
        x = cx + (p - 1) * bar_width
        bar = ax.bar(x, g["passes"][p], width=bar_width, color=shades[p],
                      edgecolor="black", linewidth=0.3)

    # Cloud baseline dashed line across this group
    x_left = cx - 1.5 * bar_width - 0.02
    x_right = cx + 1.5 * bar_width + 0.02
    ax.plot([x_left, x_right], [g["cloud"], g["cloud"]],
            color="black", ls="--", lw=0.7)

    # Delta annotation above Pass 3 bar
    delta = g["passes"][2] - g["passes"][0]
    x_p3 = cx + bar_width
    y_top = g["passes"][2] + 0.01
    ax.text(x_p3, y_top, "+%.3f" % delta, ha="center", va="bottom",
            fontsize=5.5, fontstyle="italic")

# X axis labels
ax.set_xticks(group_centers)
ax.set_xticklabels([g["label"] for g in groups], fontsize=6.5)
ax.set_ylabel("nDCG@5")

# Legend
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_elements = [
    Patch(facecolor=shades[0], edgecolor="black", lw=0.3, label="Pass 1"),
    Patch(facecolor=shades[1], edgecolor="black", lw=0.3, label="Pass 2"),
    Patch(facecolor=shades[2], edgecolor="black", lw=0.3, label="Pass 3"),
    Line2D([0], [0], color="black", ls="--", lw=0.7, label="Cloud baseline"),
]
ax.legend(handles=legend_elements, loc="upper left", fontsize=6, frameon=False)

ax.set_ylim(0.3, 0.95)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout(pad=0.6)
fig.savefig("fig_multipass.pdf", bbox_inches="tight", dpi=300)
fig.savefig("fig_multipass.png", bbox_inches="tight", dpi=300)
print("Saved fig_multipass.pdf/png")
