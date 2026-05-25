#!/usr/bin/env python3
"""Figure 3 — Gate Threshold Tradeoff (two panels)."""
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
datasets = {
    "NFCorpus": {
        "tau": [0.84, 0.88, 0.90, 0.92, 0.95],
        "ndcg": [0.232, 0.273, 0.304, 0.341, 0.366],
        "local": [63.8, 44.0, 28.2, 16.7, 5.9],
        "cloud": 0.3794,
    },
    "SciFact": {
        "tau": [0.84, 0.88, 0.90, 0.92, 0.95],
        "ndcg": [0.352, 0.402, 0.406, 0.490, 0.627],
        "local": [98.3, 92.0, 89.0, 78.7, 49.7],
        "cloud": 0.7074,
    },
    "QReCC": {
        "tau": [0.84, 0.88, 0.90, 0.92, 0.95],
        "ndcg": [0.385, 0.481, 0.521, 0.546, 0.644],
        "local": [89.4, 74.1, 71.3, 63.8, 31.8],
        "cloud": 0.6800,
    },
    "CAsT 2020": {
        "tau": [0.90, 0.92, 0.95, 0.97, 0.99],
        "ndcg": [0.331, 0.378, 0.533, 0.721, 0.794],
        "local": [92.2, 83.3, 59.4, 22.4, 0.5],
        "cloud": 0.7973,
    },
    "TREC-COVID": {
        "tau": [0.84, 0.88, 0.90, 0.92, 0.95],
        "ndcg": [0.610, 0.611, 0.605, 0.611, 0.682],
        "local": [100.0, 100.0, 100.0, 100.0, 78.0],
        "cloud": 0.8045,
    },
}

styles = {
    "NFCorpus":   {"ls": "-",  "marker": "o", "color": "black"},
    "SciFact":    {"ls": "--", "marker": "s", "color": "gray"},
    "QReCC":      {"ls": "-.", "marker": "^", "color": "black"},
    "CAsT 2020":  {"ls": ":",  "marker": "D", "color": "gray"},
    "TREC-COVID": {"ls": "-",  "marker": "*", "color": "black", "lw": 1.5},
}

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 2.4))

# Panel A — Quality vs Gate Threshold
for name, d in datasets.items():
    pct = [v / d["cloud"] * 100 for v in d["ndcg"]]
    ax_a.plot(d["tau"], pct, label=name, markersize=4, **styles[name])

ax_a.axhline(100, color="black", ls="--", lw=0.5)
ax_a.set_xlabel(r"Gate threshold $\tau$")
ax_a.set_ylabel(r"nDCG@5 (\% of cloud)")
ax_a.set_title("(A) Quality vs Gate Threshold")
ax_a.set_ylim(35, 108)
ax_a.set_xlim(0.83, 1.0)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
ax_a.legend(loc="lower right", fontsize=6, frameon=False)

# Panel B — Local Hit Rate
for name, d in datasets.items():
    ax_b.plot(d["tau"], d["local"], label=name, markersize=4, **styles[name])

ax_b.set_xlabel(r"Gate threshold $\tau$")
ax_b.set_ylabel("Local hit rate (%)")
ax_b.set_title("(B) Local Hit Rate vs Gate Threshold")
ax_b.set_ylim(-5, 110)
ax_b.set_xlim(0.83, 1.0)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

fig.tight_layout(pad=0.8)
fig.savefig("fig_gate_tradeoff.pdf", bbox_inches="tight", dpi=300)
fig.savefig("fig_gate_tradeoff.png", bbox_inches="tight", dpi=300)
print("Saved fig_gate_tradeoff.pdf/png")
