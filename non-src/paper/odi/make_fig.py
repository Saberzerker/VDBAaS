"""Gate-sweep operating curve: quality vs. mean latency, QReCC and CAsT 2020.

All values read off the verified single-pass full_hybrid gate sweep runs in
benchmark/results/{qrecc,cast2020}_full_hybrid_gate*/results.json.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (tau, nDCG@5, local%, mean latency ms)
QRECC = [
    (0.84, 0.3846, 89.4, 23.5),
    (0.88, 0.4805, 74.1, 46.8),
    (0.90, 0.5209, 71.3, 51.1),
    (0.92, 0.5461, 63.8, 63.3),
    (0.95, 0.6435, 31.8, 113.4),
]
CAST = [
    (0.90, 0.3312, 92.2, 15.3),
    (0.92, 0.3782, 83.3, 31.5),
    (0.95, 0.5333, 59.4, 66.6),
    (0.97, 0.7205, 22.4, 122.3),
    (0.99, 0.7937, 0.5, 151.7),
]
CLOUD = {"QReCC": (0.6800, 153.1), "CAsT 2020": (0.7973, 158.2)}

fig, ax = plt.subplots(figsize=(5.4, 2.5))

styles = {
    "QReCC": dict(color="#1f4e79", marker="o"),
    "CAsT 2020": dict(color="#a63603", marker="s"),
}

for name, data in (("QReCC", QRECC), ("CAsT 2020", CAST)):
    st = styles[name]
    lat = [d[3] for d in data]
    ndcg = [d[1] for d in data]
    ax.plot(lat, ndcg, "-", lw=1.4, ms=4.5, label=name, **st)
    for tau, y, _loc, x in data:
        ax.annotate(f"{tau:.2f}", (x, y), textcoords="offset points",
                    xytext=(4, -8), fontsize=6, color=st["color"])
    cy, cx = CLOUD[name]
    ax.plot([cx], [cy], marker=st["marker"], mfc="none", mec=st["color"],
            ms=7, mew=1.4, ls="none")
    ax.annotate("cloud", (cx, cy), textcoords="offset points",
                xytext=(-30, 3), fontsize=6.5, color=st["color"])

ax.set_xlabel("Mean end-to-end latency per query (ms)", fontsize=8)
ax.set_ylabel("nDCG@5", fontsize=8)
ax.tick_params(labelsize=7)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=7, frameon=False, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig("fig_gate_dial.pdf", bbox_inches="tight")
print("wrote fig_gate_dial.pdf")
