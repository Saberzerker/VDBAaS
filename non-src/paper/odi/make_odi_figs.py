import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "font.family": "serif",
})

# ---------- Figure 1: capacity curve ----------
K = [150, 250, 350, 455]
ws_over_k = [3.05, 1.83, 1.31, 1.01]
ndcg_p3 = [0.5592, 0.5607, 0.5946, 0.6450]
t2_hit = [13.0, 9.9, 3.1, 63.5]
ceiling_pct = [32.8, 54.6, 76.4, 99.3]

fig, ax1 = plt.subplots(figsize=(5.2, 3.0))
ax2 = ax1.twinx()

l1, = ax1.plot(K, ndcg_p3, "o-", color="#1a6b5a", linewidth=2, markersize=6, label="nDCG@5 (pass 3)")
l2, = ax2.plot(K, t2_hit, "s--", color="#c65911", linewidth=1.6, markersize=6, label="Tier-2 hit contribution (%)")

ax1.set_xlabel("Cache capacity $K$ (documents)")
ax1.set_ylabel("nDCG@5 (pass 3)", color="#1a6b5a")
ax2.set_ylabel("Tier-2 hit contribution (%)", color="#c65911")
ax1.tick_params(axis="y", labelcolor="#1a6b5a")
ax2.tick_params(axis="y", labelcolor="#c65911")
ax1.set_ylim(0.50, 0.68)
ax2.set_ylim(0, 70)

for x, y, c in zip(K, ndcg_p3, ceiling_pct):
    ax1.annotate(f"{c:.0f}% of\nK=455 ceiling", (x, y), textcoords="offset points",
                 xytext=(-2, 10), ha="center", fontsize=7.3, color="#1a1a1a")

for x, r in zip(K, ws_over_k):
    ax1.annotate(f"WS/K={r:.2f}", (x, 0.505), ha="center", fontsize=7.3, color="#555")

ax1.axvline(x=455*0.997, color="#999", linestyle=":", linewidth=1)
ax1.set_xticks(K)
ax1.set_xlim(100, 500)

lines = [l1, l2]
ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=False)
ax1.set_title("CAsT 2020, Full Hybrid, $\\tau=0.95$: quality is monotone in capacity,\nTier-2 utilization is not", fontsize=9.3)
fig.tight_layout()
fig.savefig("fig1_capacity.pdf")
print("wrote fig1_capacity.pdf")

# ---------- Figure 2: three-way loss split at two capacities ----------
import numpy as np

labels = ["Not resident", "Resident,\nnot ranked", "Resident + ranked,\ngate-rejected"]
k455_p1 = [65.5, 1.1, 33.3]
k455_p23 = [6.1, 3.0, 90.9]
k250_p1 = [87.3, 0.0, 12.7]
k250_p23 = [28.85, 47.85, 29.3]  # mean of P2 (30.2/52.8/17.0) and P3 (27.5/42.9/29.7)

fig2, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)

x = np.arange(len(labels))
width = 0.32

ax = axes[0]
ax.bar(x - width/2, k250_p1, width, label="Pass 1", color="#8fbfae")
ax.bar(x + width/2, k250_p23, width, label="Pass 2–3 (avg)", color="#1a6b5a")
ax.set_title("$K=250$ (WS/K=1.83)\nranking dominates", fontsize=9.3)
ax.set_ylabel("% of cloud-routed losses")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.6)
ax.set_ylim(0, 100)

ax = axes[1]
ax.bar(x - width/2, k455_p1, width, label="Pass 1", color="#f0b27a")
ax.bar(x + width/2, k455_p23, width, label="Pass 2–3", color="#c65911")
ax.set_title("$K=455$ (WS/K=1.01)\ngating dominates", fontsize=9.3)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.6)
ax.legend(frameon=False, loc="upper center", fontsize=7.5)

fig2.suptitle("CAsT 2020: the binding term in cloud-routed loss shifts with capacity", fontsize=9.6, y=1.03)
fig2.tight_layout()
fig2.savefig("fig2_loss_split.pdf", bbox_inches="tight")
print("wrote fig2_loss_split.pdf")
