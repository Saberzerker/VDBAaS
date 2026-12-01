import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.size": 8.3})

fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.2)
ax.axis("off")

def box(x, y, w, h, text, fc="#f4f4f0", ec="#1a1a1a", fontsize=8.0, weight="normal", ls="-"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                        linewidth=1.1, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=2)
    ax.add_patch(b)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fontsize,
            weight=weight, zorder=3, linespacing=1.25)
    return (x, y, w, h)

def arrow(p1, p2, text=None, color="#1a1a1a", style="-|>", rad=0.0, lw=1.1, ls="-", fontsize=6.8, txt_dy=0.12):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=10, color=color,
                         linewidth=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=1)
    ax.add_patch(a)
    if text:
        mx, my = (p1[0]+p2[0])/2, (p1[1]+p2[1])/2
        ax.text(mx, my + txt_dy, text, ha="center", va="bottom", fontsize=fontsize, color=color)

# Query in
q = box(0.15, 4.95, 1.7, 0.65, "Query $q$", fc="#eef2f0", fontsize=8.3, weight="bold")

# Tier 1
t1 = box(0.15, 3.55, 1.7, 1.0, "Tier 1\nPermanent index\n3% of corpus\n(never evicted)", fc="#e8f4f1")
# Tier 2
t2 = box(0.15, 2.15, 1.7, 1.0, "Tier 2\nAdaptive cache\n15--18% of corpus\n(anchor-weighted evict)", fc="#e8f4f1")

# candidate merge
cand = box(2.35, 3.05, 1.85, 1.15, "Local candidates\n$\\{d_i\\}$\n$c=\\max_i\\cos(q,d_i)$\n$b=\\max_i \\mathrm{BM25}$", fc="#ffffff", fontsize=7.6)

# gate
gate = box(4.75, 3.05, 1.95, 1.15, "Hybrid gate\n$g=\\alpha c+(1{-}\\alpha)\\sigma(b/5)$\nserve local if $g\\geq\\tau$\nand $c\\geq 0.30$", fc="#fbf3e6", ec="#8a6000", fontsize=7.6)

# local serve
serve_local = box(7.2, 4.05, 1.9, 0.7, "Serve locally\n(coverage + ranking\nboth held)", fc="#e8f4f1", fontsize=7.6)

# cloud
cloud = box(7.2, 1.95, 1.9, 1.05, "Tier 3 -- Cloud\n(HNSW, full corpus)\nground truth + fallback", fc="#fdeee0", ec="#b45309", fontsize=7.6)

# anchors
anchors = box(2.35, 0.35, 2.0, 1.05, "Anchor model\n(query-space basins)\npredict + retention tags", fc="#f1eef8", ec="#5b3a8a", fontsize=7.6)

# shadow probe
probe = box(5.05, 0.35, 2.1, 0.75, "Shadow probes\n(thinning schedule)\ncalibrate $\\tau$", fc="#f1eef8", ec="#5b3a8a", fontsize=7.6)

out = box(9.35, 2.95, 0.55, 0.9, "Answer", fc="#eef2f0", fontsize=7.8, weight="bold")

# arrows: main path
arrow((1.0, 4.95), (1.0, 4.55), lw=1.2)
arrow((1.0, 3.55), (1.0, 3.15), lw=1.2)
arrow((1.85, 4.05), (2.35, 3.75), lw=1.1)
arrow((1.85, 2.65), (2.35, 3.5), lw=1.1)
arrow((4.2, 3.65), (4.75, 3.65), lw=1.2)
arrow((6.7, 3.95), (7.2, 4.3), text="accept ($g\\geq\\tau$)", color="#1a7f4f", fontsize=6.6, txt_dy=0.06)
arrow((6.7, 3.4), (7.2, 2.6), text="reject ($g<\\tau$)", color="#b45309", fontsize=6.6, txt_dy=-0.3)
arrow((9.1, 4.3), (9.35, 3.55), lw=1.1)
arrow((9.1, 2.45), (9.35, 3.2), lw=1.1)

# cloud -> tier2 (reactive admission) and anchors (feedback), routed below everything
arrow((7.2, 2.15), (1.85, 2.45), text="reactive admission (cloud top-$k$)", rad=0.35, color="#b45309", fontsize=6.3, txt_dy=-0.55)
arrow((7.2, 2.0), (5.6, 1.1), text="operational\nfeedback", rad=-0.1, color="#b45309", fontsize=6.3, txt_dy=0.05)

# anchors -> tier2 predictive prefetch
arrow((3.0, 1.4), (1.6, 2.15), text="predictive prefetch", color="#5b3a8a", fontsize=6.3, rad=-0.25, txt_dy=-0.25)
# anchors <-> probe
arrow((4.35, 0.72), (5.05, 0.72), lw=1.0, color="#5b3a8a")
# probe -> gate (adjusts tau)
arrow((6.1, 1.1), (5.7, 3.05), text="adjust $\\tau$", color="#5b3a8a", fontsize=6.3, rad=0.2, txt_dy=0.0)

ax.text(5.0, 5.75, "Three-tier retrieval: coverage (Tiers 1--2) $\\times$ ranking (candidate set) $\\times$ gating (trust gate)",
        ha="center", va="center", fontsize=8.4, weight="bold")

fig.tight_layout()
fig.savefig("fig0_architecture.pdf", bbox_inches="tight")
print("wrote fig0_architecture.pdf")
