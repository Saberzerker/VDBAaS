"""
Generate all paper-quality plots from BEIR + QReCC benchmark results.
Saves to benchmark/results/paper_plots/
"""

import json
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path("benchmark/results/paper_plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Style
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "font.family": "serif",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.framealpha": 0.9,
})

COLORS = {
    "cloud_only": "#e74c3c",
    "local_full": "#2ecc71",
    "reactive_cache": "#3498db",
    "parallel_hybrid": "#9b59b6",
    "full_hybrid": "#f39c12",
    "random_3pct": "#95a5a6",
    "t1_plus_cloud": "#1abc9c",
}

# ============================================================
# LOAD DATA
# ============================================================

def load_beir_results():
    """Load all post-Step7 BEIR sweep results."""
    import re
    data = {}
    for d in sorted(glob.glob("benchmark/results/*_gate*_post")):
        name = os.path.basename(d).replace("_post", "")
        # Parse gate from directory name: {dataset}_{variant}_gate{NNN}
        gate_match = re.search(r"gate(\d+)", name)
        if not gate_match:
            continue
        gate_str = gate_match.group(1)  # e.g. "084"
        gate = int(gate_str) / 100.0    # e.g. 0.84
        
        try:
            r = json.load(open(f"{d}/results.json"))
            s = r["summary"]
            c = r["config"]
            variant = c.get("variant", "reactive_cache")
            dataset = c.get("manifest_file", "")
            if "nfcorpus" in dataset: ds = "NFCorpus"
            elif "scifact" in dataset: ds = "SciFact"
            elif "trec-covid" in dataset: ds = "TREC-COVID"
            elif "qrecc" in dataset: ds = "QReCC"
            else: ds = "unknown"
            
            key = (ds, variant, gate)
            data[key] = {
                "ndcg": s["mean_ndcg_at_k"],
                "mrr": s["mean_mrr_at_k"],
                "recall": s["mean_recall_at_k"],
                "local": s["local_hit_rate"] * 100,
                "latency": s["avg_latency"],
                "gate": gate,
            }
        except Exception as e:
            print(f"Skip {d}: {e}")
    return data

def load_beir_baselines():
    """Load Phase 1a baseline results."""
    baselines = {}
    for d in sorted(glob.glob("benchmark/results/pre_step7/baselines/*/results.json")):
        try:
            r = json.load(open(d))
            s = r["summary"]
            variant = r["config"].get("variant", "")
            mf = r["config"].get("manifest_file", "")
            if "nfcorpus" in mf: ds = "NFCorpus"
            elif "scifact" in mf: ds = "SciFact"
            elif "trec-covid" in mf: ds = "TREC-COVID"
            elif "qrecc" in mf: ds = "QReCC"
            else: ds = "unknown"
            
            key = (ds, variant)
            baselines[key] = {
                "ndcg": s["mean_ndcg_at_k"],
                "mrr": s["mean_mrr_at_k"],
                "recall": s["mean_recall_at_k"],
                "local": s["local_hit_rate"] * 100,
                "latency": s["avg_latency"],
            }
        except Exception as e:
            print(f"Skip baseline {d}: {e}")
    return baselines

def load_qrecc_baselines():
    """Load QReCC cloud_only and local_full baselines."""
    results = {}
    for label, path in [("cloud_only", "benchmark/results/qrecc_cloud_only_final"),
                        ("local_full", "benchmark/results/qrecc_local_full_final")]:
        try:
            r = json.load(open(f"{path}/results.json"))
            s = r["summary"]
            results[label] = {
                "ndcg": s["mean_ndcg_at_k"],
                "mrr": s["mean_mrr_at_k"],
                "recall": s["mean_recall_at_k"],
                "local": s["local_hit_rate"] * 100,
                "latency": s["avg_latency"],
            }
        except Exception as e:
            print(f"Skip QReCC baseline {label}: {e}")
    return results

def load_qrecc_multipass():
    """Load QReCC multi-pass results."""
    results = {}
    for label, path in [("reactive_cache", "benchmark/results/qrecc_reactive_cache_final"),
                        ("parallel_hybrid", "benchmark/results/qrecc_parallel_hybrid_final"),
                        ("full_hybrid", "benchmark/results/qrecc_full_hybrid_final")]:
        try:
            r = json.load(open(f"{path}/multipass_results.json"))
            passes = []
            for p in r["passes"]:
                passes.append({
                    "pass": p["pass"],
                    "ndcg": p["nDCG@5"],
                    "mrr": p["MRR@5"],
                    "recall": p["Recall@5"],
                    "local": p["local_hit_pct"],
                    "latency": p["avg_latency_ms"],
                    "anchors": p["anchors_total"],
                    "cache": p["cache_size"],
                })
            results[label] = {
                "passes": passes,
                "delta": r["delta"],
                "gate": r["config"]["gate_threshold"],
            }
        except Exception as e:
            print(f"Skip QReCC multipass {label}: {e}")
    return results

# ============================================================
# PLOT 1: BEIR gate sweep — nDCG vs gate threshold
# ============================================================

def plot_beir_gate_sweep(beir_data):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    datasets = ["NFCorpus", "SciFact", "TREC-COVID"]
    variants = ["reactive_cache", "parallel_hybrid", "full_hybrid"]
    
    for ax, ds in zip(axes, datasets):
        for var in variants:
            points = sorted(
                [(k[2], v["ndcg"]) for k, v in beir_data.items() if k[0] == ds and k[1] == var],
                key=lambda x: x[0]
            )
            if points:
                gates, ndcgs = zip(*points)
                ax.plot(gates, ndcgs, "o-", label=var.replace("_", " ").title(),
                       color=COLORS.get(var, "#333"), linewidth=2, markersize=6)
        
        ax.set_title(ds, fontsize=13, fontweight="bold")
        ax.set_xlabel("Gate Threshold")
        ax.set_ylim(0, 1.0)
    
    axes[0].set_ylabel("nDCG@5")
    axes[2].legend(fontsize=9, loc="lower left")
    fig.suptitle("BEIR: Retrieval Quality vs Gate Threshold (Post-Step 7)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "beir_gate_sweep_ndcg.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] beir_gate_sweep_ndcg.png")

# ============================================================
# PLOT 2: BEIR latency comparison bar chart
# ============================================================

def plot_beir_latency(beir_baselines, beir_data):
    datasets = ["NFCorpus", "SciFact", "TREC-COVID"]
    # Collect best reactive_cache latency per dataset
    labels = []
    cloud_lats = []
    local_lats = []
    hybrid_lats = []
    
    for ds in datasets:
        cloud = beir_baselines.get((ds, "cloud_only"), {})
        local = beir_baselines.get((ds, "local_full"), {})
        # Best gate reactive_cache
        reactive_points = [(k[2], v) for k, v in beir_data.items() 
                          if k[0] == ds and k[1] == "reactive_cache"]
        if reactive_points:
            best = max(reactive_points, key=lambda x: x[1]["ndcg"])[1]
        else:
            best = {}
        
        labels.append(ds)
        cloud_lats.append(cloud.get("latency", 0))
        local_lats.append(local.get("latency", 0))
        hybrid_lats.append(best.get("latency", 0))
    
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, cloud_lats, width, label="Cloud Only", color=COLORS["cloud_only"])
    ax.bar(x, hybrid_lats, width, label="Reactive Cache", color=COLORS["reactive_cache"])
    ax.bar(x + width, local_lats, width, label="Local Full", color=COLORS["local_full"])
    
    ax.set_ylabel("Avg Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_title("BEIR: Average Query Latency by Variant", fontsize=13, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "beir_latency_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] beir_latency_comparison.png")

# ============================================================
# PLOT 3: BEIR local hit rate vs nDCG scatter
# ============================================================

def plot_beir_quality_vs_local(beir_data, beir_baselines):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for var in ["reactive_cache", "parallel_hybrid", "full_hybrid"]:
        xs, ys = [], []
        for k, v in beir_data.items():
            if k[1] == var:
                xs.append(v["local"])
                ys.append(v["ndcg"])
        if xs:
            ax.scatter(xs, ys, label=var.replace("_", " ").title(),
                      color=COLORS.get(var, "#333"), s=60, alpha=0.7)
    
    # Add baselines
    for (ds, var), v in beir_baselines.items():
        if var in ("cloud_only", "local_full") and ds != "QReCC":
            ax.scatter(v["local"], v["ndcg"], marker="D", s=100,
                      color=COLORS.get(var, "#333"), edgecolors="black",
                      zorder=5, label=f"{var.replace('_', ' ').title()} ({ds})")
    
    ax.set_xlabel("Local Hit Rate (%)")
    ax.set_ylabel("nDCG@5")
    ax.set_title("BEIR: Quality vs Locality Tradeoff", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "beir_quality_vs_local.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] beir_quality_vs_local.png")

# ============================================================
# PLOT 4: QReCC multi-pass learning curves (main figure)
# ============================================================

def plot_qrecc_learning_curves(qrecc_mp, qrecc_bl):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    passes = [1, 2, 3]
    metrics = [
        ("nDCG@5", "ndcg", axes[0]),
        ("Local Hit Rate (%)", "local", axes[1]),
        ("Avg Latency (ms)", "latency", axes[2]),
    ]
    
    for var_name, vardata in qrecc_mp.items():
        color = COLORS.get(var_name, "#333")
        label = var_name.replace("_", " ").title()
        
        for metric_name, metric_key, ax in metrics:
            vals = [p[metric_key] for p in vardata["passes"]]
            ax.plot(passes, vals, "o-", label=label, color=color,
                   linewidth=2.5, markersize=8)
    
    # Add baseline reference lines
    for metric_name, metric_key, ax in metrics:
        if metric_key == "ndcg":
            ax.axhline(qrecc_bl.get("cloud_only", {}).get("ndcg", 0),
                       color=COLORS["cloud_only"], linestyle="--", alpha=0.7, label="Cloud Only")
            ax.axhline(qrecc_bl.get("local_full", {}).get("ndcg", 0),
                       color=COLORS["local_full"], linestyle="--", alpha=0.7, label="Local Full")
        ax.set_xlabel("Pass Number")
        ax.set_ylabel(metric_name)
        ax.set_xticks(passes)
    
    axes[0].set_title("Retrieval Quality (nDCG@5)", fontweight="bold")
    axes[1].set_title("Local Hit Rate", fontweight="bold")
    axes[2].set_title("Query Latency", fontweight="bold")
    axes[2].legend(fontsize=8)
    
    fig.suptitle("QReCC Multi-Pass Learning (500 sessions, gate=0.86)",
                fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qrecc_learning_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] qrecc_learning_curves.png")

# ============================================================
# PLOT 5: QReCC quality vs latency Pareto
# ============================================================

def plot_qrecc_pareto(qrecc_mp, qrecc_bl):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for var_name, vardata in qrecc_mp.items():
        color = COLORS.get(var_name, "#333")
        label = var_name.replace("_", " ").title()
        for p in vardata["passes"]:
            marker = "o" if p["pass"] == 1 else ("s" if p["pass"] == 2 else "D")
            ax.scatter(p["latency"], p["ndcg"], marker=marker, s=100,
                      color=color, zorder=5, alpha=0.8,
                      label=f"{label} P{p['pass']}" if p["pass"] in (1, 3) else None)
    
    # Baselines
    for bl_name, bl_data in qrecc_bl.items():
        ax.scatter(bl_data["latency"], bl_data["ndcg"], marker="*", s=200,
                  color=COLORS.get(bl_name, "#333"), edgecolors="black",
                  zorder=10, label=bl_name.replace("_", " ").title())
    
    ax.set_xlabel("Avg Latency (ms)")
    ax.set_ylabel("nDCG@5")
    ax.set_title("QReCC: Quality vs Latency Tradeoff", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qrecc_pareto.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] qrecc_pareto.png")

# ============================================================
# PLOT 6: QReCC anchor dynamics across passes
# ============================================================

def plot_qrecc_anchors(qrecc_mp):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    passes = [1, 2, 3]
    
    for var_name, vardata in qrecc_mp.items():
        color = COLORS.get(var_name, "#333")
        label = var_name.replace("_", " ").title()
        
        anchors = [p["anchors"] for p in vardata["passes"]]
        cache = [p["cache"] for p in vardata["passes"]]
        
        axes[0].plot(passes, anchors, "o-", label=label, color=color, linewidth=2, markersize=8)
        axes[1].plot(passes, cache, "o-", label=label, color=color, linewidth=2, markersize=8)
    
    axes[0].set_title("Anchor Count Across Passes", fontweight="bold")
    axes[0].set_ylabel("Total Anchors")
    axes[0].set_xlabel("Pass Number")
    axes[0].set_xticks(passes)
    
    axes[1].set_title("Tier 2 Cache Growth", fontweight="bold")
    axes[1].set_ylabel("Cache Entries")
    axes[1].set_xlabel("Pass Number")
    axes[1].set_xticks(passes)
    
    axes[0].legend()
    fig.suptitle("QReCC: Anchor & Cache Dynamics", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qrecc_anchor_dynamics.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] qrecc_anchor_dynamics.png")

# ============================================================
# PLOT 7: QReCC delta bar chart (improvement P1 -> P3)
# ============================================================

def plot_qrecc_delta(qrecc_mp):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    variants = list(qrecc_mp.keys())
    metrics = ["ndcg_improvement", "mrr_improvement", "recall_improvement"]
    metric_labels = ["nDCG@5", "MRR@5", "Recall@5"]
    
    x = np.arange(len(variants))
    width = 0.25
    
    for i, (metric, mlabel) in enumerate(zip(metrics, metric_labels)):
        vals = [qrecc_mp[v]["delta"][metric] for v in variants]
        bars = ax.bar(x + i * width, vals, width, label=mlabel, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                   f"{val:+.4f}", ha="center", va="bottom", fontsize=8)
    
    ax.set_ylabel("Improvement (P1 -> P3)")
    ax.set_xticks(x + width)
    ax.set_xticklabels([v.replace("_", " ").title() for v in variants])
    ax.legend()
    ax.set_title("QReCC: Multi-Pass Quality Improvement (Pass 1 -> Pass 3)", 
                fontsize=13, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "qrecc_delta_bar.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] qrecc_delta_bar.png")

# ============================================================
# PLOT 8: Combined summary table as figure
# ============================================================

def plot_summary_table(qrecc_mp, qrecc_bl):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")
    
    # Build table data
    headers = ["Variant", "Pass", "nDCG@5", "MRR@5", "Recall@5", "Local%", "Lat(ms)", "Delta nDCG"]
    rows = []
    
    for bl_name, bl_data in qrecc_bl.items():
        rows.append([
            bl_name.replace("_", " ").title(), "-",
            f"{bl_data['ndcg']:.4f}", f"{bl_data['mrr']:.4f}",
            f"{bl_data['recall']:.4f}", f"{bl_data['local']:.1f}%",
            f"{bl_data['latency']:.1f}", "-"
        ])
    
    rows.append(["", "", "", "", "", "", "", ""])
    
    for var_name, vardata in qrecc_mp.items():
        for p in vardata["passes"]:
            delta_str = ""
            if p["pass"] == 3:
                delta_str = f"+{vardata['delta']['ndcg_improvement']:.4f}"
            rows.append([
                var_name.replace("_", " ").title(), f"P{p['pass']}",
                f"{p['ndcg']:.4f}", f"{p['mrr']:.4f}",
                f"{p['recall']:.4f}", f"{p['local']:.1f}%",
                f"{p['latency']:.1f}", delta_str
            ])
        rows.append(["", "", "", "", "", "", "", ""])
    
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)
    
    # Style header
    for j in range(len(headers)):
        table[0, j].set_facecolor("#34495e")
        table[0, j].set_text_props(color="white", fontweight="bold")
    
    ax.set_title("QReCC Benchmark Summary (3481 queries, 500 sessions, gate=0.86)",
                fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "summary_table.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] summary_table.png")

# ============================================================
# MAIN
# ============================================================

def main():
    print("Loading data...")
    beir_data = load_beir_results()
    beir_baselines = load_beir_baselines()
    qrecc_bl = load_qrecc_baselines()
    qrecc_mp = load_qrecc_multipass()
    
    print(f"Loaded: {len(beir_data)} BEIR sweep points, "
          f"{len(beir_baselines)} BEIR baselines, "
          f"{len(qrecc_bl)} QReCC baselines, "
          f"{len(qrecc_mp)} QReCC multi-pass variants")
    
    print("\nGenerating plots...")
    plot_beir_gate_sweep(beir_data)
    plot_beir_latency(beir_baselines, beir_data)
    plot_beir_quality_vs_local(beir_data, beir_baselines)
    plot_qrecc_learning_curves(qrecc_mp, qrecc_bl)
    plot_qrecc_pareto(qrecc_mp, qrecc_bl)
    plot_qrecc_anchors(qrecc_mp)
    plot_qrecc_delta(qrecc_mp)
    plot_summary_table(qrecc_mp, qrecc_bl)
    
    print(f"\nAll plots saved to {OUT_DIR}/")

if __name__ == "__main__":
    main()
