#!/usr/bin/env python
"""
Unified Benchmark Runner — Steps 1-6 with fixed anchors.

Per-corpus pipeline:
  1. Density-medoid T1 seeding (with T1% sweep for NFCorpus/SciFact)
  2. Gate threshold sweep (find optimal gate for each T1%)
  3. Full benchmark with best T1% + gate (parallel_hybrid)

For TREC-COVID (171K): uses Optuna TPE Bayesian optimization (12 trials).

Usage:
  python scripts/run_full_benchmark.py --corpus nfcorpus
  python scripts/run_full_benchmark.py --corpus scifact
  python scripts/run_full_benchmark.py --corpus trec-covid --n-trials 12
  python scripts/run_full_benchmark.py --corpus all

Author: Dr. Arjun Rao
Date: 2026-04-29
"""

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2"

CORPORA = {
    "nfcorpus": {
        "collection": "hybrid_vdb_beir_nfcorpus",
        "corpus_count": 3633,
        "query_count": 323,
        "workload_dir": PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus",
        "manifest": PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl",
        "t1_percents": [0.02, 0.03, 0.05],
        "t2_percent": 0.15,  # Fixed T2 for gate sweep
        "gate_values": [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90],
    },
    "scifact": {
        "collection": "hybrid_vdb_beir_scifact",
        "corpus_count": 5183,
        "query_count": 300,
        "workload_dir": PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "scifact",
        "manifest": PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "scifact" / "queries_manifest.jsonl",
        "t1_percents": [0.02, 0.03, 0.05],
        "t2_percent": 0.15,
        "gate_values": [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90],
    },
    "trec-covid": {
        "collection": "hybrid_vdb_beir_trec_covid",
        "corpus_count": 171332,
        "query_count": 50,
        "workload_dir": PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "trec-covid",
        "manifest": PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "trec-covid" / "queries_manifest.jsonl",
        # Bayesian optimization — no grid
        "n_trials": 12,
    },
}


def seed_t1_density_medoid(
    collection_name: str, t1_size: int, output_dir: Path, workload_dir: Path
) -> bool:
    """Run density-medoid Tier 1 seeding."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already seeded
    if list(output_dir.glob("*.index")):
        print(f"  [SKIP] T1 already seeded: {len(list(output_dir.glob('*.index')))} index files")
        return True

    import subprocess
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "seed_density_weighted.py"),
        "--collection-name", collection_name,
        "--workload-dir", str(workload_dir),
        "--permanent-dir", str(output_dir),
        "--tier1-size", str(t1_size),
    ]

    print(f"  [SEED] T1 density-medoid: {t1_size} medoids -> {output_dir}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(f"  [WARN] Seeding returned {result.returncode}: {result.stderr[-500:]}")
        return False
    print(f"  [OK] T1 seeded")
    return True


def clear_directory(path: Path):
    """Delete all files in a directory (not subdirectories)."""
    if path.exists():
        for f in path.glob("*"):
            if f.is_file():
                f.unlink()


def run_single_benchmark(
    manifest_file: str,
    collection_name: str,
    permanent_dir: Path,
    dynamic_dir: Path,
    gate_threshold: float,
    t1_percent: float,
    t2_percent: float,
    top_k: int = 5,
) -> dict:
    """Run a single benchmark programmatically.

    Patches src.config at module level to override gate threshold.
    Creates fresh benchmark objects each run.
    """
    # Import and patch config
    import src.config as cfg_module
    original_gate = cfg_module.GATE_INITIAL_THRESHOLD
    cfg_module.GATE_INITIAL_THRESHOLD = gate_threshold
    cfg_module.config.GATE_INITIAL_THRESHOLD = gate_threshold

    # Per check #4: reset the global hybrid gate singleton's threshold.
    # _hybrid_gate is created at import time with the OLD threshold.
    # We must reset its adaptive_threshold directly.
    from src.reranker import _hybrid_gate
    original_adaptive_threshold = _hybrid_gate.adaptive_threshold.threshold
    _hybrid_gate.adaptive_threshold.threshold = gate_threshold
    # Reset precision window so the gate starts fresh
    _hybrid_gate.adaptive_threshold._window.clear()
    _hybrid_gate.adaptive_threshold._query_count = 0

    # Also patch benchmark_config
    import benchmark.benchmark_config as bcfg_module
    original_t1_pct = bcfg_module.config.TIER1_PERCENT
    original_t2_pct = bcfg_module.config.TIER2_PERCENT
    original_perm_dir = bcfg_module.config.PERMANENT_DIR
    original_dyn_dir = bcfg_module.config.DYNAMIC_DIR
    bcfg_module.config.TIER1_PERCENT = t1_percent
    bcfg_module.config.TIER2_PERCENT = t2_percent
    bcfg_module.config.PERMANENT_DIR = permanent_dir
    bcfg_module.config.DYNAMIC_DIR = dynamic_dir

    # Clear dynamic dir
    clear_directory(dynamic_dir)
    dynamic_dir.mkdir(parents=True, exist_ok=True)

    try:
        from benchmark.benchmark import HybridVDBBenchmark

        bench = HybridVDBBenchmark(
            test_mode="full",
            manifest_file=str(manifest_file),
            top_k=top_k,
            variant="parallel_hybrid",
            collection_name=collection_name,
        )

        bench.initialize_vdb_system()
        (
            query_ids, query_texts, query_embeddings,
            query_types, expected_ids, query_metadata,
        ) = bench.get_queries()

        bench.validate_labeled_workload_alignment(expected_ids)
        bench.configure_anchor_system(query_embeddings)

        bench.run_benchmark(
            query_ids, query_texts, query_embeddings,
            query_types, expected_ids, query_metadata,
        )

        bench.router.wait_for_background_prefetch()
        bench.local_vdb.save_state()
        bench.analyze_results()

        # Extract key metrics
        summary = bench.results.get("summary", {})
        result = {
            "ndcg": summary.get("mean_ndcg_at_k", 0.0),
            "mrr": summary.get("mean_mrr_at_k", 0.0),
            "latency": summary.get("avg_latency", 0.0),
            "local_pct": summary.get("local_hit_rate", 0.0),
            "t1_hit_pct": summary.get("tier1_hit_rate", 0.0),
            "t2_hit_pct": summary.get("tier2_hit_rate", 0.0),
            "prediction_accuracy": summary.get("prediction_accuracy_pct", 0.0),
            "anchor_stats": summary.get("anchor_system", {}),
        }

        # Save full results to default location, then copy to sweep-specific path
        import shutil as _shutil
        bench.save_results()
        # Default output dir: benchmark/results/{corpus_name}/full/parallel_hybrid/
        workload_name = Path(manifest_file).resolve().parent.name
        default_results_dir = (
            PROJECT_ROOT / "benchmark" / "results" / workload_name / "full" / "parallel_hybrid"
        )
        run_tag = f"t1_{t1_percent:.2f}_gate_{gate_threshold:.2f}"
        sweep_results_dir = RESULTS_DIR / "individual_runs" / workload_name / run_tag
        sweep_results_dir.mkdir(parents=True, exist_ok=True)
        if default_results_dir.exists():
            for f in default_results_dir.glob("results.*"):
                _shutil.copy2(f, sweep_results_dir / f.name)
            for f in default_results_dir.glob("*.csv"):
                _shutil.copy2(f, sweep_results_dir / f.name)

        # Save extracted metrics
        with open(sweep_results_dir / "metrics.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        # Force cleanup
        bench.router.shutdown()
        del bench
        gc.collect()

        return result

    finally:
        # Restore config
        cfg_module.GATE_INITIAL_THRESHOLD = original_gate
        cfg_module.config.GATE_INITIAL_THRESHOLD = original_gate
        _hybrid_gate.adaptive_threshold.threshold = original_adaptive_threshold
        bcfg_module.config.TIER1_PERCENT = original_t1_pct
        bcfg_module.config.TIER2_PERCENT = original_t2_pct
        bcfg_module.config.PERMANENT_DIR = original_perm_dir
        bcfg_module.config.DYNAMIC_DIR = original_dyn_dir


def run_grid_sweep(corpus_name: str, cfg: dict) -> dict:
    """Run full grid sweep for NFCorpus/SciFact."""
    print(f"\n{'#'*70}")
    print(f"# GRID SWEEP: {corpus_name.upper()}")
    print(f"# Corpus: {cfg['corpus_count']:,} docs, {cfg['query_count']} queries")
    print(f"# T1 sweep: {cfg['t1_percents']}")
    print(f"# Gate sweep: {cfg['gate_values']}")
    print(f"# T2 fixed: {cfg['t2_percent']:.0%}")
    print(f"{'#'*70}")

    all_results = {}
    best_ndcg = 0.0
    best_config = {}

    for t1_pct in cfg["t1_percents"]:
        t1_size = max(10, int(cfg["corpus_count"] * t1_pct))
        perm_dir = RESULTS_DIR / corpus_name / f"t1_{t1_pct:.2f}" / "permanent"
        dyn_dir = RESULTS_DIR / corpus_name / f"t1_{t1_pct:.2f}" / "dynamic"

        # Seed T1
        seed_t1_density_medoid(cfg["collection"], t1_size, perm_dir, cfg["workload_dir"])

        gate_results = {}
        for gate in cfg["gate_values"]:
            print(f"\n--- {corpus_name}: T1={t1_pct:.0%} ({t1_size}), gate={gate:.2f} ---")

            result = run_single_benchmark(
                manifest_file=str(cfg["manifest"]),
                collection_name=cfg["collection"],
                permanent_dir=perm_dir,
                dynamic_dir=dyn_dir,
                gate_threshold=gate,
                t1_percent=t1_pct,
                t2_percent=cfg["t2_percent"],
            )

            gate_results[gate] = result
            ndcg = result["ndcg"]
            lat = result["latency"]
            local = result["local_pct"]
            pred_acc = result["prediction_accuracy"]
            print(f"  nDCG={ndcg:.4f} MRR={result['mrr']:.4f} lat={lat:.0f}ms "
                  f"local={local:.1f}% pred_acc={pred_acc:.1f}%")

            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_config = {"t1_percent": t1_pct, "t2_percent": cfg["t2_percent"], "gate": gate}

        all_results[f"t1={t1_pct:.2f}"] = gate_results

    print(f"\n{'='*70}")
    print(f"[BEST] {corpus_name}: T1={best_config['t1_percent']:.0%} "
          f"T2={best_config['t2_percent']:.0%} gate={best_config['gate']:.2f}")
    print(f"  nDCG={best_ndcg:.4f}")
    print(f"{'='*70}")

    summary = {
        "corpus": corpus_name,
        "sweep_type": "grid",
        "best_config": best_config,
        "best_ndcg": best_ndcg,
        "all_results": all_results,
        "timestamp": time.time(),
    }

    summary_path = RESULTS_DIR / corpus_name / "sweep_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[SAVE] {summary_path}")

    return summary


def run_optuna_optimization(corpus_name: str, cfg: dict, n_trials: int = 12) -> dict:
    """Run Optuna TPE Bayesian optimization for TREC-COVID."""
    try:
        import optuna
    except ImportError:
        print("[ERROR] pip install optuna")
        return {}

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print(f"\n{'#'*70}")
    print(f"# BAYESIAN OPTIMIZATION: {corpus_name.upper()}")
    print(f"# Corpus: {cfg['corpus_count']:,} docs, {cfg['query_count']} queries")
    print(f"# Trials: {n_trials}")
    print(f"{'#'*70}")

    def objective(trial):
        t1_pct = trial.suggest_float("t1_percent", 0.005, 0.05)
        t2_pct = trial.suggest_float("t2_percent", 0.05, 0.25)
        gate = trial.suggest_float("gate", 0.75, 0.95)

        t1_size = max(10, int(cfg["corpus_count"] * t1_pct))
        perm_dir = RESULTS_DIR / corpus_name / f"optuna_t{trial.number}" / "permanent"
        dyn_dir = RESULTS_DIR / corpus_name / f"optuna_t{trial.number}" / "dynamic"

        seed_t1_density_medoid(cfg["collection"], t1_size, perm_dir, cfg["workload_dir"])

        result = run_single_benchmark(
            manifest_file=str(cfg["manifest"]),
            collection_name=cfg["collection"],
            permanent_dir=perm_dir,
            dynamic_dir=dyn_dir,
            gate_threshold=gate,
            t1_percent=t1_pct,
            t2_percent=t2_pct,
        )

        ndcg = result["ndcg"]
        print(f"  Trial {trial.number}: T1={t1_pct:.3f} T2={t2_pct:.3f} "
              f"gate={gate:.2f} -> nDCG={ndcg:.4f}")
        return ndcg

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials)

    print(f"\n{'='*70}")
    print(f"[OPTUNA BEST] {corpus_name}:")
    print(f"  Trial #{study.best_trial.number}: nDCG={study.best_value:.4f}")
    print(f"  Params: {study.best_params}")
    print(f"{'='*70}")

    summary = {
        "corpus": corpus_name,
        "sweep_type": "bayesian_optuna",
        "n_trials": n_trials,
        "best_trial": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "all_trials": [
            {"number": t.number, "params": t.params, "value": t.value}
            for t in study.trials
        ],
        "timestamp": time.time(),
    }

    summary_path = RESULTS_DIR / corpus_name / "optuna_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[SAVE] {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Unified benchmark runner")
    parser.add_argument("--corpus", choices=["nfcorpus", "scifact", "trec-covid", "all"], required=True)
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument("--skip-seeding", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    corpora = ["nfcorpus", "scifact", "trec-covid"] if args.corpus == "all" else [args.corpus]

    all_summaries = {}
    for name in corpora:
        cfg = CORPORA[name]
        if name == "trec-covid":
            summary = run_optuna_optimization(name, cfg, n_trials=args.n_trials)
        else:
            summary = run_grid_sweep(name, cfg)
        all_summaries[name] = summary

    # Cross-corpus summary
    cross_path = RESULTS_DIR / "cross_corpus_summary.json"
    with open(cross_path, "w") as f:
        json.dump(all_summaries, f, indent=2, default=str)
    print(f"\n[SAVE] {cross_path}")

    # Print comparison table
    print(f"\n{'='*70}")
    print(f"{'FINAL RESULTS':^70}")
    print(f"{'='*70}")
    print(f"{'Corpus':<15} {'nDCG@5':>8} {'MRR':>8} {'Lat(ms)':>8} {'Local%':>8} {'Config':>25}")
    print("-" * 72)
    for name, summary in all_summaries.items():
        if not summary:
            continue
        best_cfg = summary.get("best_config") or summary.get("best_params", {})
        ndcg = summary.get("best_ndcg") or summary.get("best_value", 0.0)
        cfg_str = ""
        t1 = best_cfg.get("t1_percent", 0)
        t2 = best_cfg.get("t2_percent", 0)
        g = best_cfg.get("gate", 0)
        if t1 and g:
            cfg_str = f"T1={t1:.2f} T2={t2:.2f} G={g:.2f}"
        print(f"{name:<15} {ndcg:>8.4f} {'?':>8} {'?':>8} {'?':>8} {cfg_str:>25}")
    print("=" * 72)


if __name__ == "__main__":
    main()
