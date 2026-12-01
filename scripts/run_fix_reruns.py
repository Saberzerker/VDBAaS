#!/usr/bin/env python3
"""
Run the three post-fix RC reruns and report results.
- QReCC RC single-pass (Table 4)
- QReCC RC multipass P1-P3 (Table 6)
- CAsT RC single-pass
"""

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

def run_cmd(cmd, description):
    """Run command and report status."""
    print(f"\n{'='*70}")
    print(f"{description}")
    print(f"{'='*70}")
    print(f"Command: {' '.join(cmd)}")
    print()

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    status = "✓ OK" if result.returncode == 0 else "✗ FAILED"
    print(f"{status} — {elapsed:.0f}s\n")
    return result.returncode == 0

def extract_metrics(result_path):
    """Extract nDCG, local%, latency from results.json"""
    try:
        with open(result_path) as f:
            data = json.load(f)

        summary = data.get('summary', {})
        per_query = data.get('per_query', [])

        ndcg = summary.get('mean_ndcg_at_5')
        mrr = summary.get('mean_mrr_at_5')
        recall = summary.get('mean_recall_at_5')

        local_pct = sum(1 for q in per_query if q.get('served_locally')) / len(per_query) * 100 if per_query else 0
        avg_lat = sum(q.get('latency_ms', 0) for q in per_query) / len(per_query) if per_query else 0

        return {
            'nDCG@5': ndcg,
            'MRR@5': mrr,
            'Recall@5': recall,
            'Local%': local_pct,
            'Latency(ms)': avg_lat,
        }
    except Exception as e:
        return {'error': str(e)}

def extract_multipass_metrics(multipass_result_path):
    """Extract per-pass metrics from multipass_results.json"""
    try:
        with open(multipass_result_path) as f:
            data = json.load(f)

        passes = data.get('passes', [])
        results = {}

        for pass_data in passes:
            pass_num = pass_data.get('pass')
            ndcg = pass_data.get('nDCG@5')
            mrr = pass_data.get('MRR@5')
            local_pct = pass_data.get('local_hit_pct')
            lat = pass_data.get('avg_latency_ms')

            results[f'P{pass_num}'] = {
                'nDCG@5': ndcg,
                'MRR@5': mrr,
                'Local%': local_pct,
                'Latency(ms)': lat,
            }

        return results
    except Exception as e:
        return {'error': str(e)}

def main():
    print("="*70)
    print("POST-FIX RC RERUNS")
    print("="*70)
    print(f"Branch: fix/reactive-cache-prefetch-bug")
    print(f"Change: Disable prefetch for reactive_cache variant")
    print()

    # Run 1: QReCC RC single-pass
    run_cmd(
        [sys.executable, "scripts/run_qrecc.py", "--quick", "--variant", "reactive_cache"],
        "RUN 1: QReCC RC SINGLE-PASS (quick manifest)"
    )

    # Run 2: QReCC RC multipass
    run_cmd(
        [sys.executable, "scripts/multipass_benchmark.py",
         "--manifest", "benchmark/workloads/qrecc/session_manifest_quick.jsonl",
         "--passes", "3",
         "--variant", "reactive_cache",
         "--gate-threshold", "0.95"],
        "RUN 2: QReCC RC MULTIPASS P1-P3 (gate 0.95)"
    )

    # Run 3: CAsT RC single-pass
    run_cmd(
        [sys.executable, "-m", "benchmark.benchmark",
         "--variant", "reactive_cache",
         "--manifest-file", "benchmark/workloads/cast2020/session_manifest_filtered.jsonl",
         "--collection-name", "final_vdb",
         "--top-k", "5"],
        "RUN 3: CAsT RC SINGLE-PASS"
    )

    # Collect results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print()

    print("Run 1: QReCC RC Single-Pass")
    print("-"*70)
    r1_path = sorted(Path("benchmark/results").glob("**/qrecc*quick*reactive*cache*single*results.json"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if r1_path:
        metrics = extract_metrics(r1_path[0])
        for key, val in metrics.items():
            if isinstance(val, float):
                if 'latency' in key.lower():
                    print(f"  {key:15s}: {val:8.1f}")
                else:
                    print(f"  {key:15s}: {val:8.4f}")
            else:
                print(f"  {key:15s}: {val}")

    print()
    print("Run 2: QReCC RC Multipass (P1-P3)")
    print("-"*70)
    r2_paths = sorted(Path("benchmark/results").glob("**/qrecc*quick*reactive*multipass*multipass_results.json"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    if r2_paths:
        multipass = extract_multipass_metrics(r2_paths[0])
        for pass_label in ['P1', 'P2', 'P3']:
            if pass_label in multipass:
                print(f"  {pass_label}:")
                metrics = multipass[pass_label]
                for key, val in metrics.items():
                    if isinstance(val, float):
                        if 'latency' in key.lower():
                            print(f"    {key:15s}: {val:8.1f}")
                        else:
                            print(f"    {key:15s}: {val:8.4f}")

    print()
    print("Run 3: CAsT RC Single-Pass")
    print("-"*70)
    r3_path = sorted(Path("benchmark/results").glob("**/cast2020*reactive*cache*results.json"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if r3_path:
        metrics = extract_metrics(r3_path[0])
        for key, val in metrics.items():
            if isinstance(val, float):
                if 'latency' in key.lower():
                    print(f"  {key:15s}: {val:8.1f}")
                else:
                    print(f"  {key:15s}: {val:8.4f}")
            else:
                print(f"  {key:15s}: {val}")

    print()
    print("="*70)

if __name__ == "__main__":
    main()
