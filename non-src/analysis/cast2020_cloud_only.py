"""CAsT 2020 cloud-only baseline — direct Qdrant search, no local tiers."""
import json
import time
import numpy as np
from src.cloud_client import QdrantCloudClient
from src.config import config


def compute_retrieval_metrics(pairs):
    """Compute nDCG@5, MRR@5, Recall@5 from (predicted_ids, expected_ids) pairs."""
    ndcg_scores = []
    mrr_scores = []
    recall_scores = []

    for predicted, expected in pairs:
        if not expected:
            continue

        # Relevance: binary — 1 if doc in expected, 0 otherwise
        relevance = [1.0 if doc_id in expected else 0.0 for doc_id in predicted[:5]]

        # nDCG@5
        dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevance))
        ideal_relevance = sorted([1.0] * min(len(expected), 5) + [0.0] * max(0, 5 - len(expected)), reverse=True)
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance[:5]))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_scores.append(ndcg)

        # MRR@5
        mrr = 0.0
        for i, doc_id in enumerate(predicted[:5]):
            if doc_id in expected:
                mrr = 1.0 / (i + 1)
                break
        mrr_scores.append(mrr)

        # Recall@5
        hits = sum(1 for doc_id in predicted[:5] if doc_id in expected)
        recall = hits / len(expected) if expected else 0.0
        recall_scores.append(recall)

    return {
        "ndcg@5": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        "mrr@5": float(np.mean(mrr_scores)) if mrr_scores else 0.0,
        "recall@5": float(np.mean(recall_scores)) if recall_scores else 0.0,
    }


def main():
    client = QdrantCloudClient(
        url=config.CLOUD_URL,
        api_key=config.CLOUD_API_KEY,
        collection_name="hybrid_vdb_cast2020",
        dimension=config.VECTOR_DIMENSION,
    )

    # Load manifest
    manifest = "benchmark/workloads/cast2020/session_manifest_filtered.jsonl"
    queries = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line.strip()))

    # Encode query texts using the same model as the benchmark
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("intfloat/e5-base-v2")
    query_texts = [q["payload"] or q.get("text", "") for q in queries]
    all_embeddings = model.encode(
        [f"query: {t}" for t in query_texts],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    print(f"Encoded {len(queries)} queries, embeddings shape {all_embeddings.shape}")

    # Run cloud-only search
    results = []
    for i, q in enumerate(queries):
        qid = q["query_id"]
        expected = q.get("expected_ids", [])
        qvec = all_embeddings[i].tolist()

        t0 = time.time()
        ids, scores, _ = client.search(query_vector=all_embeddings[i], k=5)
        latency = (time.time() - t0) * 1000

        retrieved = [str(doc_id) for doc_id in ids]
        results.append(
            {
                "query_id": qid,
                "expected_ids": expected,
                "retrieved_ids": retrieved,
                "latency_ms": latency,
            }
        )
        if (i + 1) % 50 == 0:
            recent = [r["latency_ms"] for r in results[-50:]]
            print(f"  [{i+1}/{len(queries)}] avg_latency={np.mean(recent):.1f}ms")

    # Compute metrics
    pairs = [(r["retrieved_ids"], r["expected_ids"]) for r in results if r["expected_ids"]]
    metrics = compute_retrieval_metrics(pairs)
    latencies = [r["latency_ms"] for r in results]

    print(f"\n=== CAsT 2020 Cloud-Only Baseline ===")
    print(f"Queries: {len(queries)}, Labeled: {len(pairs)}")
    print(f"nDCG@5:   {metrics['ndcg@5']:.4f}")
    print(f"MRR@5:    {metrics['mrr@5']:.4f}")
    print(f"Recall@5: {metrics['recall@5']:.4f}")
    print(f"Avg latency: {np.mean(latencies):.1f}ms")
    print(f"p50 latency: {np.median(latencies):.1f}ms")

    # Save
    out = {
        "workload": "cast2020",
        "variant": "cloud_only",
        "n_queries": len(queries),
        "n_labeled": len(pairs),
        "nDCG@5": metrics["ndcg@5"],
        "MRR@5": metrics["mrr@5"],
        "Recall@5": metrics["recall@5"],
        "avg_latency_ms": float(np.mean(latencies)),
        "p50_latency_ms": float(np.median(latencies)),
    }
    with open("benchmark/results/cast2020_cloud_only_baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved to benchmark/results/cast2020_cloud_only_baseline.json")


if __name__ == "__main__":
    main()
