# SOTA Comparison Numbers for CLEF 2026 Paper

## BEIR Benchmark (Thakur et al., 2021) — nDCG@10

Source: BEIR paper Table 3, reported on the BEIR leaderboard.
Note: BEIR reports nDCG@10, our system reports nDCG@5. Not directly comparable.

| Model | NFCorpus | SciFact | TREC-COVID | Avg |
|-------|----------|---------|------------|-----|
| BM25 | 0.321 | 0.660 | 0.597 | 0.479 |
| DPR | 0.230 | 0.485 | 0.457 | 0.390 |
| ANCE | 0.294 | 0.642 | 0.579 | 0.438 |
| TAS-B | 0.333 | 0.646 | 0.643 | 0.474 |
| MiniLM-L6 | 0.345 | 0.644 | 0.715 | 0.501 |
| MPNet | 0.347 | 0.674 | 0.727 | 0.516 |
| GenQ-ANCE | 0.338 | 0.660 | 0.668 | 0.489 |

## Our System (nDCG@5, same corpus, same qrels)

| Method | NFCorpus | SciFact | QReCC |
|--------|----------|---------|-------|
| BM25 | 0.310 | 0.553 | 0.445 |
| Random 15% | 0.184 | 0.153 | — |
| True LRU | 0.123 | 0.112 | 0.612 |
| Freq cache | 0.113 | 0.114 | 0.128 |
| MiniLM-L6 (ext) | — | — | 0.709 |
| Cloud-only (e5-base) | 0.380 | 0.707 | 0.678 |
| Local-full (e5-base) | 0.380 | 0.707 | 0.687 |
| Full hybrid (V2) | 0.302 | 0.460 | 0.627 |
| Parallel hybrid (V2) | 0.301 | 0.428 | 0.620 |
| Reactive cache (V2) | 0.299 | 0.436 | 0.620 |

## QReCC Shared Task (Vakulenko et al., 2022)

The SCAI-QReCC shared task at SCAI 2021 evaluated conversational question answering.
4 teams participated: Rachael, Rali, Torch, Ultron.
Evaluation focused on answer generation, not passage retrieval.
No direct nDCG@5 passage retrieval numbers available from the shared task.

Our QReCC evaluation uses the same QReCC dataset but with passage retrieval metrics,
which is not directly comparable to the shared task's answer generation metrics.

## CAsT 2020

TREC Conversational Assistance Track 2020.
216 queries, 5,687 relevant passages from MS MARCO.
Leaderboard reports nDCG@5 for passage retrieval.
Top systems: ColBERT, ANCE, T5-3B + ColBERT reranking.
We need to set up and run this dataset separately.

## Key Comparability Notes

1. BEIR reports nDCG@10; we report nDCG@5. Our nDCG@5 will be higher than nDCG@10
   for the same system on the same data (more relevant docs in top-5 than top-10 for
   datasets with few relevant docs per query).

2. Our "external retriever" baselines use the SAME corpus and qrels as our system,
   making them directly comparable. BEIR leaderboard numbers use different evaluation
   setups (different tokenization, different qrel versions).

3. QReCC shared task evaluated answer generation, not passage retrieval. Our numbers
   are not directly comparable to shared task results.

4. The most fair comparison is: our system vs. same-model retriever (e5-base-v2 cloud/local)
   vs. different-model retrievers (MiniLM, MPNet) on the same corpus with the same qrels.