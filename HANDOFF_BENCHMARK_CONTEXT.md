# Benchmark Handoff Context

## Repo and branch

- Repo: `C:\Users\makar\new_vdb_testing`
- Current working branch: `codex/main-benchmark`
- Goal: keep changes minimal and main-aligned while turning the benchmark path into a legitimate paper-grade evaluation stack, one benchmark at a time

## What was intentionally kept

- We moved back to a `main`-based workflow after broader refactors were making the repo harder to reason about.
- The benchmark path is the only area being extended.
- We are not trying to redesign the whole system yet.

## Main benchmark direction

Current plan:

1. Keep `SciFact` as benchmark #1
2. Add `NFCorpus` as benchmark #2
3. Add minimal baselines/ablations:
   - `full_hybrid`
   - `no_prefetch`
   - `local_only`
   - `cloud_only`
4. Later:
   - sessionized benchmark for anchor theory
   - multimodal benchmark
   - ANN/VDB-strength benchmark

## Key code changes already made

### Labeled BEIR workload support

- `scripts/prepare_beir_workload.py`
  - generic BEIR workload builder
  - currently used for `BeIR/scifact`
  - intended to also support `BeIR/nfcorpus`
- `benchmark/query_generator.py`
  - added manifest loading for labeled queries
- `benchmark/eval_metrics.py`
  - ranking metrics helper
- `benchmark/benchmark.py`
  - supports `--manifest-file`
  - supports `--top-k`
  - computes `Recall@k`, `MRR@k`, `nDCG@k`, `Success@1`

### Variant support

- `benchmark/benchmark.py`
  - added `--variant`
  - variants:
    - `full_hybrid`
    - `no_prefetch`
    - `local_only`
    - `cloud_only`
  - result folders now include variant name
- `src/hybrid_router.py`
  - minimal routing mode support for the above variants

### Anchor accounting fixes

- `src/cloud_client.py`
  - fixed missing `logger`
- `benchmark/benchmark.py`
  - fixed anchor console reporting to read `anchor_types` correctly
- `src/anchor_system.py`
  - predictions now use a short query horizon
  - misses are counted per source anchor on expiry, not per unmatched prediction vector
- `src/hybrid_router.py`
  - router now logs prediction misses from actual expiry, not from a naive "had active predictions and no match"

### Anchor type definition change

Current anchor categories are now based on attempts + hit rate, not raw strength alone:

- `weak`: fewer than `20` attempts or hit-rate below `10%`
- `medium`: at least `20` attempts and hit-rate `10%` to `25%`
- `strong`: at least `20` attempts and hit-rate above `25%`
- `permanent`: at least `50` attempts and hit-rate at least `40%`

Important note:
- Permanent anchors are intended as a long-horizon category, not a dynamic phase category.

## SciFact benchmark status

### Latest meaningful `full_hybrid` result

From `benchmark/results/scifact/full/full_hybrid/results.json`:

- `avg_latency`: `30.93 ms`
- `p50_latency`: `0.74 ms`
- `p95_latency`: `178.86 ms`
- `tier2_hit_rate`: `84.67%`
- `tier3_hit_rate`: `15.33%`
- `local_hit_rate`: `84.67%`
- `Recall@10`: `0.189`
- `MRR@10`: `0.146`
- `nDCG@10`: `0.157`
- `Success@1`: `0.123`
- `prediction_accuracy`: `7.02%`
- `prediction_hits`: `21`
- `prediction_misses`: `278`

Interpretation:

- The hybrid cache/router is working and provides real systems benefit.
- The anchor layer is active but still weak scientifically.
- The current evidence supports a strong latency/local-hit story more than a strong trajectory-prediction story.

## Important baseline issue

Current saved variant results show:

- `full_hybrid` looks plausible
- `local_only` is degenerate
- `no_prefetch` currently looks suspicious and is not trustworthy yet

Observed issue:

- `no_prefetch` showed near-perfect Tier 2 hit rate with near-zero retrieval quality
- that suggests baseline contamination or a variant logic/state-reset issue

Current conclusion:

- do **not** use `local_only` or `no_prefetch` paper numbers yet
- rerun all variants from a clean local state before trusting comparisons

## Required clean-run procedure for variant comparison

Before each variant run:

```powershell
Remove-Item -LiteralPath .\data\dynamic -Recurse -Force
New-Item -ItemType Directory -Path .\data\dynamic | Out-Null
python scripts\seed_permanent.py
```

Then run one variant:

```powershell
python benchmark\benchmark.py --mode full --manifest-file benchmark\workloads\beir\scifact\queries_manifest.jsonl --top-k 10 --variant full_hybrid
python benchmark\benchmark.py --mode full --manifest-file benchmark\workloads\beir\scifact\queries_manifest.jsonl --top-k 10 --variant no_prefetch
python benchmark\benchmark.py --mode full --manifest-file benchmark\workloads\beir\scifact\queries_manifest.jsonl --top-k 10 --variant local_only
python benchmark\benchmark.py --mode full --manifest-file benchmark\workloads\beir\scifact\queries_manifest.jsonl --top-k 10 --variant cloud_only
```

## NFCorpus next step

The BEIR prep script is generic enough for NFCorpus.

Use:

```powershell
$env:QDRANT_COLLECTION="hybrid_vdb_nfcorpus_20260413"
$env:TIER1_SIZE="300"

python scripts\prepare_beir_workload.py --dataset-id BeIR/nfcorpus --qrels-id BeIR/nfcorpus-qrels --output-dir benchmark\workloads\beir\nfcorpus
python scripts\seed_cloud.py --corpus-jsonl benchmark\workloads\beir\nfcorpus\corpus.jsonl --yes --recreate
python scripts\seed_permanent.py
python benchmark\benchmark.py --mode full --manifest-file benchmark\workloads\beir\nfcorpus\queries_manifest.jsonl --top-k 10 --variant full_hybrid
```

Important fix already made:

- `scripts/seed_cloud.py` no longer assumes numeric-only corpus IDs
- this was necessary because `NFCorpus` may use string IDs

## Literature / claim guidance from this chat

Broadly supported by literature:

- sequence-aware retrieval/prediction is a legitimate direction
- conversational/session retrieval benefits from history
- grouping/cluster-level cache reasoning is defensible
- ANN/system benchmarking should be separated from cache/policy benchmarking

Not yet proven by current results:

- that the current anchor mechanism is the main validated novelty
- that `SciFact` alone is sufficient to validate trajectory prediction

Current defensible claim:

- bounded hybrid local/cloud vector retrieval gives strong latency/local-hit benefits under tight local storage
- sequence-aware prediction is instrumented and plausible, but still needs stronger validation on sessionized workloads

## PDF context

User shared:

- `C:\Users\makar\Downloads\Untitled design.pdf`

Observed from the PDF:

- the project vision emphasizes:
  - hybrid edge/cloud VDB
  - predictive caching
  - privacy-aware local-first architecture
  - storage/latency tradeoffs
- some claims in the PDF are stronger than the current evidence and should be softened until validated

Examples:

- "machine learning-driven query prediction model"
  - current code is heuristic/momentum-based, not a trained ML model
- universal speed/storage/accuracy orderings
  - need actual named benchmark evidence

## What the next chat should do

1. Inspect the current `no_prefetch`, `local_only`, and `cloud_only` behavior carefully
2. Fix any variant contamination/state-reset issue if present
3. Rerun clean SciFact variant comparisons
4. Then run NFCorpus `full_hybrid`
5. Only after that decide whether to:
   - tune anchor thresholds further
   - add a session benchmark
   - add more baselines

## Files most relevant to inspect first

- `benchmark/benchmark.py`
- `benchmark/query_generator.py`
- `benchmark/eval_metrics.py`
- `scripts/prepare_beir_workload.py`
- `scripts/seed_cloud.py`
- `scripts/seed_permanent.py`
- `src/hybrid_router.py`
- `src/anchor_system.py`
- `src/cloud_client.py`

