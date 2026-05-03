"""Extract ALL metrics from benchmark results for detailed analysis."""
import json
from pathlib import Path

ROOT = Path("benchmark/results")

def load_result(corpus, variant):
    p = ROOT / corpus / "full" / variant / "results.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)

def print_summary(corpus, variant, label):
    d = load_result(corpus, variant)
    if not d:
        print(f"  {label}: NOT FOUND")
        return
    s = d.get("summary", {})

    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")

    # Retrieval quality
    print(f"  RETRIEVAL QUALITY:")
    print(f"    nDCG@5:              {s.get('mean_ndcg_at_k',0):.4f}")
    print(f"    MRR@5:               {s.get('mean_mrr_at_k',0):.4f}")
    print(f"    Recall@5:            {s.get('mean_recall_at_k',0):.4f}")
    print(f"    Precision@5:         {s.get('mean_precision_at_k',0):.4f}")
    print(f"    Success@1:           {s.get('mean_success_at_1',0):.4f}")
    print(f"    Labeled queries:     {s.get('labeled_queries',0)}")

    # Latency
    print(f"  LATENCY:")
    print(f"    Mean:                {s.get('avg_latency',0):.1f}ms")
    print(f"    P50:                 {s.get('p50_latency',0):.1f}ms")
    print(f"    P95:                 {s.get('p95_latency',0):.1f}ms")
    print(f"    P99:                 {s.get('p99_latency',0):.1f}ms")
    print(f"    Min:                 {s.get('min_latency',0):.1f}ms")
    print(f"    Max:                 {s.get('max_latency',0):.1f}ms")

    # Tier hit rates
    print(f"  TIER HIT RATES:")
    print(f"    Local total (T1+T2): {s.get('local_hit_rate',0):.1f}%")
    print(f"    Tier 1 (permanent):  {s.get('tier1_hit_rate',0):.1f}%")
    print(f"    Tier 2 (dynamic):    {s.get('tier2_hit_rate',0):.1f}%")
    print(f"    Tier 3 (cloud):      {100 - s.get('local_hit_rate',0):.1f}%")

    # Tier 2 decomposition
    print(f"  TIER 2 DECOMPOSITION:")
    print(f"    Prefetch cache hit:  {s.get('prefetch_cache_hit_rate',0):.1f}%")
    print(f"    Prefetch fetched:    {s.get('prefetch_fetched',0)}")
    print(f"    Prefetch hits:       {s.get('prefetch_hits',0)}")
    print(f"    Prefetch misses:     {s.get('prefetch_misses',0)}")
    print(f"    Prefetch skipped:    {s.get('prefetch_skipped',0)}")

    # Prediction metrics
    print(f"  PREDICTION METRICS:")
    print(f"    Geometric accuracy:  {s.get('prediction_accuracy_pct',0):.1f}%")
    print(f"    Total predictions:   {s.get('prediction_total',0)}")
    print(f"    Prediction hits:     {s.get('prediction_hits',0)}")
    print(f"    Prediction misses:   {s.get('prediction_misses',0)}")
    print(f"    Prediction yield:    {s.get('prediction_yield_pct',0):.1f}%")

    # Calibration
    print(f"  CALIBRATION (Phase 5.7):")
    print(f"    Cold queries:        {s.get('calibration_cold_queries',0)}")
    print(f"    Warmup queries:      {s.get('calibration_warmup_queries',0)}")
    print(f"    Steady queries:      {s.get('calibration_steady_queries',0)}")
    print(f"    Shadow probes:       {s.get('calibration_shadow_probes',0)}")
    print(f"    Cloud-served (cold): {s.get('calibration_cloud_served',0)}")

    # Cache admission
    print(f"  CACHE ADMISSION:")
    print(f"    Admitted:            {s.get('dynamic_admissions_total',0)}")
    print(f"    Evicted:             {s.get('dynamic_evictions_total',0)}")
    print(f"    Duplicate skips:     {s.get('dynamic_duplicate_skips_total',0)}")
    print(f"    ID skips:            {s.get('dynamic_id_skips_total',0)}")
    print(f"    Neighborhood skips:  {s.get('dynamic_neighborhood_skips_total',0)}")
    print(f"    Tier 1 skips:        {s.get('dynamic_tier1_skips_total',0)}")
    print(f"    Insert failures:     {s.get('dynamic_insert_failures_total',0)}")

    # Offline
    print(f"  OFFLINE/DEGRADATION:")
    print(f"    Offline hits:        {s.get('offline_hits',0)}")
    print(f"    Offline rate:        {s.get('offline_rate',0):.1f}%")

    # Anchor snapshots (last)
    snaps = d.get("anchor_snapshots", [])
    if snaps:
        last = snaps[-1]
        print(f"  ANCHOR SYSTEM (final snapshot, query #{last.get('query_num','?')}):")
        print(f"    Total anchors:       {last.get('total_anchors',0)}")
        print(f"    Active predictions:  {last.get('active_predictions',0)}")
        types = last.get("anchor_types", {})
        print(f"    Weak:                {types.get('weak',0)}")
        print(f"    Medium:              {types.get('medium',0)}")
        print(f"    Strong:              {types.get('strong',0)}")
        print(f"    Permanent:           {types.get('permanent',0)}")
        print(f"    Avg strength:        {last.get('avg_strength',0):.2f}")
        print(f"    Max strength:        {last.get('max_strength',0):.2f}")
        print(f"    Avg radius:          {last.get('avg_radius',0):.4f}")
        print(f"    Epsilon:             {last.get('epsilon',0):.4f}")
        print(f"    Max radius:          {last.get('max_radius',0):.4f}")
        print(f"    Pred threshold:      {last.get('prediction_threshold',0):.4f}")
        print(f"    Pred accuracy:       {last.get('prediction_accuracy',0):.1f}%")
        print(f"    Pred attempts:       {last.get('prediction_attempts',0)}")
        print(f"    Pred hits:           {last.get('total_hits',0)}")
        print(f"    Pred misses:         {last.get('total_misses',0)}")
        markov = last.get("markov", {})
        if markov:
            print(f"    Markov transitions:  {markov.get('total_transitions',0)}")
            print(f"    Markov source nodes: {markov.get('n_source_anchors',0)}")
            print(f"    Markov pairs:        {markov.get('n_transition_pairs',0)}")
            print(f"    Markov sparsity:     {markov.get('sparsity',0):.4f}")
            print(f"    Markov has prior:    {markov.get('has_prior',False)}")
    else:
        print(f"  ANCHOR SYSTEM: no snapshots")

    # Cache snapshots (last)
    csnap = d.get("cache_snapshots", [])
    if csnap:
        last_c = csnap[-1]
        print(f"  DYNAMIC CACHE (final snapshot):")
        print(f"    Size:                {last_c.get('size',0)} / {last_c.get('capacity',0)}")
        print(f"    Fill rate:           {last_c.get('fill_rate',0):.1f}%")
        print(f"    Avg weight:          {last_c.get('avg_weight',0):.2f}")


# ============================================================
# Print all variants for each corpus
# ============================================================

for corpus in ["nfcorpus", "scifact", "trec-covid"]:
    print(f"\n{'#'*80}")
    print(f"# {corpus.upper()}")
    print(f"{'#'*80}")
    for variant in ["cloud_only", "parallel_hybrid", "full_hybrid", "reactive_cache", "t1_plus_cloud"]:
        label = f"{corpus} / {variant}"
        print_summary(corpus, variant, label)
