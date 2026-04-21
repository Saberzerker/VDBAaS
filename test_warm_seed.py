"""Quick test: does warm-seed fire on Q1?"""
import logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')

from benchmark.benchmark_config import BenchmarkConfig
from src.local_vdb import LocalVDB
from src.cloud_client import QdrantCloudClient
from src.semantic_cache import SemanticClusterCache
from src.anchor_system import AnchorSystem
from src.metrics import MetricsTracker
from src.hybrid_router import HybridRouter
from benchmark.data_loader import DataLoader

cfg = BenchmarkConfig()
loader = DataLoader()

cloud = QdrantCloudClient(
    url=cfg.QDRANT_URL,
    api_key=cfg.QDRANT_API_KEY,
    collection_name="hybrid_vdb_beir_trec_covid",
    dimension=768,
)

local = LocalVDB()
cache = SemanticClusterCache()
anchors = AnchorSystem()
metrics = MetricsTracker()

router = HybridRouter(
    local_vdb=local,
    cloud_vdb=cloud,
    semantic_cache=cache,
    anchor_system=anchors,
    metrics=metrics,
    prefetch_enabled=False,
    routing_mode="parallel_hybrid",
)

q_text = "what is the origin of COVID-19"
q_vec = loader.embed_query(q_text)
print(f"Before Q1: query_count={router.query_count}, warm_seeded={router._warm_seeded}")

result = router.search(q_vec, "1", q_text, k=10)

print(f"After Q1: query_count={router.query_count}, warm_seeded={router._warm_seeded}")
print(f"Tier 2 size: {local.get_dynamic_count()}")
print(f"Bandit fill: {router._bandit.current_fill()}")
print(f"Source: {result.get('source')}")
print(f"Warm seeded count: {result.get('warm_seeded', 'NOT SET')}")
print(f"Bandit stats: {router._bandit.get_stats()}")
