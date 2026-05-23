"""Test eviction loop in isolation."""
import sys
sys.path.insert(0, ".")
from src.storage_engine import StorageEngine
from src.config import Config
import numpy as np
import os

config = Config()
config.DYNAMIC_LAYER_CAPACITY = 10
config.BASE_LAYER_PATH = "data/workloads/cast2020/permanent"
config.DYNAMIC_LAYER_PATH = "C:/Users/makar/AppData/Local/Temp/opencode/test_dyn"

os.makedirs("C:/Users/makar/AppData/Local/Temp/opencode/test_dyn", exist_ok=True)

se = StorageEngine(config)
print(f"Initial: count={se._count_dynamic()}, capacity={se.dynamic_capacity}")

# Admit 15 vectors (5 over capacity)
for i in range(15):
    vec = np.random.randn(768).astype("float32")
    vec = vec / np.linalg.norm(vec)
    diag = se.admit_dynamic(vec, f"test_{i}", {"source": "test", "weight": 1.0, "anchor_id": None})
    admitted = diag.get("cache_admitted_count", 0)
    evicted = diag.get("cache_evicted_count", 0)
    failed = diag.get("cache_insert_failed_count", 0)
    dup = diag.get("cache_duplicate_skip_count", 0)
    count = se._count_dynamic()
    if i >= 8:
        print(f"  Admit {i}: admitted={admitted}, evicted={evicted}, failed={failed}, dup={dup}, count={count}")

print(f"After 15 admits: count={se._count_dynamic()}, capacity={se.dynamic_capacity}")
print(f"deleted_ids: {len(se.deleted_ids)}")
