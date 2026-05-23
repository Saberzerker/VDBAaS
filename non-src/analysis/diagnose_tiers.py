"""Diagnostic: check T1/T2 state after CAsT benchmark."""
import sys
sys.path.insert(0, ".")

from src.config import Config
from src.local_vdb import LocalVDB
from benchmark.workload_utils import derive_local_data_dirs, resolve_workload_dir
from pathlib import Path
import pickle
import numpy as np

wd = resolve_workload_dir(manifest_file="benchmark/workloads/cast2020/session_manifest_filtered.jsonl")
perm_dir, dyn_dir = derive_local_data_dirs(wd)

config = Config()
config.BASE_LAYER_PATH = str(perm_dir)
config.DYNAMIC_LAYER_PATH = str(dyn_dir)
config.PERMANENT_LAYER_CAPACITY = max(10, int(3037 * 0.01))  # 1% = 30
config.DYNAMIC_LAYER_CAPACITY = max(50, int(3037 * 0.05))    # 5% = 151

vdb = LocalVDB(config)

# T1 diagnostics
t1_count = vdb.get_permanent_count()
t1_ids = set(vdb.storage.permanent_metadata.keys())
print(f"=== T1 (Permanent) ===")
print(f"  FAISS ntotal: {t1_count}")
print(f"  Metadata IDs: {len(t1_ids)}")
print(f"  First 5 IDs: {list(t1_ids)[:5]}")

# T2 diagnostics
t2_count = vdb.get_dynamic_count()
t2_faiss = vdb.storage.dynamic_index.ntotal
t2_ids_list = vdb.storage.dynamic_ids
t2_ids_set = set(vdb.storage.dynamic_metadata.keys())
t2_deleted = vdb.storage.deleted_ids
t2_capacity = vdb.storage.dynamic_capacity
print(f"\n=== T2 (Dynamic) ===")
print(f"  _count_dynamic(): {t2_count}")
print(f"  FAISS ntotal: {t2_faiss}")
print(f"  dynamic_ids list: {len(t2_ids_list)}")
print(f"  dynamic_metadata keys: {len(t2_ids_set)}")
print(f"  deleted_ids: {len(t2_deleted)}")
print(f"  capacity: {t2_capacity}")
print(f"  OVER CAPACITY: {t2_count > t2_capacity} ({t2_count}/{t2_capacity})")
print(f"  First 5 IDs: {t2_ids_list[:5]}")

# Overlap check
overlap = t1_ids & t2_ids_set
print(f"\n=== T1/T2 Overlap ===")
print(f"  Shared IDs: {len(overlap)}")
if overlap:
    print(f"  Overlap IDs: {list(overlap)[:10]}")

# Check if any T2 IDs are actually T1 vectors in FAISS
# Search T1 for each T2 ID
t2_in_t1_search = 0
sample_t2_ids = list(t2_ids_set)[:20]
for vid in sample_t2_ids:
    if vid in t1_ids:
        t2_in_t1_search += 1
print(f"  T2 IDs also in T1 metadata (sample of {len(sample_t2_ids)}): {t2_in_t1_search}")

# Check dynamic stats
stats = vdb.get_dynamic_stats()
print(f"\n=== Dynamic Stats ===")
for k, v in stats.items():
    print(f"  {k}: {v}")

# Check if T1 partitions grew
print(f"\n=== T1 Partitions ===")
for i, p in enumerate(vdb.storage.permanent_partitions):
    print(f"  Partition {i}: ntotal={p['index'].ntotal}, file={p.get('file', '?')}")
