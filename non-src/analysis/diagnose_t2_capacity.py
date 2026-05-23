"""Check T2 metadata and capacity enforcement."""
import sys
sys.path.insert(0, ".")
from src.config import Config
from src.local_vdb import LocalVDB
from benchmark.workload_utils import derive_local_data_dirs, resolve_workload_dir

wd = resolve_workload_dir(manifest_file="benchmark/workloads/cast2020/session_manifest_filtered.jsonl")
perm_dir, dyn_dir = derive_local_data_dirs(wd)

config = Config()
config.BASE_LAYER_PATH = str(perm_dir)
config.DYNAMIC_LAYER_PATH = str(dyn_dir)
config.PERMANENT_LAYER_CAPACITY = max(10, int(3037 * 0.01))
config.DYNAMIC_LAYER_CAPACITY = max(50, int(3037 * 0.05))

vdb = LocalVDB(config)

# Check T2 metadata for anchor_id
meta = vdb.storage.dynamic_metadata
has_anchor = sum(1 for v in meta.values() if v.get("anchor_id") is not None)
no_anchor = sum(1 for v in meta.values() if v.get("anchor_id") is None)
print(f"T2 metadata: {len(meta)} entries")
print(f"  has anchor_id: {has_anchor}")
print(f"  no anchor_id: {no_anchor}")

# Show a few entries
for vid, m in list(meta.items())[:5]:
    aid = m.get("anchor_id")
    w = m.get("weight")
    s = m.get("source")
    print(f"  {vid}: anchor_id={aid}, weight={w}, source={s}")

# Capacity check
print(f"\nhas_dynamic_space(1): {vdb.storage.has_dynamic_space(1)}")
print(f"_count_dynamic(): {vdb.storage._count_dynamic()}")
print(f"capacity: {vdb.storage.dynamic_capacity}")
print(f"is_dynamic_full: {vdb.storage.is_dynamic_full()}")

# Now test: what happens when we try to admit one more vector?
import numpy as np
test_vec = np.random.randn(768).astype("float32")
test_vec = test_vec / np.linalg.norm(test_vec)
diag = vdb.storage.admit_dynamic(test_vec, "TEST_PROBE_VEC", {"source": "test"}, neighborhood_threshold=None)
print(f"\nAdmit test vector result: {diag}")
print(f"After admit: _count_dynamic()={vdb.storage._count_dynamic()}, deleted_ids={len(vdb.storage.deleted_ids)}")
