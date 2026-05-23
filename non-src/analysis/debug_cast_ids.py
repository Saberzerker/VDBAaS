"""Debug CAsT 2020 cloud vs manifest ID alignment."""
import json
from src.cloud_client import QdrantCloudClient
from src.config import config

# Check manifest expected IDs
with open("benchmark/workloads/cast2020/session_manifest_filtered.jsonl", "r") as f:
    lines = [json.loads(l) for l in f if l.strip()]

# Show first few expected IDs
for q in lines[:5]:
    eid = q["expected_ids"][:3]
    print(f"qid={q['query_id']}, expected_ids={eid}...")

# Check cloud collection IDs
client = QdrantCloudClient(
    url=config.CLOUD_URL,
    api_key=config.CLOUD_API_KEY,
    collection_name="hybrid_vdb_cast2020",
    dimension=config.VECTOR_DIMENSION,
)

# Scroll a few points
raw = client.client.scroll(
    collection_name="hybrid_vdb_cast2020", limit=5, with_payload=True
)
for pt in raw[0]:
    doc_id = pt.payload.get("doc_id") if pt.payload else None
    print(f"cloud_id={pt.id}, type={type(pt.id).__name__}, doc_id={doc_id}")

# Also check corpus IDs
with open("benchmark/workloads/cast2020/corpus.jsonl", "r") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        rec = json.loads(line.strip())
        did = rec.get("doc_id") or rec.get("_id")
        print(f"corpus_id={did}")
