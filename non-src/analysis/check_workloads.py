"""Check workload sizes and session structure."""
import json
from pathlib import Path

base = Path("benchmark/workloads")

for f in sorted(base.rglob("session_manifest*.jsonl")):
    lines = sum(1 for _ in open(f))
    first = json.loads(open(f).readline())
    has_session = "session_id" in (first.get("metadata") or {})
    sessions = set()
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            meta = d.get("metadata") or {}
            sid = meta.get("session_id")
            if sid:
                sessions.add(sid)
    rel = f.relative_to(base)
    print(f"{rel}: {lines} queries, session_id={has_session}, sessions={len(sessions)}")

for f in sorted(base.rglob("metadata.json")):
    d = json.loads(f.read_text())
    corpus = d.get("corpus_size", d.get("num_documents", "N/A"))
    rel = f.relative_to(base)
    print(f"{rel}: corpus={corpus}")