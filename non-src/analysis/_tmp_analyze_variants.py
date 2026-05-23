import json

fh = json.load(open("benchmark/results/qrecc/full/full_hybrid/results.json"))
rc = json.load(open("benchmark/results/qrecc/full/reactive_cache/results.json"))

cnt = 0
for f, r in zip(fh["per_query"], rc["per_query"]):
    fid = f.get("ids", [])
    rid = r.get("ids", [])
    if fid and rid and fid == rid:
        cnt += 1
print(f"{cnt} of {len(fh['per_query'])} have identical result IDs")

# Check where sources differ
for f, r in zip(fh["per_query"], rc["per_query"]):
    if f["source"] != r["source"]:
        print(f"  Q{f['query_num']:4d} fh={f['source']:20s} rc={r['source']:20s}")

# Check how many queries where BOTH go to cloud vs BOTH serve local
both_cloud = sum(1 for f, r in zip(fh["per_query"], rc["per_query"]) if f["source"] == "tier3_cloud" and r["source"] == "tier3_cloud")
both_local = sum(1 for f, r in zip(fh["per_query"], rc["per_query"]) if f["source"] != "tier3_cloud" and r["source"] != "tier3_cloud")
print(f"\nBoth cloud: {both_cloud}, Both local: {both_local}")

# Check gate_signal distributions
fh_gate_served = [f.get("gate_signal", 0) for f in fh["per_query"] if f.get("served_locally")]
fh_gate_cloud = [f.get("gate_signal", 0) for f in fh["per_query"] if f.get("source") == "tier3_cloud"]
print(f"\nfull_hybrid gate_signal: local mean={sum(fh_gate_served)/max(len(fh_gate_served),1):.4f}, cloud mean={sum(fh_gate_cloud)/max(len(fh_gate_cloud),1):.4f}")

rc_gate_served = [r.get("gate_signal", 0) for r in rc["per_query"] if r.get("served_locally")]
rc_gate_cloud = [r.get("gate_signal", 0) for r in rc["per_query"] if r.get("source") == "tier3_cloud"]
print(f"reactive_cache gate_signal: local mean={sum(rc_gate_served)/max(len(rc_gate_served),1):.4f}, cloud mean={sum(rc_gate_cloud)/max(len(rc_gate_cloud),1):.4f}")
