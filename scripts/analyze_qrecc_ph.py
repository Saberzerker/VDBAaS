import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\parallel_hybrid\results.json'))

# Check anchor snapshots over time
snapshots = data.get('anchor_snapshots', [])
if snapshots:
    print(f'Anchor snapshots: {len(snapshots)}')
    first = snapshots[0]
    last = snapshots[-1]
    print(f'\nFirst snapshot (query {first["query_num"]}):')
    for k, v in first.items():
        print(f'  {k}: {v}')
    print(f'\nLast snapshot (query {last["query_num"]}):')
    for k, v in last.items():
        print(f'  {k}: {v}')

    # Track anchor count over time
    print('\nAnchor count progression:')
    for snap in snapshots[::5]:  # Every 5th snapshot
        print(f'  Query {snap["query_num"]}: {snap["total_anchors"]} anchors, types={snap.get("anchor_types", {})}')
else:
    print('No anchor snapshots')

# Check cache snapshots
cache_snaps = data.get('cache_snapshots', [])
if cache_snaps:
    print(f'\nCache snapshots: {len(cache_snaps)}')
    first_c = cache_snaps[0]
    last_c = cache_snaps[-1]
    print(f'First cache (query {first_c.get("query_num", "?")}): size={first_c.get("current_size", 0)}, capacity={first_c.get("capacity", 0)}')
    print(f'Last cache (query {last_c.get("query_num", "?")}): size={last_c.get("current_size", 0)}, capacity={last_c.get("capacity", 0)}')

# Check per-query source distribution over turns
per_query = data.get('per_query', [])
turn_sources = {}
for row in per_query:
    turn = row.get('metadata', {}).get('turn_id', 0)
    if turn not in turn_sources:
        turn_sources[turn] = {}
    src = row.get('source', 'unknown')
    turn_sources[turn][src] = turn_sources[turn].get(src, 0) + 1

print('\nSource distribution by turn:')
for turn in sorted(turn_sources.keys())[:10]:
    total = sum(turn_sources[turn].values())
    local = turn_sources[turn].get('tier1_permanent', 0) + turn_sources[turn].get('tier2_dynamic', 0)
    cloud = turn_sources[turn].get('tier3_cloud', 0)
    print(f'  Turn {turn}: local={local}/{total} ({local/total*100:.1f}%), cloud={cloud}/{total}')