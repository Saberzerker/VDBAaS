import json, os

base = r'C:\Users\makar\new_vdb_testing\benchmark\results\validation'

# Check original cloud_only format
rpath = os.path.join(base, 'qrecc_cloud_only', 'results.json')
with open(rpath) as f:
    d = json.load(f)
print('ORIGINAL cloud_only:')
print('  Top-level keys:', list(d.keys()))
s = d.get('summary', {})
print('  Summary keys:', list(s.keys())[:20])
pq = d.get('per_query', [])
print('  Per-query count:', len(pq))

# Check quick format
rpath2 = os.path.join(base, 'qrecc_cloud_only_quick', 'results.json')
with open(rpath2) as f:
    d2 = json.load(f)
print()
print('QUICK cloud_only:')
print('  Top-level keys:', list(d2.keys()))
s2 = d2.get('summary', {})
print('  Summary keys:', list(s2.keys())[:20])
pq2 = d2.get('per_query', [])
print('  Per-query count:', len(pq2))

# Check gate086 format
rpath3 = os.path.join(base, 'qrecc_cloud_only_gate086', 'results.json')
with open(rpath3) as f:
    d3 = json.load(f)
print()
print('GATE086 cloud_only:')
print('  Top-level keys:', list(d3.keys()))
s3 = d3.get('summary', {})
print('  Summary keys:', list(s3.keys())[:20])
pq3 = d3.get('per_query', [])
print('  Per-query count:', len(pq3))

# Check if there are gate086 dirs for other variants
print()
print('All dirs with gate086:')
for d in os.listdir(base):
    if 'gate' in d.lower() or '086' in d:
        print(f'  {d}')