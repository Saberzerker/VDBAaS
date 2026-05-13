"""Build paper ablation tables from all benchmark results."""
import json, glob, re, os

beir_rows = []
for d in sorted(glob.glob('benchmark/results/*_gate*_post')):
    name = os.path.basename(d).replace('_post', '')
    gate_match = re.search(r'gate(\d+)', name)
    if not gate_match:
        continue
    gate = int(gate_match.group(1)) / 100.0
    r = json.load(open(d + '/results.json'))
    s = r['summary']
    c = r['config']
    variant = c.get('variant', '?')
    mf = c.get('manifest_file', '')
    if 'nfcorpus' in mf: ds = 'NFCorpus'
    elif 'scifact' in mf: ds = 'SciFact'
    elif 'trec-covid' in mf: ds = 'TREC-COVID'
    else: ds = '?'
    beir_rows.append({
        'dataset': ds, 'variant': variant, 'gate': gate,
        'ndcg': round(s['mean_ndcg_at_k'], 4),
        'mrr': round(s['mean_mrr_at_k'], 4),
        'recall': round(s['mean_recall_at_k'], 4),
        'local_pct': round(s['local_hit_rate'] * 100, 1),
        'latency_ms': round(s['avg_latency'], 1),
    })

for d in sorted(glob.glob('benchmark/results/pre_step7/baselines/*/results.json')):
    r = json.load(open(d))
    s = r['summary']
    c = r['config']
    variant = c.get('variant', '?')
    mf = c.get('manifest_file', '')
    if 'nfcorpus' in mf: ds = 'NFCorpus'
    elif 'scifact' in mf: ds = 'SciFact'
    elif 'trec-covid' in mf: ds = 'TREC-COVID'
    elif 'qrecc' in mf: ds = 'QReCC'
    else: ds = '?'
    beir_rows.append({
        'dataset': ds, 'variant': variant, 'gate': '-',
        'ndcg': round(s['mean_ndcg_at_k'], 4),
        'mrr': round(s['mean_mrr_at_k'], 4),
        'recall': round(s['mean_recall_at_k'], 4),
        'local_pct': round(s['local_hit_rate'] * 100, 1),
        'latency_ms': round(s['avg_latency'], 1),
    })

qrecc_rows = []
for label, path in [('cloud_only', 'benchmark/results/qrecc_cloud_only_final'),
                    ('local_full', 'benchmark/results/qrecc_local_full_final')]:
    r = json.load(open(path + '/results.json'))
    s = r['summary']
    qrecc_rows.append({
        'variant': label, 'pass': '-', 'gate': '-',
        'ndcg': round(s['mean_ndcg_at_k'], 4),
        'mrr': round(s['mean_mrr_at_k'], 4),
        'recall': round(s['mean_recall_at_k'], 4),
        'local_pct': round(s['local_hit_rate'] * 100, 1),
        'latency_ms': round(s['avg_latency'], 1),
        'anchors': '-', 'cache_size': '-',
    })

for d in sorted(glob.glob('benchmark/results/pre_step7/baselines/qrecc_*/results.json')):
    r = json.load(open(d))
    s = r['summary']
    c = r['config']
    qrecc_rows.append({
        'variant': c.get('variant', '?'), 'pass': '1', 'gate': '-',
        'ndcg': round(s['mean_ndcg_at_k'], 4),
        'mrr': round(s['mean_mrr_at_k'], 4),
        'recall': round(s['mean_recall_at_k'], 4),
        'local_pct': round(s['local_hit_rate'] * 100, 1),
        'latency_ms': round(s['avg_latency'], 1),
        'anchors': '-', 'cache_size': '-',
    })

for label, path in [('reactive_cache', 'benchmark/results/qrecc_reactive_cache_final'),
                    ('parallel_hybrid', 'benchmark/results/qrecc_parallel_hybrid_final'),
                    ('full_hybrid', 'benchmark/results/qrecc_full_hybrid_final')]:
    r = json.load(open(path + '/multipass_results.json'))
    for p in r['passes']:
        qrecc_rows.append({
            'variant': label, 'pass': p['pass'], 'gate': r['config']['gate_threshold'],
            'ndcg': round(p['nDCG@5'], 4),
            'mrr': round(p['MRR@5'], 4),
            'recall': round(p['Recall@5'], 4),
            'local_pct': round(p['local_hit_pct'], 1),
            'latency_ms': round(p['avg_latency_ms'], 1),
            'anchors': p['anchors_total'],
            'cache_size': p['cache_size'],
        })

output = {'beir_ablation': beir_rows, 'qrecc_multipass_ablation': qrecc_rows}
with open('benchmark/results/paper_ablation_tables.json', 'w') as f:
    json.dump(output, f, indent=2)

print(f'BEIR ablation: {len(beir_rows)} rows')
print(f'QReCC ablation: {len(qrecc_rows)} rows')

# Print tables
print('\n' + '=' * 95)
print('TABLE 1: BEIR ABLATION (static retrieval, 3 datasets x 3 variants x 5 gates)')
print('=' * 95)
hdr = f'{"Dataset":>12} {"Variant":>18} {"Gate":>5} {"nDCG@5":>8} {"MRR@5":>8} {"Recall":>8} {"Local%":>8} {"Lat(ms)":>9}'
print(hdr)
print('-' * len(hdr))
for row in sorted(beir_rows, key=lambda x: (x['dataset'], str(x['variant']), str(x['gate']))):
    g = str(row['gate'])
    print(f'{row["dataset"]:>12} {row["variant"]:>18} {g:>5} {row["ndcg"]:>8.4f} {row["mrr"]:>8.4f} {row["recall"]:>8.4f} {row["local_pct"]:>7.1f}% {row["latency_ms"]:>8.1f}')

print('\n' + '=' * 95)
print('TABLE 2: QReCC MULTI-PASS ABLATION (session retrieval, gate=0.86)')
print('=' * 95)
hdr2 = f'{"Variant":>18} {"Pass":>5} {"nDCG@5":>8} {"MRR@5":>8} {"Recall":>8} {"Local%":>8} {"Lat(ms)":>9} {"Anchors":>8} {"Cache":>6}'
print(hdr2)
print('-' * len(hdr2))
for row in qrecc_rows:
    a = str(row['anchors'])
    c = str(row['cache_size'])
    print(f'{row["variant"]:>18} {str(row["pass"]):>5} {row["ndcg"]:>8.4f} {row["mrr"]:>8.4f} {row["recall"]:>8.4f} {row["local_pct"]:>7.1f}% {row["latency_ms"]:>8.1f} {a:>8} {c:>6}')
