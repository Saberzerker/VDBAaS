import json

with open(r'C:\Users\makar\new_vdb_testing\benchmark\workloads\beir\nfcorpus\corpus.jsonl', 'r', encoding='utf-8') as f:
    line = f.readline().strip()
    rec = json.loads(line)
    print(f"Keys: {list(rec.keys())}")
    doc_id = rec.get('doc_id', rec.get('_id', '?'))
    print(f"First doc_id: {doc_id}")
    text = rec.get('text', '')
    print(f"Text preview: {text[:100]}")
    
    # Count total
    count = 1
    for line in f:
        count += 1
    print(f"Total docs: {count}")