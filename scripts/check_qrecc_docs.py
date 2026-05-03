import json

docs = [json.loads(l) for l in open(r'C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc\documents.jsonl', encoding='utf-8')]
lens = [len(d['text'].split()) for d in docs]
print(f'Document count: {len(docs)}')
print(f'Avg words: {sum(lens)/len(lens):.1f}')
print(f'Min words: {min(lens)}, Max words: {max(lens)}')
print(f'Median words: {sorted(lens)[len(lens)//2]}')
empty = sum(1 for l in lens if l == 0)
short = sum(1 for l in lens if l < 5)
print(f'Empty docs: {empty}, Short (<5 words): {short}')

# Show samples
for d in docs[:3]:
    did = d['id'][:20]
    txt = d['text'][:120]
    print(f'  [{did}...] {txt}...')

# Show a short doc
short_docs = [d for d in docs if len(d['text'].split()) < 5 and len(d['text'].split()) > 0]
if short_docs:
    d = short_docs[0]
    print(f'\nShort doc sample: [{d["id"][:20]}...] "{d["text"]}"')

# Show a good doc
good_docs = [d for d in docs if 20 < len(d['text'].split()) < 50]
if good_docs:
    d = good_docs[0]
    print(f'Good doc sample: [{d["id"][:20]}...] "{d["text"][:150]}"')