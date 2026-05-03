import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\data\qrecc\scai-qrecc21-training-ground-truth.json', encoding='utf-8'))
has_passages = sum(1 for d in data if d.get('Truth_passages'))
total_passages = sum(len(d.get('Truth_passages', [])) for d in data)
unique_passages = set()
for d in data:
    for p in d.get('Truth_passages', []):
        unique_passages.add(p)
print(f'Entries with passages: {has_passages}/{len(data)}')
print(f'Total passage references: {total_passages}')
print(f'Unique passages: {len(unique_passages)}')

# Show entry with passages
for d in data:
    if d.get('Truth_passages'):
        cno = d['Conversation_no']
        tno = d['Turn_no']
        rw = d['Truth_rewrite'][:100]
        ps = d['Truth_passages'][:3]
        ans = d['Truth_answer'][:100]
        print(f'Conv {cno} Turn {tno}:')
        print(f'  Rewrite: {rw}')
        print(f'  Passages: {ps}')
        print(f'  Answer: {ans}')
        break

# Show a full conversation
conv_id = 1
conv_turns = [d for d in data if d['Conversation_no'] == conv_id]
conv_turns.sort(key=lambda x: x['Turn_no'])
print(f'\n--- Conversation {conv_id} ({len(conv_turns)} turns) ---')
for t in conv_turns[:5]:
    rw = t.get('Truth_rewrite', '')[:80]
    np = len(t.get('Truth_passages', []))
    print(f'  Turn {t["Turn_no"]}: {rw}... ({np} passages)')