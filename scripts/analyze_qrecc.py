import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\data\qrecc\scai-qrecc21-training-turns.json', encoding='utf-8'))
print(f'Total turns: {len(data)}')
convos = set(d['Conversation_no'] for d in data)
print(f'Unique conversations: {len(convos)}')
sources = set(d.get('Conversation_source', '') for d in data)
print(f'Sources: {sources}')

turns_per_convo = {}
for d in data:
    turns_per_convo.setdefault(d['Conversation_no'], []).append(d['Turn_no'])
lens = [len(v) for v in turns_per_convo.values()]
print(f'Turns per conversation: min={min(lens)}, max={max(lens)}, mean={sum(lens)/len(lens):.1f}')

# Show first turn
print(f'Sample turn keys: {list(data[0].keys())}')
cno = data[0]['Conversation_no']
tno = data[0]['Turn_no']
q = data[0]['Question'][:80]
rw = data[0].get('Rewrite', data[0].get('Truth_rewrite', ''))[:80]
src = data[0].get('Conversation_source', '')
print(f'Sample: conv={cno}, turn={tno}, q={q}...')
print(f'Rewrite: {rw}...')
print(f'Source: {src}')

# Check passage IDs
has_passages = sum(1 for d in data if d.get('Truth_passages') or d.get('Passages'))
print(f'Turns with passage IDs: {has_passages}/{len(data)}')

# Check by source
from collections import Counter
source_counts = Counter(d.get('Conversation_source', 'unknown') for d in data)
print(f'By source: {dict(source_counts)}')

# Average turns per conversation by source
from collections import defaultdict
source_turns = defaultdict(list)
for d in data:
    source_turns[d.get('Conversation_source', 'unknown')].append(d['Conversation_no'])
for src, convos_list in source_turns.items():
    n_convos = len(set(convos_list))
    n_turns = len(convos_list)
    print(f'  {src}: {n_convos} conversations, {n_turns} turns, avg {n_turns/n_convos:.1f} turns/convo')