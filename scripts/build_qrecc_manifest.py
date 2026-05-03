"""
Build QReCC session manifest for anchor validation.

Strategy:
- Use QReCC conversations as session-ordered queries
- Use Truth_rewrite as query text (context-independent)
- Use Truth_answer as document text (proxy for passage content)
- Use Truth_passages as relevance judgments
- Build session manifest compatible with our benchmark runner

Based on: QReCC [Anantha et al., 2021] — session-ordered conversational QA
Check: Using answer text as document proxy vs full passage corpus
"""

import json
import hashlib
import os
from collections import defaultdict

DATA_DIR = r"C:\Users\makar\new_vdb_testing\data\qrecc"
OUTPUT_DIR = r"C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc"

def make_doc_id(passage_url: str) -> str:
    """Convert QReCC passage URL to a clean document ID."""
    # e.g. "http://web.archive.org/web/.../https://en.wikipedia.org/wiki/Van_Halen_p13"
    # -> "QReCC-wiki-Van_Halen-p13"
    # Extract the meaningful part after the last /
    parts = passage_url.rstrip('/').split('/')
    last = parts[-1] if parts else passage_url
    # Remove _pN suffix and re-add as -pN
    if '_p' in last:
        base, pnum = last.rsplit('_p', 1)
        clean = f"QReCC-{base}-p{pnum}"
    else:
        clean = f"QReCC-{last}"
    # Hash to ensure valid Qdrant point ID (must be uint64 or UUID)
    # Use first 16 hex chars of SHA256 as int
    h = hashlib.sha256(clean.encode()).hexdigest()[:16]
    return f"doc-{h}"


def build_session_manifest():
    """Build session manifest from QReCC training data."""
    turns_path = os.path.join(DATA_DIR, "scai-qrecc21-training-turns.json")
    gt_path = os.path.join(DATA_DIR, "scai-qrecc21-training-ground-truth.json")

    turns = json.load(open(turns_path, encoding='utf-8'))
    gt = json.load(open(gt_path, encoding='utf-8'))

    # Build lookup: (Conversation_no, Turn_no) -> ground truth
    gt_lookup = {}
    for entry in gt:
        key = (entry['Conversation_no'], entry['Turn_no'])
        gt_lookup[key] = entry

    # Group turns by conversation
    conversations = defaultdict(list)
    for turn in turns:
        conversations[turn['Conversation_no']].append(turn)

    # Build documents from ground truth passages
    # Each unique passage becomes a document with answer text as content
    documents = {}  # doc_id -> {id, text, metadata}
    doc_id_map = {}  # passage_url -> doc_id

    # First pass: collect all unique passages and their answer text
    passage_answers = {}  # passage_url -> answer text (best available)
    for entry in gt:
        for purl in entry.get('Truth_passages', []):
            if purl not in passage_answers:
                passage_answers[purl] = entry.get('Truth_answer', '')

    # Create document entries
    for purl, answer_text in passage_answers.items():
        doc_id = make_doc_id(purl)
        doc_id_map[purl] = doc_id
        documents[doc_id] = {
            "id": doc_id,
            "text": answer_text if answer_text else f"Passage from {purl}",
            "metadata": {
                "source": "qrecc",
                "passage_url": purl,
                "modality": "text"
            }
        }

    print(f"Total documents from passages: {len(documents)}")

    # Build session manifest entries
    manifest_entries = []
    session_stats = defaultdict(int)

    for conv_id in sorted(conversations.keys()):
        conv_turns = sorted(conversations[conv_id], key=lambda x: x['Turn_no'])

        # Only include conversations with >= 2 turns (need session structure)
        if len(conv_turns) < 2:
            continue

        session_id = f"qrecc_conv_{conv_id:05d}"

        for turn_idx, turn in enumerate(conv_turns):
            key = (turn['Conversation_no'], turn['Turn_no'])
            gt_entry = gt_lookup.get(key, {})

            # Use Truth_rewrite if available, else original Question
            query_text = gt_entry.get('Truth_rewrite', turn.get('Question', ''))
            if not query_text:
                query_text = turn.get('Question', '')

            # Get expected document IDs from Truth_passages
            expected_ids = []
            for purl in gt_entry.get('Truth_passages', []):
                did = doc_id_map.get(purl)
                if did:
                    expected_ids.append(did)

            # Get context (previous turns in conversation)
            context = turn.get('Context', [])
            if isinstance(context, str):
                context = [context]

            entry = {
                "query_id": f"QReCC-{conv_id}-{turn['Turn_no']}",
                "payload": query_text,
                "modality": "text",
                "expected_ids": expected_ids,
                "query_type": "session",
                "metadata": {
                    "dataset": "QReCC",
                    "session_id": session_id,
                    "turn_id": turn['Turn_no'],
                    "total_turns": len(conv_turns),
                    "order_index": turn_idx,
                    "conversation_source": turn.get('Conversation_source', ''),
                    "original_question": turn.get('Question', ''),
                    "context": context[:3],  # Keep last 3 context turns
                    "has_ground_truth": len(expected_ids) > 0
                }
            }
            manifest_entries.append(entry)

        session_stats[len(conv_turns)] += 1

    print(f"\nSession statistics:")
    for turns_count in sorted(session_stats.keys()):
        print(f"  {turns_count}-turn conversations: {session_stats[turns_count]}")

    print(f"\nTotal manifest entries: {len(manifest_entries)}")
    print(f"Entries with ground truth: {sum(1 for e in manifest_entries if e['metadata']['has_ground_truth'])}")

    # Write manifest
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manifest_path = os.path.join(OUTPUT_DIR, "session_manifest.jsonl")
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry) + '\n')
    print(f"\nWrote manifest to {manifest_path}")

    # Write documents
    docs_path = os.path.join(OUTPUT_DIR, "documents.jsonl")
    with open(docs_path, 'w', encoding='utf-8') as f:
        for doc in documents.values():
            f.write(json.dumps(doc) + '\n')
    print(f"Wrote {len(documents)} documents to {docs_path}")

    # Write session summary
    sessions = defaultdict(list)
    for entry in manifest_entries:
        sessions[entry['metadata']['session_id']].append(entry)

    summary = {
        "total_conversations": len(sessions),
        "total_turns": len(manifest_entries),
        "turns_with_ground_truth": sum(1 for e in manifest_entries if e['metadata']['has_ground_truth']),
        "total_documents": len(documents),
        "avg_turns_per_conversation": len(manifest_entries) / len(sessions) if sessions else 0,
        "source_distribution": dict(session_stats)
    }
    summary_path = os.path.join(OUTPUT_DIR, "summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote summary to {summary_path}")

    return manifest_entries, documents


if __name__ == "__main__":
    manifest, docs = build_session_manifest()