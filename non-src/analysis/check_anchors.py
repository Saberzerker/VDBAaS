import json, os

base = r'C:\Users\makar\new_vdb_testing\benchmark\results\multipass'

for variant in ['reactive_cache', 'full_hybrid', 'parallel_hybrid']:
    for p in [1, 2, 3]:
        dirname = f'qrecc_{variant}_p{p}_quick'
        rpath = os.path.join(base, dirname, 'results.json')
        if not os.path.exists(rpath):
            continue
        with open(rpath) as f:
            d = json.load(f)
        anchors = d.get('anchor_snapshots', [])
        if anchors:
            final = anchors[-1]
            total = final.get('total_anchors', 0)
            types = final.get('anchor_types', {})
            avg_str = final.get('avg_strength', 0)
            max_str = final.get('max_strength', 0)
            pred_acc = final.get('prediction_accuracy', 0)
            markov = final.get('markov', {})
            n_trans = markov.get('total_transitions', 0)
            n_pairs = markov.get('n_transition_pairs', 0)
            sparsity = markov.get('sparsity', 0)
            print(f'{variant} P{p}: anchors={total}, types={types}, avg_str={avg_str:.2f}, max_str={max_str:.2f}, pred_acc={pred_acc:.1f}%, transitions={n_trans:.0f}, pairs={n_pairs}, sparsity={sparsity:.2f}')
        else:
            print(f'{variant} P{p}: NO anchor snapshots')

    # Also show anchor evolution across passes
    print()
    # First anchor snapshot vs last for P1
    dirname = f'qrecc_{variant}_p1_quick'
    rpath = os.path.join(base, dirname, 'results.json')
    if os.path.exists(rpath):
        with open(rpath) as f:
            d = json.load(f)
        anchors = d.get('anchor_snapshots', [])
        if len(anchors) >= 2:
            first = anchors[0]
            last = anchors[-1]
            print(f'  {variant} P1 evolution: anchors {first.get("total_anchors",0)} -> {last.get("total_anchors",0)}, strength {first.get("avg_strength",0):.2f} -> {last.get("avg_strength",0):.2f}')