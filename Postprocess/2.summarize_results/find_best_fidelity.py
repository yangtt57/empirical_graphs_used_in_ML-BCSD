import pickle
import numpy as np
import sys

def find_best_samples(pkl_path, threshold='0.30', top_k=10):
    """
    Find samples with best fidelity at a given threshold
    Also consider original similarity and graph size

    Args:
        pkl_path: input pkl path
        threshold: mask threshold
        top_k: return top-k samples
    """
    print(f"Loading data from {pkl_path}...")

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded {len(data)} samples.")

    candidates = []

    for sample in data:
        sample_data = sample

        # Basic fields
        pair_id = sample_data['pair_id']
        original_sim = sample_data['original_similarity']

        # Graph size
        num_nodes_a = sample_data['graph_a']['graph'][3]
        num_nodes_b = sample_data['graph_b']['graph'][3]
        num_edges_a = len(sample_data['graph_a']['graph'][0])
        num_edges_b = len(sample_data['graph_b']['graph'][0])
        avg_nodes = (num_nodes_a + num_nodes_b) / 2
        avg_edges = (num_edges_a + num_edges_b) / 2

        # threshold_stats
        threshold_stats = sample_data.get('threshold_stats', {})

        if threshold in threshold_stats:
            subgraph_sim = threshold_stats[threshold]['subgraph_similarity']
            print(pair_id, subgraph_sim)
            # if pair_id == 67:
            #     print(threshold_stats[threshold], original_sim)
            #     exit()
            # Skip invalid subgraph similarity
            if subgraph_sim < 0:
                continue

            # fidelity = subgraph_sim / original_sim
            if original_sim > 0:
                fidelity = subgraph_sim / original_sim
            else:
                continue

            # Store candidate
            candidates.append({
                'pair_id': pair_id,
                'fidelity': fidelity,
                'original_sim': original_sim,
                'subgraph_sim': subgraph_sim,
                'avg_nodes': avg_nodes,
                'avg_edges': avg_edges,
                'num_nodes_a': num_nodes_a,
                'num_nodes_b': num_nodes_b,
                'num_edges_a': num_edges_a,
                'num_edges_b': num_edges_b,
            })

    print(f"\nFound {len(candidates)} valid samples at threshold {threshold}")

    if len(candidates) == 0:
        print("No valid samples found!")
        return

    # Prepare for ranking
    candidates_array = np.array(candidates)

    # Normalize each metric to [0, 1]
    fidelities = np.array([c['fidelity'] for c in candidates])
    original_sims = np.array([c['original_sim'] for c in candidates])
    avg_nodes_list = np.array([c['avg_nodes'] for c in candidates])
    avg_edges_list = np.array([c['avg_edges'] for c in candidates])

    # Normalize (min-max normalization)
    norm_fidelity = (fidelities - fidelities.min()) / (fidelities.max() - fidelities.min() + 1e-8)
    norm_orig_sim = (original_sims - original_sims.min()) / (original_sims.max() - original_sims.min() + 1e-8)

    # Normalize graph size (smaller is better, so invert)
    norm_nodes = 1 - (avg_nodes_list - avg_nodes_list.min()) / (avg_nodes_list.max() - avg_nodes_list.min() + 1e-8)
    norm_edges = 1 - (avg_edges_list - avg_edges_list.min()) / (avg_edges_list.max() - avg_edges_list.min() + 1e-8)

    # Combined score (tunable weights)
    # Weight fidelity highest, then original similarity, then graph size
    scores = (
        norm_fidelity * 0.5 +      # fidelity 50%
        norm_orig_sim * 0.3 +      # original sim 30%
        norm_nodes * 0.1 +         # nodes 10%
        norm_edges * 0.1           # edges 10%
    )

    # Sort
    top_indices = np.argsort(scores)[-top_k:][::-1]

    # print(f"\n{'='*80}")
    # print(f"Top {top_k} samples at threshold {threshold}:")
    # print(f"{'='*80}")
    # print(f"{'Rank':<6} {'PairID':<10} {'Fidelity':<12} {'OrigSim':<12} {'SubSim':<12} {'AvgNodes':<10} {'AvgEdges':<10} {'Score':<10}")
    # print(f"{'-'*80}")

    # for rank, idx in enumerate(top_indices, 1):
    #     c = candidates[idx]
    #     print(f"{rank:<6} {c['pair_id']:<10} {c['fidelity']:<12.4f} {c['original_sim']:<12.4f} "
    #           f"{c['subgraph_sim']:<12.4f} {c['avg_nodes']:<10.1f} {c['avg_edges']:<10.1f} {scores[idx]:<10.4f}")

    # # Details
    # print(f"\n{'='*80}")
    # print("Detailed Information for Top Samples:")
    # print(f"{'='*80}")

    # for rank, idx in enumerate(top_indices, 1):
    #     c = candidates[idx]
    #     print(f"\nRank {rank}: Pair ID = {c['pair_id']}")
    #     print(f"  Fidelity: {c['fidelity']:.4f}")
    #     print(f"  Original Similarity: {c['original_sim']:.4f}")
    #     print(f"  Subgraph Similarity: {c['subgraph_sim']:.4f}")
    #     print(f"  Graph A: {c['num_nodes_a']} nodes, {c['num_edges_a']} edges")
    #     print(f"  Graph B: {c['num_nodes_b']} nodes, {c['num_edges_b']} edges")
    #     print(f"  Score: {scores[idx]:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python find_best_fidelity.py <input_pkl> [threshold] [top_k]")
        print("Example: python find_best_fidelity.py explanation_summary.pkl 0.30 10")
        sys.exit(1)

    INPUT_FILE = sys.argv[1]
    THRESHOLD = sys.argv[2] if len(sys.argv) > 2 else '0.30'
    TOP_K = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    find_best_samples(INPUT_FILE, THRESHOLD, TOP_K)