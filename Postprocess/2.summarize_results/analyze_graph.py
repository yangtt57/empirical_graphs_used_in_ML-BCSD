import pandas as pd
import pickle
import os
from tqdm import tqdm

def analyze_graph_statistics(csv_path, pkl_path, idb_column='idb_path', fva_column='fva'):
    """
    Compute average node and edge counts from CSV and pickle

    Args:
        csv_path: CSV path with idb_path and fva columns
        pkl_path: pickle path with graph data
        idb_column: CSV column for IDB path
        fva_column: CSV column for function address

    Returns:
        dict: statistics summary
    """
    # Load CSV
    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Total functions: {len(df)}")

    # Load pickle
    print(f"Loading pickle: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    # Accumulators
    node_counts = []
    edge_counts = []
    not_found = []

    # Iterate CSV rows
    print("Computing statistics...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        idb_path = row[idb_column]
        fva = row[fva_column]

        # Ensure fva has 0x prefix
        if not str(fva).startswith('0x'):
            fva = hex(int(fva)) if isinstance(fva, (int, float)) else f"0x{fva}"
        else:
            fva = str(fva)

        # Lookup graph data
        try:
            graph_data = data[idb_path][fva]['graph']

            # edges: len(graph[0])
            num_edges = len(graph_data[0])

            # nodes: graph[3]
            num_nodes = graph_data[3]

            node_counts.append(num_nodes)
            edge_counts.append(num_edges)

        except KeyError as e:
            not_found.append((idb_path, fva, str(e)))

    # Aggregate stats
    results = {
        'total_functions': len(df),
        'found_functions': len(node_counts),
        'not_found_functions': len(not_found),
        'avg_nodes': sum(node_counts) / len(node_counts) if node_counts else 0,
        'avg_edges': sum(edge_counts) / len(edge_counts) if edge_counts else 0,
        'max_nodes': max(node_counts) if node_counts else 0,
        'min_nodes': min(node_counts) if node_counts else 0,
        'max_edges': max(edge_counts) if edge_counts else 0,
        'min_edges': min(edge_counts) if edge_counts else 0,
        'node_counts': node_counts,
        'edge_counts': edge_counts,
        'not_found': not_found
    }

    # Print summary
    print("\n" + "=" * 60)
    print("Statistics:")
    print("=" * 60)
    print(f"Total functions:   {results['total_functions']}")
    print(f"Found:             {results['found_functions']}")
    print(f"Not found:         {results['not_found_functions']}")
    print(f"Avg nodes:         {results['avg_nodes']:.2f}")
    print(f"Avg edges:         {results['avg_edges']:.2f}")
    print(f"Node range:        [{results['min_nodes']}, {results['max_nodes']}]")
    print(f"Edge range:        [{results['min_edges']}, {results['max_edges']}]")
    print("=" * 60)

    if not_found:
        print(f"\nFirst 10 missing functions:")
        for i, (idb, fva, err) in enumerate(not_found[:10]):
            print(f"  {i+1}. {idb} - {fva} (Error: {err})")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Analyze graph node and edge count statistics')
    parser.add_argument('csv_path', help='CSV file path')
    parser.add_argument('pkl_path', help='Pickle file path')
    parser.add_argument('--idb-column', default='idb_path', help='IDB path column')
    parser.add_argument('--fva-column', default='fva', help='Function address column')
    parser.add_argument('-o', '--output', help='Save per-function stats to CSV')

    args = parser.parse_args()

    results = analyze_graph_statistics(
        args.csv_path,
        args.pkl_path,
        args.idb_column,
        args.fva_column
    )

    # Optional detailed CSV output
    if args.output:
        import numpy as np
        stats_df = pd.DataFrame({
            'num_nodes': results['node_counts'],
            'num_edges': results['edge_counts']
        })
        stats_df.to_csv(args.output, index=False)
        print(f"\nDetailed stats saved to: {args.output}")


if __name__ == "__main__":
    main()