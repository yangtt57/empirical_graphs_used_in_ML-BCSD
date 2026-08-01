import json
import os
import pickle
import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
from pathlib import Path

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[2])
).expanduser()
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()
RESULTS_ROOT = Path(
    os.environ.get("MLBCSD_RESULTS_ROOT", CODE_ROOT / "Outputs")
).expanduser()

# ==========================================
# 1. Layout (unchanged)
# ==========================================
def hierarchical_layout(G):
    """ Custom hierarchical layout """
    entry_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]
    if not entry_nodes and len(G) > 0: entry_nodes = [min(G.nodes())]

    levels = {}
    visited = set()
    queue = deque([(node, 0) for node in entry_nodes])

    while queue:
        node, level = queue.popleft()
        if node in visited: continue
        visited.add(node)
        levels[node] = max(levels.get(node, -1), level)
        for neighbor in G.successors(node):
            if neighbor not in visited:
                queue.append((neighbor, level + 1))

    for node in G.nodes():
        if node not in levels:
            levels[node] = max(levels.values()) + 1 if levels else 0

    layer_nodes = {}
    for node, level in levels.items():
        layer_nodes.setdefault(level, []).append(node)

    pos = {}
    for level, nodes in sorted(layer_nodes.items()):
        nodes_sorted = sorted(nodes)
        n_nodes = len(nodes_sorted)
        for i, node in enumerate(nodes_sorted):
            x = (i - (n_nodes - 1) / 2) * 3
            y = -level * 4
            pos[node] = (x, y)
    return pos

# ==========================================
# 2. Color helpers
# ==========================================
def get_original_node_color(node_id, nverbs):
    """ Base node color (control vs data) """
    node_str = str(node_id)
    full_verb = nverbs.get(node_str, "")
    if full_verb == 'Entry' or 'CBRANCH' in full_verb:
        return '#D1E7DD'  # light green (control)
    else:
        return '#CFE2FF'  # light blue (data)

# ==========================================
# 3. Highlight-mode visualization
# ==========================================
def visualize_with_highlight(graph_name, pdg_data, mask_tensor, output_prefix, top_percent=0.4, strategy='loose'):
    """
    Args:
        strategy: 'loose' (highlight nodes on kept edges) or 'strict' (highlight only nodes with all incident edges kept)
    """
    # 1. Prepare data
    raw_nodes = pdg_data['PDG']['nodes']
    raw_edges = pdg_data['PDG']['edges']
    nverbs = pdg_data['PDG']['nverbs']

    # Validate/truncate mask length
    num_edges = len(raw_edges)
    if len(mask_tensor) != num_edges:
        min_len = min(len(mask_tensor), num_edges)
        mask_tensor = mask_tensor[:min_len]
        raw_edges = raw_edges[:min_len]

    # 2. Select highlighted edges
    num_keep = int(num_edges * top_percent)
    mask_values = mask_tensor.tolist()
    sorted_indices = np.argsort(mask_values)
    kept_edge_indices = set(sorted_indices[-num_keep:]) # indices of kept edges

    print(f"[{graph_name}] Strategy: {strategy} | Highlights: {num_keep}/{num_edges} edges")

    # 3. Select highlighted nodes
    highlighted_nodes = set()
    node_incident_map = {n: [] for n in raw_nodes}
    for idx, (u, v, _) in enumerate(raw_edges):
        if u in node_incident_map: node_incident_map[u].append(idx)
        if v in node_incident_map: node_incident_map[v].append(idx)

    if strategy == 'loose':
        for idx in kept_edge_indices:
            u, v, _ = raw_edges[idx]
            highlighted_nodes.add(u)
            highlighted_nodes.add(v)
    elif strategy == 'strict':
        for node in raw_nodes:
            incident_indices = node_incident_map.get(node, [])
            if not incident_indices: continue
            is_perfect = True
            for idx in incident_indices:
                if idx not in kept_edge_indices:
                    is_perfect = False
                    break
            if is_perfect:
                highlighted_nodes.add(node)

    # 4. Build NetworkX graph
    G = nx.DiGraph()
    G.add_nodes_from(raw_nodes)
    for idx, (u, v, t) in enumerate(raw_edges):
        G.add_edge(u, v, edge_type=t, original_index=idx)

    # 5. Draw settings
    plt.figure(figsize=(14, 10))
    pos = hierarchical_layout(G)

    # --- A. Edges: background gray layer ---
    # Darker gray edges, alpha 0.6, arrows
    gray_edges = []
    for u, v, d in G.edges(data=True):
        if d['original_index'] not in kept_edge_indices:
            gray_edges.append((u, v))

    nx.draw_networkx_edges(G, pos, edgelist=gray_edges,
                           edge_color='#999999',  # <--- darker gray (was E0E0E0)
                           width=1.0,
                           style='solid',         # use dotted style if preferred
                           arrows=True,           # <--- show arrows
                           arrowstyle='-|>',      # arrow style
                           arrowsize=10,          # <--- smaller arrows
                           alpha=0.6)             # <--- higher alpha (was 0.5)

    # --- B. Edges: highlighted colored layer ---
    control_edges = []
    data_edges = []
    for u, v, d in G.edges(data=True):
        if d['original_index'] in kept_edge_indices:
            if d['edge_type'] == 1:
                control_edges.append((u, v))
            elif d['edge_type'] == 2:
                data_edges.append((u, v))

    # Control (red dashed) - keep vivid
    nx.draw_networkx_edges(G, pos, edgelist=control_edges,
                           edge_color='#D9534F', style='dashed', width=2.5,
                           arrows=True, arrowsize=22, connectionstyle='arc3,rad=0.1',
                           alpha=1.0) # fully opaque

    # Data (blue solid) - keep vivid
    nx.draw_networkx_edges(G, pos, edgelist=data_edges,
                           edge_color='#0275D8', style='solid', width=2.0,
                           arrows=True, arrowsize=22, connectionstyle='arc3,rad=0.1',
                           alpha=1.0)

    # --- C. Draw nodes ---
    node_color_list = []
    node_border_list = []

    for node in G.nodes():
        if node in highlighted_nodes:
            node_color_list.append(get_original_node_color(node, nverbs))
            node_border_list.append('black')
        else:
            # Slightly darker background nodes
            node_color_list.append('#E8E8E8') # slightly darker gray-white
            node_border_list.append('#B0B0B0') # darker border

    nx.draw_networkx_nodes(G, pos,
                           node_color=node_color_list,
                           edgecolors=node_border_list,
                           node_size=800,
                           linewidths=1.5)

    # --- D. Labels ---
    labels = {n: str(n) for n in G.nodes()}
    high_labels = {n: str(n) for n in G.nodes() if n in highlighted_nodes}
    gray_labels = {n: str(n) for n in G.nodes() if n not in highlighted_nodes}

    nx.draw_networkx_labels(G, pos, labels=high_labels, font_color='black', font_weight='bold', font_size=12)
    # Darker label color on background nodes
    nx.draw_networkx_labels(G, pos, labels=gray_labels, font_color='#666666', font_size=10)

    # --- Title & Save ---
    title_text = f"{graph_name} - Highlight Top {top_percent*100:.0f}% Edges\nStrategy: {strategy.capitalize()}"
    # plt.title(title_text, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()

    filename = f"{output_prefix}_{strategy}_highlight_v2.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"Saved visualization: {filename}")
# ==========================================
# 4. Main entry
# ==========================================
if __name__ == "__main__":
    if os.environ.get("MLBCSD_ALLOW_HISTORICAL_CASE_STUDY") != "1":
        raise SystemExit(
            "The retained case-study inputs are x86-gcc-5-Os/x86-clang-9-Os, "
            "while camera-ready Figure 7 is labelled O0/O3. Set "
            "MLBCSD_ALLOW_HISTORICAL_CASE_STUDY=1 only to audit the historical source."
        )
    # Paths
    pdg_dir = DATA_ROOT / "DBs/Dataset-1/features/testing/pdg_pcode_Dataset-1_testing"
    JSON_PATH_A = pdg_dir / "x86-clang-9-Os_z3.json"
    JSON_PATH_B = pdg_dir / "x86-gcc-5-Os_z3.json"
    PKL_PATH = (
        RESULTS_ROOT
        / "EXPs/pdg-opcxxx/Output-pdg-opcxxx-ggnn/explanations/explanation_summary.pkl"
    )

    KEY_A = '0x83ba574'
    KEY_B = '0x8301946'
    SAMPLE_IDX = 67

    # Load data
    print("Loading data...")
    with open(PKL_PATH, 'rb') as f:
        pkl_data = pickle.load(f)

    sample_data = pkl_data[SAMPLE_IDX]
    if isinstance(sample_data, tuple): sample_data = sample_data[1]

    mask_a = sample_data['masks']['mask_a']
    mask_b = sample_data['masks']['mask_b']

    with open(JSON_PATH_A, 'r') as f:
        pdg_a = json.load(f)['IDBs/Dataset-1/z3/x86-clang-9-Os_z3.i64'][KEY_A]

    with open(JSON_PATH_B, 'r') as f:
        pdg_b = json.load(f)['IDBs/Dataset-1/z3/x86-gcc-5-Os_z3.i64'][KEY_B]

    # Render four figures
    # Graph A - Loose
    visualize_with_highlight("Graph_A", pdg_a, mask_a, f"pdg_graph_a_mask", strategy='loose')
    # Graph A - Strict
    # visualize_with_highlight("Graph_A", pdg_a, mask_a, f"vis_{SAMPLE_IDX}_A", strategy='strict')

    # Graph B - Loose
    visualize_with_highlight("Graph_B", pdg_b, mask_b, f"pdg_graph_b_mask", strategy='loose')
    # Graph B - Strict
    # visualize_with_highlight("Graph_B", pdg_b, mask_b, f"vis_{SAMPLE_IDX}_B", strategy='strict')
