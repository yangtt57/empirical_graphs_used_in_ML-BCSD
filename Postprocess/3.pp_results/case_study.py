import json
import networkx as nx
import matplotlib.pyplot as plt
import os
import re
from pathlib import Path

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[2])
).expanduser()
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()
PDG_DIR = (
    DATA_ROOT
    / "DBs"
    / "Dataset-1"
    / "features"
    / "testing"
    / "pdg_pcode_Dataset-1_testing"
)

if os.environ.get("MLBCSD_ALLOW_HISTORICAL_CASE_STUDY") != "1":
    raise RuntimeError(
        "The retained case-study inputs are x86-gcc-5-Os/x86-clang-9-Os, "
        "while camera-ready Figure 7 is labelled O0/O3. Set "
        "MLBCSD_ALLOW_HISTORICAL_CASE_STUDY=1 only to audit the historical source."
    )

# ==========================================
# 1. Prepare data
# ==========================================
with (PDG_DIR / "x86-gcc-5-Os_z3.json").open('r') as f:
    pdg_data_source_b = json.load(f)['IDBs/Dataset-1/z3/x86-gcc-5-Os_z3.i64']['0x8301946']

with (PDG_DIR / "x86-clang-9-Os_z3.json").open('r') as f:
    pdg_data_source_a = json.load(f)['IDBs/Dataset-1/z3/x86-clang-9-Os_z3.i64']['0x83ba574']



# ==========================================
# 2. Draw with NetworkX
# ==========================================

import json
import networkx as nx
import matplotlib.pyplot as plt
import re
from collections import deque

# ==========================================
# Hierarchical layout helper
# ==========================================

def hierarchical_layout(G):
    """
    Custom hierarchical layout for program dependence graphs
    Layer nodes from entry points
    """
    # Find entry nodes (in-degree 0)
    entry_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]
    if not entry_nodes:
        # If none (cycles), use smallest node id
        entry_nodes = [min(G.nodes())]

    # BFS layer assignment
    levels = {}
    visited = set()
    queue = deque([(node, 0) for node in entry_nodes])

    while queue:
        node, level = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        # Max layer when multiple paths
        levels[node] = max(levels.get(node, -1), level)

        # Enqueue successors
        for neighbor in G.successors(node):
            if neighbor not in visited:
                queue.append((neighbor, level + 1))

    # Assign layers to unreachable nodes
    for node in G.nodes():
        if node not in levels:
            levels[node] = max(levels.values()) + 1 if levels else 0

    # Group nodes by layer
    layer_nodes = {}
    for node, level in levels.items():
        layer_nodes.setdefault(level, []).append(node)

    # Compute coordinates
    pos = {}
    for level, nodes in sorted(layer_nodes.items()):
        # Sort nodes within layer by id
        nodes_sorted = sorted(nodes)
        n_nodes = len(nodes_sorted)

        for i, node in enumerate(nodes_sorted):
            # Even horizontal spacing within layer
            x = (i - (n_nodes - 1) / 2) * 3
            # Vertical: deeper layer -> smaller y
            y = -level * 4
            pos[node] = (x, y)

    return pos

# ==========================================
# Main draw function
# ==========================================
def draw_pdg_networkx(pdg_data, output_filename="pdg_visualization_nx.pdf", layout='hierarchical'):
    nodes = pdg_data['PDG']['nodes']
    nverbs = pdg_data['PDG']['nverbs']
    edges = pdg_data['PDG']['edges']

    G = nx.DiGraph()
    for node_id in nodes:
        G.add_node(node_id)

    control_edges = []
    data_edges = []
    for src, dst, edge_type in edges:
        G.add_edge(src, dst, edge_type=edge_type)
        if edge_type == 1:
            control_edges.append((src, dst))
        elif edge_type == 2:
            data_edges.append((src, dst))

    # Smaller figure, bigger labels
    plt.figure(figsize=(14, 10))

    if layout == 'hierarchical':
        pos = hierarchical_layout(G)
    elif layout == 'kamada_kawai':
        pos = nx.kamada_kawai_layout(G)
    elif layout == 'circular':
        pos = nx.circular_layout(G)
    elif layout == 'spectral':
        pos = nx.spectral_layout(G)
    else:
        pos = nx.spring_layout(G, k=3, iterations=100, seed=42)

    # Labels: numbers only
    labels = {node_id: str(node_id) for node_id in G.nodes()}

    # Node colors: Entry/CBRANCH = control color; others = blue (data nodes)
    control_color = '#D1E7DD'  # Entry color
    data_color = '#CFE2FF'     # Blue for data nodes
    node_colors = []
    for node_id in G.nodes():
        full_verb = nverbs.get(str(node_id), "")
        if full_verb == 'Entry' or 'CBRANCH' in full_verb:
            node_colors.append(control_color)
        else:
            node_colors.append(data_color)

    nx.draw_networkx_nodes(
        G, pos, node_color=node_colors, node_size=800, alpha=0.9,
        edgecolors='black', linewidths=1.5
    )

    nx.draw_networkx_edges(
        G, pos, edgelist=control_edges, edge_color='#D9534F', style='dashed',
        width=2, arrows=True, arrowsize=20, arrowstyle='->',
        connectionstyle='arc3,rad=0.1', alpha=0.7
    )

    nx.draw_networkx_edges(
        G, pos, edgelist=data_edges, edge_color='#0275D8', style='solid',
        width=1.5, arrows=True, arrowsize=20, arrowstyle='->',
        connectionstyle='arc3,rad=0.1', alpha=0.7
    )

    # Bigger label font, numbers only
    nx.draw_networkx_labels(G, pos, labels, font_size=16, font_weight='bold')

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#D9534F', linestyle='dashed', lw=2, label='Control Dependency'),
        Line2D([0], [0], color='#0275D8', linestyle='solid', lw=2, label='Data Dependency'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=control_color, markersize=10, label='Control Node (Entry/CBRANCH)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=data_color, markersize=10, label='Data Node'),
    ]
    # plt.legend(handles=legend_elements, loc='upper right', fontsize=12)

    # plt.title(f"Program Dependence Graph (PDG) - {layout.capitalize()} Layout", fontsize=16, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Graph saved as {output_filename}")

# ==========================================
# Example usage
# ==========================================

# Hierarchical layout (recommended)
draw_pdg_networkx(pdg_data_source_b, layout='hierarchical')

# Other layouts
# draw_pdg_networkx(pdg_data_source, layout='spring')
# draw_pdg_networkx(pdg_data_source, layout='kamada_kawai')
# draw_pdg_networkx(pdg_data_source, layout='circular')
# draw_pdg_networkx(pdg_data_source, layout='spectral')
