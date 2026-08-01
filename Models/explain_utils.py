import numpy as np
import torch
import torch.nn as nn

class SiameseModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self,
                x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                **kwargs):

        edge_weight_a = kwargs.get('edge_weight_a', None)
        edge_weight_b = kwargs.get('edge_weight_b', None)
        node_weight_a = kwargs.get('node_weight_a', None)
        node_weight_b = kwargs.get('node_weight_b', None)

        z_a = self.model(x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                        edge_weight=edge_weight_a, node_weight=node_weight_a)

        z_b = self.model(x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                        edge_weight=edge_weight_b, node_weight=node_weight_b)

        return z_a, z_b


def _align_feats_to_adjacency(row, col, data, n_row, f):
    """Make dense node features row-aligned with sparse adjacency.

    This mirrors GraphFactoryBase._align_feats_to_adjacency for the
    explanation path. Some OPC pickles store features as [seq_len, n_nodes];
    without this normalization, GIN can see node embeddings whose final
    dimension is the node count instead of the hidden size during subgraph
    evaluation.
    """
    if not isinstance(f, np.ndarray):
        f = f.toarray()
    if f.ndim == 1:
        f = np.expand_dims(f, axis=1)
    elif f.ndim == 0:
        f = np.asarray([[f.item()]])

    n_graph = int(n_row)
    nr, nc = f.shape
    if nr != n_graph and nc == n_graph and nr <= 4096:
        f = np.ascontiguousarray(f.T)
        nr, nc = f.shape

    if nr < n_graph:
        pad = np.zeros((n_graph - nr, nc), dtype=f.dtype)
        f = np.vstack([f, pad])
    elif nr > n_graph:
        f = f[:n_graph]

    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    data = np.asarray(data)
    valid = (row >= 0) & (col >= 0) & (row < n_graph) & (col < n_graph)
    if not np.all(valid):
        row, col, data = row[valid], col[valid], data[valid]

    return row, col, data, f


def process_graph(graphs, features):
    from_idx = []
    to_idx = []
    node_features = []
    graph_idx = []
    attr = []

    n_total_nodes = 0
    for i, d in enumerate(zip(graphs, features)):
        g, f = d[0], d[1]
        # g: ([row_indexs], [col_indexs], [data], n_rows, n_cols)
        # f: scipy sparse matrix / np array
        row, col, data, n_row, n_col = g
        row, col, data, f = _align_feats_to_adjacency(
            row, col, data, n_row, f)
        n_nodes = f.shape[0]

        # shift the node indices for the edges
        from_idx.append(row + n_total_nodes)
        to_idx.append(col + n_total_nodes)
        attr.append(data)
        node_features.append(f)
        graph_idx.append(np.ones(n_nodes, dtype=np.int32) * i)

        n_total_nodes += n_nodes
    if node_features[0].dtype.kind == 'f':
        node_features = np.concatenate(node_features, axis=0)
    else:
        node_features = np.concatenate(node_features, axis=0, dtype=np.int32)
    from_idx = np.concatenate(from_idx, axis=0)
    to_idx = np.concatenate(to_idx, axis=0)
    graph_idx = np.concatenate(graph_idx, axis=0)
    attr = np.concatenate(attr, axis=0)

    batch_size = len(graphs)

    node_features = torch.tensor(node_features)
    edge_feat = torch.tensor(attr - 1, dtype=torch.int)
    graph_idx = torch.tensor(graph_idx, dtype=torch.long)
    edge_index = torch.from_numpy(
        np.stack((from_idx, to_idx), axis=0)).to(dtype=torch.long)
    return node_features, edge_index, edge_feat, graph_idx, batch_size


def node_only_inputs(inputs):
    """Keep node features and graph ids while dropping all original edges."""
    node_feat, edge_index, edge_feat, graph_idx, batch_size = inputs
    return [
        node_feat,
        edge_index[:, :0],
        edge_feat[:0],
        graph_idx,
        batch_size,
    ]


def build_pruned_subgraph(inputs, edge_mask, node_prune_mode="keep_all"):
    """Build subgraph inputs from a retained-edge mask.

    node_prune_mode:
      - keep_all: keep all original nodes and only prune edges.
      - drop_isolated: keep only nodes touched by at least one retained edge.
    """
    node_feat, edge_index, edge_feat, graph_idx, batch_size = inputs
    if node_prune_mode not in {"keep_all", "drop_isolated"}:
        raise ValueError(f"Unknown node_prune_mode: {node_prune_mode}")

    sub_edge_index = edge_index[:, edge_mask]
    sub_edge_feat = edge_feat[edge_mask]

    if node_prune_mode == "keep_all":
        return [
            node_feat,
            sub_edge_index,
            sub_edge_feat,
            graph_idx,
            batch_size,
        ]

    if sub_edge_index.numel() == 0:
        empty_nodes = node_feat[:0]
        empty_graph_idx = graph_idx[:0] if graph_idx is not None else None
        return [
            empty_nodes,
            sub_edge_index,
            sub_edge_feat,
            empty_graph_idx,
            batch_size,
        ]

    kept_nodes = torch.unique(sub_edge_index)
    node_map = torch.full(
        (int(edge_index.max().item()) + 1,),
        -1,
        dtype=torch.long,
        device=edge_index.device,
    )
    node_map[kept_nodes] = torch.arange(
        kept_nodes.numel(),
        dtype=torch.long,
        device=edge_index.device,
    )
    sub_graph_idx = graph_idx[kept_nodes] if graph_idx is not None else None
    return [
        node_feat[kept_nodes],
        node_map[sub_edge_index],
        sub_edge_feat,
        sub_graph_idx,
        batch_size,
    ]
