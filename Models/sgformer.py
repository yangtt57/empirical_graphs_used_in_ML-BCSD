##############################################################################
# SGFormer
#
# Adapted from qitianwu/SGFormer to this repository's graph-embedding
# interface.
#
#  * Transformer branch: kernel-based full-attention (Q (KᵀV) form, with
#    global Frobenius normalization on Q/K). The reference operates on a
#    single graph; we apply attention per-graph in a packed batch to avoid
#    cross-graph leakage. Only the attention call needs per-graph slicing —
#    the surrounding linear / LayerNorm / dropout layers are batch-wise and
#    are kept on the full tensor for efficiency.
#  * GNN branch: symmetric-normalised GraphConv. The reference is node-only,
#    but this repo provides rich edge attributes; we project them into the
#    message space and add into the source-node messages (GINE-style),
#    instead of pre-mixing them into node features as a one-shot hack.
##############################################################################

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import degree

from mlp import reset_subnet


def _maybe_compile(fn, **kwargs):
    """Wrap *fn* with ``torch.compile`` when available (PyTorch ≥ 2.0).

    Compiled kernels are cached in GPU memory — a deliberate space-for-time
    trade.  Falls back to the original function on older PyTorch.
    """
    if hasattr(torch, "compile"):
        return torch.compile(fn, **kwargs)
    return fn


# ---------------------------------------------------------------------------
#  Core attention operator (block-diagonal per-graph, fully vectorized)
# ---------------------------------------------------------------------------

def full_attention_conv(
    qs: Tensor,
    ks: Tensor,
    vs: Tensor,
    graph_idx: Tensor,
    batch_size: int,
) -> Tensor:
    """SGFormer kernel attention (Q (Kᵀ V) form) over a packed batch.

    The reference implementation runs on a single graph; in a packed batch
    we need block-diagonal attention so nodes in different graphs do not
    interact. Naively this would force a Python loop over graphs (one
    attention per graph), which dominates wall-clock time for BCSD
    workloads with dozens of small graphs per step.

    The kernel form makes vectorization straightforward: every per-graph
    sum (KᵀV, sum(K), node count, Frobenius norm) is a segment-sum keyed
    by ``graph_idx`` — a single ``index_add_`` does the whole batch in
    one launch. The result is bit-equivalent to the per-graph loop but
    avoids per-graph kernel-launch / sync overhead.

    This version fuses the original 5 ``index_add_`` calls into 2 to
    reduce CUDA kernel-launch overhead (the dominant cost for small/
    medium batch sizes). The extra memory for the stacked intermediates
    is negligible.
    """
    H, M, D = ks.shape[1], ks.shape[2], vs.shape[2]
    N = qs.size(0)

    # ------------------------------------------------------------------
    #  Fused segment-sum #1: three per‑graph scalars in one kernel launch
    #    col 0  →  Σ qs²     (Frobenius norm numerator)
    #    col 1  →  Σ ks²     (Frobenius norm numerator)
    #    col 2  →  |g|        (node count)
    # ------------------------------------------------------------------
    qs_sq = qs.pow(2).sum(dim=(1, 2))                                        # [N]
    ks_sq = ks.pow(2).sum(dim=(1, 2))                                        # [N]
    stacked_scalars = torch.stack(
        [qs_sq, ks_sq, qs.new_ones(N)], dim=-1
    )                                                                        # [N, 3]
    scalar_sums = qs.new_zeros(batch_size, 3)
    scalar_sums.index_add_(0, graph_idx, stacked_scalars)

    qs_norm = (
        scalar_sums[:, 0].sqrt().clamp_min(1e-12)[graph_idx].view(-1, 1, 1)
    )
    ks_norm = (
        scalar_sums[:, 1].sqrt().clamp_min(1e-12)[graph_idx].view(-1, 1, 1)
    )
    Ng_per_node = scalar_sums[:, 2][graph_idx].view(-1, 1, 1)               # [N, 1, 1]

    qs = qs / qs_norm
    ks = ks / ks_norm

    # ------------------------------------------------------------------
    #  Fused segment-sum #2: KᵀV and ΣK in one kernel launch
    #    last dim  [0:D)  →  KV   = Σ_{l∈g} k[l] ⊗ v[l]   (outer product)
    #    last dim  [D]    →  Ksum = Σ_{l∈g} k[l]
    # ------------------------------------------------------------------
    kv_per_node = ks.unsqueeze(-1) * vs.unsqueeze(-2)                        # [N, H, M, D]
    ks_uns = ks.unsqueeze(-1)                                                # [N, H, M, 1]
    stacked_state = torch.cat([kv_per_node, ks_uns], dim=-1)                 # [N, H, M, D+1]

    state_sums = qs.new_zeros(batch_size, H, M, D + 1)
    state_sums.index_add_(0, graph_idx, stacked_state)

    KV = state_sums[:, :, :, :D]                                             # [B, H, M, D]
    Ksum = state_sums[:, :, :, D]                                            # [B, H, M]

    # Numerator   Q (KᵀV) + |g| · V , broadcast KV/Ksum back to per-node.
    KV_per_node = KV[graph_idx]                                              # [N, H, M, D]
    Ksum_per_node = Ksum[graph_idx]                                          # [N, H, M]
    attention_num = torch.einsum(
        "nhm,nhmd->nhd", qs, KV_per_node
    ) + Ng_per_node * vs

    # Denominator Q · sum(K) + |g|
    attention_den = torch.einsum(
        "nhm,nhm->nh", qs, Ksum_per_node
    ).unsqueeze(-1) + Ng_per_node

    return attention_num / attention_den


# Compiled variant (cached kernels → faster repeated calls).
_full_attention_conv_compiled = _maybe_compile(
    full_attention_conv, mode="reduce-overhead"
)


# ---------------------------------------------------------------------------
#  Transformer branch
# ---------------------------------------------------------------------------

class TransConvLayer(nn.Module):
    """Single transformer layer with fused QKV projection.

    Instead of three separate ``nn.Linear`` layers for Q, K, V, a single
    fused projection is used (standard practice in efficient transformer
    implementations, e.g. ViT / BERT).  One large matmul reads the input
    once and is substantially faster on GPU than three smaller ones.
    """

    def __init__(self, in_channels: int, out_channels: int, num_heads: int, use_weight: bool = True):
        super().__init__()
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_weight = use_weight
        inner_dim = out_channels * num_heads
        # Fused QKV: output = [Q | K | V] concatenated along the last dim.
        n_splits = 3 if use_weight else 2
        self.Wqkv = nn.Linear(in_channels, inner_dim * n_splits)

    def reset_parameters(self):
        self.Wqkv.reset_parameters()

    def forward(
        self,
        query_input: Tensor,
        source_input: Tensor,
        graph_idx: Tensor,
        batch_size: int,
    ) -> Tensor:
        inner_dim = self.out_channels * self.num_heads
        if self.use_weight:
            qkv = self.Wqkv(query_input)                                     # [N, 3·H·C]
            q, k, v = qkv.split(inner_dim, dim=-1)
            v = v.reshape(-1, self.num_heads, self.out_channels)
        else:
            qk = self.Wqkv(query_input)                                      # [N, 2·H·C]
            q, k = qk.split(inner_dim, dim=-1)
            v = source_input.reshape(-1, 1, self.out_channels)
        q = q.reshape(-1, self.num_heads, self.out_channels)
        k = k.reshape(-1, self.num_heads, self.out_channels)
        return _full_attention_conv_compiled(
            q, k, v, graph_idx, batch_size
        ).mean(dim=1)


class TransConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 1,
        num_heads: int = 1,
        alpha: float = 0.5,
        dropout: float = 0.5,
        use_bn: bool = True,
        use_residual: bool = True,
        use_weight: bool = True,
        use_act: bool = False,
    ):
        super().__init__()
        self.fcs = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        self.convs = nn.ModuleList([
            TransConvLayer(hidden_channels, hidden_channels, num_heads, use_weight)
            for _ in range(num_layers)
        ])
        self.bns = nn.ModuleList([
            nn.LayerNorm(hidden_channels) for _ in range(num_layers + 1)
        ])
        self.dropout = dropout
        self.activation = F.relu
        self.use_bn = use_bn
        self.use_residual = use_residual
        self.alpha = alpha
        self.use_act = use_act

    def reset_parameters(self):
        reset_subnet(self.fcs)
        reset_subnet(self.convs)
        reset_subnet(self.bns)

    def forward(self, x: Tensor, graph_idx: Tensor, batch_size: int) -> Tensor:
        # Every layer is applied to the whole packed batch in a single call;
        # block-diagonal per-graph behavior is enforced inside the kernel
        # attention itself (see ``full_attention_conv``).
        layer_: List[Tensor] = []

        x = self.fcs[0](x)
        if self.use_bn:
            x = self.bns[0](x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        layer_.append(x)

        for idx, conv in enumerate(self.convs):
            x = conv(x, x, graph_idx, batch_size)
            if self.use_residual:
                x = self.alpha * x + (1 - self.alpha) * layer_[idx]
            if self.use_bn:
                x = self.bns[idx + 1](x)
            if self.use_act:
                x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_.append(x)
        return x


# ---------------------------------------------------------------------------
#  GNN branch  (matches reference GraphConv, with optional edge messages)
# ---------------------------------------------------------------------------

class GraphConvLayer(nn.Module):
    """Single symmetric-normalised graph convolution layer.

    Equivalent to the reference ``GraphConvLayer`` from SGFormer, with an
    optional pre-projected ``edge_msg`` term added to the source-node
    features before symmetric normalisation (GINE-style). ``index_add`` is
    used for the sparse matmul so that ``torch_sparse`` is not required.
    """

    def __init__(self, in_channels: int, out_channels: int, use_weight: bool = True, use_init: bool = False):
        super().__init__()
        self.use_init = use_init
        self.use_weight = use_weight
        in_channels_ = 2 * in_channels if self.use_init else in_channels
        self.W = nn.Linear(in_channels_, out_channels)

    def reset_parameters(self):
        self.W.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        x0: Tensor,
        edge_msg: Optional[Tensor] = None,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        N = x.shape[0]
        row, col = edge_index  # PyG convention: row=src, col=dst

        # symmetric normalisation D^{-1/2} A D^{-1/2} (in/out degrees coincide
        # for undirected graphs; this matches the reference).
        d = degree(col, N).float()
        d_norm_in = (1.0 / d[col]).sqrt()
        d_norm_out = (1.0 / d[row]).sqrt()
        value = d_norm_in * d_norm_out
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

        msg = x[row]
        if edge_msg is not None:
            msg = msg + edge_msg
        if edge_weight is not None:
            msg = msg * edge_weight.view(-1, 1)
        msg = msg * value.unsqueeze(-1)

        out = torch.zeros(N, x.size(1), device=x.device, dtype=x.dtype)
        out.index_add_(0, col, msg)
        x = out

        if self.use_init:
            x = torch.cat([x, x0], dim=1)
            x = self.W(x)
        elif self.use_weight:
            x = self.W(x)

        return x


class GraphConv(nn.Module):
    """GNN branch matching the reference SGFormer ``GraphConv``."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        use_bn: bool = True,
        use_residual: bool = True,
        use_weight: bool = True,
        use_init: bool = False,
        use_act: bool = True,
    ):
        super().__init__()
        self.fcs = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_channels)])
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GraphConvLayer(hidden_channels, hidden_channels, use_weight, use_init)
            )
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.dropout = dropout
        self.activation = F.relu
        self.use_bn = use_bn
        self.use_residual = use_residual
        self.use_act = use_act

    def reset_parameters(self):
        reset_subnet(self.fcs)
        reset_subnet(self.bns)
        reset_subnet(self.convs)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_msg: Optional[Tensor] = None,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        layer_: List[Tensor] = []

        x = self.fcs[0](x)
        if self.use_bn:
            x = self.bns[0](x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        layer_.append(x)

        for i, conv in enumerate(self.convs):
            x = conv(
                x,
                edge_index,
                layer_[0],
                edge_msg=edge_msg,
                edge_weight=edge_weight,
            )
            if self.use_bn:
                x = self.bns[i + 1](x)
            if self.use_act:
                x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_residual:
                x = x + layer_[-1]

        return x


# ---------------------------------------------------------------------------
#  Main model
# ---------------------------------------------------------------------------

class SGFormer(nn.Module):
    def __init__(
        self,
        encoder,
        aggr,
        n_node_feat_dim: int,
        n_edge_feat_dim: int,
        num_layers: int = 1,
        num_heads: int = 1,
        alpha: float = 0.5,
        dropout: float = 0.5,
        use_bn: bool = True,
        use_residual: bool = True,
        use_weight: bool = True,
        use_graph: bool = True,
        use_act: bool = False,
        graph_weight: float = 0.8,
        aggregate: str = "add",
        gnn_layers: int = 2,
        feat_type=None,
        use_compile: bool = True,
    ):
        super().__init__()
        if aggregate not in ("add", "cat"):
            raise ValueError(f"Invalid aggregate type: {aggregate}")

        self.encoder = encoder
        self.aggr = aggr
        self.trans_conv = TransConv(
            in_channels=n_node_feat_dim,
            hidden_channels=n_node_feat_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            alpha=alpha,
            dropout=dropout,
            use_bn=use_bn,
            use_residual=use_residual,
            use_weight=use_weight,
            use_act=use_act,
        )
        self.gnn = GraphConv(
            in_channels=n_node_feat_dim,
            hidden_channels=n_node_feat_dim,
            num_layers=gnn_layers,
            dropout=dropout,
            use_bn=use_bn,
            use_residual=use_residual,
            use_weight=use_weight,
            use_init=False,
            use_act=use_act,
        ) if use_graph else None
        # Reference SGFormer is node-only; this repo carries rich edge
        # attributes, so we project them into the GNN branch's message space.
        # Edge information stays in the GNN branch — the transformer branch
        # remains pure node-feature attention, preserving the two-branch
        # complementarity of the original design.
        self.edge_msg_proj = (
            nn.Linear(n_edge_feat_dim, n_node_feat_dim) if use_graph else None
        )
        self.fc = nn.Linear(
            n_node_feat_dim if aggregate == "add" else 2 * n_node_feat_dim,
            n_node_feat_dim,
        )
        self.use_graph = use_graph
        self.graph_weight = graph_weight
        self.aggregate = aggregate
        self.feat_type = feat_type
        self.reset_parameters()

        # torch.compile the core forward for a substantial speed-up.
        # "default" is used here (rather than "reduce-overhead") because graph
        # sizes vary per batch and CUDA-graph recompilation would dominate.
        if use_compile:
            self._compiled_forward = _maybe_compile(
                self._forward_impl, mode="default"
            )
        else:
            self._compiled_forward = None

    def reset_parameters(self):
        if hasattr(self.encoder, "reset_parameters"):
            self.encoder.reset_parameters()
        self.trans_conv.reset_parameters()
        if self.gnn is not None:
            self.gnn.reset_parameters()
        if self.edge_msg_proj is not None:
            self.edge_msg_proj.reset_parameters()
        self.fc.reset_parameters()

    def forward(
        self,
        x,
        edge_index,
        edge_feat,
        graph_idx,
        batch_size: int,
        edge_weight: Optional[Tensor] = None,
        node_weight: Optional[Tensor] = None,
    ):
        if self._compiled_forward is not None and node_weight is None:
            return self._compiled_forward(
                x, edge_index, edge_feat, graph_idx, batch_size, edge_weight
            )
        return self._forward_impl(
            x, edge_index, edge_feat, graph_idx, batch_size, edge_weight, node_weight
        )

    def _forward_impl(
        self,
        x,
        edge_index,
        edge_feat,
        graph_idx,
        batch_size: int,
        edge_weight: Optional[Tensor] = None,
        node_weight: Optional[Tensor] = None,
    ):
        if self.feat_type == "nofeat":
            x = x.new_ones(x.size())
        x, edge_attr = self.encoder(x, edge_feat)

        x1 = self.trans_conv(x, graph_idx, batch_size)
        if self.use_graph:
            edge_msg = None
            if edge_attr is not None and edge_attr.numel() > 0:
                edge_msg = self.edge_msg_proj(edge_attr)
            x2 = self.gnn(
                x, edge_index, edge_msg=edge_msg, edge_weight=edge_weight
            )
            if self.aggregate == "add":
                x = self.graph_weight * x2 + (1 - self.graph_weight) * x1
            else:
                x = torch.cat((x1, x2), dim=1)
        else:
            x = x1
        x = self.fc(x)
        if node_weight is not None:
            x = x * node_weight.view(-1, 1).to(dtype=x.dtype, device=x.device)
        return self.aggr(x, graph_idx, batch_size)
