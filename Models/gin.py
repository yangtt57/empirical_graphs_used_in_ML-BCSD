##############################################################################
# Graph Isomorphism Network
#
# The convolution follows the original GIN update:
#     h_v <- MLP((1 + eps) * h_v + sum_{u in N(v)} h_u)
# with optional learnable eps.
##############################################################################

from typing import Optional

import torch
from torch import Tensor
from torch import nn
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import Adj

from mlp import reset_subnet


class GINMLP(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int, use_batch_norm: bool = True):
        super().__init__()
        if num_layers < 1:
            raise ValueError("GIN MLP must have at least one layer")

        layers = []
        for layer_idx in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if layer_idx != num_layers - 1:
                if use_batch_norm:
                    layers.append(nn.LayerNorm(hidden_dim))
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    @torch.jit.ignore
    def reset_parameters(self):
        reset_subnet(self.layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class GINConv(MessagePassing):
    def __init__(
        self,
        mlp: nn.Module,
        hidden_dim: int,
        edge_dim: int,
        eps: float = 0.0,
        train_eps: bool = False,
    ):
        super().__init__(aggr="add", node_dim=0)
        self.mlp = mlp
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.initial_eps = eps
        if train_eps:
            self.eps = Parameter(torch.empty(1))
        else:
            self.register_buffer("eps", torch.empty(1))
        self.reset_parameters()

    @torch.jit.ignore
    def reset_parameters(self):
        if hasattr(self.mlp, "reset_parameters"):
            self.mlp.reset_parameters()
        self.edge_encoder.reset_parameters()
        self.eps.data.fill_(self.initial_eps)

    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_attr: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        out = self.propagate(
            edge_index,
            x=x,
            edge_attr=edge_attr,
            edge_weight=edge_weight,
        )
        out = out + (1.0 + self.eps) * x
        return self.mlp(out)

    def message(
        self,
        x_j: Tensor,
        edge_attr: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        in_f = self.edge_encoder.in_features
        # Some pipelines (e.g. batched edge encodings) yield [edge_dim, num_edges].
        if (
            edge_attr.dim() == 2
            and edge_attr.size(0) == in_f
            and edge_attr.size(1) == x_j.size(0)
        ):
            edge_attr = edge_attr.t()
        msg = x_j + self.edge_encoder(edge_attr)
        if edge_weight is not None:
            msg = msg * edge_weight.view(-1, 1)
        return msg


class GIN(torch.nn.Module):
    def __init__(
        self,
        encoder,
        aggr,
        n_node_feat_dim: int,
        n_edge_feat_dim: int,
        num_layers: int = 5,
        num_mlp_layers: int = 2,
        train_eps: bool = True,
        eps: float = 0.0,
        use_batch_norm: bool = True,
        output_mode: str = "last",
        feat_type=None,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("GIN must have at least one convolution layer")
        if output_mode not in ("last", "concat"):
            raise ValueError("GIN output_mode must be 'last' or 'concat'")

        self.encoder = encoder
        self.aggr = aggr
        self.convs = torch.nn.ModuleList([
            GINConv(
                GINMLP(num_mlp_layers, n_node_feat_dim, use_batch_norm),
                n_node_feat_dim,
                n_edge_feat_dim,
                eps=eps,
                train_eps=train_eps,
            )
            for _ in range(num_layers)
        ])
        self.batch_norms = torch.nn.ModuleList([
            nn.LayerNorm(n_node_feat_dim)
            for _ in range(num_layers)
        ])
        self._output_mode = output_mode
        self.layer_weights = Parameter(torch.empty(num_layers + 1))
        self.feat_type = feat_type
        self.reset_parameters()

    @torch.jit.ignore
    def reset_parameters(self):
        if hasattr(self.encoder, "reset_parameters"):
            self.encoder.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        reset_subnet(self.batch_norms)
        self.layer_weights.data.zero_()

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
        if self.feat_type == "nofeat":
            x = x.new_ones(x.size())
        x, edge_attr = self.encoder(x, edge_feat)

        if graph_idx is not None:
            n_nodes = int(graph_idx.numel())
        elif edge_index.numel() > 0:
            n_nodes = int(edge_index.max().item()) + 1
        else:
            n_nodes = int(x.size(0)) if x.dim() == 2 else 0
        if (
            x.dim() == 2
            and x.size(0) != n_nodes
            and x.size(1) == n_nodes
        ):
            x = x.contiguous().t()
        num_edges = int(edge_index.size(1))
        if (
            edge_attr.dim() == 2
            and num_edges > 0
            and edge_attr.size(1) == num_edges
            and edge_attr.size(0) != num_edges
        ):
            edge_attr = edge_attr.contiguous().t()

        hiddens = [x]
        for layer_idx, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_attr, edge_weight=edge_weight)
            x = self.batch_norms[layer_idx](x)
            x = torch.relu(x)
            hiddens.append(x)

        if self._output_mode == "concat":
            x = torch.cat(hiddens, dim=-1)
        else:
            layer_scores = torch.softmax(self.layer_weights, dim=0)
            x = torch.stack(hiddens, dim=0)
            x = torch.einsum("l,lnh->nh", layer_scores, x)
        if node_weight is not None:
            x = x * node_weight.view(-1, 1).to(dtype=x.dtype, device=x.device)
        return self.aggr(x, graph_idx, batch_size)
