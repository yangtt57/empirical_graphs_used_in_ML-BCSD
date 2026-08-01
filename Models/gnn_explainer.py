import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from explain_utils import build_pruned_subgraph


def _valid_train_ratios(train_ratios):
    if train_ratios is None:
        train_ratios = [0.3, 0.5, 0.7, 0.9]
    ratios = [float(r) for r in train_ratios if 0.0 < float(r) <= 1.0]
    return ratios or [0.3, 0.5, 0.7, 0.9]


class KeepAllSTEExplainer:
    """
    SimGNNExplainer: edge-mask optimization explainer for graph pair (A, B)
    similarity on SimGNN.

    Core change in this version: training objective switched from "soft-mask
    continuous weighted forward" to "discrete top-k subgraph forward +
    Straight-Through Estimator (STE)", with fidelity optimized at multiple
    ratios simultaneously. This aligns training directly with the top-k
    subgraph edge-selection logic used at evaluation time
    (gnn_model.py:1232-1244), fixing unreliable long-tail edge importance
    caused by train/test input distribution mismatch in the original
    implementation.
    """

    def __init__(
        self,
        model: nn.Module,
        epochs: int = 200,
        lr: float = 0.01,
        # Primary: multi-ratio STE fidelity loss
        train_ratios: list[float] | None = None,
        fidelity_loss_weight: float = 1.0,
        # Auxiliary: full soft-mask embedding MSE
        embed_loss_weight: float = 0.1,
        # Legacy params; disabled by default (STE-topk training anchors ranking;
        # these regularizers are usually unnecessary)
        sim_loss_weight: float = 0.0,
        cf_loss_weight: float = 0.0,
        edge_size: float = 0.0,
        edge_ent: float = 0.0,
        verbose: bool = True,
    ):
        self.model = model
        self.epochs = epochs
        self.lr = lr

        self.train_ratios = _valid_train_ratios(train_ratios)

        self.fidelity_loss_weight = fidelity_loss_weight
        self.embed_loss_weight = embed_loss_weight
        self.sim_loss_weight = sim_loss_weight
        self.cf_loss_weight = cf_loss_weight
        self.edge_size = edge_size
        self.edge_ent = edge_ent
        self.verbose = verbose

    @staticmethod
    def _hard_topk_ste(
        soft_mask: torch.Tensor,
        ratio: float,
        edge_graph_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward: discrete top-k (0/1) mask; backward: gradients through soft mask (STE).
        Matches the top-k edge-selection logic at evaluation time in gnn_model.py:1232-1244.

        Args:
            soft_mask: concatenated edge mask, shape [total_edges].
            ratio: per-graph edge retention ratio.
            edge_graph_idx: shape [total_edges], graph index (0..N-1) for each edge.
                None treats input as a single graph. During batched explainer forward
                (gnn_model.py:1372 batches multiple pairs into one batch), top-k must
                be applied per graph segment; otherwise pairs are mixed and semantics
                diverge from per-pair independent top-k at evaluation time.
        """
        num_edges = soft_mask.size(0)
        if num_edges == 0:
            return soft_mask

        if edge_graph_idx is None:
            num_keep = max(1, int(num_edges * ratio))
            num_keep = min(num_keep, num_edges)
            _, top_idx = torch.topk(soft_mask, num_keep, largest=True)
            hard = torch.zeros_like(soft_mask)
            hard[top_idx] = 1.0
        else:
            # Per-graph segmented top-k; each batch pair independently selects topk×|E_pair|
            hard = torch.zeros_like(soft_mask)
            unique_graphs = torch.unique(edge_graph_idx)
            for g in unique_graphs.tolist():
                seg_idx = (edge_graph_idx == g).nonzero(as_tuple=True)[0]
                if seg_idx.numel() == 0:
                    continue
                sub = soft_mask[seg_idx]
                n_keep = max(1, int(sub.numel() * ratio))
                n_keep = min(n_keep, sub.numel())
                _, top_local = torch.topk(sub, n_keep, largest=True)
                hard[seg_idx[top_local]] = 1.0

        return hard.detach() + soft_mask - soft_mask.detach()

    def _create_mask_tensor(self, num_nodes: int, num_edges: int, device: str) -> nn.Parameter:
        std = torch.nn.init.calculate_gain('relu') * np.sqrt(2.0 / max(2 * num_nodes, 1))
        mask_tensor = (torch.randn(num_edges) * std).to(device)
        return nn.Parameter(mask_tensor)

    def _set_masks(
        self,
        x_a: torch.Tensor, edge_index_a: torch.Tensor,
        x_b: torch.Tensor, edge_index_b: torch.Tensor,
    ):
        self.edge_mask_a = self._create_mask_tensor(
            x_a.size(0), edge_index_a.size(1), x_a.device
        )
        self.edge_mask_b = self._create_mask_tensor(
            x_b.size(0), edge_index_b.size(1), x_b.device
        )

    def _clear_masks(self):
        self.edge_mask_a = None
        self.edge_mask_b = None

    def _compute_similarity(self, z_a, z_b):
        z_a = F.normalize(z_a, p=2, dim=-1)
        z_b = F.normalize(z_b, p=2, dim=-1)
        return (z_a * z_b).sum(dim=-1)

    def _sanity_check_edge_weight(
        self,
        x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
        x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
    ):
        with torch.no_grad():
            ones_a = torch.ones(edge_index_a.size(1), device=x_a.device)
            ones_b = torch.ones(edge_index_b.size(1), device=x_b.device)
            zeros_a = torch.zeros(edge_index_a.size(1), device=x_a.device)
            zeros_b = torch.zeros(edge_index_b.size(1), device=x_b.device)

            z_a_one, z_b_one = self.model(
                x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                edge_weight_a=ones_a, edge_weight_b=ones_b,
            )
            z_a_zero, z_b_zero = self.model(
                x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                edge_weight_a=zeros_a, edge_weight_b=zeros_b,
            )
            diff = (z_a_one - z_a_zero).abs().mean() + (z_b_one - z_b_zero).abs().mean()

        if diff.item() < 1e-6:
            print('[WARN][KeepAllSTEExplainer] edge_weight has almost no effect on model output '
                  '(|Δ|≈{:.2e}). Check whether GNN message aggregation actually multiplies '
                  'by edge_weight; otherwise mask learning is effectively random.'.format(diff.item()))
        elif self.verbose:
            print(f'[OK][KeepAllSTEExplainer] edge_weight path is effective, |Δ|={diff.item():.4f}')

    def explain_graph_pair(
        self,
        x_a: torch.Tensor,
        edge_index_a: torch.Tensor,
        edge_feat_a, graph_idx_a, batch_size_a,
        x_b: torch.Tensor,
        edge_index_b: torch.Tensor,
        edge_feat_b, graph_idx_b, batch_size_b,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()

        self._sanity_check_edge_weight(
            x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
            x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
        )

        self._set_masks(x_a, edge_index_a, x_b, edge_index_b)

        # Graph index per edge: graph_idx of edge.src is the edge's graph_idx.
        # Under batched explain (gnn_model.py:1372), graph_idx_a/b come from
        # process_graph; one batch contains batch_size graphs. Use that for per-pair top-k splits.
        if isinstance(graph_idx_a, torch.Tensor) and graph_idx_a.numel() > 0:
            edge_graph_idx_a = graph_idx_a[edge_index_a[0]].detach()
        else:
            edge_graph_idx_a = None
        if isinstance(graph_idx_b, torch.Tensor) and graph_idx_b.numel() > 0:
            edge_graph_idx_b = graph_idx_b[edge_index_b[0]].detach()
        else:
            edge_graph_idx_b = None

        with torch.no_grad():
            z_a_orig, z_b_orig = self.model(
                x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
            )
            z_a_orig = z_a_orig.detach()
            z_b_orig = z_b_orig.detach()
            sim_orig = self._compute_similarity(z_a_orig, z_b_orig).detach()

        optimizer = torch.optim.Adam(
            [self.edge_mask_a, self.edge_mask_b], lr=self.lr
        )

        for epoch in range(self.epochs):
            optimizer.zero_grad()

            mask_a_sig = torch.sigmoid(self.edge_mask_a)
            mask_b_sig = torch.sigmoid(self.edge_mask_b)

            # 1. Multi-ratio STE fidelity loss (primary)
            loss_fid = mask_a_sig.new_tensor(0.0)
            sim_at_ratio: dict[float, float] = {}
            for r in self.train_ratios:
                m_a = self._hard_topk_ste(mask_a_sig, r, edge_graph_idx_a)
                m_b = self._hard_topk_ste(mask_b_sig, r, edge_graph_idx_b)
                z_a_r, z_b_r = self.model(
                    x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                    x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                    edge_weight_a=m_a, edge_weight_b=m_b,
                )
                sim_r = self._compute_similarity(z_a_r, z_b_r)
                loss_fid = loss_fid + F.mse_loss(sim_r, sim_orig)
                if self.verbose:
                    sim_at_ratio[r] = sim_r.detach().mean().item()
            loss_fid = self.fidelity_loss_weight * (loss_fid / len(self.train_ratios))

            # 2. Full soft-mask embedding consistency (small auxiliary term)
            loss_emb = mask_a_sig.new_tensor(0.0)
            loss_sim_soft = mask_a_sig.new_tensor(0.0)
            loss_cf = mask_a_sig.new_tensor(0.0)
            need_soft_forward = (
                self.embed_loss_weight > 0.0
                or self.sim_loss_weight > 0.0
            )
            need_cf_forward = self.cf_loss_weight > 0.0
            if need_soft_forward:
                z_a_soft, z_b_soft = self.model(
                    x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                    x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                    edge_weight_a=mask_a_sig, edge_weight_b=mask_b_sig,
                )
                if self.embed_loss_weight > 0.0:
                    loss_emb = self.embed_loss_weight * (
                        F.mse_loss(z_a_soft, z_a_orig) + F.mse_loss(z_b_soft, z_b_orig)
                    )
                if self.sim_loss_weight > 0.0:
                    sim_soft = self._compute_similarity(z_a_soft, z_b_soft)
                    loss_sim_soft = self.sim_loss_weight * F.mse_loss(sim_soft, sim_orig)
            if need_cf_forward:
                z_a_inv, z_b_inv = self.model(
                    x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                    x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                    edge_weight_a=1.0 - mask_a_sig, edge_weight_b=1.0 - mask_b_sig,
                )
                sim_inv = self._compute_similarity(z_a_inv, z_b_inv)
                loss_cf = -self.cf_loss_weight * F.mse_loss(sim_inv, sim_orig)

            # 3. Legacy regularizers (default weight 0)
            loss_size = mask_a_sig.new_tensor(0.0)
            loss_ent = mask_a_sig.new_tensor(0.0)
            if self.edge_size > 0.0:
                loss_size = self.edge_size * (mask_a_sig.mean() + mask_b_sig.mean())
            if self.edge_ent > 0.0:
                ent_a = -mask_a_sig * torch.log(mask_a_sig + 1e-10) - (1 - mask_a_sig) * torch.log(1 - mask_a_sig + 1e-10)
                ent_b = -mask_b_sig * torch.log(mask_b_sig + 1e-10) - (1 - mask_b_sig) * torch.log(1 - mask_b_sig + 1e-10)
                loss_ent = self.edge_ent * (ent_a.mean() + ent_b.mean())

            loss = loss_fid + loss_emb + loss_sim_soft + loss_cf + loss_size + loss_ent

            loss.backward()
            optimizer.step()

            if self.verbose and (epoch + 1) % 50 == 0:
                ratio_str = ' '.join(f'sim@{r:.2f}={v:.3f}' for r, v in sim_at_ratio.items())
                print(
                    f'[KeepAllSTEExplainer] ep{epoch+1}/{self.epochs} '
                    f'loss={loss.item():.4f} '
                    f'fid={loss_fid.item():.4f} emb={loss_emb.item():.4f} '
                    f'cf={loss_cf.item():.4f} size={loss_size.item():.4f} ent={loss_ent.item():.4f} '
                    f'| sim_orig={sim_orig.mean().item():.3f} {ratio_str}'
                )

        edge_mask_a_final = torch.sigmoid(self.edge_mask_a).detach()
        edge_mask_b_final = torch.sigmoid(self.edge_mask_b).detach()
        self._clear_masks()
        return edge_mask_a_final, edge_mask_b_final


class NodeAwareSTEExplainer(KeepAllSTEExplainer):
    """STE edge-mask training with a differentiable node gate surrogate.

    The forward pass uses hard top-k edges and hard touched-node gates. The
    backward pass uses soft edge scores to build a smooth touched-node gate.
    Evaluation can then use true drop_isolated subgraphs.
    """

    @staticmethod
    def _node_gate_ste(
        edge_mask: torch.Tensor,
        soft_mask: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        if num_nodes == 0:
            return soft_mask.new_zeros((0,))
        if edge_index.numel() == 0:
            return soft_mask.new_zeros((num_nodes,))

        hard_gate = soft_mask.new_zeros(num_nodes)
        hard_selected = (edge_mask.detach() > 0.5)
        if hard_selected.any():
            touched = torch.unique(edge_index[:, hard_selected])
            hard_gate[touched] = 1.0

        incident = soft_mask.new_zeros(num_nodes)
        incident.index_add_(0, edge_index[0], soft_mask)
        incident.index_add_(0, edge_index[1], soft_mask)
        soft_gate = 1.0 - torch.exp(-incident)
        return hard_gate.detach() + soft_gate - soft_gate.detach()

    def explain_graph_pair(
        self,
        x_a: torch.Tensor,
        edge_index_a: torch.Tensor,
        edge_feat_a, graph_idx_a, batch_size_a,
        x_b: torch.Tensor,
        edge_index_b: torch.Tensor,
        edge_feat_b, graph_idx_b, batch_size_b,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()

        self._sanity_check_edge_weight(
            x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
            x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
        )
        self._set_masks(x_a, edge_index_a, x_b, edge_index_b)

        if isinstance(graph_idx_a, torch.Tensor) and graph_idx_a.numel() > 0:
            edge_graph_idx_a = graph_idx_a[edge_index_a[0]].detach()
        else:
            edge_graph_idx_a = None
        if isinstance(graph_idx_b, torch.Tensor) and graph_idx_b.numel() > 0:
            edge_graph_idx_b = graph_idx_b[edge_index_b[0]].detach()
        else:
            edge_graph_idx_b = None

        with torch.no_grad():
            z_a_orig, z_b_orig = self.model(
                x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
            )
            z_a_orig = z_a_orig.detach()
            z_b_orig = z_b_orig.detach()
            sim_orig = self._compute_similarity(z_a_orig, z_b_orig).detach()

        optimizer = torch.optim.Adam(
            [self.edge_mask_a, self.edge_mask_b], lr=self.lr
        )

        for epoch in range(self.epochs):
            optimizer.zero_grad()
            mask_a_sig = torch.sigmoid(self.edge_mask_a)
            mask_b_sig = torch.sigmoid(self.edge_mask_b)

            loss_fid = mask_a_sig.new_tensor(0.0)
            sim_at_ratio: dict[float, float] = {}
            for r in self.train_ratios:
                m_a = self._hard_topk_ste(mask_a_sig, r, edge_graph_idx_a)
                m_b = self._hard_topk_ste(mask_b_sig, r, edge_graph_idx_b)
                n_a = self._node_gate_ste(m_a, mask_a_sig, edge_index_a, x_a.size(0))
                n_b = self._node_gate_ste(m_b, mask_b_sig, edge_index_b, x_b.size(0))
                z_a_r, z_b_r = self.model(
                    x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a,
                    x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b,
                    edge_weight_a=m_a,
                    edge_weight_b=m_b,
                    node_weight_a=n_a,
                    node_weight_b=n_b,
                )
                sim_r = self._compute_similarity(z_a_r, z_b_r)
                loss_fid = loss_fid + F.mse_loss(sim_r, sim_orig)
                if self.verbose:
                    sim_at_ratio[r] = sim_r.detach().mean().item()
            loss_fid = self.fidelity_loss_weight * (loss_fid / len(self.train_ratios))

            loss_size = mask_a_sig.new_tensor(0.0)
            loss_ent = mask_a_sig.new_tensor(0.0)
            if self.edge_size > 0.0:
                loss_size = self.edge_size * (mask_a_sig.mean() + mask_b_sig.mean())
            if self.edge_ent > 0.0:
                ent_a = -mask_a_sig * torch.log(mask_a_sig + 1e-10) - (1 - mask_a_sig) * torch.log(1 - mask_a_sig + 1e-10)
                ent_b = -mask_b_sig * torch.log(mask_b_sig + 1e-10) - (1 - mask_b_sig) * torch.log(1 - mask_b_sig + 1e-10)
                loss_ent = self.edge_ent * (ent_a.mean() + ent_b.mean())

            loss = loss_fid + loss_size + loss_ent
            loss.backward()
            optimizer.step()

            if self.verbose and (epoch + 1) % 50 == 0:
                ratio_str = ' '.join(f'sim@{r:.2f}={v:.3f}' for r, v in sim_at_ratio.items())
                print(
                    f'[NodeAwareSTEExplainer] ep{epoch+1}/{self.epochs} '
                    f'loss={loss.item():.4f} fid={loss_fid.item():.4f} '
                    f'size={loss_size.item():.4f} ent={loss_ent.item():.4f} '
                    f'| sim_orig={sim_orig.mean().item():.3f} {ratio_str}'
                )

        edge_mask_a_final = torch.sigmoid(self.edge_mask_a).detach()
        edge_mask_b_final = torch.sigmoid(self.edge_mask_b).detach()
        self._clear_masks()
        return edge_mask_a_final, edge_mask_b_final


class DropIsolatedCEMExplainer:
    """Discrete optimizer for true drop-isolated subgraph evaluation.

    This path does not use edge_weight STE. Each candidate is evaluated through
    build_pruned_subgraph(..., "drop_isolated"), so training and evaluation use
    the same node-deletion semantics.
    """

    def __init__(
        self,
        model: nn.Module,
        epochs: int = 50,
        train_ratios: list[float] | None = None,
        fidelity_loss_weight: float = 1.0,
        cem_samples: int = 20,
        cem_elite_frac: float = 0.2,
        cem_alpha: float = 0.7,
        cem_noise_scale: float = 1.0,
        verbose: bool = True,
        **_kwargs,
    ):
        self.model = model
        self.epochs = max(1, int(epochs))
        self.train_ratios = _valid_train_ratios(train_ratios)
        self.fidelity_loss_weight = float(fidelity_loss_weight)
        self.cem_samples = max(2, int(cem_samples))
        self.cem_elite_frac = min(max(float(cem_elite_frac), 0.01), 1.0)
        self.cem_alpha = min(max(float(cem_alpha), 0.0), 1.0)
        self.cem_noise_scale = max(float(cem_noise_scale), 1e-6)
        self.verbose = verbose

    def _compute_similarity(self, z_a, z_b):
        z_a = F.normalize(z_a, p=2, dim=-1)
        z_b = F.normalize(z_b, p=2, dim=-1)
        return (z_a * z_b).sum(dim=-1)

    @staticmethod
    def _topk_bool(scores: torch.Tensor, ratio: float) -> torch.Tensor:
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if scores.numel() == 0:
            return mask
        n_keep = max(1, int(scores.numel() * ratio))
        n_keep = min(n_keep, scores.numel())
        _, top_idx = torch.topk(scores, n_keep, largest=True)
        mask[top_idx] = True
        return mask

    def _candidate_loss(
        self,
        inputs_a,
        inputs_b,
        scores_a: torch.Tensor,
        scores_b: torch.Tensor,
        sim_orig: torch.Tensor,
    ) -> float:
        losses = []
        for ratio in self.train_ratios:
            mask_a = self._topk_bool(scores_a, ratio)
            mask_b = self._topk_bool(scores_b, ratio)
            in_a = build_pruned_subgraph(inputs_a, mask_a, "drop_isolated")
            in_b = build_pruned_subgraph(inputs_b, mask_b, "drop_isolated")
            if in_a[0].shape[0] == 0 or in_b[0].shape[0] == 0:
                sim = sim_orig.new_zeros(sim_orig.shape)
            else:
                z_a, z_b = self.model(*in_a, *in_b)
                sim = self._compute_similarity(z_a, z_b)
            losses.append(F.mse_loss(sim, sim_orig).item())
        return self.fidelity_loss_weight * (sum(losses) / len(losses))

    @staticmethod
    def _batch_subgraphs(subgraphs):
        node_chunks = []
        edge_index_chunks = []
        edge_feat_chunks = []
        graph_idx_chunks = []
        node_offset = 0
        for graph_id, inputs in enumerate(subgraphs):
            node_feat, edge_index, edge_feat, _graph_idx, _batch_size = inputs
            num_nodes = int(node_feat.shape[0])
            if num_nodes == 0:
                continue
            node_chunks.append(node_feat)
            if edge_index.numel() > 0:
                edge_index_chunks.append(edge_index + node_offset)
                edge_feat_chunks.append(edge_feat)
            graph_idx_chunks.append(
                torch.full(
                    (num_nodes,),
                    graph_id,
                    dtype=torch.long,
                    device=node_feat.device,
                )
            )
            node_offset += num_nodes

        if not node_chunks:
            return None

        first = subgraphs[0]
        batched_nodes = torch.cat(node_chunks, dim=0)
        batched_graph_idx = torch.cat(graph_idx_chunks, dim=0)
        if edge_index_chunks:
            batched_edge_index = torch.cat(edge_index_chunks, dim=1)
            batched_edge_feat = torch.cat(edge_feat_chunks, dim=0)
        else:
            batched_edge_index = first[1][:, :0]
            batched_edge_feat = first[2][:0]
        return [
            batched_nodes,
            batched_edge_index,
            batched_edge_feat,
            batched_graph_idx,
            len(subgraphs),
        ]

    def _candidate_losses_batched(
        self,
        inputs_a,
        inputs_b,
        candidate_scores: list[tuple[torch.Tensor, torch.Tensor]],
        sim_orig: torch.Tensor,
    ) -> torch.Tensor:
        device = sim_orig.device
        losses = torch.empty(len(candidate_scores), device=device)
        valid_a = []
        valid_b = []
        valid_pos = []
        invalid_loss = F.mse_loss(sim_orig.new_zeros(sim_orig.shape), sim_orig)

        for cand_idx, (scores_a, scores_b) in enumerate(candidate_scores):
            for ratio_idx, ratio in enumerate(self.train_ratios):
                mask_a = self._topk_bool(scores_a, ratio)
                mask_b = self._topk_bool(scores_b, ratio)
                in_a = build_pruned_subgraph(inputs_a, mask_a, "drop_isolated")
                in_b = build_pruned_subgraph(inputs_b, mask_b, "drop_isolated")
                if in_a[0].shape[0] == 0 or in_b[0].shape[0] == 0:
                    valid_pos.append((cand_idx, ratio_idx, False))
                    continue
                valid_pos.append((cand_idx, ratio_idx, True))
                valid_a.append(in_a)
                valid_b.append(in_b)

        per_ratio_losses = torch.full(
            (len(candidate_scores), len(self.train_ratios)),
            invalid_loss,
            dtype=sim_orig.dtype,
            device=device,
        )
        if valid_a:
            batched_a = self._batch_subgraphs(valid_a)
            batched_b = self._batch_subgraphs(valid_b)
            z_a, z_b = self.model(*batched_a, *batched_b)
            sims = self._compute_similarity(z_a, z_b)
            target = sim_orig.expand_as(sims)
            valid_losses = F.mse_loss(sims, target, reduction="none")
            valid_i = 0
            for cand_idx, ratio_idx, is_valid in valid_pos:
                if not is_valid:
                    continue
                per_ratio_losses[cand_idx, ratio_idx] = valid_losses[valid_i]
                valid_i += 1

        losses.copy_(per_ratio_losses.mean(dim=1) * self.fidelity_loss_weight)
        return losses

    def _elite_frequency(
        self,
        candidate_scores: list[tuple[torch.Tensor, torch.Tensor]],
        elite_indices: torch.Tensor,
        num_edges_a: int,
        num_edges_b: int,
        device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freq_a = torch.zeros(num_edges_a, device=device)
        freq_b = torch.zeros(num_edges_b, device=device)
        denom = max(1, int(elite_indices.numel()) * len(self.train_ratios))
        for idx in elite_indices.tolist():
            scores_a, scores_b = candidate_scores[idx]
            for ratio in self.train_ratios:
                freq_a += self._topk_bool(scores_a, ratio).float()
                freq_b += self._topk_bool(scores_b, ratio).float()
        return freq_a / denom, freq_b / denom

    def explain_graph_pair(
        self,
        x_a: torch.Tensor,
        edge_index_a: torch.Tensor,
        edge_feat_a, graph_idx_a, batch_size_a,
        x_b: torch.Tensor,
        edge_index_b: torch.Tensor,
        edge_feat_b, graph_idx_b, batch_size_b,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        inputs_a = [x_a, edge_index_a, edge_feat_a, graph_idx_a, batch_size_a]
        inputs_b = [x_b, edge_index_b, edge_feat_b, graph_idx_b, batch_size_b]
        if int(batch_size_a) != 1 or int(batch_size_b) != 1:
            raise ValueError("DropIsolatedCEMExplainer expects one graph pair per call")

        num_edges_a = int(edge_index_a.size(1))
        num_edges_b = int(edge_index_b.size(1))
        device = x_a.device
        logits_a = torch.zeros(num_edges_a, device=device)
        logits_b = torch.zeros(num_edges_b, device=device)

        with torch.no_grad():
            z_a_orig, z_b_orig = self.model(*inputs_a, *inputs_b)
            sim_orig = self._compute_similarity(z_a_orig, z_b_orig).detach()

            elite_count = max(1, int(self.cem_samples * self.cem_elite_frac))
            for epoch in range(self.epochs):
                candidate_scores = []
                for _ in range(self.cem_samples):
                    scores_a = logits_a + torch.randn_like(logits_a) * self.cem_noise_scale
                    scores_b = logits_b + torch.randn_like(logits_b) * self.cem_noise_scale
                    candidate_scores.append((scores_a, scores_b))

                loss_tensor = self._candidate_losses_batched(
                    inputs_a, inputs_b, candidate_scores, sim_orig
                )
                elite_indices = torch.topk(
                    -loss_tensor, min(elite_count, loss_tensor.numel()), largest=True
                ).indices
                freq_a, freq_b = self._elite_frequency(
                    candidate_scores, elite_indices, num_edges_a, num_edges_b, device
                )
                eps = 1e-4
                target_a = torch.logit(freq_a.clamp(eps, 1.0 - eps))
                target_b = torch.logit(freq_b.clamp(eps, 1.0 - eps))
                logits_a = (1.0 - self.cem_alpha) * logits_a + self.cem_alpha * target_a
                logits_b = (1.0 - self.cem_alpha) * logits_b + self.cem_alpha * target_b

                if self.verbose and (epoch + 1) % 10 == 0:
                    print(
                        f"[DropIsolatedCEMExplainer] ep{epoch+1}/{self.epochs} "
                        f"best_loss={loss_tensor.min().item():.4f} "
                        f"mean_loss={loss_tensor.mean().item():.4f} "
                        f"sim_orig={sim_orig.mean().item():.3f}"
                    )

        return torch.sigmoid(logits_a).detach(), torch.sigmoid(logits_b).detach()


SimGNNExplainer = KeepAllSTEExplainer
