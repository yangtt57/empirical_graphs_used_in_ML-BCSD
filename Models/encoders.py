##############################################################################
#                                                                            #
#  Code for the USENIX Security '24 paper:                                   #
#  Code is not Natural Language: Unlock the Power of Semantics-Oriented      #
#             Graph Representation for Binary Code Similarity Detection      #
#                                                                            #
#  MIT License                                                               #
#                                                                            #
#  Copyright (c) 2023 SJTU NSSL Lab                                     #
#                                                                            #
##############################################################################

import math
import os
from pathlib import Path
import torch
import gc
import torch.nn as nn
from torch.autograd import Variable
from typing import Optional

from ggnn import GGNN
from mlp import MLP
import numpy as np
from torch_geometric.nn import Linear
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LINEAR_INIT = {
    'weight_initializer': 'kaiming_uniform',
    'bias_initializer': 'zeros',
}

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[1])
).expanduser()
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()
DEFAULT_EMBEDDING_MATRIX = (
    DATA_ROOT / "Inputs" / "Dataset-1_training" / "embeddings.npy"
)


def edge_feat_matrix(e):
    e = e.to(dtype=torch.float)
    if e.dim() == 1:
        return e.reshape(e.shape[0], 1)
    return e.reshape(e.shape[0], math.prod(e.shape[1:]))


def get_sequence_lengths(features, pad_token=0):
    """Compute per-row non-padding lengths for token id matrices."""
    mask = features != pad_token
    lengths = mask.sum(dim=1)
    return torch.clamp(lengths, min=1).to(torch.int64)


class HBMPEncoder(nn.Module):
    """
    Prepare and encode sentence embeddings
    """

    def __init__(self, hbmp_config, n_edge_feat_dim: Optional[int] = None):
        super(HBMPEncoder, self).__init__()
        self.word_embedding = nn.Embedding(
            hbmp_config["embed_size"], hbmp_config["embed_dim"], 0)
        self.encoder = HBMP(hbmp_config)
        proj_size = hbmp_config['proj_size']
        self.proj_lin = MLP(1, proj_size) if proj_size > 0 else None
        self._seq_limit = hbmp_config['seq_limit']
        # GIN convolutions expect n_edge_feat_dim; map scalar ACFG edges (1) -> D. GGNN
        # checkpoints omit this, so n_edge_feat_dim is left None for the legacy path.
        if n_edge_feat_dim is not None:
            self.edge_encoder = nn.Linear(1, n_edge_feat_dim)
        else:
            self.edge_encoder = None

    def forward(self, input_sentence, edge_feat):

        input_sentence = input_sentence[:, :self._seq_limit]
        lengths = get_sequence_lengths(input_sentence)
        input_sentence = input_sentence.permute(1, 0).to(dtype=torch.long)

        sentence = self.word_embedding(input_sentence)
        embedding = self.encoder(sentence, lengths)
        if self.proj_lin is not None:
            embedding = self.proj_lin(embedding)
        e = edge_feat.to(dtype=torch.float).view(-1, 1)
        if self.edge_encoder is not None:
            e = self.edge_encoder(e)
        return embedding, e


class HBMP(nn.Module):
    """
    Hierarchical Bi-LSTM Max Pooling Encoder
    """

    def __init__(self, hbmp_config):
        super(HBMP, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.cells = hbmp_config["layers"]*2
        self.hidden_dim = hbmp_config["hidden_dim"]
        self.rnn1 = nn.LSTM(input_size=hbmp_config["embed_dim"],
                            hidden_size=hbmp_config["hidden_dim"],
                            num_layers=hbmp_config["layers"],
                            dropout=hbmp_config["dropout"],
                            bidirectional=True)
        self.rnn2 = nn.LSTM(input_size=hbmp_config["embed_dim"],
                            hidden_size=hbmp_config["hidden_dim"],
                            num_layers=hbmp_config["layers"],
                            dropout=hbmp_config["dropout"],
                            bidirectional=True)
        self.rnn3 = nn.LSTM(input_size=hbmp_config["embed_dim"],
                            hidden_size=hbmp_config["hidden_dim"],
                            num_layers=hbmp_config["layers"],
                            dropout=hbmp_config["dropout"],
                            bidirectional=True)

    def _packed_max_pool(self, packed_out, sorted_lengths):
        padded_out, _ = pad_packed_sequence(packed_out)
        max_len = padded_out.size(0)
        mask = torch.arange(max_len, device=padded_out.device).unsqueeze(1)
        mask = mask >= sorted_lengths.unsqueeze(0)
        padded_out = padded_out.masked_fill(
            mask.unsqueeze(-1), torch.finfo(padded_out.dtype).min
        )
        return padded_out.max(dim=0).values

    def forward(self, inputs, lengths):
        sort_idx = torch.argsort(lengths, descending=True)
        unsort_idx = torch.argsort(sort_idx)
        sort_idx_device = sort_idx.to(inputs.device)
        unsort_idx_device = unsort_idx.to(inputs.device)
        sorted_lengths = lengths.index_select(0, sort_idx).to(inputs.device)
        sorted_inputs = inputs.index_select(1, sort_idx_device)

        packed_inputs = pack_padded_sequence(
            sorted_inputs,
            sorted_lengths.cpu(),
            enforce_sorted=True,
        )
        batch_size = sorted_inputs.size(1)
        h_0 = c_0 = torch.zeros(
            self.cells, batch_size, self.hidden_dim, device=inputs.device
        )

        out1, (ht1, ct1) = self.rnn1(packed_inputs, (h_0, c_0))
        emb1 = self._packed_max_pool(out1, sorted_lengths)

        out2, (ht2, ct2) = self.rnn2(packed_inputs, (ht1, ct1))
        emb2 = self._packed_max_pool(out2, sorted_lengths)

        out3, (ht3, ct3) = self.rnn3(packed_inputs, (ht2, ct2))
        emb3 = self._packed_max_pool(out3, sorted_lengths)

        emb = torch.cat([emb1, emb2, emb3], dim=-1)
        return emb.index_select(0, unsort_idx_device)


class GruEncoder(nn.Module):
    """
    Prepare and encode sentence embeddings
    """

    def __init__(self, c, n_edge_feat_dim: Optional[int] = None):
        super().__init__()
        self.word_embedding = nn.Embedding(c["embed_size"], c["embed_dim"], 0)
        self.encoder = nn.GRU(  input_size=c["embed_dim"],
                                hidden_size=c["hidden_dim"],
                                num_layers=c["layers"],
                                bidirectional=True)
        proj_size = c['proj_size']
        self.proj_lin = MLP(1, proj_size) if proj_size > 0 else None
        self._hidden_dim = c["hidden_dim"]
        self._seq_limit = c['seq_limit']
        if n_edge_feat_dim is not None:
            self.edge_encoder = nn.Linear(1, n_edge_feat_dim)
        else:
            self.edge_encoder = None

    def forward(self, input_sentence, edge_feat):
        input_sentence = input_sentence[:, :self._seq_limit]
        input_sentence = input_sentence.permute(1, 0).to(dtype=torch.long)
        sentence = self.word_embedding(input_sentence)
        # take the last inst embedding
        embedding, hn = self.encoder(sentence)
        embedding = torch.concat([
            embedding[-1, :, :self._hidden_dim],
            embedding[ 0, :, self._hidden_dim:],
        ], dim = -1)
        if self.proj_lin is not None:
            embedding = self.proj_lin(embedding)
        e = edge_feat.to(dtype=torch.float).view(-1, 1)
        if self.edge_encoder is not None:
            e = self.edge_encoder(e)
        return embedding, e

class I2VAttn(nn.Module):
    # TODO: modify this to different positions
    def __init__(self, n_edge_attr=8, embedding_matrix=None):
        super().__init__()
        embedding_matrix = (
            DEFAULT_EMBEDDING_MATRIX
            if embedding_matrix is None
            else Path(embedding_matrix).expanduser()
        )
        embeddings = np.load(embedding_matrix)
        self.embeddings = nn.Embedding.from_pretrained(
            torch.tensor(embeddings, dtype=torch.float), freeze=True)
        print(f"Loaded {embedding_matrix} with shape {embeddings.shape}")
        self.position_weights = nn.Parameter(
            torch.normal(
                mean=0.0, std=0.01, size=(1, 200, 1) # 200 is the max sequence length
            ),
            requires_grad=True
        )
        self.node_encoder = Linear(-1, 32, **LINEAR_INIT)
        self.edge_encoder = Linear(-1, n_edge_attr, **LINEAR_INIT)

    def forward(self, x, e):
        # Convert node indices to embeddings
        x = self.embeddings(x)
        # Add positional weights
        x = torch.sum((x * self.position_weights), dim=1)
        x = x / (torch.norm(x, p=2, dim=-1, keepdim=True) + 1e-8)
        x = self.node_encoder(x.to(dtype=torch.float))
        e  = self.edge_encoder(edge_feat_matrix(e))
        return x, e

class I2vrnn(nn.Module):
    def __init__(self, n_edge_attr=8, embedding_matrix=None):
        super().__init__()
        embedding_matrix = (
            DEFAULT_EMBEDDING_MATRIX
            if embedding_matrix is None
            else Path(embedding_matrix).expanduser()
        )
        embeddings = np.load(embedding_matrix)
        self.embeddings = nn.Embedding.from_pretrained(
            torch.tensor(embeddings, dtype=torch.float), freeze=True)
        print(f"Loaded {embedding_matrix} with shape {embeddings.shape}")
        self.gru = nn.GRU(
            input_size=embeddings.shape[1],
            hidden_size=32,
            num_layers=2,
            bidirectional=False
        )
        self.node_encoder = Linear(-1, 32, **LINEAR_INIT)
        self.edge_encoder = Linear(-1, n_edge_attr, **LINEAR_INIT)

    def forward(self, x, e):
        # Convert node indices to embeddings
        lengths = self.get_sequence_lengths_efficient(x)
        x = self.embeddings(x)
        sorted_lengths, sorted_idx = lengths.sort(descending=True)
        sorted_x = x[sorted_idx]


        packed_x = pack_padded_sequence(sorted_x, sorted_lengths, batch_first=True)
        packed_output, hidden = self.gru(packed_x)
        output, _ = pad_packed_sequence(packed_output, batch_first=True)

        # Restore original order
        _, unsorted_idx = sorted_idx.sort()
        output = output[unsorted_idx]

        x = hidden[-1][unsorted_idx]
        x = self.node_encoder(x.to(dtype=torch.float))
        e = self.edge_encoder(edge_feat_matrix(e))
        return x, e
    def get_sequence_lengths_efficient(self, features, pad_token=0):
        """
        Efficiently compute sequence lengths.
        """
        return get_sequence_lengths(features, pad_token=pad_token).cpu()
