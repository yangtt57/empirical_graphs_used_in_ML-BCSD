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

import os
import pickle

import torch

import numpy as np
from tqdm import tqdm
from enum import Enum
from multiprocessing import Pool

import logging
log = logging.getLogger('gnn')


def pkl_exist(fp):
    return os.path.exists(fp + ".pkl")


def load_pkl(fp):
    with open(fp + ".pkl", "rb") as f:
        return pickle.load(f)


def dump_pkl(obj, fp):
    with open(fp + ".pkl", "wb") as f:
        pickle.dump(obj, f)


def filter_edges(args):
    idb, idb_data, used_subgraphs = args
    for fva, f_data in idb_data.items():
        g = f_data['graph']
        row, col, data, n_row, n_col = g
        mask = [d in used_subgraphs for d in (((data-1) & 3)+1)]
        row, col, data = row[mask], col[mask], data[mask]
        f_data['graph'] = (row, col, data, n_row, n_col)
    return idb, idb_data


class GraphFactoryMode(Enum):
    TRAIN = 0
    VALIDATE = 1
    TEST = 2


class GraphFactoryBase(object):
    """Base class for all the graph similarity learning datasets.

    This class defines some common interfaces a graph similarity dataset can have,
    in particular the functions that creates iterators over pairs and triplets.
    """
    SUBGRAPH_IDS = [1, 2, 3, 4]

    def __init__(self, mode, feat_path, batch_size, used_subgraphs, edge_feature_dim, feature_type) -> None:
        self._mode = mode
        self._batch_size = batch_size
        log.info("Batch size ({}): {}".format(mode, self._batch_size))

        self._features_type = 'opc' if 'opc' in feature_type else 'features'

        self._used_subgraphs = used_subgraphs
        self._need_g_filter = set(
            self.SUBGRAPH_IDS) != set(self._used_subgraphs)
        used_subg_str = (
            '_' + '_'.join([str(i) for i in used_subgraphs])) if self._need_g_filter else ''

        # Load function features
        log.info("Loading {}".format(feat_path[:-5]+'.pkl'))
        cache_path = feat_path[:-5]

        filter_g_cache_path = cache_path + used_subg_str
        if pkl_exist(filter_g_cache_path):
            self._fdict = load_pkl(filter_g_cache_path)
        else:
            if not pkl_exist(cache_path):
                raise FileNotFoundError(f"{cache_path}.pkl does not exist. ")
            self._fdict = load_pkl(cache_path)
            log.info(f"Cache data {cache_path} used. ")

            if self._need_g_filter:
                self._filter_edges()
                dump_pkl(self._fdict, filter_g_cache_path)
        # data = self._fdict
        # fd = data[list(data.keys())[0]][list(data[list(data.keys())[0]].keys())[0]]
        # breakpoint()
        # Inferring feature_dim
        self._edge_feature_dim = edge_feature_dim

    def _filter_edges(self):
        POOL_SIZE = 12
        log.info(f"Filter Edges with pool size {POOL_SIZE}")
        with Pool(POOL_SIZE) as p:
            args = [(idb, idb_data, self._used_subgraphs)
                    for idb, idb_data in self._fdict.items()]
            for idb, idb_data in tqdm(p.imap_unordered(filter_edges, args), total=len(args)):
                self._fdict[idb] = idb_data

    @staticmethod
    def _align_feats_to_adjacency(row, col, data, n_row, f):
        """Make dense node features `f` row-aligned with sparse adjacency (n_row nodes).

        PDG/SOG opc matrices are [n_nodes, seq_len]. Some pickles store [seq_len, n_nodes]
        (transpose); that makes f.shape[0] match seq_len (e.g. 12) while edges use
        0..n_row-1 and breaks GNN message passing.
        """
        if not isinstance(f, np.ndarray):
            f = f.toarray()
        if f.ndim == 1:
            # Some SOG/OPC pickles store one token id per node as shape [n_nodes].
            # Treat that as a single-token sequence per node.
            f = np.expand_dims(f, axis=1)
        elif f.ndim == 0:
            f = np.asarray([[f.item()]])
        n_graph = int(n_row)
        nr, nc = f.shape

        # Transpose [seq, nodes] -> [nodes, seq] when second dim matches n_graph.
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
            n_drop = int(np.size(row) - np.count_nonzero(valid))
            if n_drop > 0:
                log.debug(
                    "_pack_batch: dropped %d edges outside node range [0, %d)",
                    n_drop, n_graph)
            row, col, data = row[valid], col[valid], data[valid]

        return row, col, data, f

    def _pack_batch(self, graphs, features):
        from_idx = []
        to_idx = []
        node_features = []
        graph_idx = []
        attr = []
        n_total_nodes = 0
        n_total_edges = 0
        for i, d in enumerate(zip(graphs, features)):
            g, f = d[0], d[1]

            # g: ([row_indexs], [col_indexs], [data], n_rows, n_cols)
            # f: scipy sparse matrix / np array
            row, col, data, n_row, n_col = g
            row, col, data, f = self._align_feats_to_adjacency(
                row, col, data, n_row, f)
            n_nodes = f.shape[0]
            n_edges = len(row)

            # shift the node indices for the edges
            from_idx.append(row + n_total_nodes)
            to_idx.append(col + n_total_nodes)
            attr.append(data)
            node_features.append(f)
            graph_idx.append(np.ones(n_nodes, dtype=np.int32)*i)

            n_total_nodes += n_nodes
            n_total_edges += n_edges
        if node_features[0].dtype.kind == 'f':
            node_features = np.concatenate(node_features, axis=0)
        else:
            node_features = np.concatenate(
                node_features, axis=0, dtype=np.int32)
        from_idx = np.concatenate(from_idx, axis=0)
        to_idx = np.concatenate(to_idx, axis=0)
        graph_idx = np.concatenate(graph_idx, axis=0)
        attr = np.concatenate(attr, axis=0)

        batch_size = len(graphs)

        node_features = torch.tensor(node_features)
        edge_feat = torch.tensor(attr, dtype=torch.int)
        graph_idx = torch.tensor(graph_idx, dtype=torch.long)
        edge_index = torch.from_numpy(
            np.stack((from_idx, to_idx), axis=0)).to(dtype=torch.long)
        return node_features, edge_index, edge_feat, graph_idx, batch_size

    def _triplets(self):
        """Create an iterator over triplets."""
        pass

    def _pairs(self):
        """Create an iterator over pairs."""
        pass

    def _batch_triplets(self):
        """Create an iterator over a batch of triplets."""
        pass

    def pairs(self):
        return self._pairs()

    def triplets(self):
        return self._triplets()

    def batch_triplets(self):
        return self._batch_triplets()
