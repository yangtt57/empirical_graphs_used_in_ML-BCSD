

import collections
from typing import Dict
import numpy as np
import os
import pandas as pd
import random
import time
import torch
import scipy
import pickle
import json

import torch as tf
# from torch.profiler import profile, record_function, ProfilerActivity, schedule, tensorboard_trace_handler
from torch.nn.functional import relu
import torch.nn.functional as F

from os.path import basename, dirname, join
from scipy.stats import rankdata

from build_dataset import *
from ggnn import *
from gin import *
from sgformer import *
from s2v import *
from encoders import *
from aggrs import *

from loss import pairwise_loss
from loss import triplet_loss
from similarities import (
    pairwise_cosine_similarity,
    compute_similarity,
)
from explain_utils import (
    build_pruned_subgraph,
    node_only_inputs,
    process_graph,
    SiameseModel,
)
from gnn_explainer import DropIsolatedCEMExplainer, KeepAllSTEExplainer, NodeAwareSTEExplainer
from config import dump_config_to_json
import logging
log = logging.getLogger('gnn')


def _it_check_condition(it_num, threshold):
    """
    Utility function to make the code cleaner.

    Args:
        it_num: the iteration number.
        threshold: threshold at which the condition must be verfied.

    Return:
        True if it_num +1 is a multiple of the threshold.
    """
    return (it_num + 1) % threshold == 0


def reshape_and_split_tensor(tensor, n_splits: int):
    """Reshape and split a 2D tensor along the last dimension.

    Args:
      tensor: a [num_examples, feature_dim] tensor.  num_examples must be a
        multiple of `n_splits`.
      n_splits: int, number of splits to split the tensor into.

    Returns:
      splits: a list of `n_splits` tensors.  The first split is [tensor[0],
        tensor[n_splits], tensor[n_splits * 2], ...], the second split is
        [tensor[1], tensor[n_splits + 1], tensor[n_splits * 2 + 1], ...], etc..
    """
    feature_dim = tensor.shape[-1]
    # feature dim must be known, otherwise you can provide that as an input
    assert isinstance(feature_dim, int)
    tensor = tensor.view(-1, feature_dim * n_splits)
    return torch.split(tensor, feature_dim, dim=-1)


def batch_to(batch_inputs, device, non_blocking=False):
    return [
        t.to(device, non_blocking=non_blocking)
        if isinstance(t, torch.Tensor) else t
        for t in batch_inputs]


class TrainHelper(torch.nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self._model = model
        self._train_mode = config['training']['mode']
        self._loss_type = config['training']['loss']
        self._loss_opt = config['training']['opt']
        self._loss_margin = config['training']['margin']
        self._loss_gama = config['training']['gama']
        self._gv_regular_w = config['training']['graph_vec_regularizer_weight']
        self._s = config['training']['norm_neg_sampling_s']
        self._k = config['training']['n_sim_funcs']
        assert not self._loss_type.startswith('batch') or self._k >= 2

    def forward(self, labels, x_dict, edge_index_dict, edge_feat, batch_dict, batch_size: int) -> Dict[str, torch.Tensor]:
        model = self._model
        loss_type = self._loss_type
        graph_vectors = model(
            x_dict, edge_index_dict, edge_feat, batch_dict, batch_size
        )
        rloss_mean, rloss_max = torch.tensor(0.), torch.tensor(0.)
        if self._train_mode == 'pair':
            x, y = reshape_and_split_tensor(graph_vectors, 2)
            loss = pairwise_loss(x, y, labels,
                                 loss_type=loss_type,
                                 margin=self._loss_margin)
            # torch.no_grad() is buggy under torch.jit.script
            # Replace it with detachs is ok
            # with torch.no_grad():
            # optionally monitor the similarity between positive and negative pairs
            is_pos = (labels == 1).to(dtype=torch.float32, device="cpu")
            is_neg = 1 - is_pos
            n_pos = tf.sum(is_pos)
            n_neg = tf.sum(is_neg)
            sim = compute_similarity(loss_type, x.detach(), y.detach()).cpu()
            sim_pos = tf.sum(sim * is_pos) / (n_pos + 1e-8)
            sim_neg = tf.sum(sim * is_neg) / (n_neg + 1e-8)
        elif self._train_mode == 'triplet':
            x_1, y, z = reshape_and_split_tensor(graph_vectors, 3)
            loss = triplet_loss(x_1, y, x_1, z,
                                loss_type=loss_type,
                                margin=self._loss_margin)
            rloss_mean = loss.detach().mean().cpu()
            rloss_max = loss.detach().max().cpu()
            if self._loss_gama < 1e+3:
                delta = 1. if self._loss_type.endswith('cosine') else 0.
                loss = torch.log(
                    (torch.exp(self._loss_gama * loss)-delta).sum() + 1.) / self._loss_gama
            sim_pos = tf.mean(compute_similarity(
                loss_type, x_1.detach(), y.detach())).cpu()
            sim_neg = tf.mean(compute_similarity(
                loss_type, x_1.detach(), z.detach())).cpu()
        elif self._train_mode.startswith('batch'):
            is_pair = self._train_mode.endswith('pair')
            is_cosine = self._loss_type.endswith('cosine')
            k = self._k
            embeds = graph_vectors
            m, n = graph_vectors.shape
            m_range = list(range(m))
            # dists: m x m matrix
            if self._loss_type == 'margin':
                dists = torch.cdist(embeds, embeds, p=2.)
            elif self._loss_type == 'cosine':
                dists = 1 - pairwise_cosine_similarity(embeds, embeds)
            else:
                raise Exception(
                    f"{self._loss_type} is not supported with batch loss. ")
            ss = [i & (-k) for i in m_range]
            se = [(i & (-k)) + k for i in m_range]
            # sim_dists: m x (k - 1) matrix
            # ifs inside [] are not supported by torch script
            sim_dists = dists[
                [[i] for i in m_range], # dists[m x 1, m x (k - 1)]
                [[j for j in range(ss[i], se[i]) if j != i] for i in m_range]]
            # diff_dists: m x (m - k)
            diff_dists = torch.stack([
                torch.cat((dists[i, :ss[i]], dists[i, se[i]:])) for i in m_range])
            if self._loss_opt == 'circle':
                if self._s is not None:
                    w = -(n-2)*diff_dists - ((n-3)/2) * \
                        (1-diff_dists*diff_dists/4)
                    w = torch.softmax(w * self._s, dim=1)
                    ## int(j[0].item()): the convertion to int
                    ##      is a workaround for the type check of the torch jit.
                    _i = torch.tensor(m_range).view(m, 1)
                    _j = torch.multinomial(w, k-1)
                    ## Using _i, _j as indices rather than [_i, _j] is
                    ##  a workaround of a pytorch jit bug, indexing tensor with [_i, _j]
                    ##  behaves differently under pytorch and torch jit.
                    ### loss: m x k matrix
                    if is_pair:
                        loss = relu(sim_dists - self._loss_margin) + \
                            relu(1 - self._loss_margin - diff_dists[_i, _j])
                        # loss = torch.concat((
                        #     relu(sim_dists - self._loss_margin),
                        #     relu(1 - self._loss_margin - diff_dists[_i, _j])), dim=1)
                    else:
                        loss = relu(
                            self._loss_margin + sim_dists - diff_dists[_i, _j])
                else:
                    ## Totally m x (k - 1) x (m - k) items
                    if is_pair:
                        loss = relu(sim_dists - self._loss_margin).unsqueeze(2) + \
                            relu(1 - self._loss_margin -
                                 diff_dists).unsqueeze(1)
                    else:
                        loss = relu(self._loss_margin +
                                    sim_dists.unsqueeze(2) - diff_dists.unsqueeze(1))
                rloss_mean = loss.detach().mean().cpu()
                rloss_max = loss.detach().max().cpu()
                if self._loss_gama < 1e+3:
                    loss = torch.log(
                        (torch.exp(self._loss_gama * loss)-1.).sum() + 1.) / self._loss_gama
            elif self._loss_opt == 'log':
                loss = -torch.log(1/(1+sim_dists)+1e-10) - \
                    torch.log(1-1/(1+diff_dists)+1e-10)
                rloss_mean = loss.detach().mean().cpu()
                rloss_max = loss.detach().max().cpu()
            sim_pos = -sim_dists.detach().mean().cpu()
            sim_neg = -diff_dists.detach().mean().cpu()
        else:
            raise Exception(f'Unkown train mode {self._train_mode}')

        loss = loss.mean()
        if self._gv_regular_w > 0:
            graph_vec_scale = tf.mean(graph_vectors**2)
            grw = self._gv_regular_w
            loss += (grw * 0.5 * graph_vec_scale)
        else:
            # with torch.no_grad():
            graph_vec_scale = tf.mean(graph_vectors.detach()**2)

        loss.backward()

        loss = loss.detach().cpu()
        graph_vec_scale = graph_vec_scale.detach().cpu()

        return {
            'loss': loss,
            'rloss_mean': rloss_mean,
            'rloss_max': rloss_max,
            'graph_vec_scale': graph_vec_scale,
            'sim_pos': sim_pos,
            'sim_neg': sim_neg,
            'sim_diff': sim_pos - sim_neg
        }


class GNNModel:

    def __init__(self, config):
        """
        GNNModel initialization

        Args:
            config: global configuration
        """
        self._config = config
        self._model_name = self._get_model_name()

        checkpoint_dir = self._config['checkpoint_dir']
        self._checkpoint_path = os.path.join(checkpoint_dir, self._model_name)
        if not os.path.exists(self._checkpoint_path):
            os.makedirs(self._checkpoint_path, exist_ok=True)

        # Set random seeds
        seed = config['seed']
        random.seed(seed)
        np.random.seed(seed + 1)

        self._device = torch.device(config['device'])

        self._inited = False

        return

    def get_model_name(self):
        return self._model_name

    def _get_model_name(self):
        """Return the name of the model based to the configuration."""
        training_mode = self._config['training']['mode']
        feature_name = self._config['testing']['features_testing_path']
        feature_name = basename(dirname(dirname(feature_name)))
        model_key = self._config.get('args', {}).get('model', 'ggnn')
        model_name = "graph-{}-{}-{}".format(model_key,
                                             training_mode, feature_name)
        return model_name

    def _get_debug_str(self, mean_accumulated_metrics):
        """Return a string with the mean of the input values"""
        info_str = ', '.join([' %s %.6f' % (k, v)
                              for k, v in mean_accumulated_metrics.items()])
        return info_str

    def _create_encoder(self):
        config = self._config
        encoder_map = {
            'mlp': MLPEncoder,
            'hbmp': HBMPEncoder,
            'gru': GruEncoder,
            'embed': EmbeddingEncoder,
            'lin': LinearEncoder,
            'i2vattn': I2VAttn,
            'i2vrnn': I2vrnn,
        }
        name = config['encoder']['name']
        if config['encoder'][name] is None:
            aggr = encoder_map[name]()
        else:
            enc_kwargs = config['encoder'][name]
            model_key = config.get('args', {}).get('model')
            edge_vector_models = {
                'gin': 'gin_net',
                'sgformer': 'sgformer_net',
            }
            if name in ('hbmp', 'gru') and model_key in edge_vector_models:
                n_edge = config.get('edge_feature_dim')
                if n_edge is None:
                    net_name = edge_vector_models[model_key]
                    n_edge = config.get(net_name, {}).get('n_edge_feat_dim', 8)
                enc_kwargs = {**enc_kwargs, 'n_edge_feat_dim': n_edge}
            aggr = encoder_map[name](**enc_kwargs)
        return aggr

    def _create_aggr(self, name=None):
        config = self._config
        aggr_map = {
            'gated': GatedAggr,
            'set2set': Set2Set,
            'settrans': SetTransformerAggr,
            'softmax': SoftmaxAggr,
            'msoftv2': AdapMultiSoftmaxAggrV2,
        }
        aggr_net = config['aggr']['name'] if name is None else name
        aggr = aggr_map[aggr_net](**config['aggr'][aggr_net])
        return aggr

    def _checkpoint_path_for_restore(self, ckpt=None):
        """Same file as ``restore_model`` will load. ``None`` if no checkpoint."""
        if ckpt is not None and os.path.isfile(
                os.path.normpath(os.path.abspath(ckpt))):
            return os.path.normpath(os.path.abspath(ckpt))
        if self._config.get('checkpoint_name'):
            p = os.path.join(
                self._checkpoint_path, self._config['checkpoint_name'])
            if os.path.isfile(p):
                return os.path.normpath(os.path.abspath(p))
        p = self._latest_checkpoint()
        if p and os.path.isfile(p):
            return os.path.normpath(os.path.abspath(p))
        return None

    def _model_initialize(self):
        """Initialize the model"""
        if self._config['args']['model'] == 's2v_net':
            self._model = Structure2Vec(
                self._create_encoder(),
                self._create_aggr(),
                **self._config['s2v_net'],
            ).to(self._device)
            self._inited = True
        elif self._config['args']['model'] == 'ggnn':
            self._model = GGNN(
                self._create_encoder(),
                self._create_aggr(),
                **self._config['ggnn_net'],
            ).to(self._device)
            self._inited = True
        elif self._config['args']['model'] == 'gin':
            self._model = GIN(
                self._create_encoder(),
                self._create_aggr(),
                **self._config['gin_net'],
            ).to(self._device)
            self._inited = True
        elif self._config['args']['model'] == 'sgformer':
            self._model = SGFormer(
                self._create_encoder(),
                self._create_aggr(),
                **self._config['sgformer_net'],
            ).to(self._device)
            self._inited = True
        else:
            raise ValueError(
                f"Unsupported model: {self._config['args']['model']}. "
                "Expected one of s2v_net, ggnn, gin, or sgformer."
            )
        # print(self._model)
        return

    # optimizer=opt, net=net, iterator=iterator
    def _save_checkpoint(self, epoch):
        """save checkpoints"""
        path = os.path.join(self._checkpoint_path, f"checkpoint_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self._model.state_dict(),
            'optimizer_state_dict': self._optimizer.state_dict(),
        }, path)
        return path

    def _latest_checkpoint(self):
        cp_prefix = "checkpoint_"
        cp_postfix = ".pt"
        all_cps = sorted([
            (cp, int(cp[len(cp_prefix):cp.find(cp_postfix)]))
            for cp in os.listdir(self._checkpoint_path)
            if cp.endswith(cp_postfix) and cp.startswith(cp_prefix)
        ], key=lambda x: x[1], reverse=True)
        if len(all_cps) == 0:
            return None
        return os.path.join(self._checkpoint_path, all_cps[0][0])

    def _restore_model(self, ckpt=None):
        checkpoint = torch.load(ckpt, map_location=self._device)
        self._model.load_state_dict(checkpoint['model_state_dict'])
        if getattr(self, '_optimizer', None) is not None:
            self._optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        return {'epoch': epoch}

    def restore_model(self, ckpt=None):
        """Restore the model from the latest checkpoint"""
        if ckpt is not None:
            ckpt_to_restore = ckpt
        elif 'checkpoint_name' in self._config and self._config['checkpoint_name'] is not None:
            ckpt_to_restore = os.path.join(
                self._checkpoint_path, self._config['checkpoint_name'])
        else:
            ckpt_to_restore = self._latest_checkpoint()
        if ckpt_to_restore:
            log.info("Loading trained model from: {}".format(ckpt_to_restore))
            state = self._restore_model(ckpt_to_restore)
        else:
            log.info("No checkpoint to restore, initializing from scratch.")
            state = {}
        return state

    def restore_model_at_epoch(self, epoch: int):
        """Restore the model from the latest checkpoint"""
        ckpt_to_restore = os.path.join(
            self._checkpoint_path, f"checkpoint_{epoch}.pt")
        log.info(f"Loading trained model from: {ckpt_to_restore}")
        state = self._restore_model(ckpt_to_restore)
        return state

    def _embed_one_batch(self, *args):
        args = batch_to(args, self._device)
        self._model.eval()
        with torch.no_grad():
            eval_pairs = self._model(*args)
        return eval_pairs.detach()

    def _infer_one_batch(self, *args):
        loss = self._config['training']['loss']
        eval_pairs = self._embed_one_batch(*args)
        x, y = reshape_and_split_tensor(eval_pairs, 2)
        similarity = compute_similarity(loss, x, y)
        return similarity.cpu()

    def _run_evaluation(self, batch_generator):
        """
        Common operations for the dataset evaluation.
        Used with validation and testing.

        Args:
            batch_generator: provides batches of input data.
        """
        embeds_list = list()

        for batch_inputs in batch_generator.pairs():
            embeds = self._embed_one_batch(*batch_inputs)
            embeds_list.append(embeds)

        embeds = torch.cat(embeds_list)
        gids = batch_generator.get_group_ids()
        assert len(embeds) == len(gids)

        val_size = len(embeds)

        mrr1 = 0.
        recalls = [0, 0, 0, 0]
        recalls_rankf_raw = [0.01, 0.05, 0.10]
        recalls_rank = [1] + [int(r*val_size) for r in recalls_rankf_raw]
        pair_sizes = []
        skip_nexts, nfunc = 0, 0
        for anchor, gid in zip(embeds, gids):
            if skip_nexts > 0:
                skip_nexts -= 1
                continue
            dists = - \
                compute_similarity(
                    self._config['training']['loss'], embeds, anchor)
            ranks = rankdata(dists.cpu(), method='ordinal', nan_policy='raise')
            group = gids == gid
            group_size = sum(group)
            worest_rank = max(ranks[group]) - group_size + 1
            g_ranks = np.sort(ranks[group]) - np.array(list(range(sum(group))))
            g_ranks[g_ranks > recalls_rank[1]] = 1e+7
            mrr1 += (1 / g_ranks).mean()
            for j, it_rank in enumerate(recalls_rank):
                if it_rank >= worest_rank:
                    recalls[j] += 1
            skip_nexts = group_size
            pair_sizes.append(group_size)
            nfunc += 1
        mrr1 /= nfunc
        for i, recall in enumerate(recalls):
            recalls[i] = recall / nfunc

        log.info("AVG pair size: %.2f" % (sum(pair_sizes)/len(pair_sizes)))
        log.info("Pool size: %.2f. No. func: %d. " % (val_size, nfunc))
        log.info("mrr.01: %.4f" % mrr1)

        # Print the Recalls
        log.info("\t\tRecall@(%d): %.4f", 1, recalls[0])
        for limit, item in zip(recalls_rankf_raw, recalls[1:]):
            log.info("\t\tRecall@(%.2f): %.4f", limit, item)

        return mrr1, recalls

    def trace_model(self, batch_input):
        # Run on CPU to avoid GPU OOM with large PDG graphs.
        # This only initializes lazy PyG layers — no gradients needed.
        prev_device = self._device
        self._model.cpu()
        cpu_input = [t.cpu() if isinstance(t, torch.Tensor) else t
                     for t in batch_input]
        with torch.no_grad():
            _ = self._model(*cpu_input)
        self._model.to(prev_device)
        torch.cuda.empty_cache()

    # XLA_FLAGS=--xla_gpu_cuda_data_dir=$CONDA_PREFIX/lib
    def model_train(self, restore=None):
        """Run model training"""
        # Create a training and validation dataset
        training_set, validation_set = \
            build_train_validation_generators(self._config)

        # Model initialization
        self._model_initialize()
        batch_inputs, label = next(iter(training_set))
        self.trace_model(batch_inputs)  # runs on CPU internally
        trainHelper = TrainHelper(self._model, self._config)

        for name, parameters in self._model.named_parameters():
            print(name, ':', parameters.size())

        lr = self._config['training']['learning_rate']
        wd = self._config['training']['weight_decay']
        self._optimizer = torch.optim.Adam(
            self._model.parameters(), lr=lr, weight_decay=wd)

        # Model restoring
        epoch_counter = 0
        if restore:
            state = self.restore_model()
            epoch_counter = state['epoch'] + \
                1 if 'epoch' in state else epoch_counter

        # Logging
        print_after = self._config['training']['print_after']
        evaluate_after = self._config['training']['evaluate_after']
        run_initial_evaluation = self._config['training'].get('run_initial_evaluation', True)
        epoh_tolerate = self._config['training']['epoh_tolerate']
        clean_after = self._config['training']['clean_cache_after']

        clip_value = self._config['training']['clip_value']

        log.info("Starting model training!")

        t_start = time.time()

        best_mrr = 0
        best_mrr_ckpt = None
        cnt_from_last_best = 0
        accumulated_metrics = collections.defaultdict(list)

        # Iterates over the training data.
        it_num = 0

        # Init Data Loader
        # def worker_init(worker_id):
        #     training_set.reset_seed(worker_id)
        training_batch_generator = data.DataLoader(
            training_set, batch_size=None, persistent_workers=True,
            num_workers=1, prefetch_factor=3, pin_memory=True)
            # worker_init_fn=worker_init)

        # An initial full validation pass is useful for some runs, but very
        # expensive for sequence-heavy encoders such as HBMP.
        if run_initial_evaluation:
            self._run_evaluation(validation_set)
            self._save_checkpoint(-1)

        batch_inputs = None
        max_node_size, max_edge_size = 0, 0
        total_num_epochs = self._config['training']['num_epochs']
        while epoch_counter < self._config['training']['num_epochs']:
            log.info("Epoch %d", epoch_counter)

            self._model.train()
            training_set.step()

            for next_batch_inputs, labels in training_batch_generator:
                # Training step
                self._optimizer.zero_grad()
                if _it_check_condition(it_num, clean_after):
                    torch.cuda.empty_cache()

                # Overlay the data transfer with computation
                next_batch_inputs = batch_to(
                    next_batch_inputs, self._device, True)
                if batch_inputs is None:
                    batch_inputs = next_batch_inputs
                    continue

                try:
                    train_metrics = trainHelper(labels, *batch_inputs)
                except RuntimeError as e:
                    log.warning(e)
                    torch.cuda.empty_cache()
                    train_metrics = trainHelper(labels, *batch_inputs)

                batch_inputs = next_batch_inputs

                params = list(self._model.parameters())
                if clip_value > 0:
                    grad_scale = torch.nn.utils.clip_grad_norm_(
                        params, max_norm=clip_value).detach().cpu()
                else:
                    grad_scale = 0
                self._optimizer.step()
                param_scale = torch.sqrt(sum(
                    [torch.norm(p.detach().double()).cpu()**2 for p in params]))

                train_metrics['grad_scale'] = grad_scale
                train_metrics['param_scale'] = param_scale

                # Accumulate over minibatches to reduce variance
                for k, v in train_metrics.items():
                    accumulated_metrics[k].append(v)
                accumulated_metrics["npairs"].append(labels.shape[0])

                # Logging
                if _it_check_condition(it_num, print_after):

                    # Print the AVG for each metric
                    metrics_to_print = {k: np.mean(v)
                                        for k, v in accumulated_metrics.items()}
                    info_str = self._get_debug_str(metrics_to_print)
                    elapsed_time = time.time() - t_start
                    log.info('Iter %d, %s, time %.2fs' %
                             (it_num + 1, info_str, elapsed_time))

                    # Reset
                    accumulated_metrics = collections.defaultdict(list)

                it_num += 1

                if batch_inputs[0].shape[0] > max_node_size:
                    max_node_size = batch_inputs[0].shape[0]
                    log.debug(f"max batch node size: {max_node_size}")
                if batch_inputs[1].shape[1] > max_edge_size:
                    max_edge_size = batch_inputs[1].shape[1]
                    log.debug(f"max batch edge size: {max_edge_size}")

            elapsed_time = time.time() - t_start
            log.info("End of Epoch %d (elapsed_time %.2fs)",
                     epoch_counter, elapsed_time)

            # Run the evaluation every `evaluate_after` epoch:
            if _it_check_condition(epoch_counter, evaluate_after):
                log.info("Validation set")
                mrr, type_aucs = self._run_evaluation(validation_set)
                if mrr >= best_mrr:
                    cnt_from_last_best = 0
                    best_mrr = mrr
                    log.warning("best_mrr: %.4f", best_mrr)
                    # Save the model
                    best_mrr_ckpt = self._save_checkpoint(epoch_counter)
                    log.info("Model saved: {}".format(best_mrr_ckpt))
                    saved_ckpt = best_mrr_ckpt
                else:
                    cnt_from_last_best += evaluate_after
                    if _it_check_condition(epoch_counter, 10) or \
                            epoch_counter == total_num_epochs - 1:
                        saved_ckpt = self._save_checkpoint(epoch_counter)
                        log.info("Model saved: {}".format(saved_ckpt))

            if cnt_from_last_best > epoh_tolerate:
                break
            epoch_counter += 1

        return best_mrr, best_mrr_ckpt, saved_ckpt

    def model_validate(self):
        """Run model validation"""
        # Create a validation dataset
        _, validation_set = build_train_validation_generators(self._config)

        # Model initialization
        if not self._inited:
            self._model_initialize()
            self.restore_model()

        # Evaluate the validation set
        self._run_evaluation(validation_set)

        return

    def model_test(self, subname="test_out"):
        """Testing the GNN model on a single CSV with function pairs"""

        if subname is not None:
            out_dir = join(self._config['outputdir'], subname)
            os.makedirs(out_dir, exist_ok=True)
        else:
            out_dir = self._config['outputdir']

        infer_tasks = self._config['testing'].get('infer_tasks', [])
        if infer_tasks:
            t0 = infer_tasks[0]
            p0 = t0[1] if isinstance(t0, (list, tuple)) and len(t0) > 1 else None
            if isinstance(p0, str):
                if "testing_Dataset-1.pkl" in p0 and "last" not in p0:
                    out_dir = p0.replace("testing_Dataset-1.pkl", "last/testing_Dataset-1.pkl")
                elif "testing_Dataset-2.pkl" in p0 and "last" not in p0:
                    out_dir = p0.replace("testing_Dataset-2.pkl", "last/testing_Dataset-2.pkl")
                elif "testing_Dataset-3.pkl" in p0 and "last" not in p0:
                    out_dir = p0.replace("testing_Dataset-3.pkl", "last/testing_Dataset-3.pkl")
                elif "last" in p0 and p0.endswith(".pkl"):
                    out_dir = p0

        print(f"Testing tasks: {infer_tasks}")
        for infer_inp in infer_tasks:
            output_pkl: str | None = None
            if isinstance(infer_inp, (list, tuple)) and len(infer_inp) >= 2:
                output_pkl = os.path.normpath(infer_inp[1])
                output_name = basename(output_pkl)
                infer_inp = infer_inp[0]
            else:
                output_name = basename(infer_inp)[:-4] + ".pkl"

            batch_generator = build_testing_generator(
                self._config, infer_inp)

            # Model initialization
            if not self._inited:
                self._model_initialize()
                self.restore_model()
                print(
                    f"Tot. Param. {sum(p.numel() for p in self._model.parameters())}")

            batch_generator = data.DataLoader(
                batch_generator, batch_size=None, persistent_workers=False,
                num_workers=1, prefetch_factor=3, pin_memory=True)

            embeddings = []
            for batch_inputs in batch_generator:
                batch_inputs = batch_to(batch_inputs, self._device, True)
                batch_embeds = self._embed_one_batch(*batch_inputs).cpu()
                embeddings.append(batch_embeds)
            embeddings = torch.concat(embeddings, dim=0)

            infer_out = output_pkl if output_pkl is not None else join(out_dir, output_name)
            d = dirname(infer_out)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(infer_out, 'wb') as f:
                pickle.dump(embeddings, f)
            log.info("Result embeddings saved to {}".format(infer_out))

        return

    def extract_subgraph(self, edge_index, edge_feat, node_feat, edge_mask, graph_idx=None, keep_all_nodes=False):
        """
        Physically extract a subgraph.

        By default this is an edge-induced node subgraph: keep only nodes
        incident to selected edges and reindex them.
        When keep_all_nodes=True, only edges are filtered; all nodes and
        original node IDs are preserved. This is useful when evaluating
        model similarity after top-k edge retention, avoiding loss of node
        features when edges are removed.

        Args:
            edge_index: [2, num_edges] original edge indices
            edge_feat: [num_edges, edge_feat_dim] edge features
            node_feat: [num_nodes, node_feat_dim] node features
            edge_mask: [num_edges] boolean mask; True means keep the edge
            graph_idx: [num_nodes] graph index per node (optional)

        Returns:
            sub_edge_index: [2, num_sub_edges] reindexed edges
            sub_edge_feat: [num_sub_edges, edge_feat_dim] subgraph edge features
            sub_node_feat: [num_sub_nodes, node_feat_dim] subgraph node features
            sub_graph_idx: [num_sub_nodes] subgraph graph indices (if provided)
            node_mapping: dict {original node ID -> new node ID}
        """
        # 1. Extract subgraph edges
        sub_edge_index = edge_index[:, edge_mask]  # [2, num_sub_edges]
        sub_edge_feat = edge_feat[edge_mask]  # [num_sub_edges, feat_dim]

        if keep_all_nodes:
            num_nodes = node_feat.shape[0]
            node_mapping = {idx: idx for idx in range(num_nodes)}
            sub_graph_idx = graph_idx if graph_idx is not None else None
            return sub_edge_index, sub_edge_feat, node_feat, sub_graph_idx, node_mapping

        # 2. Collect all nodes involved in the subgraph (deduplicated)
        sub_nodes = torch.unique(sub_edge_index)  # [num_sub_nodes]
        num_sub_nodes = sub_nodes.numel()

        # 3. Build node mapping: original ID -> new ID (0, 1, 2, ...)
        node_mapping = {old_id.item(): new_id for new_id, old_id in enumerate(sub_nodes)}

        # 4. Reindex edges
        # Method 1: loop (slow but clear)
        # sub_edge_index_reindexed = torch.tensor([
        #     [node_mapping[src.item()], node_mapping[dst.item()]]
        #     for src, dst in sub_edge_index.t()
        # ], dtype=edge_index.dtype, device=edge_index.device).t()

        # Method 2: vectorized (fast)
        # Build a large mapping tensor
        max_node_id = edge_index.max().item() + 1
        node_map_tensor = torch.zeros(max_node_id, dtype=torch.long, device=edge_index.device)
        node_map_tensor[sub_nodes] = torch.arange(num_sub_nodes, device=edge_index.device)

        # Apply mapping
        sub_edge_index_reindexed = node_map_tensor[sub_edge_index]

        # 5. Extract subgraph node features
        if node_feat.dim() == 1:
            sub_node_feat = node_feat[sub_nodes]  # [num_sub_nodes]
        else:
            sub_node_feat = node_feat[sub_nodes]  # [num_sub_nodes, feat_dim]

        # 6. Handle graph_idx (if present)
        sub_graph_idx = None
        if graph_idx is not None:
            sub_graph_idx = graph_idx[sub_nodes]

        return sub_edge_index_reindexed, sub_edge_feat, sub_node_feat, sub_graph_idx, node_mapping


    def model_explain(self):
        explain_cfg = dict(self._config.get('explainer', {}))
        explain_root = self._config['explaining'].get('outputdir')
        out_dir = join(explain_root.replace("/0/",''), 'explanations')
        os.makedirs(out_dir, exist_ok=True)
        explain_data_path = self._config['explaining'].get('explain_data_path')
        print(f"outputdir: {out_dir}")
        print(f'explaining data path: {explain_data_path}')
        with open(explain_data_path, 'rb') as f:
            graph_pairs = pickle.load(f)

        max_pairs = explain_cfg.get('max_pairs')
        if max_pairs is not None:
            graph_pairs = graph_pairs[:max_pairs]
        log.info(f"Loaded {len(graph_pairs)} graph pairs for explanation")

        strategy = explain_cfg.get('strategy', 'ste_keep_all')
        if strategy not in {'ste_keep_all', 'cem_drop_isolated', 'node_aware_ste_drop_isolated'}:
            raise ValueError(f"Unknown explainer strategy: {strategy}")
        node_prune_mode = explain_cfg.get('node_prune_mode', 'keep_all')
        if strategy in {'cem_drop_isolated', 'node_aware_ste_drop_isolated'}:
            node_prune_mode = 'drop_isolated'

        metadata = {
            'strategy': strategy,
            'epochs': explain_cfg.get('epochs', 300),
            'lr': explain_cfg.get('lr', 0.01),
            'embed_loss_weight': explain_cfg.get('embed_loss_weight', 0.1),
            'edge_size': explain_cfg.get('edge_size', 0.0),
            'edge_ent': explain_cfg.get('edge_ent', 0.0),
            'cf_loss_weight': explain_cfg.get('cf_loss_weight', 0.0),
            'sim_loss_weight': explain_cfg.get('sim_loss_weight', 0.0),
            'fidelity_loss_weight': explain_cfg.get('fidelity_loss_weight', 1.0),
            'train_ratios': explain_cfg.get('train_ratios', [0.3, 0.5, 0.7, 0.9]),
            'batch_size': explain_cfg.get('batch_size', 1),
            'max_pairs': max_pairs,
            'explain_data_path': explain_data_path,
            'model_name': self.get_model_name(),
            'node_prune_mode': node_prune_mode,
            'train_objective': (
                'edge_weight_ste_keep_all'
                if strategy == 'ste_keep_all'
                else (
                    'node_aware_ste_drop_isolated'
                    if strategy == 'node_aware_ste_drop_isolated'
                    else 'cem_true_drop_isolated'
                )
            ),
            'cem_samples': explain_cfg.get('cem_samples', 20),
            'cem_elite_frac': explain_cfg.get('cem_elite_frac', 0.2),
            'cem_alpha': explain_cfg.get('cem_alpha', 0.7),
            'cem_noise_scale': explain_cfg.get('cem_noise_scale', 1.0),
        }
        with open(join(out_dir, 'explainer_config.json'), 'w') as f:
            json.dump(metadata, f, indent=2, sort_keys=True)

        if not self._inited:
            self._model_initialize()
            self.restore_model()
            print(f"Tot. Param. {sum(p.numel() for p in self._model.parameters())}")
        summary_path = join(out_dir, 'explanation_summary.pkl')
        explanation_results = []
        for key in graph_pairs[0][1].keys():
            if 'opc' in key:
                feature_type = 'opc'
            else:
                feature_type = 'features'

        model = SiameseModel(model=self._model)
        print(model)
        if metadata['strategy'] == 'cem_drop_isolated':
            explainer = DropIsolatedCEMExplainer(
                model=model,
                epochs=metadata['epochs'],
                train_ratios=metadata.get('train_ratios', [0.3, 0.5, 0.7, 0.9]),
                fidelity_loss_weight=metadata.get('fidelity_loss_weight', 1.0),
                cem_samples=metadata.get('cem_samples', 20),
                cem_elite_frac=metadata.get('cem_elite_frac', 0.2),
                cem_alpha=metadata.get('cem_alpha', 0.7),
                cem_noise_scale=metadata.get('cem_noise_scale', 1.0),
            )
        elif metadata['strategy'] == 'node_aware_ste_drop_isolated':
            explainer = NodeAwareSTEExplainer(
                model=model,
                epochs=metadata['epochs'],
                lr=metadata['lr'],
                edge_size=metadata['edge_size'],
                edge_ent=metadata['edge_ent'],
                train_ratios=metadata.get('train_ratios', [0.3, 0.5, 0.7, 0.9]),
                fidelity_loss_weight=metadata.get('fidelity_loss_weight', 1.0),
            )
        else:
            explainer = KeepAllSTEExplainer(
                model=model,
                epochs=metadata['epochs'],
                lr=metadata['lr'],
                embed_loss_weight=metadata['embed_loss_weight'],
                edge_size=metadata['edge_size'],
                edge_ent=metadata['edge_ent'],
                cf_loss_weight=metadata.get('cf_loss_weight', 0.0),
                sim_loss_weight=metadata.get('sim_loss_weight', 0.0),
                train_ratios=metadata.get('train_ratios', [0.3, 0.5, 0.7, 0.9]),
                fidelity_loss_weight=metadata.get('fidelity_loss_weight', 1.0),
            )
        explain_batch_size = max(1, int(metadata.get('batch_size', 1)))
        if metadata['strategy'] == 'cem_drop_isolated' and explain_batch_size != 1:
            log.info("Drop-isolated CEM uses one graph pair per explainer batch")
            explain_batch_size = 1
        log.info(f"Explainer mask optimization batch size: {explain_batch_size}")

        def build_pair_result(idx, graph1, graph2, edge_mask_a, edge_mask_b, original_sim):
            g1, f1 = [graph1['graph']], [graph1[feature_type]]
            g2, f2 = [graph2['graph']], [graph2[feature_type]]
            in1 = batch_to(process_graph(g1, f1), self._device)
            in2 = batch_to(process_graph(g2, f2), self._device)
            # Keep edges by percentage: from 100% down to 0%, step 1%
            keep_ratios = [i / 100.0 for i in range(100, -1, -1)]
            threshold_stats = {}
            for ratio in keep_ratios:
                threshold_key = f"{ratio:.2f}"
                # 1. Compute number of edges to keep
                num_orig_edges_a = in1[1].shape[1]
                num_orig_edges_b = in2[1].shape[1]
                num_keep_edges_a = int(num_orig_edges_a * ratio)
                num_keep_edges_b = int(num_orig_edges_b * ratio)

                # 2. Select top-k edges with highest weights
                if num_keep_edges_a > 0:
                    _, top_indices_a = torch.topk(edge_mask_a, num_keep_edges_a, largest=True)
                    mask_a_bool = torch.zeros_like(edge_mask_a, dtype=torch.bool)
                    mask_a_bool[top_indices_a] = True
                else:
                    mask_a_bool = torch.zeros_like(edge_mask_a, dtype=torch.bool)

                if num_keep_edges_b > 0:
                    _, top_indices_b = torch.topk(edge_mask_b, num_keep_edges_b, largest=True)
                    mask_b_bool = torch.zeros_like(edge_mask_b, dtype=torch.bool)
                    mask_b_bool[top_indices_b] = True
                else:
                    mask_b_bool = torch.zeros_like(edge_mask_b, dtype=torch.bool)

                # 3. Record original graph sizes
                num_orig_nodes_a = in1[0].shape[0]
                num_orig_nodes_b = in2[0].shape[0]

                num_sub_edges_a = mask_a_bool.sum().item()
                num_sub_edges_b = mask_b_bool.sum().item()
                edge_percent_a = (num_sub_edges_a / num_orig_edges_a) if num_orig_edges_a > 0 else 0
                edge_percent_b = (num_sub_edges_b / num_orig_edges_b) if num_orig_edges_b > 0 else 0

                # 4. Optionally prune nodes with no retained incident edges
                in1_sub = build_pruned_subgraph(
                    in1, mask_a_bool, metadata['node_prune_mode'])
                in2_sub = build_pruned_subgraph(
                    in2, mask_b_bool, metadata['node_prune_mode'])

                num_sub_nodes_a = in1_sub[0].shape[0]
                num_sub_nodes_b = in2_sub[0].shape[0]
                node_percent_a = (num_sub_nodes_a / num_orig_nodes_a) if num_orig_nodes_a > 0 else 0
                node_percent_b = (num_sub_nodes_b / num_orig_nodes_b) if num_orig_nodes_b > 0 else 0

                # 5. Compute subgraph similarity
                subgraph_sim = 0.0
                if ratio == 0.0:
                    with torch.no_grad():
                        z_a_sub, z_b_sub = model(
                            *node_only_inputs(in1), *node_only_inputs(in2))
                        subgraph_sim = self.compute_similarity(
                            z_a_sub, z_b_sub).item()
                elif num_sub_edges_a == 0 or num_sub_edges_b == 0:
                    # Preserve legacy non-0.00 behavior: empty-edge subgraph similarity is 0
                    subgraph_sim = 0.0
                    log.warning(f"Empty subgraph at ratio {ratio:.2f}: "
                               f"edges_a={num_sub_edges_a}, edges_b={num_sub_edges_b}")
                else:
                    with torch.no_grad():
                        z_a_sub, z_b_sub = model(*in1_sub, *in2_sub)
                        subgraph_sim = self.compute_similarity(z_a_sub, z_b_sub).item()

                # 6. Store statistics
                threshold_stats[threshold_key] = {
                    'keep_ratio': ratio,
                    'edge_percent_a': edge_percent_a,
                    'edge_percent_b': edge_percent_b,
                    'node_percent_a': node_percent_a,
                    'node_percent_b': node_percent_b,
                    'subgraph_similarity': subgraph_sim,
                    'decline': original_sim - subgraph_sim,
                    'num_sub_nodes_a': num_sub_nodes_a,
                    'num_sub_nodes_b': num_sub_nodes_b,
                    'num_sub_edges_a': num_sub_edges_a,
                    'num_sub_edges_b': num_sub_edges_b,
                }
            # import pprint
            # pprint.pprint(threshold_stats)
            # exit()
            # Save results
            save_data = {
                'pair_id': idx,
                'graph_a': graph1,
                'graph_b': graph2,
                'original_similarity': original_sim,
                'threshold_stats': threshold_stats,
                'explainer_config': metadata,
                'masks': {
                    'mask_a': edge_mask_a.detach().cpu(),
                    'mask_b': edge_mask_b.detach().cpu()
                }
            }
            return save_data

        def edge_count(graph):
            return len(graph['graph'][0])

        for batch_start in range(0, len(graph_pairs), explain_batch_size):
            batch_pairs = list(enumerate(
                graph_pairs[batch_start: batch_start + explain_batch_size],
                start=batch_start
            ))
            log.info(
                f"Explaining batch {batch_start + 1}-"
                f"{min(batch_start + explain_batch_size, len(graph_pairs))}/"
                f"{len(graph_pairs)}"
            )

            valid_items = []
            for idx, (graph1, graph2) in batch_pairs:
                num_edges_1 = edge_count(graph1)
                num_edges_2 = edge_count(graph2)
                if num_edges_1 == 0 or num_edges_2 == 0:
                    log.warning(f"Skipping pair {idx+1}: graph has no edges "
                            f"(edges_1={num_edges_1}, edges_2={num_edges_2})")
                    continue
                valid_items.append((idx, graph1, graph2, num_edges_1, num_edges_2))

            if not valid_items:
                continue

            g1_batch = [item[1]['graph'] for item in valid_items]
            f1_batch = [item[1][feature_type] for item in valid_items]
            g2_batch = [item[2]['graph'] for item in valid_items]
            f2_batch = [item[2][feature_type] for item in valid_items]
            in1_batch = batch_to(process_graph(g1_batch, f1_batch), self._device)
            in2_batch = batch_to(process_graph(g2_batch, f2_batch), self._device)

            with torch.no_grad():
                z_a_orig, z_b_orig = model(*in1_batch, *in2_batch)
                original_sims = self.compute_similarity(z_a_orig, z_b_orig).detach().cpu()

            edge_mask_a_batch, edge_mask_b_batch = explainer.explain_graph_pair(
                *in1_batch, *in2_batch
            )
            edge_counts_a = [item[3] for item in valid_items]
            edge_counts_b = [item[4] for item in valid_items]
            edge_masks_a = list(torch.split(edge_mask_a_batch, edge_counts_a))
            edge_masks_b = list(torch.split(edge_mask_b_batch, edge_counts_b))

            for local_i, (idx, graph1, graph2, _num_edges_1, _num_edges_2) in enumerate(valid_items):
                save_data = build_pair_result(
                    idx,
                    graph1,
                    graph2,
                    edge_masks_a[local_i],
                    edge_masks_b[local_i],
                    float(original_sims[local_i].item()),
                )
                explanation_results.append(save_data)


        with open(summary_path, 'wb') as f:
            pickle.dump(explanation_results, f)
        log.info(f"Explanation completed. Results saved to {out_dir}")

    def compute_similarity(self, z_a, z_b):
        """
        Compute cosine similarity between pairs of embedding vectors.
        """
        z_a = F.normalize(z_a, p=2, dim=-1)
        z_b = F.normalize(z_b, p=2, dim=-1)
        # (z_a * z_b).sum(dim=-1) returns per-sample similarity in the batch
        return (z_a * z_b).sum(dim=-1)
