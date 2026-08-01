from os.path import join, basename
import json
import os
import random
import string
import coloredlogs
import logging

from runtime_paths import CODE_ROOT, expand_runtime_vars

LOG_NAME = 'gnn'
log = logging.getLogger(LOG_NAME)


def random_str(size):
    chars = string.ascii_letters + string.digits
    return ''.join(random.sample(chars, size))


def set_logger_filehandler(log_name, debug, outputdir, mode="train"):
    """
    Set logger level, syntax, and logfile

    Args:
        debug: if True, set the log level to DEBUG
        outputdir: path of the output directory for the logfile
    """
    log = logging.getLogger(log_name)

    fh = logging.FileHandler(os.path.join(
        outputdir, '{}_{}_{}.log'.format(log_name, mode, random_str(4))))
    fh.setLevel(logging.DEBUG)

    fmt = '%(asctime)s %(levelname)s:: %(message)s'
    formatter = coloredlogs.ColoredFormatter(fmt)
    fh.setFormatter(formatter)
    log.addHandler(fh)

    if debug:
        loglevel = 'DEBUG'
    else:
        loglevel = 'INFO'
    coloredlogs.install(fmt=fmt,
                        datefmt='%H:%M:%S',
                        level=loglevel,
                        logger=log)
    return log, fh


def dump_config_to_json(config, outputdir):
    """
    Dump the configuration file to JSON

    Args:
        config: a dictionary with model configuration
        outputdir: path of the output directory
    """
    with open(os.path.join(outputdir, "config.json"), "w") as f_out:
        json.dump(config, f_out)
    return


def load_config_from_json(workingdir):
    """
    Load the configuration file of current workdir.

    Args:
        workingdir: path of the workdir
    """
    config_fp = os.path.join(workingdir, "config.json")
    with open(config_fp, "r") as f:
        config = expand_runtime_vars(json.load(f))
    return config

def resolve_datasetone_inputdir(inputdir):
    """Prefer the common-pkl-filtered Dataset-1 CSV directory when available."""
    inputdir = os.path.normpath(inputdir)
    if os.path.exists(os.path.join(inputdir, "training_Dataset-1.csv")):
        return inputdir

    filtered_dir = os.path.join(inputdir, "Dataset-1_common_pkl_filtered")
    if os.path.exists(os.path.join(filtered_dir, "training_Dataset-1.csv")):
        return filtered_dir

    dataset_dir = os.path.join(inputdir, "Dataset-1")
    if os.path.exists(os.path.join(dataset_dir, "training_Dataset-1.csv")):
        return dataset_dir

    return dataset_dir

def update_config_datasetone(config_dict, inputdir, outputdir, featuresdir, feature_json_name, explain=None, explain_data_path=None, explain_outputdir=None):
    """Config for Dataset-1."""
    inputdir = resolve_datasetone_inputdir(inputdir)

    # Training
    func_csv_fn = "training_Dataset-1.csv"
    config_dict['training']['df_train_path'] = \
        os.path.join(inputdir, func_csv_fn)
    config_dict['training']['features_train_path'] = \
        os.path.join(
            featuresdir, 'Dataset-1_training',
            feature_json_name)

    # Validation
    valdir = os.path.join(inputdir, "pairs", "validation")
    config_dict['validation'] = dict(
        func_info_csv_path=os.path.join(valdir, "validation_functions.csv"),
        features_validation_path=os.path.join(
            featuresdir, 'Dataset-1_validation',
            feature_json_name)
    )

    # Testing
    testing_csv = os.path.join(inputdir, "testing_Dataset-1_with_size.csv")
    if not os.path.exists(testing_csv):
        testing_csv = os.path.join(inputdir, "testing_Dataset-1.csv")
    config_dict['testing'] = dict(
        infer_tasks=[
            (
                testing_csv,
                os.path.join(outputdir, "testing_Dataset-1.pkl"),
            )
        ],
        features_testing_path=os.path.join(
            featuresdir, 'Dataset-1_testing',
            feature_json_name)
    )
    # explaining
    config_dict['explaining'] = dict(
        outputdir = explain_outputdir or outputdir,
        explain_data_path = explain_data_path
    ) if explain_data_path is not None else dict()

def update_config_datasettwo(config_dict, inputdir, outputdir, featuresdir, feature_json_name):
    """Config for Dataset-2."""
    inputdir = os.path.join(inputdir, "Dataset-2") if "Dataset-2" not in inputdir else inputdir

    # Testing
    config_dict['testing'] = dict(
        infer_tasks=[
            (
                os.path.join(inputdir, "testing_Dataset-2_with_size.csv"),
                os.path.join(outputdir, "testing_Dataset-2.pkl"),
            )
        ],
        features_testing_path=os.path.join(
            featuresdir, 'Dataset-2_testing',
            feature_json_name)
    )

def update_config_datasetthree(config_dict, inputdir, outputdir, featuresdir, feature_json_name, explain=None, explain_data_path=None, explain_outputdir=None):
    """Config for Dataset-3."""
    inputdir = os.path.join(inputdir, "Dataset-3") if "Dataset-3" not in inputdir else inputdir

    # Testing
    config_dict['testing'] = dict(
        infer_tasks=[
            (
                os.path.join(inputdir, "testing_Dataset-3_with_size.csv"),
                os.path.join(outputdir, "testing_Dataset-3.pkl"),
            )
        ],
        features_testing_path=os.path.join(
            featuresdir, 'Dataset-3_testing',
            feature_json_name)
    )
    # explaining
    config_dict['explaining'] = dict(
        outputdir = explain_outputdir or outputdir,
        explain_data_path = explain_data_path
    ) if explain_data_path is not None else dict()

def get_config(args):
    """The default configs."""
    NODE_STATE_DIM = 32
    EDGE_STATE_DIM = 8
    GRAPH_REP_DIM = 128

    config_dict = dict(
        s2v_net=dict(),
        ggnn_net=dict(
            n_node_feat_dim=NODE_STATE_DIM,
            n_edge_feat_dim=EDGE_STATE_DIM,
            layer_groups=[1, 1, 1, 1, 1, 1],
            n_message_net_layers=3,
            skip_mode=0, # 0<-no skip, 1<-trival add, 2<-adap skip
            output_mode=0, # 0<-plain, 1<-concat hiddens, 2<-attention
            concat_skip=0,
            num_query=4, # used when output_mode==2
            n_atte_layers=0, # used when output_mode==2
            layer_aggr="add",
            layer_aggr_kwargs=dict(),
            feat_type=None
        ),
        gin_net=dict(
            n_node_feat_dim=NODE_STATE_DIM,
            n_edge_feat_dim=EDGE_STATE_DIM,
            num_layers=5,
            num_mlp_layers=2,
            train_eps=True,
            eps=0.0,
            use_batch_norm=True,
            output_mode="last",
            feat_type=None,
        ),
        sgformer_net=dict(
            n_node_feat_dim=NODE_STATE_DIM,
            n_edge_feat_dim=EDGE_STATE_DIM,
            num_layers=1,
            num_heads=1,
            alpha=0.5,
            dropout=0.5,
            use_bn=True,
            use_residual=True,
            use_weight=True,
            use_graph=True,
            use_act=False,
            graph_weight=0.8,
            aggregate="add",
            gnn_layers=2,
            feat_type=None,
        ),
        encoder=dict(
            name='embed',
            hbmp=dict(
                hbmp_config=dict(
                    embed_size=500+2,
                    embed_dim=32,
                    hidden_dim=16,
                    seq_limit=48,
                    layers=1,
                    dropout=0.05,
                    proj_size=0,
                )
            ),
            gru=dict(
                c=dict(
                    embed_size=500+2,
                    embed_dim=32,
                    hidden_dim=16,
                    seq_limit=48,
                    layers=1,
                    proj_size=0,
                )
            ),
            mlp=dict(
                n_node_feat_dim=NODE_STATE_DIM,
                n_edge_feat_dim=EDGE_STATE_DIM,
            ),
            embed=dict(
                n_node_feat_dim=NODE_STATE_DIM,
                n_edge_feat_dim=EDGE_STATE_DIM,
                n_node_attr=195,
                n_edge_attr=4,
                n_pos_enc=4,
            ),
        ),
        aggr=dict(
            name='msoftv2',
            gated=dict(
                n_node_trans=1,
                n_hidden_channels=GRAPH_REP_DIM * 2,
                n_out_channels=GRAPH_REP_DIM,
                gated=True,
            ),
            softmax=dict(
                out_channels=GRAPH_REP_DIM,
                n_graph_trans=0,
            ),
            msoftv2=dict(
                num_querys=6,
                hidden_channels=GRAPH_REP_DIM//2,
                n_node_trans=1,
                n_agg_trans=1,
                q_scale=1.,
                out_method='lin',
            ),
            set2set=dict(
                out_channels=GRAPH_REP_DIM,
                processing_steps=5,
                num_layers=1,
            ),
            ## Settrans cost too much memory ...
            ## Needing modification.
            settrans=dict(
                channels=NODE_STATE_DIM,
                num_seed_points=4,
                num_encoder_blocks=1,
                num_decoder_blocks=0,
                heads=1,
                concat=True,
                layer_norm=True,
                dropout=0.,
            ),
        ),

        used_subgraphs=[1, 2, 3, 4],
        max_vertices=-1,
        edge_feature_dim=EDGE_STATE_DIM,

        training=dict(
            # Choices: ['pair', 'triplet', 'batch', 'batch_pair']
            mode="batch_pair",
            # Alternative is 'hamming' ('margin' == -euclidean)
            loss='cosine',
            opt='circle',
            gama=2.,
            margin=0.40,
            norm_neg_sampling_s=1.0,
            # A small regularizer on the graph vector scales to avoid the graph
            # vectors blowing up.  If numerical issues is particularly bad in
            # the model we can add `snt.LayerNorm` to the outputs of each layer
            # , the aggregated messages and aggregated node representations to
            # keep the network activation scale in  reasonable range.
            graph_vec_regularizer_weight=1e-8,
            # Add gradient clipping to avoid large gradients.
            clip_value=10.0,
            learning_rate=1e-3,
            weight_decay=0.0,
            # decay_steps=10000,
            # decay_rate=1.0,
            num_epochs=args.num_epochs,
            batch_size=40,
            max_num_nodes=220000,
            max_num_edges=400000,
            n_sim_funcs=4,
            epoh_tolerate=1e+7,
            clean_cache_after=1e+7,
            evaluate_after=1,
            print_after=1250),
        validation=dict(),
        testing=dict(),
        explaining=dict(),
        explainer=dict(
            epochs=300,
            lr=0.01,
            embed_loss_weight=1.0,
            edge_size=0.005,
            edge_ent=0.1,
            batch_size=1,
            max_pairs=None,
        ),
        tunning=dict(
            run_test=["last"],
        ),
        outputdir=args.outputdir,

        device=args.device,
        batch_size=200,
        checkpoint_dir=args.outputdir,
        seed=11
    )
    update_config(config_dict, args)

    return config_dict


def update_config(config_dict, args):
    if args.dataset == 'one':
        if args.explain:
            update_config_datasetthree(
                config_dict, args.inputdir, args.outputdir, args.featuresdir, args.feature_json_name, args.explain, args.explain_data_path, getattr(args, 'explain_outputdir', None))
        else:
            update_config_datasetone(
                config_dict, args.inputdir, args.outputdir, args.featuresdir, args.feature_json_name)
    if args.dataset == 'two':
        update_config_datasettwo(
            config_dict, args.inputdir, args.outputdir, args.featuresdir, args.feature_json_name)
    if args.dataset == 'three':
        if args.explain:
            update_config_datasetthree(
                config_dict, args.inputdir, args.outputdir, args.featuresdir, args.feature_json_name, args.explain, args.explain_data_path, getattr(args, 'explain_outputdir', None))
        else:
            update_config_datasetthree(
                config_dict, args.inputdir, args.outputdir, args.featuresdir, args.feature_json_name, )
    if args.device is not None:
        config_dict['device'] = args.device

    explainer_cfg = config_dict.setdefault('explainer', {})
    if getattr(args, 'explainer_edge_size', None) is not None:
        explainer_cfg['edge_size'] = args.explainer_edge_size
    if getattr(args, 'explainer_edge_ent', None) is not None:
        explainer_cfg['edge_ent'] = args.explainer_edge_ent
    if getattr(args, 'explainer_embed_loss_weight', None) is not None:
        explainer_cfg['embed_loss_weight'] = args.explainer_embed_loss_weight
    if getattr(args, 'explainer_epochs', None) is not None:
        explainer_cfg['epochs'] = args.explainer_epochs
    if getattr(args, 'explainer_lr', None) is not None:
        explainer_cfg['lr'] = args.explainer_lr
    if getattr(args, 'explainer_batch_size', None) is not None:
        explainer_cfg['batch_size'] = args.explainer_batch_size
    if getattr(args, 'explainer_max_pairs', None) is not None:
        explainer_cfg['max_pairs'] = args.explainer_max_pairs
    if getattr(args, 'explainer_train_ratios', None) is not None:
        explainer_cfg['train_ratios'] = [
            float(r) for r in args.explainer_train_ratios.split(',') if r.strip()
        ]
    if getattr(args, 'explainer_strategy', None) is not None:
        explainer_cfg['strategy'] = args.explainer_strategy
    if getattr(args, 'explainer_node_prune_mode', None) is not None:
        explainer_cfg['node_prune_mode'] = args.explainer_node_prune_mode
    if getattr(args, 'explainer_cem_samples', None) is not None:
        explainer_cfg['cem_samples'] = args.explainer_cem_samples
    if getattr(args, 'explainer_cem_elite_frac', None) is not None:
        explainer_cfg['cem_elite_frac'] = args.explainer_cem_elite_frac
    if getattr(args, 'explainer_cem_alpha', None) is not None:
        explainer_cfg['cem_alpha'] = args.explainer_cem_alpha
    if getattr(args, 'explainer_cem_noise_scale', None) is not None:
        explainer_cfg['cem_noise_scale'] = args.explainer_cem_noise_scale
    return config_dict


def stat_model(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel()
                        for p in model.parameters() if p.requires_grad)
    return total_num, trainable_num
