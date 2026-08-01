import argparse
import logging
import os
import sys
import json
import re
from os.path import join, basename, isdir
from datetime import datetime
import collections.abc
from config import (
    LOG_NAME,
    dump_config_to_json,
    expand_runtime_vars,
    get_config,
    load_config_from_json,
    set_logger_filehandler,
    update_config,
)
from runtime_paths import DATA_ROOT
from gnn_model import GNNModel
log = None

def generate_output_dir(args, base_output_dir="Outputs", custom_desc=None):

    currentDateAndTime = datetime.now()
    currentTime = currentDateAndTime.strftime("%m%d_%H%M%S")
    custom_desc = custom_desc + '-' if custom_desc is not None else 'default'
    outdirname = f"Output-{custom_desc}-{currentTime}"
    outputdir = join(base_output_dir, outdirname)
    # From Models/, repo-local bases are like "Outputs/EXPs/...". Bases that are
    # absolute or already escape via ".." (e.g. another disk) must not get an
    # extra "../" prefix.
    norm = os.path.normpath(base_output_dir)
    if os.path.isabs(base_output_dir) or norm.split(os.sep)[0] == "..":
        return outputdir
    return "../" + outputdir

def update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def find_latest_checkpoint_epoch(outputdir):
    pattern = re.compile(r"checkpoint_(-?\d+)\.pt$")
    latest = None
    if not os.path.isdir(outputdir):
        return None
    for root, _dirs, files in os.walk(outputdir):
        for name in files:
            match = pattern.match(name)
            if match is None:
                continue
            epoch = int(match.group(1))
            latest = epoch if latest is None else max(latest, epoch)
    return latest


def apply_resume_runtime_overrides(config, args):
    """Keep saved run settings intact while allowing runtime-only overrides."""
    config['outputdir'] = args.outputdir
    config['checkpoint_dir'] = args.outputdir
    if args.device is not None:
        config['device'] = args.device
    return config


def iter_configs(args):
    COMMAN = "common"
    with open(args.cfg, "r") as f:
        tunning_params = expand_runtime_vars(json.load(f))
    base_output_dir = args.outputdir if args.outputdir is not None else "Results-debug"
    common_config = {}
    reserved_config = {}
    if COMMAN in tunning_params:
        common_config = tunning_params[COMMAN]
        del tunning_params[COMMAN]
    if 'explainer' in tunning_params:
        reserved_config['explainer'] = tunning_params['explainer']
        del tunning_params['explainer']
    log_fh = None
    global log
    for desc, params in tunning_params.items():
        repeating = params.get('repeating', 1)
        if getattr(args, 'repeats', None) is not None:
            repeating = args.repeats
        if (
            not args.test
            and not args.explain
            and not getattr(args, 'validate', False)
            and not getattr(args, 'resume', False)
        ):
            args.outputdir = None
        # Apply common config args first, then group-specific args (later overrides earlier)
        if "args" in common_config:
            for key, val in common_config['args'].items():
                setattr(args, key, val)
        if "args" in params:
            for key, val in params['args'].items():
                setattr(args, key, val)

        if args.featuresdir is None or not isdir(args.featuresdir):
            print("[!] Non existing featuresdir: {}".format(args.featuresdir))
            return

        if args.outputdir is None:
            args.outputdir = generate_output_dir(args, base_output_dir, desc)

        # Create the output directory
        if not isdir(args.outputdir):
            os.makedirs(args.outputdir, exist_ok=True)
            print("Created outputdir: {}".format(args.outputdir))

        testing = params.get('is_testing', False)
        explaining = params.get('is_explaining', False)
        if args.test:
            testing = True
        if args.explain:
            explaining = True
        validating = getattr(args, 'validate', False)
        item_outputdir = args.outputdir
        for idx in range(repeating):
            only_repeat = getattr(args, 'only_repeat', None)
            if only_repeat is not None and idx != only_repeat:
                continue
            resume_training = False
            if repeating > 1:
                args.outputdir = join(item_outputdir, str(idx))
                if not isdir(args.outputdir):
                    os.makedirs(args.outputdir, exist_ok=True)
                    print("Created outputdir: {}".format(args.outputdir))

            # Create logger
            if log_fh is not None:
                log.removeHandler(log_fh)
            log_outputdir = args.outputdir
            if explaining and getattr(args, 'explain_outputdir', None) is not None:
                log_outputdir = args.explain_outputdir
                os.makedirs(log_outputdir, exist_ok=True)
            log, log_fh = set_logger_filehandler(LOG_NAME, args.debug,
                                                 log_outputdir, "tunning")

            resuming_saved_run = False
            if testing or explaining or validating:
                config = load_config_from_json(args.outputdir)
                config = update_config(config, args)
            elif getattr(args, 'resume', False) and os.path.isfile(join(args.outputdir, "config.json")):
                config = load_config_from_json(args.outputdir)
                config = apply_resume_runtime_overrides(config, args)
                resume_training = find_latest_checkpoint_epoch(args.outputdir) is not None
                resuming_saved_run = True
            else:
                config = get_config(args)
            # Do not merge template-cfg common/params over a saved run: doing so
            # could overwrite the saved architecture and break checkpoint loading.
            if not (testing or explaining or validating or resuming_saved_run):
                update(config, common_config)
                update(config, params)
            update(config, reserved_config)
            if testing or explaining or validating:
                config = update_config(config, args)

            # config.json from a prior run stores outputdir/checkpoint_dir relative to
            # the old layout (e.g. ../Outputs/... on another disk). Keep the live
            # repeat directory from CLI (-o / --resume-output-dir).
            if getattr(args, 'resume', False):
                config = apply_resume_runtime_overrides(config, args)
            elif validating or testing or explaining:
                config['outputdir'] = args.outputdir
                config['checkpoint_dir'] = args.outputdir

            ckpt_name = getattr(args, 'checkpoint', None)
            if ckpt_name and validating:
                config['checkpoint_name'] = ckpt_name

            if getattr(args, 'resume', False) and not (testing or explaining):
                latest_epoch = find_latest_checkpoint_epoch(args.outputdir)
                target_epoch = config['training']['num_epochs'] - 1
                if latest_epoch is not None and latest_epoch >= target_epoch:
                    print(f"Skip completed repeat: {args.outputdir} (latest checkpoint epoch {latest_epoch})")
                    continue
                resume_training = latest_epoch is not None
                if resume_training:
                    print(f"Resume repeat: {args.outputdir} from checkpoint epoch {latest_epoch}")

            yield config, desc, testing, explaining, resume_training, validating

def model_train(gnn_model: GNNModel, config, desc, restore=False):
    log.info("Running model training")
    if not restore:
        dump_config_to_json(config, config['outputdir'])
    best_val_auc, best_val_ckpt, last_ckpt = gnn_model.model_train(restore=restore)
    dump_config_to_json(config, config['outputdir'])
    log.info(f"{desc}:\t{best_val_auc}")

    # Reload checkpoints for testing.
    # for test_desc in config['tunning']['run_test']:
    #     if 'best' == test_desc:
    #         gnn_model.restore_model(best_val_ckpt)
    #         gnn_model.model_test(test_desc)
    #     elif 'last' == test_desc:
    #         gnn_model.restore_model(last_ckpt)
    #         gnn_model.model_test(test_desc)
    #     elif isinstance(test_desc, int):
    #         gnn_model.restore_model_at_epoch(test_desc)
    #         gnn_model.model_test(f"ckpt_{test_desc}")


def model_test(gnn_model: GNNModel, test_outdir):
    log.info("Running model testing.")
    gnn_model.model_test(test_outdir)


def model_validate(gnn_model: GNNModel):
    log.info("Running model validation.")
    gnn_model.model_validate()


def model_explain(gnn_model: GNNModel):
    log.info("Running model explaining.")
    gnn_model.model_explain()

def main():
    parser = argparse.ArgumentParser(
        prog="ml-bcsd-models",
        description="Train, validate, test, or explain an ML-BCSD graph model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--debug", action="store_true", help="Enable debug mode")
    group0 = parser.add_mutually_exclusive_group(required=True)
    group0.add_argument("--train", action="store_true", help="Train the model")
    group0.add_argument("--validate", action="store_true", help="Run model validation")
    group0.add_argument("--test", action="store_true", help="Run model test")
    group0.add_argument("--explain", action="store_true", help="Run model explanation")
    # Configure most options in cfgs/xxx.json; only flexible overrides are listed here
    parser.add_argument("--inputdir", default=str(DATA_ROOT / "DBs"),
                        help="Path to the Input dir (DBs)")
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use for training/testing (default: cuda)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["one", "two", "three"],
        help="Dataset to use for training/testing",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        required=False,
        default=50,
        help="Number of epochs to train the model (default: 50)",
    )
    parser.add_argument(
        "--cfg",
        required=True,
        help="Path to the configuration file (JSON format)",
    )
    parser.add_argument(
        "--test_outdir",
        required=False,
        help="Output directory for test results",
    )
    parser.add_argument('--label', required=False, default=None,
                        help='label are part of the output dir name. ')

    parser.add_argument('-o', '--outputdir', required=False, default=None,
                        help='Output dir')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training in an existing output directory; completed repeat subdirs are skipped and interrupted ones continue from the latest checkpoint')
    parser.add_argument(
        '--checkpoint',
        default=None,
        help=(
            'When validating, load this file inside the run checkpoint subdir '
            '(e.g. checkpoint_49.pt). Default: latest checkpoint.'
        ),
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=None,
        help=(
            'Override the config repeat count. Use --repeats 10 to request '
            "the paper-reported number of executions; this does not recover "
            'the historical run identities or seeds.'
        ),
    )
    parser.add_argument(
        '--only-repeat',
        type=int,
        default=None,
        help='With multi-repeat configs, only run this repeat index (0-based).',
    )
    parser.add_argument('--explain_outputdir', required=False, default=None,
                        help='Directory where explanation artifacts should be written; defaults to outputdir')
    parser.add_argument('--explainer_edge_size', type=float, required=False, default=None,
                        help='Override explainer edge-size regularization coefficient')
    parser.add_argument('--explainer_edge_ent', type=float, required=False, default=None,
                        help='Override explainer edge-entropy regularization coefficient')
    parser.add_argument('--explainer_embed_loss_weight', type=float, required=False, default=None,
                        help='Override explainer embedding reconstruction loss coefficient')
    parser.add_argument('--explainer_epochs', type=int, required=False, default=None,
                        help='Override explainer optimization epochs')
    parser.add_argument('--explainer_lr', type=float, required=False, default=None,
                        help='Override explainer learning rate')
    parser.add_argument('--explainer_batch_size', type=int, required=False, default=None,
                        help='Optimize masks for this many graph pairs per explainer batch')
    parser.add_argument('--explainer_max_pairs', type=int, required=False, default=None,
                        help='Only explain the first N graph pairs; useful for smoke tests')
    parser.add_argument('--explainer_train_ratios', required=False, default=None,
                        help='Comma-separated train keep ratios for explainer optimization')
    parser.add_argument('--explainer_strategy', required=False, default=None,
                        choices=['ste_keep_all', 'cem_drop_isolated', 'node_aware_ste_drop_isolated'],
                        help='Explainer training/evaluation strategy')
    parser.add_argument('--explainer_node_prune_mode', required=False, default=None,
                        choices=['keep_all', 'drop_isolated'],
                        help='Subgraph node pruning mode for explanation evaluation')
    parser.add_argument('--explainer_cem_samples', type=int, required=False, default=None,
                        help='Number of CEM candidates per iteration for cem_drop_isolated')
    parser.add_argument('--explainer_cem_elite_frac', type=float, required=False, default=None,
                        help='Elite candidate fraction for cem_drop_isolated')
    parser.add_argument('--explainer_cem_alpha', type=float, required=False, default=None,
                        help='EMA update weight for cem_drop_isolated logits')
    parser.add_argument('--explainer_cem_noise_scale', type=float, required=False, default=None,
                        help='Candidate noise scale for cem_drop_isolated')

    args = parser.parse_args()

    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be at least 1")

    if args.outputdir is None and args.debug is False:
        args.outputdir = generate_output_dir(args, custom_desc=args.label)
        os.makedirs(args.outputdir, exist_ok=True)
        print("Created outputdir: {}".format(args.outputdir))

    # In debug mode, if outputdir is not specified, don't create one
    if args.debug and args.outputdir is None:
        print("Debug mode: No output directory created")

    print("\033[1;31mnum_epochs: ", args.num_epochs, "\033[0m")
    # Iter config items
    for config, desc, testing, explaining, resume_training, validating in iter_configs(args):
        # Setup GNNModel.
        gnn_model = GNNModel(config)
        if testing:
            model_test(gnn_model, args.test_outdir)
        elif explaining:
            model_explain(gnn_model)
        elif validating:
            model_validate(gnn_model)
        else:
            model_train(gnn_model, config, desc, restore=resume_training)

if __name__ == '__main__':
    main()
