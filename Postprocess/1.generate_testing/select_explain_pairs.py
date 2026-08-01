#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Select Dataset-1 graph pairs for explanation experiments.

The script samples positive pairs that are correctly retrieved by all selected
GGNN embedding results at poolsize 10000, and writes both a CSV manifest and
the graph-pair pickle files consumed by Models/gnn_model.py --explain.

It can also select false-positive pairs: negative pairs that are ranked above
the true positive pair by all selected GGNN embeddings.
"""

import argparse
import glob
import json
import os
import pickle
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from os.path import basename, dirname, join
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(os.environ.get("MLBCSD_CODE_ROOT", REPO_ROOT)).expanduser()
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()
RESULTS_ROOT = Path(
    os.environ.get("MLBCSD_RESULTS_ROOT", CODE_ROOT / "Outputs")
).expanduser()
DEFAULT_DATASET_DIR = str(DATA_ROOT / "DBs" / "Dataset-1_common_pkl_filtered")
DEFAULT_INPUTS_DIR = str(DATA_ROOT / "Inputs")
DEFAULT_MODEL_ROOT = str(RESULTS_ROOT / "EXPs")
DEFAULT_OUTPUT_DIR = str(DATA_ROOT / "Inputs" / "explain")
DEFAULT_TASKS = ["XA", "XO", "XC", "XA+XO", "XC+XO", "XA+XC+XO"]
GRAPH_DATA_BY_TYPE = None
GRAPH_SPECS = {
    "acfg_opc200": {
        "display": "acfg-opc200",
        "exp_dir": "acfg-opc200",
        "run_glob": "Output-acfg-opc200--*",
        "feature_pkl": "graph_func_dict_opcxxx_acfg.pkl",
        "output_pkl": "acfg_opc.pkl",
    },
    "acfg_opc_microcode": {
        "display": "acfg-opcxxx-microcode",
        "exp_dir": "acfg-opcxxx-microcode",
        "run_glob": "Output-acfg-opcxxx-microcode--*",
        "feature_pkl": "graph_func_dict_opcxxx_acfg_microcode.pkl",
        "output_pkl": "acfg_opc_microcode.pkl",
    },
    "acfg_opc_pcode": {
        "display": "acfg-opcxxx-pcode",
        "exp_dir": "acfg-opcxxx-pcode",
        "run_glob": "Output-acfg-opcxxx-pcode--*",
        "feature_pkl": "graph_func_dict_opcxxx_acfg_pcode.pkl",
        "output_pkl": "acfg_opc_pcode.pkl",
    },
    "bdg": {
        "display": "bdg",
        "exp_dir": "bdg-opcxxx",
        "run_glob": "Output-bdg-opcxxx-ggnn--*",
        "feature_pkl": "graph_func_dict_opcxxx_bdg.pkl",
        "output_pkl": "bdg_opc.pkl",
    },
    "ddsg": {
        "display": "ddsg",
        "exp_dir": "ddsg-opcxxx",
        "run_glob": "Output-ddsg-opcxxx-ggnn--*",
        "feature_pkl": "graph_func_dict_opcxxx_ddsg.pkl",
        "output_pkl": "ddsg_opc.pkl",
    },
    "dfg": {
        "display": "dfg",
        "exp_dir": "dfg-opcxxx",
        "run_glob": "Output-dfg-opcxxx-ggnn--*",
        "feature_pkl": "graph_func_dict_opcxxx_dfg.pkl",
        "output_pkl": "dfg_opc.pkl",
    },
    "lsfg": {
        "display": "lsfg",
        "exp_dir": "lsfg-opcxxx",
        "run_glob": "Output-lsfg-opcxxx-ggnn--*",
        "feature_pkl": "graph_func_dict_opcxxx_lsfg.pkl",
        "output_pkl": "lsfg_opc.pkl",
    },
    "pdg": {
        "display": "pdg",
        "exp_dir": "pdg-opcxxx",
        "run_glob": "Output-pdg-opcxxx-ggnn--*",
        "feature_pkl": "graph_func_dict_opcxxx_pdg.pkl",
        "output_pkl": "pdg_opc.pkl",
    },
    "sog": {
        "display": "sog",
        "exp_dir": "sog-opcxxx",
        "run_glob": "Output-sog-opcxxx-ggnn--*",
        "feature_pkl": "graph_func_dict_opcxxx_sog.pkl",
        "output_pkl": "sog_opc.pkl",
    },
}
DEFAULT_GRAPH_TYPES = list(GRAPH_SPECS.keys())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select positive Dataset-1 pairs for explanation experiments."
    )
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--inputs-dir", default=DEFAULT_INPUTS_DIR)
    parser.add_argument("--model-root", default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--selection-mode",
        choices=["positive_correct", "fp_top1", "fn_anyneg"],
        default="positive_correct",
        help=(
            "positive_correct preserves the original behavior. fp_top1 selects "
            "negative pairs whose aggregate GGNN similarity is the top candidate "
            "for an anchor and exceeds the true positive similarity for every "
            "selected model. fn_anyneg selects true positive pairs where some "
            "negative in the pool has higher similarity than the positive for "
            "every selected model (i.e., positives the models mis-rank)."
        ),
    )
    parser.add_argument(
        "--from-selected-csv",
        default=None,
        help=(
            "Materialize graph-pair PKLs from an existing selected-pair CSV "
            "instead of re-running selection."
        ),
    )
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument(
        "--graph-types",
        nargs="+",
        default=None,
        help=(
            "Graph types to write and structurally filter. Default: all explanation graph types. "
            f"Choices: {', '.join(DEFAULT_GRAPH_TYPES)}"
        ),
    )
    parser.add_argument(
        "--model-graph-types",
        nargs="+",
        default=None,
        help=(
            "Graph types whose GGNN embeddings are used for correctness filtering. "
            "Default: same as --graph-types."
        ),
    )
    parser.add_argument("--num-pairs", type=int, default=300)
    parser.add_argument("--per-task", type=int, default=None)
    parser.add_argument("--poolsize", type=int, default=10000)
    parser.add_argument(
        "--fp-min-models",
        type=int,
        default=None,
        help=(
            "Minimum number of selected models that must rank the FP pair above "
            "the true positive pair. Default: all selected models."
        ),
    )
    parser.add_argument(
        "--fn-min-models",
        type=int,
        default=None,
        help=(
            "Minimum number of selected models that must mis-rank the positive "
            "pair (some negative beats it). Default: all selected models."
        ),
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--min-nodes", type=int, default=10)
    parser.add_argument("--max-nodes", type=int, default=500)
    parser.add_argument("--min-edge-node-ratio", type=float, default=1.0)
    parser.add_argument("--max-edge-node-ratio", type=float, default=5.0)
    parser.add_argument("--chunksize", type=int, default=500000)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of tasks to process in parallel. Parallelism is task-level; "
            "each worker loads graph data and scans its task's negative CSVs."
        ),
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=None,
        help="Only use the first N model result pkls; useful for smoke tests.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def task_to_slug(task):
    return task.lower()


def pair_csv_path(dataset_dir, task, pos=True):
    prefix = "pos" if pos else "neg"
    return join(
        dataset_dir,
        "exps",
        f"{prefix}-{task_to_slug(task)}-1000-10000_Ds1.csv",
    )


def load_pair_csv(path):
    return pd.read_csv(path, index_col=0)


def normalize_fva(value):
    if isinstance(value, str):
        return value.lower()
    if pd.isna(value):
        return value
    return hex(int(value)).lower()


def graph_stats(graph_record):
    row, _col, _data, n_row, _n_col = graph_record["graph"]
    n_nodes = int(n_row)
    n_edges = int(len(row))
    ratio = float(n_edges) / n_nodes if n_nodes else float("inf")
    return n_nodes, n_edges, ratio


def load_graph_data(inputs_dir, graph_type):
    spec = graph_spec(graph_type)
    path = join(inputs_dir, "Dataset-1_testing", spec["feature_pkl"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing graph feature pickle: {path}")
    with open(path, "rb") as f:
        return pickle.load(f), path


def load_graph_data_by_type(inputs_dir, graph_types):
    graph_data_by_type = {}
    graph_paths = {}
    for graph_type in graph_types:
        graph_data, graph_path = load_graph_data(inputs_dir, graph_type)
        graph_data_by_type[graph_type] = graph_data
        graph_paths[graph_type] = graph_path
    return graph_data_by_type, graph_paths


def normalize_graph_type(graph_type):
    graph_type = graph_type.replace("-", "_")
    aliases = {
        "acfg_opc": "acfg_opc200",
        "acfg_opcxxx_microcode": "acfg_opc_microcode",
        "acfg_opcxxx_pcode": "acfg_opc_pcode",
    }
    return aliases.get(graph_type, graph_type)


def graph_spec(graph_type):
    graph_type = normalize_graph_type(graph_type)
    if graph_type not in GRAPH_SPECS:
        raise ValueError(
            f"Unknown graph type {graph_type!r}. "
            f"Known: {', '.join(DEFAULT_GRAPH_TYPES)}"
        )
    return GRAPH_SPECS[graph_type]


def get_graph_record(graph_data, idb_path, fva):
    funcs = graph_data.get(idb_path)
    if funcs is None:
        return None
    return funcs.get(normalize_fva(fva))


def add_structure_columns(df, graph_data_by_type, args):
    keep = np.ones(len(df), dtype=bool)
    stat_cols = {}

    for graph_type, graph_data in graph_data_by_type.items():
        for side in ("1", "2"):
            nodes_col = f"{graph_type}_nodes_{side}"
            edges_col = f"{graph_type}_edges_{side}"
            ratio_col = f"{graph_type}_edge_node_ratio_{side}"
            nodes_values = []
            edges_values = []
            ratio_values = []
            side_keep = []

            for row in df.itertuples(index=False):
                idb_path = getattr(row, f"idb_path_{side}")
                fva = getattr(row, f"fva_{side}")
                record = get_graph_record(graph_data, idb_path, fva)
                if record is None:
                    nodes_values.append(np.nan)
                    edges_values.append(np.nan)
                    ratio_values.append(np.nan)
                    side_keep.append(False)
                    continue

                n_nodes, n_edges, ratio = graph_stats(record)
                nodes_values.append(n_nodes)
                edges_values.append(n_edges)
                ratio_values.append(ratio)
                side_keep.append(
                    args.min_nodes <= n_nodes <= args.max_nodes
                    and args.min_edge_node_ratio <= ratio <= args.max_edge_node_ratio
                )

            stat_cols[nodes_col] = nodes_values
            stat_cols[edges_col] = edges_values
            stat_cols[ratio_col] = ratio_values
            keep &= np.asarray(side_keep, dtype=bool)

    for col, values in stat_cols.items():
        df[col] = values
    return df, keep


def normalize_graph_types(graph_types):
    if graph_types is None:
        return list(DEFAULT_GRAPH_TYPES)
    return [normalize_graph_type(graph_type) for graph_type in graph_types]


def discover_latest_run_dirs(model_root, graph_types=None):
    graph_types = normalize_graph_types(graph_types)
    run_dirs = {}
    for graph_type in graph_types:
        spec = graph_spec(graph_type)
        pattern = join(model_root, spec["exp_dir"], spec["run_glob"])
        candidates = [p for p in glob.glob(pattern) if os.path.isdir(p)]
        if not candidates:
            raise FileNotFoundError(
                f"No default GGNN run found for {spec['display']}: {pattern}"
            )
        run_dirs[graph_type] = sorted(candidates)[-1]
    return run_dirs


def discover_model_pkls(model_root, graph_types=None, max_models=None):
    run_dirs = discover_latest_run_dirs(model_root, graph_types)
    model_items = []
    for graph_type, run_dir in sorted(run_dirs.items()):
        pkl_path = join(run_dir, "0", "last", "testing_Dataset-1.pkl")
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"No repeat-0 testing result found: {pkl_path}")
        spec = graph_spec(graph_type)
        model_items.append(
            {
                "graph_type": graph_type,
                "display": spec["display"],
                "repeat": "0",
                "run_dir": run_dir,
                "pkl_path": pkl_path,
                "name": f"{spec['display']}/repeat_0",
            }
        )
    if max_models is not None:
        model_items = model_items[:max_models]
    return model_items, run_dirs


def load_embeddings(path, device):
    with open(path, "rb") as f:
        embeddings = pickle.load(f)
    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.as_tensor(embeddings)
    return embeddings.to(device)


def load_embeddings_by_model(model_items, device):
    embeddings_by_name = {}
    for model_item in model_items:
        print(f"[D] Loading embeddings: {model_item['name']}", flush=True)
        embeddings_by_name[model_item["name"]] = load_embeddings(
            model_item["pkl_path"], device
        )
    return embeddings_by_name


def release_embeddings(embeddings_by_name, device):
    embeddings_by_name.clear()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def cosine_for_indices(embeddings, idx_1, idx_2):
    idx_1 = np.asarray(idx_1, dtype=np.int64).copy()
    idx_2 = np.asarray(idx_2, dtype=np.int64).copy()
    i1 = torch.as_tensor(idx_1, dtype=torch.long, device=embeddings.device)
    i2 = torch.as_tensor(idx_2, dtype=torch.long, device=embeddings.device)
    sims = F.cosine_similarity(embeddings[i1], embeddings[i2], dim=1)
    return sims.detach().cpu().numpy()


def compute_positive_sims(df_pos, embeddings):
    return cosine_for_indices(
        embeddings,
        df_pos["idx_1"].to_numpy(np.int64),
        df_pos["idx_2"].to_numpy(np.int64),
    )


def compute_max_negative_sims(neg_csv, candidate_idx1, embeddings, poolsize, chunksize):
    needed_per_anchor = max(poolsize - 1, 0)
    candidate_idx1 = set(int(x) for x in candidate_idx1)
    counts = defaultdict(int)
    max_sims = {idx: -float("inf") for idx in candidate_idx1}
    if needed_per_anchor == 0:
        return max_sims
    usecols = ["idx_1", "idx_2"]

    reader = pd.read_csv(neg_csv, usecols=usecols, chunksize=chunksize)
    for chunk in tqdm(reader, desc=f"scan {basename(neg_csv)}", unit="chunk"):
        if not candidate_idx1:
            break
        chunk = chunk[chunk["idx_1"].isin(candidate_idx1)]
        if chunk.empty:
            continue

        selected_frames = []
        for idx_1, group in chunk.groupby("idx_1", sort=False):
            idx_1 = int(idx_1)
            remaining = needed_per_anchor - counts[idx_1]
            if remaining <= 0:
                continue
            take = group.head(remaining)
            counts[idx_1] += len(take)
            selected_frames.append(take)
            if counts[idx_1] >= needed_per_anchor:
                candidate_idx1.discard(idx_1)

        if not selected_frames:
            continue
        selected = pd.concat(selected_frames, ignore_index=True)
        sims = cosine_for_indices(
            embeddings,
            selected["idx_1"].to_numpy(np.int64),
            selected["idx_2"].to_numpy(np.int64),
        )
        selected_idx1 = selected["idx_1"].to_numpy(np.int64)
        for idx_1, sim in zip(selected_idx1, sims):
            if sim > max_sims[int(idx_1)]:
                max_sims[int(idx_1)] = float(sim)

    missing = [idx for idx, count in counts.items() if count < needed_per_anchor]
    never_seen = sorted(candidate_idx1 - set(counts.keys()))
    if missing or never_seen:
        print(
            "[W] Some anchors have fewer negatives than requested: "
            f"partial={len(missing)}, never_seen={len(never_seen)}"
        )
    return max_sims


def compute_max_negative_sims_for_models(
    neg_csv,
    candidate_idx1,
    embeddings_by_name,
    poolsize,
    chunksize,
):
    needed_per_anchor = max(poolsize - 1, 0)
    active_idx1 = set(int(x) for x in candidate_idx1)
    counts = defaultdict(int)
    max_sims_by_model = {
        name: {idx: -float("inf") for idx in active_idx1}
        for name in embeddings_by_name
    }
    if needed_per_anchor == 0:
        return max_sims_by_model

    reader = pd.read_csv(neg_csv, usecols=["idx_1", "idx_2"], chunksize=chunksize)
    for chunk in tqdm(reader, desc=f"scan {basename(neg_csv)}", unit="chunk"):
        if not active_idx1:
            break
        chunk = chunk[chunk["idx_1"].isin(active_idx1)]
        if chunk.empty:
            continue

        selected_frames = []
        for idx_1, group in chunk.groupby("idx_1", sort=False):
            idx_1 = int(idx_1)
            remaining = needed_per_anchor - counts[idx_1]
            if remaining <= 0:
                continue
            take = group.head(remaining)
            counts[idx_1] += len(take)
            selected_frames.append(take)
            if counts[idx_1] >= needed_per_anchor:
                active_idx1.discard(idx_1)

        if not selected_frames:
            continue
        selected = pd.concat(selected_frames, ignore_index=True)
        idx_1_values = selected["idx_1"].to_numpy(np.int64)
        idx_2_values = selected["idx_2"].to_numpy(np.int64)
        for model_name, embeddings in embeddings_by_name.items():
            sims = cosine_for_indices(embeddings, idx_1_values, idx_2_values)
            max_sims = max_sims_by_model[model_name]
            for idx_1, sim in zip(idx_1_values, sims):
                idx_1 = int(idx_1)
                if sim > max_sims[idx_1]:
                    max_sims[idx_1] = float(sim)

    missing = [idx for idx, count in counts.items() if count < needed_per_anchor]
    never_seen = sorted(active_idx1 - set(counts.keys()))
    if missing or never_seen:
        print(
            "[W] Some anchors have fewer negatives than requested: "
            f"partial={len(missing)}, never_seen={len(never_seen)}",
            flush=True,
        )
    return max_sims_by_model


def compute_fp_top1_for_models(
    neg_csv,
    df_pos,
    embeddings_by_name,
    poolsize,
    chunksize,
):
    needed_per_anchor = max(poolsize - 1, 0)
    active_idx1 = set(int(x) for x in df_pos["idx_1"].unique())
    counts = defaultdict(int)
    top_records = {}
    top_scores = {idx: -float("inf") for idx in active_idx1}

    if needed_per_anchor == 0:
        return top_records

    usecols = [
        "idb_path_1",
        "fva_1",
        "idx_1",
        "idb_path_2",
        "fva_2",
        "idx_2",
        "db_type",
        "func_name_1",
        "func_name_2",
    ]
    reader = pd.read_csv(neg_csv, usecols=usecols, chunksize=chunksize)
    for chunk in tqdm(reader, desc=f"scan {basename(neg_csv)}", unit="chunk"):
        if not active_idx1:
            break
        chunk = chunk[chunk["idx_1"].isin(active_idx1)]
        if chunk.empty:
            continue

        selected_frames = []
        for idx_1, group in chunk.groupby("idx_1", sort=False):
            idx_1 = int(idx_1)
            remaining = needed_per_anchor - counts[idx_1]
            if remaining <= 0:
                continue
            take = group.head(remaining)
            counts[idx_1] += len(take)
            selected_frames.append(take)
            if counts[idx_1] >= needed_per_anchor:
                active_idx1.discard(idx_1)

        if not selected_frames:
            continue
        selected = pd.concat(selected_frames, ignore_index=True)
        idx_1_values = selected["idx_1"].to_numpy(np.int64)
        idx_2_values = selected["idx_2"].to_numpy(np.int64)

        sim_columns = {}
        sim_arrays = []
        for model_name, embeddings in embeddings_by_name.items():
            sims = cosine_for_indices(embeddings, idx_1_values, idx_2_values)
            sim_columns[model_name] = sims
            sim_arrays.append(sims)
        aggregate_scores = np.vstack(sim_arrays).mean(axis=0)
        selected = selected.reset_index(drop=True)
        selected["__fp_score"] = aggregate_scores

        for idx_1, group in selected.groupby("idx_1", sort=False):
            idx_1 = int(idx_1)
            best_pos = group["__fp_score"].idxmax()
            score = float(selected.at[best_pos, "__fp_score"])
            if score <= top_scores[idx_1]:
                continue

            record = selected.loc[best_pos].drop(labels=["__fp_score"]).to_dict()
            record["fp_rank_score"] = score
            for model_name, sims in sim_columns.items():
                record[f"{model_name}_top1_neg_sim"] = float(sims[best_pos])
            top_records[idx_1] = record
            top_scores[idx_1] = score

    missing = [idx for idx, count in counts.items() if count < needed_per_anchor]
    never_seen = sorted(active_idx1 - set(counts.keys()))
    if missing or never_seen:
        print(
            "[W] Some anchors have fewer negatives than requested: "
            f"partial={len(missing)}, never_seen={len(never_seen)}",
            flush=True,
        )
    return top_records


def filter_task_by_all_models(df_task, neg_csv, model_items, args):
    embeddings_by_name = load_embeddings_by_model(model_items, args.device)
    try:
        for model_item in model_items:
            model_name = model_item["name"]
            pos_col = f"{model_name}_pos_sim"
            df_task[pos_col] = compute_positive_sims(
                df_task, embeddings_by_name[model_name]
            )

        max_neg_by_model = compute_max_negative_sims_for_models(
            neg_csv,
            df_task["idx_1"].unique(),
            embeddings_by_name,
            args.poolsize,
            args.chunksize,
        )
    finally:
        release_embeddings(embeddings_by_name, args.device)

    ok_cols = []
    counts_after_model = {}
    for model_item in model_items:
        model_name = model_item["name"]
        pos_col = f"{model_name}_pos_sim"
        neg_col = f"{model_name}_max_neg_sim"
        ok_col = f"{model_name}_correct_at_p{args.poolsize}"
        df_task[neg_col] = [
            max_neg_by_model[model_name].get(int(x), -float("inf"))
            for x in df_task["idx_1"]
        ]
        df_task[ok_col] = df_task[pos_col] >= df_task[neg_col]
        ok_cols.append(ok_col)
        counts_after_model[model_name] = int(df_task[ok_col].sum())

    all_ok = np.ones(len(df_task), dtype=bool)
    for ok_col in ok_cols:
        all_ok &= df_task[ok_col].to_numpy(dtype=bool)
    df_task = df_task[all_ok].copy()
    return df_task, ok_cols, counts_after_model


def select_fp_pairs_for_task(task, graph_data_by_type, model_items, args):
    pos_csv = pair_csv_path(args.dataset_dir, task, pos=True)
    neg_csv = pair_csv_path(args.dataset_dir, task, pos=False)
    if not os.path.exists(pos_csv):
        raise FileNotFoundError(f"Missing positive pair file: {pos_csv}")
    if not os.path.exists(neg_csv):
        raise FileNotFoundError(f"Missing negative pair file: {neg_csv}")

    df_pos = load_pair_csv(pos_csv)
    df_pos["task"] = task
    before = len(df_pos)
    df_pos, positive_structure_keep = add_structure_columns(
        df_pos,
        graph_data_by_type,
        args,
    )
    df_pos = df_pos[positive_structure_keep].copy()
    counts = {"positive_pairs": before, "after_positive_structure": len(df_pos)}
    print(
        f"[D] {task}: {before} positives, {len(df_pos)} after positive structure filters",
        flush=True,
    )

    embeddings_by_name = load_embeddings_by_model(model_items, args.device)
    try:
        for model_item in model_items:
            model_name = model_item["name"]
            pos_col = f"{model_name}_pos_sim"
            df_pos[pos_col] = compute_positive_sims(
                df_pos,
                embeddings_by_name[model_name],
            )

        print(
            f"[D] {task}: finding aggregate top-1 negatives for {len(model_items)} models",
            flush=True,
        )
        top_records = compute_fp_top1_for_models(
            neg_csv,
            df_pos,
            embeddings_by_name,
            args.poolsize,
            args.chunksize,
        )
    finally:
        release_embeddings(embeddings_by_name, args.device)

    rows = []
    for _idx, pos_row in df_pos.iterrows():
        idx_1 = int(pos_row["idx_1"])
        top_record = top_records.get(idx_1)
        if top_record is None:
            continue

        row = dict(top_record)
        row["task"] = task
        row["pos_idb_path_2"] = pos_row["idb_path_2"]
        row["pos_fva_2"] = pos_row["fva_2"]
        row["pos_idx_2"] = int(pos_row["idx_2"])
        row["pos_func_name_2"] = pos_row["func_name_2"]
        row["pos_db_type"] = pos_row["db_type"]

        fp_hits = 0
        for model_item in model_items:
            model_name = model_item["name"]
            pos_col = f"{model_name}_pos_sim"
            neg_col = f"{model_name}_top1_neg_sim"
            ok_col = f"{model_name}_fp_at_p{args.poolsize}"
            row[pos_col] = float(pos_row[pos_col])
            row[ok_col] = float(row[neg_col]) > float(pos_row[pos_col])
            fp_hits += int(bool(row[ok_col]))
        row["fp_hit_models"] = fp_hits
        row["fp_required_models"] = args.fp_min_models
        row["fp_all_models"] = fp_hits == len(model_items)
        rows.append(row)

    df_fp = pd.DataFrame(rows)
    counts["after_top1_negative"] = len(df_fp)
    if df_fp.empty:
        raise RuntimeError(f"Task {task} has no aggregate top-1 negatives.")

    df_fp, fp_structure_keep = add_structure_columns(df_fp, graph_data_by_type, args)
    df_fp = df_fp[fp_structure_keep].copy()
    counts["after_fp_structure"] = len(df_fp)

    fp_cols = []
    counts_after_model = {}
    for model_item in model_items:
        model_name = model_item["name"]
        ok_col = f"{model_name}_fp_at_p{args.poolsize}"
        fp_cols.append(ok_col)
        counts_after_model[model_name] = int(df_fp[ok_col].sum())
        counts[f"fp_{model_name}"] = counts_after_model[model_name]

    df_fp = df_fp[df_fp["fp_hit_models"] >= args.fp_min_models].copy()
    counts["after_all_models"] = len(df_fp)
    print(f"[D] {task}: {len(df_fp)} FP pairs remain after all models", flush=True)

    if len(df_fp) < args.per_task:
        raise RuntimeError(
            f"Task {task} has only {len(df_fp)} eligible FP pairs; "
            f"need {args.per_task}. Counts: {counts}"
        )

    selected = df_fp.sample(n=args.per_task, random_state=args.seed).copy()
    selected["selected"] = True
    return selected, counts, fp_cols


def select_fn_pairs_for_task(task, graph_data_by_type, model_items, args):
    pos_csv = pair_csv_path(args.dataset_dir, task, pos=True)
    neg_csv = pair_csv_path(args.dataset_dir, task, pos=False)
    if not os.path.exists(pos_csv):
        raise FileNotFoundError(f"Missing positive pair file: {pos_csv}")
    if not os.path.exists(neg_csv):
        raise FileNotFoundError(f"Missing negative pair file: {neg_csv}")

    df = load_pair_csv(pos_csv)
    df["task"] = task
    before = len(df)
    df, structure_keep = add_structure_columns(df, graph_data_by_type, args)
    df = df[structure_keep].copy()
    counts = {"positive_pairs": before, "after_structure": len(df)}
    print(
        f"[D] {task}: {before} positives, {len(df)} after structure filters",
        flush=True,
    )

    embeddings_by_name = load_embeddings_by_model(model_items, args.device)
    try:
        for model_item in model_items:
            model_name = model_item["name"]
            pos_col = f"{model_name}_pos_sim"
            df[pos_col] = compute_positive_sims(
                df, embeddings_by_name[model_name]
            )

        print(
            f"[D] {task}: computing max negative sims for {len(model_items)} models",
            flush=True,
        )
        max_neg_by_model = compute_max_negative_sims_for_models(
            neg_csv,
            df["idx_1"].unique(),
            embeddings_by_name,
            args.poolsize,
            args.chunksize,
        )
    finally:
        release_embeddings(embeddings_by_name, args.device)

    fn_cols = []
    counts_after_model = {}
    for model_item in model_items:
        model_name = model_item["name"]
        pos_col = f"{model_name}_pos_sim"
        neg_col = f"{model_name}_max_neg_sim"
        ok_col = f"{model_name}_fn_at_p{args.poolsize}"
        df[neg_col] = [
            max_neg_by_model[model_name].get(int(x), -float("inf"))
            for x in df["idx_1"]
        ]
        df[ok_col] = df[pos_col] < df[neg_col]
        fn_cols.append(ok_col)
        counts_after_model[model_name] = int(df[ok_col].sum())
        counts[f"fn_{model_name}"] = counts_after_model[model_name]

    df["fn_hit_models"] = (
        sum(df[c].astype(int) for c in fn_cols)
        if fn_cols else 0
    )
    df["fn_required_models"] = args.fn_min_models
    df["fn_all_models"] = df["fn_hit_models"] == len(model_items)

    df = df[df["fn_hit_models"] >= args.fn_min_models].copy()
    counts["after_all_models"] = len(df)
    print(f"[D] {task}: {len(df)} FN pairs remain after all models", flush=True)

    if len(df) < args.per_task:
        raise RuntimeError(
            f"Task {task} has only {len(df)} eligible FN pairs; "
            f"need {args.per_task}. Counts: {counts}"
        )

    selected = df.sample(n=args.per_task, random_state=args.seed).copy()
    selected["selected"] = True
    return selected, counts, fn_cols


def select_pairs_for_task(task, graph_data_by_type, model_items, args):
    pos_csv = pair_csv_path(args.dataset_dir, task, pos=True)
    neg_csv = pair_csv_path(args.dataset_dir, task, pos=False)
    if not os.path.exists(pos_csv):
        raise FileNotFoundError(f"Missing positive pair file: {pos_csv}")
    if not os.path.exists(neg_csv):
        raise FileNotFoundError(f"Missing negative pair file: {neg_csv}")

    df = load_pair_csv(pos_csv)
    df["task"] = task
    before = len(df)
    df, structure_keep = add_structure_columns(df, graph_data_by_type, args)
    df = df[structure_keep].copy()
    counts = {"positive_pairs": before, "after_structure": len(df)}
    print(
        f"[D] {task}: {before} positives, {len(df)} after structure filters",
        flush=True,
    )

    print(
        f"[D] {task}: checking {len(model_items)} models with one negative scan",
        flush=True,
    )
    df, ok_cols, counts_after_model = filter_task_by_all_models(
        df, neg_csv, model_items, args
    )
    for model_name, count in counts_after_model.items():
        counts[f"correct_{model_name}"] = count
    counts["after_all_models"] = len(df)
    print(f"[D] {task}: {len(df)} remain after all models", flush=True)

    if len(df) < args.per_task:
        raise RuntimeError(
            f"Task {task} has only {len(df)} eligible pairs; "
            f"need {args.per_task}. Counts: {counts}"
        )

    selected = df.sample(n=args.per_task, random_state=args.seed).copy()
    selected["selected"] = True
    return selected, counts, ok_cols


def select_pairs_for_task_worker(task, graph_types, model_items, args):
    global GRAPH_DATA_BY_TYPE
    if GRAPH_DATA_BY_TYPE is None:
        print(f"[D] {task}: loading graph data in worker", flush=True)
        GRAPH_DATA_BY_TYPE, _graph_paths = load_graph_data_by_type(
            args.inputs_dir, graph_types
        )
    if args.selection_mode == "fp_top1":
        selected, counts, ok_cols = select_fp_pairs_for_task(
            task,
            GRAPH_DATA_BY_TYPE,
            model_items,
            args,
        )
    elif args.selection_mode == "fn_anyneg":
        selected, counts, ok_cols = select_fn_pairs_for_task(
            task,
            GRAPH_DATA_BY_TYPE,
            model_items,
            args,
        )
    else:
        selected, counts, ok_cols = select_pairs_for_task(
            task,
            GRAPH_DATA_BY_TYPE,
            model_items,
            args,
        )
    return task, selected, counts, ok_cols


def make_explain_pair(row, graph_data):
    rec_1 = get_graph_record(graph_data, row["idb_path_1"], row["fva_1"])
    rec_2 = get_graph_record(graph_data, row["idb_path_2"], row["fva_2"])
    if rec_1 is None or rec_2 is None:
        raise KeyError(f"Missing graph record for selected pair idx={row.name}")
    return (
        {"graph": rec_1["graph"], "opc": rec_1["opc"]},
        {"graph": rec_2["graph"], "opc": rec_2["opc"]},
    )


def ensure_outputs_can_write(args, graph_types):
    os.makedirs(args.output_dir, exist_ok=True)
    csv_name = selected_csv_name(args)
    manifest_name = selected_manifest_name(args)
    paths = [
        join(args.output_dir, csv_name),
        join(args.output_dir, manifest_name),
    ]
    paths.extend(join(args.output_dir, graph_spec(graph_type)["output_pkl"]) for graph_type in graph_types)
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist. Use --overwrite to replace them:\n"
            + "\n".join(existing)
        )


def selected_csv_name(args):
    if args.selection_mode == "fp_top1":
        return f"explain_fp_pairs_{args.num_pairs}.csv"
    if args.selection_mode == "fn_anyneg":
        return f"explain_fn_pairs_{args.num_pairs}.csv"
    return f"explain_pairs_{args.num_pairs}.csv"


def selected_manifest_name(args):
    if args.selection_mode == "fp_top1":
        return "explain_fp_pairs_manifest.json"
    if args.selection_mode == "fn_anyneg":
        return "explain_fn_pairs_manifest.json"
    return "explain_pairs_manifest.json"


def write_outputs(selected_df, graph_data_by_type, graph_paths, model_items, run_dirs, counts, args):
    graph_types = list(graph_data_by_type.keys())
    ensure_outputs_can_write(args, graph_types)

    csv_path = join(args.output_dir, selected_csv_name(args))
    selected_df.to_csv(csv_path)

    pkl_paths = {}
    for graph_type, graph_data in graph_data_by_type.items():
        pairs = [make_explain_pair(row, graph_data) for _idx, row in selected_df.iterrows()]
        pkl_path = join(args.output_dir, graph_spec(graph_type)["output_pkl"])
        with open(pkl_path, "wb") as f:
            pickle.dump(pairs, f)
        pkl_paths[graph_type] = pkl_path

    manifest = {
        "dataset_dir": args.dataset_dir,
        "inputs_dir": args.inputs_dir,
        "model_root": args.model_root,
        "selection_mode": args.selection_mode,
        "fp_rank_score": "mean selected GGNN cosine similarity"
        if args.selection_mode == "fp_top1" else None,
        "fp_min_models": args.fp_min_models
        if args.selection_mode == "fp_top1" else None,
        "fn_min_models": args.fn_min_models
        if args.selection_mode == "fn_anyneg" else None,
        "tasks": args.tasks,
        "num_pairs": args.num_pairs,
        "per_task": args.per_task,
        "poolsize": args.poolsize,
        "seed": args.seed,
        "node_range": [args.min_nodes, args.max_nodes],
        "edge_node_ratio_range": [
            args.min_edge_node_ratio,
            args.max_edge_node_ratio,
        ],
        "graph_feature_paths": graph_paths,
        "ggnn_run_dirs": run_dirs,
        "ggnn_model_pkls": model_items,
        "counts": counts,
        "outputs": {"csv": csv_path, "pkls": pkl_paths},
        "task_distribution": selected_df["task"].value_counts().sort_index().to_dict(),
    }
    manifest_path = join(args.output_dir, selected_manifest_name(args))
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(f"[D] Wrote {csv_path}")
    for graph_type, pkl_path in pkl_paths.items():
        print(f"[D] Wrote {graph_type}: {pkl_path}")
    print(f"[D] Wrote {manifest_path}")


def materialize_pkls_from_selected_csv(args):
    output_graph_types = normalize_graph_types(args.graph_types)
    selected_csv = Path(args.from_selected_csv)
    if not selected_csv.exists():
        raise FileNotFoundError(f"Missing selected-pair CSV: {selected_csv}")
    os.makedirs(args.output_dir, exist_ok=True)

    graph_data_by_type, graph_paths = load_graph_data_by_type(args.inputs_dir, output_graph_types)
    selected_df = pd.read_csv(selected_csv, index_col=0)
    if selected_df.empty:
        raise ValueError(f"Selected-pair CSV is empty: {selected_csv}")

    pkl_paths = {}
    for graph_type, graph_data in graph_data_by_type.items():
        pkl_path = join(args.output_dir, graph_spec(graph_type)["output_pkl"])
        if os.path.exists(pkl_path) and not args.overwrite:
            raise FileExistsError(f"Output exists; use --overwrite: {pkl_path}")
        pairs = [make_explain_pair(row, graph_data) for _idx, row in selected_df.iterrows()]
        with open(pkl_path, "wb") as f:
            pickle.dump(pairs, f)
        pkl_paths[graph_type] = pkl_path
        print(f"[D] Wrote {graph_type}: {pkl_path}", flush=True)

    manifest_path = join(args.output_dir, "materialized_from_selected_manifest.json")
    manifest = {
        "mode": "materialize_from_selected_csv",
        "selected_csv": str(selected_csv),
        "num_pairs": int(len(selected_df)),
        "graph_feature_paths": graph_paths,
        "outputs": {"pkls": pkl_paths},
        "task_distribution": selected_df["task"].value_counts().sort_index().to_dict()
        if "task" in selected_df else {},
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"[D] Wrote {manifest_path}", flush=True)


def main():
    args = parse_args()
    if args.from_selected_csv is not None:
        materialize_pkls_from_selected_csv(args)
        return
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.workers > 1 and args.device.startswith("cuda"):
        raise ValueError("--workers > 1 with --device cuda is not supported")
    if args.per_task is None:
        if args.num_pairs % len(args.tasks) != 0:
            raise ValueError("--num-pairs must be divisible by number of tasks")
        args.per_task = args.num_pairs // len(args.tasks)
    if args.per_task * len(args.tasks) != args.num_pairs:
        raise ValueError("--per-task * len(tasks) must equal --num-pairs")
    if args.workers > len(args.tasks):
        print(
            f"[W] --workers {args.workers} is larger than task count "
            f"{len(args.tasks)}; using {len(args.tasks)}",
            flush=True,
        )
        args.workers = len(args.tasks)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_graph_types = normalize_graph_types(args.graph_types)
    model_graph_types = (
        normalize_graph_types(args.model_graph_types)
        if args.model_graph_types is not None else output_graph_types
    )

    model_items, run_dirs = discover_model_pkls(
        args.model_root,
        graph_types=model_graph_types,
        max_models=args.max_models,
    )
    if args.fp_min_models is None:
        args.fp_min_models = len(model_items)
    if args.fp_min_models < 1 or args.fp_min_models > len(model_items):
        raise ValueError("--fp-min-models must be between 1 and number of models")
    if args.fn_min_models is None:
        args.fn_min_models = len(model_items)
    if args.fn_min_models < 1 or args.fn_min_models > len(model_items):
        raise ValueError("--fn-min-models must be between 1 and number of models")
    global GRAPH_DATA_BY_TYPE
    print("[D] Loading graph data in parent", flush=True)
    GRAPH_DATA_BY_TYPE, graph_paths = load_graph_data_by_type(args.inputs_dir, output_graph_types)
    ensure_outputs_can_write(args, output_graph_types)

    print("[D] Output graph types:", ", ".join(output_graph_types), flush=True)
    print("[D] Correctness model graph types:", ", ".join(model_graph_types), flush=True)
    print("[D] Model results:", flush=True)
    for item in model_items:
        print("   ", item["name"], item["pkl_path"], flush=True)

    selected_parts = []
    counts = {}
    if args.workers == 1:
        for task in args.tasks:
            if args.selection_mode == "fp_top1":
                selected, task_counts, _ok_cols = select_fp_pairs_for_task(
                    task,
                    GRAPH_DATA_BY_TYPE,
                    model_items,
                    args,
                )
            elif args.selection_mode == "fn_anyneg":
                selected, task_counts, _ok_cols = select_fn_pairs_for_task(
                    task,
                    GRAPH_DATA_BY_TYPE,
                    model_items,
                    args,
                )
            else:
                selected, task_counts, _ok_cols = select_pairs_for_task(
                    task,
                    GRAPH_DATA_BY_TYPE,
                    model_items,
                    args,
                )
            selected_parts.append(selected)
            counts[task] = task_counts
    else:
        print(f"[D] Processing tasks with {args.workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    select_pairs_for_task_worker,
                    task,
                    output_graph_types,
                    model_items,
                    args,
                ): task
                for task in args.tasks
            }
            results_by_task = {}
            for future in as_completed(futures):
                task = futures[future]
                task_name, selected, task_counts, _ok_cols = future.result()
                results_by_task[task_name] = selected
                counts[task_name] = task_counts
                print(f"[D] {task}: completed", flush=True)
        for task in args.tasks:
            selected_parts.append(results_by_task[task])

    selected_df = pd.concat(selected_parts, ignore_index=True)
    selected_df = selected_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    write_outputs(
        selected_df,
        GRAPH_DATA_BY_TYPE,
        graph_paths,
        model_items,
        run_dirs,
        counts,
        args,
    )


if __name__ == "__main__":
    main()
